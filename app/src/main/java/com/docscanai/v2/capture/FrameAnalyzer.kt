package com.docscanai.v2.capture

import android.graphics.Bitmap
import android.os.SystemClock
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.docscanai.v2.core.util.BitmapUtils
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import com.docscanai.v2.detection.DocumentPresenceGate
import com.docscanai.v2.detection.ImuMotionMonitor
import com.docscanai.v2.detection.PageDetector
import com.docscanai.v2.detection.QuadKalmanFilter
import com.docscanai.v2.detection.QuadProvenance
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.hypot
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * Atomic per-frame analysis output. Every field is published together in a single
 * [FrameAnalyzer.snapshot] assignment so consumers never observe torn frame metadata.
 */
data class FrameSnapshot(
    val quad: Quad? = null,
    val gatePass: Boolean = false,
    val gateScore: Double = 0.0,
    val autoCaptureEligible: Boolean = false,
    val clippedAtBorder: Boolean = false,
    val frameSignature: ByteArray? = null,
    val frameTimestampMs: Long = 0L,
    val frameAspectRatio: Float = PreviewFrameMapping.PREVIEW_ASPECT,
    val liveInferMs: Long = 0L,
    val docProb: Float? = null
)

/** Mean absolute difference in `[0, 1]` between two luma frame signatures, or `null` if incomparable. */
internal fun signatureMotionMad(a: ByteArray?, b: ByteArray?): Double? {
    if (a == null || b == null || a.size != b.size || a.isEmpty()) return null
    var sum = 0L
    for (i in a.indices) {
        sum += abs((a[i].toInt() and 0xFF) - (b[i].toInt() and 0xFF))
    }
    return sum.toDouble() / a.size / 255.0
}

/**
 * Live `ImageAnalysis.Analyzer` combining:
 *  - **Dual motion gate**: IMU (`gyro` / `linear accel`) OR 16x16 content MAD > [MOTION_SKIP_MAD].
 *  - **FairScan v1.2.0 FP32 ONNX** detection + segmentation-aware [PagePlausibility].
 *  - **8-state constant-velocity Kalman filter** ([QuadKalmanFilter]) for jitter-free corner tracking.
 */
class FrameAnalyzer(
    private val pageDetector: PageDetector,
    private val imuMotionMonitor: ImuMotionMonitor,
    private val scope: CoroutineScope,
    private val dispatcher: CoroutineDispatcher,
    private val documentPresenceGate: DocumentPresenceGate? = null,
    private val workingLongEdge: Int = 512
) : ImageAnalysis.Analyzer {

    private val kalman = QuadKalmanFilter(lostFrameTolerance = 4)
    private val stateLock = Any()
    private val busy = AtomicBoolean(false)

    @Volatile
    var paused: Boolean = false

    private var lastSignature: ByteArray? = null
    private var lastMotionLogAtMs = 0L
    private var lastDocGateScore: DocumentPresenceGate.Score? = null
    private var lastDocGateAtMs = 0L
    private var lastDocGateSig: ByteArray? = null
    private var trackingGeneration = 0L

    private val _snapshot = MutableStateFlow(FrameSnapshot())
    val snapshot: StateFlow<FrameSnapshot> = _snapshot.asStateFlow()

    override fun analyze(image: ImageProxy) {
        if (paused || !busy.compareAndSet(false, true)) {
            image.close()
            return
        }

        var full: Bitmap? = null
        val frame: Bitmap? = try {
            full = BitmapUtils.imageProxyToBitmap(image)
            if (full == null) null else BitmapUtils.downscaleToLongEdge(full, workingLongEdge)
        } catch (_: Throwable) {
            full?.let { runCatching { if (!it.isRecycled) it.recycle() } }
            null
        } finally {
            image.close()
        }

        val working = frame ?: run {
            busy.set(false)
            return
        }
        val timestampMs = SystemClock.elapsedRealtime()
        val aspectRatio = working.width.toFloat() / working.height.toFloat()

        try {
            scope.launch(dispatcher, start = CoroutineStart.ATOMIC) {
                try {
                    if (!isActive) return@launch
                    val gen = synchronized(stateLock) { trackingGeneration }
                    val signature = signatureOf(working)
                    val mad = synchronized(stateLock) {
                        val m = signatureMotionMad(lastSignature, signature)
                        lastSignature = signature
                        m
                    }

                    val imuMoving = imuMotionMonitor.isMoving
                    val madMoving = mad != null && mad > MOTION_SKIP_MAD
                    if (imuMoving || madMoving) {
                        if (timestampMs - lastMotionLogAtMs >= MOTION_LOG_INTERVAL_MS) {
                            lastMotionLogAtMs = timestampMs
                            Diag.log(
                                "FrameAnalyzer",
                                String.format(
                                    java.util.Locale.US,
                                    "motion skip imu=%b mad=%.3f",
                                    imuMoving, mad ?: -1.0
                                )
                            )
                        }
                        synchronized(stateLock) {
                            if (trackingGeneration == gen) {
                                kalman.reset()
                                publish(
                                    quad = null,
                                    gatePass = false,
                                    gateScore = 0.0,
                                    autoCaptureEligible = false,
                                    signature = signature,
                                    timestampMs = timestampMs,
                                    aspectRatio = aspectRatio
                                )
                            }
                        }
                        return@launch
                    }

                    val inferStart = SystemClock.elapsedRealtime()
                    val detection = try {
                        pageDetector.detectWithResult(working, fastLive = true)
                    } catch (_: Throwable) {
                        null
                    }
                    val liveInferMs = SystemClock.elapsedRealtime() - inferStart
                    val rawQuad = detection?.quad
                    val reportedDocProb = detection?.docProb
                        ?: (pageDetector as? com.docscanai.v2.detection.FairScanPageDetector)?.lastLiveDocProb

                    var accepted: Quad? = null
                    var autoEligible = false
                    var clippedAtBorder = false
                    var gateScore = 0.0

                    if (rawQuad != null) {
                        val builtInDocProb = detection.docProb
                        if (detection.provenance == QuadProvenance.SEGMENTATION_MODEL && builtInDocProb != null) {
                            val baseGate = PagePlausibility.evaluate(
                                working,
                                rawQuad,
                                "live",
                                detection,
                                runContentAnalysis = false
                            )
                            gateScore = baseGate.score
                            if (baseGate.passed) {
                                val (liveOk, autoOk) = evaluateDualHeadGate(builtInDocProb, detection.maskScore)
                                if (liveOk) {
                                    accepted = rawQuad
                                    clippedAtBorder = PagePlausibility.isQuadClippedAtBorder(rawQuad, working.width, working.height)
                                    autoEligible = autoOk && !clippedAtBorder
                                }
                            }
                        } else if (documentPresenceGate == null || detection.provenance != QuadProvenance.SEGMENTATION_MODEL) {
                            val gate = PagePlausibility.evaluate(
                                working,
                                rawQuad,
                                "live",
                                detection,
                                runContentAnalysis = true
                            )
                            gateScore = gate.score
                            if (gate.passed) {
                                accepted = rawQuad
                                clippedAtBorder = PagePlausibility.isQuadClippedAtBorder(rawQuad, working.width, working.height)
                                autoEligible = gate.autoCaptureEligible && !clippedAtBorder
                            }
                        } else {
                            val baseGate = PagePlausibility.evaluate(
                                working,
                                rawQuad,
                                "live",
                                detection,
                                runContentAnalysis = false
                            )
                            gateScore = baseGate.score
                            if (baseGate.passed) {
                                val cached = synchronized(stateLock) {
                                    val c = lastDocGateScore
                                    val canReuse = c != null &&
                                        trackingGeneration == gen &&
                                        (timestampMs - lastDocGateAtMs) < DOC_GATE_CACHE_MS &&
                                        (signatureMotionMad(lastDocGateSig, signature)?.let { it <= DOC_GATE_REUSE_MAD } == true)
                                    if (canReuse) c else null
                                }
                                val docScore = cached ?: runCatching {
                                    documentPresenceGate.evaluate(working)
                                }.getOrNull()?.also { score ->
                                    synchronized(stateLock) {
                                        if (trackingGeneration == gen) {
                                            lastDocGateScore = score
                                            lastDocGateAtMs = timestampMs
                                            lastDocGateSig = signature
                                        }
                                    }
                                }
                                if (docScore != null) {
                                    if (docScore.isDocumentLive) {
                                        accepted = rawQuad
                                        clippedAtBorder = PagePlausibility.isQuadClippedAtBorder(rawQuad, working.width, working.height)
                                        autoEligible = detection.maskScore >= DOC_GATE_MASK_AUTO_MIN &&
                                            docScore.isDocumentAuto && !clippedAtBorder
                                    }
                                } else {
                                    // Gate model failed to load/evaluate: fall back to content analysis.
                                    val fallback = PagePlausibility.evaluate(
                                        working,
                                        rawQuad,
                                        "live",
                                        detection,
                                        runContentAnalysis = true
                                    )
                                    gateScore = fallback.score
                                    if (fallback.passed) {
                                        accepted = rawQuad
                                        clippedAtBorder = PagePlausibility.isQuadClippedAtBorder(rawQuad, working.width, working.height)
                                        autoEligible = fallback.autoCaptureEligible && !clippedAtBorder
                                    }
                                }
                            }
                        }
                    }

                    val normalized = accepted?.let { normalize(it, working.width, working.height) }
                    val confidence = (detection?.maskScore ?: gateScore.takeIf { it > 0.0 } ?: 1.0)
                        .toFloat()
                        .coerceIn(0.3f, 1.0f)
                    val filtered = updateTrackingIfCurrent(gen, normalized, timestampMs, confidence) ?: return@launch
                    synchronized(stateLock) {
                        if (trackingGeneration == gen) {
                            publish(
                                quad = filtered.quad,
                                gatePass = accepted != null,
                                gateScore = gateScore,
                                autoCaptureEligible = autoEligible && accepted != null && imuMotionMonitor.isStill,
                                clippedAtBorder = clippedAtBorder && accepted != null,
                                signature = signature,
                                timestampMs = timestampMs,
                                aspectRatio = aspectRatio,
                                liveInferMs = liveInferMs,
                                docProb = reportedDocProb
                            )
                        }
                    }
                } finally {
                    runCatching { if (!working.isRecycled) working.recycle() }
                    busy.set(false)
                }
            }
        } catch (_: Throwable) {
            runCatching { if (!working.isRecycled) working.recycle() }
            busy.set(false)
        }
    }

    fun resetTracking() {
        synchronized(stateLock) {
            trackingGeneration++
            kalman.reset()
            lastSignature = null
            lastDocGateScore = null
            lastDocGateAtMs = 0L
            lastDocGateSig = null
            _snapshot.value = _snapshot.value.copy(
                quad = null,
                gatePass = false,
                gateScore = 0.0,
                autoCaptureEligible = false
            )
        }
    }

    fun release() {
        resetTracking()
        _snapshot.value = _snapshot.value.copy(
            frameSignature = null,
            frameTimestampMs = 0L
        )
    }

    private fun publish(
        quad: Quad?,
        gatePass: Boolean,
        gateScore: Double,
        autoCaptureEligible: Boolean,
        clippedAtBorder: Boolean = false,
        signature: ByteArray?,
        timestampMs: Long,
        aspectRatio: Float,
        liveInferMs: Long = 0L,
        docProb: Float? = null
    ) {
        _snapshot.value = FrameSnapshot(
            quad = quad,
            gatePass = gatePass,
            gateScore = gateScore,
            autoCaptureEligible = autoCaptureEligible,
            clippedAtBorder = clippedAtBorder,
            frameSignature = signature,
            frameTimestampMs = timestampMs,
            frameAspectRatio = aspectRatio,
            liveInferMs = liveInferMs,
            docProb = docProb
        )
    }

    private data class TrackingResult(val quad: Quad?)

    private fun isCurrentGeneration(gen: Long): Boolean =
        synchronized(stateLock) { trackingGeneration == gen }

    private fun updateTrackingIfCurrent(gen: Long, measured: Quad?, timestampMs: Long, confidence: Float): TrackingResult? {
        synchronized(stateLock) {
            if (trackingGeneration != gen) return null
            return TrackingResult(kalman.update(measured, timestampMs, confidence))
        }
    }

    private fun signatureOf(bitmap: Bitmap): ByteArray? = try {
        val small = Bitmap.createScaledBitmap(bitmap, SIG_EDGE, SIG_EDGE, true)
        try {
            val pixels = IntArray(SIG_EDGE * SIG_EDGE)
            small.getPixels(pixels, 0, SIG_EDGE, 0, 0, SIG_EDGE, SIG_EDGE)
            ByteArray(pixels.size) { i ->
                val c = pixels[i]
                val r = (c shr 16) and 0xFF
                val g = (c shr 8) and 0xFF
                val b = c and 0xFF
                ((r * 77 + g * 150 + b * 29) shr 8).toByte()
            }
        } finally {
            if (small !== bitmap) small.recycle()
        }
    } catch (_: Throwable) {
        null
    }

    private fun normalize(quad: Quad, width: Int, height: Int): Quad {
        val fw = width.toFloat().coerceAtLeast(1f)
        val fh = height.toFloat().coerceAtLeast(1f)
        return Quad(
            topLeft = Point(quad.topLeft.x / fw, quad.topLeft.y / fh),
            topRight = Point(quad.topRight.x / fw, quad.topRight.y / fh),
            bottomRight = Point(quad.bottomRight.x / fw, quad.bottomRight.y / fh),
            bottomLeft = Point(quad.bottomLeft.x / fw, quad.bottomLeft.y / fh)
        )
    }

    companion object {
        private const val SIG_EDGE = 24
        private const val MOTION_SKIP_MAD = 0.045
        private const val MOTION_LOG_INTERVAL_MS = 1000L
        private const val DOC_GATE_CACHE_MS = 300L
        const val DOC_GATE_REUSE_MAD = 0.035
        const val DOC_GATE_MASK_AUTO_MIN = 0.72
        const val LIVE_DOC_PROB_THRESHOLD = 0.45f
        const val AUTO_DOC_PROB_THRESHOLD = 0.55f

        /** Pure threshold evaluator for the Dual-Head Live Student `doc_prob` head. */
        internal fun evaluateDualHeadGate(docProb: Float, maskScore: Double): Pair<Boolean, Boolean> {
            val livePass = docProb >= LIVE_DOC_PROB_THRESHOLD
            val autoPass = livePass &&
                docProb >= AUTO_DOC_PROB_THRESHOLD &&
                maskScore >= DOC_GATE_MASK_AUTO_MIN
            return livePass to autoPass
        }
    }
}
