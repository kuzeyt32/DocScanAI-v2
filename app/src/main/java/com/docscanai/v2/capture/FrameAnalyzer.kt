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
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.hypot
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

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
    private val workingLongEdge: Int = 512,
    private val maxJitter: Float = 0.045f
) : ImageAnalysis.Analyzer {

    private val kalman = QuadKalmanFilter()
    private val stateLock = Any()
    private val busy = AtomicBoolean(false)

    private var lastSignature: ByteArray? = null
    private var lastMotionLogAtMs = 0L
    private var lastDocGateScore: DocumentPresenceGate.Score? = null
    private var lastDocGateAtMs = 0L
    private var lastDocGateSig: ByteArray? = null

    private val _quad = MutableStateFlow<Quad?>(null)
    val quad: StateFlow<Quad?> = _quad.asStateFlow()

    private val _stableFrames = MutableStateFlow(0)
    val stableFrames: StateFlow<Int> = _stableFrames.asStateFlow()

    private val _gatePass = MutableStateFlow(false)
    val gatePass: StateFlow<Boolean> = _gatePass.asStateFlow()

    private val _gateScore = MutableStateFlow(0.0)
    val gateScore: StateFlow<Double> = _gateScore.asStateFlow()

    private val _autoCaptureEligible = MutableStateFlow(false)
    val autoCaptureEligible: StateFlow<Boolean> = _autoCaptureEligible.asStateFlow()

    private val _frameSignature = MutableStateFlow<ByteArray?>(null)
    val frameSignature: StateFlow<ByteArray?> = _frameSignature.asStateFlow()

    private val _frameTimestampMs = MutableStateFlow(0L)
    val frameTimestampMs: StateFlow<Long> = _frameTimestampMs.asStateFlow()

    private val _frameAspectRatio = MutableStateFlow(PreviewFrameMapping.PREVIEW_ASPECT)
    val frameAspectRatio: StateFlow<Float> = _frameAspectRatio.asStateFlow()

    override fun analyze(image: ImageProxy) {
        if (!busy.compareAndSet(false, true)) {
            image.close()
            return
        }

        val frame: Bitmap? = try {
            val full = BitmapUtils.imageProxyToBitmap(image)
            if (full == null) null else BitmapUtils.downscaleToLongEdge(full, workingLongEdge)
        } catch (_: Throwable) {
            null
        } finally {
            image.close()
        }

        val working = frame ?: run {
            busy.set(false)
            return
        }
        val timestampMs = SystemClock.elapsedRealtime()
        _frameAspectRatio.value = working.width.toFloat() / working.height.toFloat()
        _frameTimestampMs.value = timestampMs

        try {
            scope.launch(dispatcher) {
                try {
                    val signature = signatureOf(working)
                    val mad = motionMad(lastSignature, signature)
                    lastSignature = signature
                    _frameSignature.value = signature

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
                        _gatePass.value = false
                        _autoCaptureEligible.value = false
                        _gateScore.value = 0.0
                        updateTracking(null, timestampMs, 0f)
                        return@launch
                    }

                    val rawQuad = try {
                        pageDetector.detect(working)
                    } catch (_: Throwable) {
                        null
                    }
                    val detection = pageDetector.lastDetection
                    val gate = rawQuad?.let { PagePlausibility.evaluate(working, it, "live", detection) }
                    var accepted = if (gate != null && gate.passed) rawQuad else null
                    var autoEligible = gate?.autoCaptureEligible == true

                    if (accepted != null && documentPresenceGate != null) {
                        val cached = lastDocGateScore
                        val canReuse = cached != null &&
                            (timestampMs - lastDocGateAtMs) < DOC_GATE_CACHE_MS &&
                            (motionMad(lastDocGateSig, signature)?.let { it <= DOC_GATE_REUSE_MAD } == true)
                        val docScore = if (canReuse) {
                            cached
                        } else {
                            runCatching { documentPresenceGate.evaluate(working) }.getOrNull()?.also {
                                lastDocGateScore = it
                                lastDocGateAtMs = timestampMs
                                lastDocGateSig = signature
                            }
                        }
                        if (docScore != null) {
                            if (!docScore.isDocumentLive) {
                                accepted = null
                                _gatePass.value = false
                                _autoCaptureEligible.value = false
                                _gateScore.value = 0.0
                                updateTracking(null, timestampMs, 0f)
                                return@launch
                            }
                            autoEligible = (detection != null && detection.maskScore >= DOC_GATE_MASK_AUTO_MIN) &&
                                docScore.isDocumentAuto
                        }
                    }

                    _gatePass.value = accepted != null
                    _autoCaptureEligible.value = autoEligible
                    _gateScore.value = gate?.score ?: 0.0

                    val normalized = accepted?.let { normalize(it, working.width, working.height) }
                    val confidence = (detection?.maskScore ?: gate?.score ?: 1.0).toFloat().coerceIn(0.3f, 1.0f)
                    updateTracking(normalized, timestampMs, confidence)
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
            kalman.reset()
            lastSignature = null
            lastDocGateScore = null
            lastDocGateAtMs = 0L
            lastDocGateSig = null
        }
        _quad.value = null
        _stableFrames.value = 0
        _gatePass.value = false
        _autoCaptureEligible.value = false
        _gateScore.value = 0.0
    }

    fun release() {
        resetTracking()
        _frameSignature.value = null
        _frameTimestampMs.value = 0L
    }

    private fun updateTracking(measured: Quad?, timestampMs: Long, confidence: Float) {
        synchronized(stateLock) {
            val filtered = kalman.update(measured, timestampMs, confidence)
            _quad.value = filtered
            if (measured == null || filtered == null) {
                if (filtered == null) _stableFrames.value = 0
                return
            }
            val jitter = maxCornerDelta(filtered, measured)
            _stableFrames.value = if (jitter <= maxJitter) {
                (_stableFrames.value + 1).coerceAtMost(120)
            } else {
                0
            }
        }
    }

    private fun motionMad(a: ByteArray?, b: ByteArray?): Double? {
        if (a == null || b == null || a.size != b.size || a.isEmpty()) return null
        var sum = 0L
        for (i in a.indices) {
            sum += kotlin.math.abs((a[i].toInt() and 0xFF) - (b[i].toInt() and 0xFF))
        }
        return sum.toDouble() / a.size / 255.0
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

    private fun maxCornerDelta(a: Quad, b: Quad): Float {
        var maxDelta = 0f
        a.points.zip(b.points).forEach { (p, q) ->
            val d = hypot((p.x - q.x).toDouble(), (p.y - q.y).toDouble()).toFloat()
            if (d > maxDelta) maxDelta = d
        }
        return maxDelta
    }

    private companion object {
        const val SIG_EDGE = 16
        const val MOTION_SKIP_MAD = 0.055
        const val MOTION_LOG_INTERVAL_MS = 1000L
        const val DOC_GATE_CACHE_MS = 300L
        const val DOC_GATE_REUSE_MAD = 0.035
        const val DOC_GATE_MASK_AUTO_MIN = 0.72
    }
}
