package com.docscanai.v2.capture

import android.content.Context
import android.graphics.Bitmap
import com.docscanai.v2.core.util.BitmapUtils
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.EnhancementMode
import com.docscanai.v2.data.PageEnhanceSettings
import com.docscanai.v2.data.PageSagitta
import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import com.docscanai.v2.data.ScanDocument
import com.docscanai.v2.data.ScannedPage
import com.docscanai.v2.detection.PageDetector
import com.docscanai.v2.detection.QuadProvenance
import com.docscanai.v2.imaging.DewarpProcessor
import com.docscanai.v2.imaging.Enhancer
import java.io.File
import java.io.IOException
import java.util.UUID
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.coroutines.coroutineContext
import kotlin.math.max
import kotlin.math.roundToInt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

enum class PipelineStage { IDLE, DETECTING, WARPING, ENHANCING, STORING, DONE, FAILED }

data class CaptureTelemetry(
    val maskScore: Double = 0.0,
    val outsideMean: Double = 0.0,
    val provenance: String = "UNKNOWN",
    val modelLabel: String = "UNKNOWN",
    val loadMs: Long = 0L,
    val prepMs: Long = 0L,
    val inferMs: Long = 0L,
    val postMs: Long = 0L,
    val plausibilityMs: Long = 0L,
    val detectMs: Long = 0L,
    val warpMs: Long = 0L,
    val enhanceMs: Long = 0L,
    val storeMs: Long = 0L,
    val totalMs: Long = 0L
)

/**
 * Clean DocScan AI v2 still processing pipeline:
 *   full-still FairScan detect (or explicit `manualQuadOverride`) -> full-res source (<=4096 px)
 *   -> Perspective + UVDoc 45x31 single-remap -> capped page (<=2600 px) -> ClassicalEnhancer
 *   -> persist raw / page / thumb.
 */
class ScanPipeline(
    private val context: Context,
    private val pageDetector: PageDetector,
    private val dewarpProcessor: DewarpProcessor,
    private val enhancer: Enhancer
) {

    private val executor: ExecutorService =
        Executors.newSingleThreadExecutor { r -> Thread(r, "docscan-pipeline") }
    private val dispatcher: CoroutineDispatcher = executor.asCoroutineDispatcher()

    suspend fun process(
        sessionId: String,
        source: Bitmap,
        manualQuadOverride: Quad? = null,
        sagittaOverride: PageSagitta = PageSagitta.ZERO,
        enhancement: PageEnhanceSettings,
        saveRaw: Boolean = true,
        onStage: ((PipelineStage) -> Unit)? = null,
        onTelemetry: ((CaptureTelemetry) -> Unit)? = null
    ): ScannedPage = withContext(dispatcher) {
        val pageId = UUID.randomUUID().toString()
        val dir = sessionDir(sessionId)
        val rawFile = File(File(dir, DIR_RAW), "$pageId.jpg")
        val pageFile = File(File(dir, DIR_PAGE), "$pageId.jpg")
        val thumbFile = File(File(dir, DIR_THUMB), "$pageId.jpg")

        val overallStart = System.currentTimeMillis()
        Diag.stageEnter(
            "Pipeline",
            "session=$sessionId page=${pageId.take(8)} mode=${enhancement.mode.id} manual=${manualQuadOverride != null} ${Diag.describe(source)}"
        )

        // All pipeline-owned intermediate bitmaps; `source` is never recycled here.
        val owned = ArrayList<Bitmap>()
        var current: Bitmap = source
        fun adopt(next: Bitmap): Bitmap {
            if (next !== current && next !== source) {
                owned.add(next)
                if (current !== source && owned.remove(current)) {
                    runCatching { if (!current.isRecycled) current.recycle() }
                }
            }
            current = next
            return next
        }

        try {
            report(PipelineStage.DETECTING, onStage)
            val detectStart = System.currentTimeMillis()
            val detectedOk: Boolean
            val effectiveQuad: Quad
            var effectiveSagitta: PageSagitta = sagittaOverride
            var detMaskScore = 0.0
            var detOutsideMean = 0.0
            var detProvenance = "NONE"
            var detModelLabel = "NONE"
            var detLoadMs = 0L
            var detPrepMs = 0L
            var detInferMs = 0L
            var detPostMs = 0L
            var detPlausibilityMs = 0L

            if (manualQuadOverride != null) {
                detectedOk = true
                effectiveQuad = manualQuadOverride
                detProvenance = "MANUAL"
                detModelLabel = "manual"
                Diag.stageExit("Detect", 0L, "manualQuadOverride=true")
            } else {
                val detection = try {
                    pageDetector.detectWithResult(source)
                } catch (ce: CancellationException) {
                    throw ce
                } catch (t: Throwable) {
                    Diag.logThrowable("Detect", t)
                    null
                }
                val detectedRaw = detection?.quad
                val tPlaus = System.currentTimeMillis()
                val gate = detectedRaw?.let {
                    PagePlausibility.evaluate(
                        source,
                        it,
                        "still",
                        detection,
                        requireLineProof = false,
                        // Skip dead 12 MP content analysis for segmentation models (still only checks gate.passed).
                        runContentAnalysis = (detection.provenance != QuadProvenance.SEGMENTATION_MODEL)
                    )
                }
                detPlausibilityMs = System.currentTimeMillis() - tPlaus
                val docProbReject = detection?.docProb?.let { it < FrameAnalyzer.LIVE_DOC_PROB_THRESHOLD } == true
                val passed = detectedRaw != null && !docProbReject && (gate == null || gate.passed)
                detectedOk = passed
                effectiveQuad = if (passed) detectedRaw!! else BitmapUtils.fullFrameQuad(source.width, source.height)
                if (passed) effectiveSagitta = detection?.sagitta ?: PageSagitta.ZERO
                detMaskScore = detection?.maskScore ?: 0.0
                detOutsideMean = detection?.outsideMean ?: 0.0
                detProvenance = detection?.provenance?.name ?: "NONE"
                detModelLabel = detection?.modelLabel ?: "NONE"
                detLoadMs = detection?.loadMs ?: 0L
                detPrepMs = detection?.prepMs ?: 0L
                detInferMs = detection?.inferMs ?: 0L
                detPostMs = detection?.postMs ?: 0L
                Diag.stageExit(
                    "Detect",
                    System.currentTimeMillis() - detectStart,
                    "found=$detectedOk model=$detModelLabel prov=$detProvenance load=$detLoadMs prep=$detPrepMs inf=$detInferMs post=$detPostMs plaus=$detPlausibilityMs score=${fmt4(gate?.score ?: -1.0)}"
                )
            }
            val detectMs = System.currentTimeMillis() - detectStart

            // Pass normal 12 MP captures straight through so crop/dewarp samples full-res pixels once.
            // Only downscale oversized imports (> 4096 px) for memory safety.
            var workingQuad: Quad = effectiveQuad
            val srcLong = max(source.width, source.height)
            if (srcLong > MAX_SOURCE_LONG_EDGE) {
                val scale = MAX_SOURCE_LONG_EDGE.toFloat() / srcLong.toFloat()
                val w = (source.width * scale).roundToInt().coerceAtLeast(1)
                val h = (source.height * scale).roundToInt().coerceAtLeast(1)
                val scaled = runCatching { Bitmap.createScaledBitmap(source, w, h, true) }.getOrNull()
                if (scaled != null && scaled !== source) {
                    adopt(scaled)
                    workingQuad = scaleQuad(
                        effectiveQuad,
                        scaled.width.toFloat() / source.width.toFloat(),
                        scaled.height.toFloat() / source.height.toFloat()
                    )
                }
            }

            coroutineContext.ensureActive()
            report(PipelineStage.WARPING, onStage)
            val warpStart = System.currentTimeMillis()
            val skipWarp = enhancement.mode == EnhancementMode.UNCUT || !detectedOk
            if (skipWarp) {
                Diag.log("Warp", if (enhancement.mode == EnhancementMode.UNCUT) "skipped (uncut mode)" else "skipped (no confident detection)")
            } else {
                try {
                    val out = dewarpProcessor.dewarp(current, workingQuad, effectiveSagitta)
                    if (!out.isRecycled) adopt(out)
                } catch (ce: CancellationException) {
                    throw ce
                } catch (t: Throwable) {
                    Diag.logThrowable("Warp", t)
                }
            }
            val warpMs = System.currentTimeMillis() - warpStart

            // Cap delivered page (including UNCUT / warp fallbacks) at <= 2600 px before enhancement.
            val warpedLong = max(current.width, current.height)
            if (warpedLong > MAX_PAGE_LONG_EDGE) {
                val scale = MAX_PAGE_LONG_EDGE.toFloat() / warpedLong.toFloat()
                val w = (current.width * scale).roundToInt().coerceAtLeast(1)
                val h = (current.height * scale).roundToInt().coerceAtLeast(1)
                val scaled = runCatching { Bitmap.createScaledBitmap(current, w, h, true) }.getOrNull()
                if (scaled != null && scaled !== current) {
                    adopt(scaled)
                }
            }

            coroutineContext.ensureActive()
            report(PipelineStage.ENHANCING, onStage)
            val enhanceStart = System.currentTimeMillis()
            try {
                val out = enhancer.enhance(current, enhancement)
                if (!out.isRecycled) adopt(out)
            } catch (ce: CancellationException) {
                throw ce
            } catch (t: Throwable) {
                Diag.logThrowable("Enhance", t)
            }
            val enhanceMs = System.currentTimeMillis() - enhanceStart
            val enhanced = current

            coroutineContext.ensureActive()
            report(PipelineStage.STORING, onStage)
            val storeStart = System.currentTimeMillis()
            val rawSaved = if (saveRaw) {
                runCatching { BitmapUtils.saveJpeg(source, rawFile, PAGE_JPEG_QUALITY) }.getOrDefault(false)
            } else {
                false
            }
            val pageSaved = runCatching { BitmapUtils.saveJpeg(enhanced, pageFile, PAGE_JPEG_QUALITY) }.getOrDefault(false)
            if ((!saveRaw && !pageSaved) || (saveRaw && !pageSaved && !rawSaved)) {
                throw IOException("Failed to save captured page (storage full or I/O error)")
            }
            val thumbPath: String? = try {
                val thumb = BitmapUtils.createThumbnail(enhanced, THUMB_LONG_EDGE)
                try {
                    if (BitmapUtils.saveJpeg(thumb, thumbFile, 85)) thumbFile.absolutePath else null
                } finally {
                    if (!thumb.isRecycled) thumb.recycle()
                }
            } catch (_: Throwable) {
                null
            }
            val storeMs = System.currentTimeMillis() - storeStart
            val totalMs = System.currentTimeMillis() - overallStart

            runCatching {
                onTelemetry?.invoke(
                    CaptureTelemetry(
                        maskScore = detMaskScore,
                        outsideMean = detOutsideMean,
                        provenance = detProvenance,
                        modelLabel = detModelLabel,
                        loadMs = detLoadMs,
                        prepMs = detPrepMs,
                        inferMs = detInferMs,
                        postMs = detPostMs,
                        plausibilityMs = detPlausibilityMs,
                        detectMs = detectMs,
                        warpMs = warpMs,
                        enhanceMs = enhanceMs,
                        storeMs = storeMs,
                        totalMs = totalMs
                    )
                )
            }
            val summary = "det ${detectMs}ms ($detModelLabel: ld$detLoadMs pr$detPrepMs inf$detInferMs pst$detPostMs) · wrp ${warpMs}ms · enh ${enhanceMs}ms · str ${storeMs}ms · tot ${totalMs}ms"
            Diag.reportPipelineSummary(summary)
            Diag.log("Timing", "page=${pageId.take(8)} $summary")

            report(PipelineStage.DONE, onStage)
            Diag.stageExit("Pipeline", totalMs, "raw=$rawSaved page=$pageSaved ${Diag.memString()}")

            ScannedPage(
                id = pageId,
                imageFile = if (pageSaved) pageFile.absolutePath else rawFile.absolutePath,
                rawFile = if (rawSaved) rawFile.absolutePath else null,
                thumbnailFile = thumbPath,
                corners = effectiveQuad,
                order = 0,
                enhancement = enhancement,
                sagitta = effectiveSagitta
            )
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            Diag.logThrowable("Pipeline", t)
            report(PipelineStage.FAILED, onStage)
            if (!saveRaw) throw t
            val fallbackSaved = runCatching { BitmapUtils.saveJpeg(source, rawFile, PAGE_JPEG_QUALITY) }.getOrDefault(false)
            if (!fallbackSaved) throw t
            ScannedPage(
                id = pageId,
                imageFile = rawFile.absolutePath,
                rawFile = rawFile.absolutePath,
                thumbnailFile = null,
                corners = manualQuadOverride ?: BitmapUtils.fullFrameQuad(source.width, source.height),
                order = 0,
                enhancement = enhancement
            )
        } finally {
            owned.forEach { runCatching { if (!it.isRecycled) it.recycle() } }
            owned.clear()
        }
    }

    fun sessionDir(sessionId: String): File = File(File(context.filesDir, SCANS_DIR), sessionId)

    fun deleteSession(sessionId: String) {
        runCatching { sessionDir(sessionId).deleteRecursively() }
    }

    /** Returns `doc.sessionId` plus every session directory under `filesDir/scans/` referenced by its pages. */
    fun referencedSessionIds(doc: ScanDocument): Set<String> {
        val ids = LinkedHashSet<String>()
        ids.add(doc.sessionId)
        val scansRoot = File(context.filesDir, SCANS_DIR).canonicalPath
        for (page in doc.pages) {
            for (path in listOfNotNull(page.imageFile, page.rawFile, page.thumbnailFile)) {
                val parent = runCatching { File(path).parentFile }.getOrNull() ?: continue
                val grandParent = runCatching { parent.parentFile?.canonicalPath }.getOrNull()
                if (grandParent == scansRoot) {
                    ids.add(parent.name)
                }
            }
        }
        return ids
    }

    fun pruneOrphanSessions(activeSessionId: String) {
        pruneOrphanSessions(setOf(activeSessionId))
    }

    fun pruneOrphanSessions(keepSessionIds: Set<String>) {
        runCatching {
            val root = File(context.filesDir, SCANS_DIR)
            root.listFiles()?.forEach { child ->
                if (child.isDirectory && child.name !in keepSessionIds) child.deleteRecursively()
            }
        }
    }

    private fun report(stage: PipelineStage, onStage: ((PipelineStage) -> Unit)?) {
        runCatching { onStage?.invoke(stage) }
    }

    private fun scaleQuad(quad: Quad, sx: Float, sy: Float): Quad = Quad(
        topLeft = Point(quad.topLeft.x * sx, quad.topLeft.y * sy),
        topRight = Point(quad.topRight.x * sx, quad.topRight.y * sy),
        bottomRight = Point(quad.bottomRight.x * sx, quad.bottomRight.y * sy),
        bottomLeft = Point(quad.bottomLeft.x * sx, quad.bottomLeft.y * sy)
    )

    private fun fmt4(v: Double): String = if (v < 0) "-1" else String.format(java.util.Locale.US, "%.4f", v)

    companion object {
        const val SCANS_DIR = "scans"
        const val DIR_RAW = "raw"
        const val DIR_PAGE = "page"
        const val DIR_THUMB = "thumb"
        private const val THUMB_LONG_EDGE = 320
        private const val MAX_SOURCE_LONG_EDGE = 4096
        private const val MAX_PAGE_LONG_EDGE = 2600
        private const val PAGE_JPEG_QUALITY = 95
    }
}
