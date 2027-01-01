package com.docscanai.v2.detection

import android.graphics.Bitmap
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import com.docscanai.v2.ml.OnnxModel
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Primary DocScan AI v2 document detector powered by **FairScan v1.2.0 FP32 ONNX**
 * (`[1, 3, 256, 256]` NCHW RGB ImageNet-normalized, direct resize — NEVER letterboxed —
 * returning `[1, 1, 256, 256]` sigmoid probabilities).
 *
 * Includes mandatory OpenCV `COLOR_RGBA2RGB` conversion and non-constant tensor guard to prevent
 * the silent 4-channel copy bug encountered in v1.
 *
 * When [modelProvider] returns `null` (e.g., AI toggle OFF or missing asset), falls back cleanly
 * to a lightweight classical Canny/contour detector tagged [QuadProvenance.CLASSICAL_FALLBACK].
 */
class FairScanPageDetector(
    private val modelProvider: () -> OnnxModel?,
    private val stage2ModelProvider: () -> OnnxModel? = { null },
    private val stage2InputSize: Int = STAGE2_INPUT_SIZE
) : PageDetector {

    @Volatile
    var lastLiveDocProb: Float? = null
        private set

    private var lastDocRejectLogMs: Long = 0L

    override suspend fun detectWithResult(bitmap: Bitmap, fastLive: Boolean): DetectionResult? {
        if (bitmap.isRecycled || bitmap.width < 16 || bitmap.height < 16) {
            return null
        }

        val startMs = System.currentTimeMillis()
        var loadMs = 0L
        val stage2Model = if (!fastLive) {
            val tLoad = System.currentTimeMillis()
            val m = try {
                stage2ModelProvider()
            } catch (t: Throwable) {
                Diag.logThrowable(TAG, t)
                null
            }
            loadMs = System.currentTimeMillis() - tLoad
            m
        } else {
            null
        }
        if (stage2Model != null) {
            val resolvedSize = stage2Model.inputShape
                ?.getOrNull(2)
                ?.toInt()
                ?.takeIf { it in 64..2048 }
                ?: stage2InputSize
            detectWithSegmentationModel(stage2Model, resolvedSize, "stage2_$resolvedSize", bitmap, startMs, loadMs, fastLive = false)
                ?.let { return it }
            Diag.warn(TAG, "stage2_$resolvedSize returned null; falling back to live256")
        }

        val liveStartMs = System.currentTimeMillis()
        val liveLoadStart = liveStartMs
        val model = try {
            modelProvider()
        } catch (t: Throwable) {
            Diag.logThrowable(TAG, t)
            null
        }
        val liveLoadMs = System.currentTimeMillis() - liveLoadStart

        if (model != null) {
            return detectWithSegmentationModel(model, INPUT_SIZE, "live256", bitmap, liveStartMs, liveLoadMs, fastLive)
        }

        if (stage2Model != null) {
            return null
        }

        // Classical fallback strictly for AI-OFF / missing-asset mode.
        val fallback = detectClassical(bitmap)
        if (fallback != null) {
            Diag.log(
                TAG,
                "classical fallback found quad in ${System.currentTimeMillis() - startMs}ms"
            )
            return DetectionResult(
                quad = fallback,
                maskScore = 0.0,
                outsideMean = 0.0,
                provenance = QuadProvenance.CLASSICAL_FALLBACK,
                modelLabel = "classical"
            )
        }
        return null
    }

    override fun reset() = Unit

    override fun release() = Unit

    private fun detectWithSegmentationModel(
        model: OnnxModel,
        inputSize: Int,
        label: String,
        bitmap: Bitmap,
        startMs: Long,
        loadMs: Long,
        fastLive: Boolean
    ): DetectionResult? {
        return try {
            val tPrep = System.currentTimeMillis()
            val buffer = RgbTensorPrep.prepare(
                bitmap = bitmap,
                inputSize = inputSize,
                meanR = MEAN_R,
                meanG = MEAN_G,
                meanB = MEAN_B,
                stdR = STD_R,
                stdG = STD_G,
                stdB = STD_B
            ) ?: return null
            val prepMs = System.currentTimeMillis() - tPrep

            val outputName = if (model.outputNames.contains(OUTPUT_NAME)) {
                OUTPUT_NAME
            } else {
                model.outputNames.firstOrNull()
            }
            val inputShape = longArrayOf(1L, 3L, inputSize.toLong(), inputSize.toLong())
            val isDualHead = outputName != null && model.outputNames.contains(DOC_PROB_OUTPUT_NAME)
            val tInfer = System.currentTimeMillis()
            val probs: FloatArray
            val docProb: Float?
            if (isDualHead) {
                val outs = model.runFloats(
                    buffer,
                    inputShape,
                    listOf(outputName!!, DOC_PROB_OUTPUT_NAME)
                ) ?: return null
                probs = outs[outputName] ?: return null
                docProb = outs[DOC_PROB_OUTPUT_NAME]
                    ?.firstOrNull()
                    ?.takeIf { it.isFinite() }
                    ?.coerceIn(0f, 1f)
            } else {
                probs = model.runFloat(
                    buffer,
                    inputShape,
                    outputName = outputName
                ) ?: return null
                docProb = null
            }
            val inferMs = System.currentTimeMillis() - tInfer

            if (fastLive && docProb != null) {
                lastLiveDocProb = docProb
                if (docProb < com.docscanai.v2.capture.FrameAnalyzer.LIVE_DOC_PROB_THRESHOLD) {
                    val now = System.currentTimeMillis()
                    if (now - lastDocRejectLogMs >= 1000L) {
                        lastDocRejectLogMs = now
                        Diag.log(
                            TAG,
                            String.format(
                                java.util.Locale.US,
                                "%s docProb reject p=%.3f < %.2f (inf=%dms)",
                                label, docProb, com.docscanai.v2.capture.FrameAnalyzer.LIVE_DOC_PROB_THRESHOLD, inferMs
                            )
                        )
                    }
                    return null
                }
            }

            val plane = inputSize * inputSize
            if (probs.size != plane) {
                Diag.warn(TAG, "unexpected $label output length=${probs.size}, expected=$plane")
                return null
            }
            for (v in probs) {
                if (!v.isFinite()) {
                    Diag.warn(TAG, "$label output contains non-finite value; rejecting")
                    return null
                }
            }

            val tPost = System.currentTimeMillis()
            val extracted = MaskQuadExtractor.extract(
                probs = probs,
                mw = inputSize,
                mh = inputSize,
                origW = bitmap.width,
                origH = bitmap.height,
                fastLive = fastLive
            )
            val postMs = System.currentTimeMillis() - tPost
            if (extracted == null) {
                if (Diag.diagnosticsEnabled) {
                    Diag.log(TAG, "$label MaskQuadExtractor returned null (inf=${inferMs}ms post=${postMs}ms)")
                }
                return null
            }

            val elapsed = System.currentTimeMillis() - startMs
            val docStr = docProb?.let { String.format(java.util.Locale.US, " docProb=%.3f", it) } ?: ""
            Diag.log(
                TAG,
                String.format(
                    java.util.Locale.US,
                    "%s ok ms=%d (load=%d prep=%d inf=%d post=%d) maskScore=%.3f outside=%.3f gap=%.3f%s",
                    label,
                    elapsed,
                    loadMs,
                    prepMs,
                    inferMs,
                    postMs,
                    extracted.maskScore,
                    extracted.outsideMean,
                    extracted.maskScore - extracted.outsideMean,
                    docStr
                )
            )
            DetectionResult(
                quad = extracted.quad,
                maskScore = extracted.maskScore,
                outsideMean = extracted.outsideMean,
                provenance = QuadProvenance.SEGMENTATION_MODEL,
                sagitta = extracted.sagitta,
                docProb = docProb,
                modelLabel = label,
                loadMs = loadMs,
                prepMs = prepMs,
                inferMs = inferMs,
                postMs = postMs
            )
        } catch (t: Throwable) {
            Diag.logThrowable(TAG, t)
            null
        }
    }

    /** Simple Canny + largest 4-vertex convex contour fallback when AI is switched OFF. */
    private fun detectClassical(bitmap: Bitmap): Quad? {
        var ownedArgb: Bitmap? = null
        val rgba = Mat()
        val gray = Mat()
        val small = Mat()
        val blur = Mat()
        val edges = Mat()
        val dilated = Mat()
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))
        val hierarchy = Mat()
        val contours = ArrayList<MatOfPoint>()
        return try {
            val argb = if (bitmap.config == Bitmap.Config.ARGB_8888) {
                bitmap
            } else {
                bitmap.copy(Bitmap.Config.ARGB_8888, false)?.also { ownedArgb = it } ?: return null
            }
            Utils.bitmapToMat(argb, rgba)
            Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
            val longEdge = max(gray.cols(), gray.rows()).coerceAtLeast(1)
            val scale = if (longEdge > CLASSICAL_WORK_EDGE) CLASSICAL_WORK_EDGE.toDouble() / longEdge else 1.0
            val sw = (gray.cols() * scale).roundToInt().coerceAtLeast(16)
            val sh = (gray.rows() * scale).roundToInt().coerceAtLeast(16)
            Imgproc.resize(gray, small, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            Imgproc.GaussianBlur(small, blur, Size(5.0, 5.0), 0.0)
            Imgproc.Canny(blur, edges, 50.0, 150.0)
            Imgproc.dilate(edges, dilated, kernel)
            Imgproc.findContours(dilated, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)

            val minArea = 0.08 * sw * sh
            var bestQuad: Array<QuadGeometry.Vec2>? = null
            var bestArea = 0.0
            for (c in contours) {
                val area = abs(Imgproc.contourArea(c))
                if (area < minArea || area <= bestArea) continue
                val c2f = MatOfPoint2f(*c.toArray())
                val approx = MatOfPoint2f()
                try {
                    val peri = Imgproc.arcLength(c2f, true)
                    Imgproc.approxPolyDP(c2f, approx, 0.02 * peri, true)
                    val pts = approx.toArray()
                    if (pts.size == 4) {
                        val v = QuadGeometry.orderQuadCw(
                            Array(4) { i -> QuadGeometry.Vec2(pts[i].x / scale, pts[i].y / scale) }
                        )
                        if (QuadGeometry.isConvexQuad(v)) {
                            bestArea = area
                            bestQuad = v
                        }
                    }
                } finally {
                    c2f.release()
                    approx.release()
                }
            }
            bestQuad?.let {
                Quad(
                    topLeft = Point(it[0].x.toFloat(), it[0].y.toFloat()),
                    topRight = Point(it[1].x.toFloat(), it[1].y.toFloat()),
                    bottomRight = Point(it[2].x.toFloat(), it[2].y.toFloat()),
                    bottomLeft = Point(it[3].x.toFloat(), it[3].y.toFloat())
                )
            }
        } catch (t: Throwable) {
            Diag.logThrowable(TAG, t)
            null
        } finally {
            contours.forEach { it.release() }
            hierarchy.release()
            kernel.release()
            dilated.release()
            edges.release()
            blur.release()
            small.release()
            gray.release()
            rgba.release()
            ownedArgb?.let { if (!it.isRecycled) it.recycle() }
        }
    }

    companion object {
        private const val TAG = "Detect"
        const val INPUT_SIZE = RgbTensorPrep.INPUT_SIZE
        const val STAGE2_INPUT_SIZE = 512
        private const val OUTPUT_NAME = "probs"
        private const val DOC_PROB_OUTPUT_NAME = "doc_prob"
        private const val CLASSICAL_WORK_EDGE = 512

        // Exact ImageNet RGB normalization from FairScan train.py (Albumentations default).
        private const val MEAN_R = 123.675f
        private const val MEAN_G = 116.28f
        private const val MEAN_B = 103.53f
        private const val STD_R = 58.395f
        private const val STD_G = 57.12f
        private const val STD_B = 57.375f
    }
}
