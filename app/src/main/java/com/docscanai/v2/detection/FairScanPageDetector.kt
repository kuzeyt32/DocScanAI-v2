package com.docscanai.v2.detection

import android.graphics.Bitmap
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import com.docscanai.v2.ml.OnnxModel
import java.nio.FloatBuffer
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
    private val modelProvider: () -> OnnxModel?
) : PageDetector {

    @Volatile
    override var lastDetection: DetectionResult? = null
        private set

    override suspend fun detect(bitmap: Bitmap): Quad? {
        if (bitmap.isRecycled || bitmap.width < 16 || bitmap.height < 16) {
            lastDetection = null
            return null
        }

        val startMs = System.currentTimeMillis()
        val model = try {
            modelProvider()
        } catch (t: Throwable) {
            Diag.logThrowable(TAG, t)
            null
        }

        if (model != null) {
            val segResult = detectWithFairScan(model, bitmap, startMs)
            if (segResult != null) {
                lastDetection = segResult
                return segResult.quad
            }
            lastDetection = null
            return null
        }

        // Classical fallback strictly for AI-OFF / missing-asset mode.
        val fallback = detectClassical(bitmap)
        if (fallback != null) {
            val res = DetectionResult(
                quad = fallback,
                maskScore = 0.0,
                outsideMean = 0.0,
                provenance = QuadProvenance.CLASSICAL_FALLBACK
            )
            lastDetection = res
            Diag.log(
                TAG,
                "classical fallback found quad in ${System.currentTimeMillis() - startMs}ms"
            )
            return fallback
        }
        lastDetection = null
        return null
    }

    override fun reset() {
        lastDetection = null
    }

    override fun release() {
        lastDetection = null
    }

    private fun detectWithFairScan(model: OnnxModel, bitmap: Bitmap, startMs: Long): DetectionResult? {
        var ownedArgb: Bitmap? = null
        val rgba = Mat()
        val resizedRgba = Mat()
        val resizedRgb = Mat()
        return try {
            val argb = if (bitmap.config == Bitmap.Config.ARGB_8888) {
                bitmap
            } else {
                bitmap.copy(Bitmap.Config.ARGB_8888, false)?.also { ownedArgb = it } ?: return null
            }

            Utils.bitmapToMat(argb, rgba)
            if (rgba.empty() || rgba.channels() != 4) {
                Diag.warn(TAG, "unexpected input Mat channels=${rgba.channels()} empty=${rgba.empty()}")
                return null
            }
            // Direct 256x256 INTER_LINEAR resize FIRST (FairScan was trained without letterboxing),
            // then drop full-res rgba before converting the tiny 256x256 Mat to RGB (avoids ~36 MB alloc on stills).
            Imgproc.resize(rgba, resizedRgba, Size(INPUT_SIZE.toDouble(), INPUT_SIZE.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            rgba.release()
            // Mandatory RGBA -> RGB conversion (silent OpenCV bug guard from v1).
            Imgproc.cvtColor(resizedRgba, resizedRgb, Imgproc.COLOR_RGBA2RGB)
            resizedRgba.release()
            if (!resizedRgb.isContinuous || resizedRgb.channels() != 3) {
                Diag.warn(TAG, "resized RGB Mat invalid: continuous=${resizedRgb.isContinuous} ch=${resizedRgb.channels()}")
                return null
            }

            val plane = INPUT_SIZE * INPUT_SIZE
            val bytes = rgbBytesTl.get()!!
            resizedRgb.get(0, 0, bytes)

            var minByte = 255
            var maxByte = 0
            val buffer = floatBufTl.get()!!.apply { clear() }
            for (i in 0 until plane) {
                val base = i * 3
                val r = bytes[base].toInt() and 0xFF
                val g = bytes[base + 1].toInt() and 0xFF
                val b = bytes[base + 2].toInt() and 0xFF
                if (r < minByte) minByte = r
                if (g < minByte) minByte = g
                if (b < minByte) minByte = b
                if (r > maxByte) maxByte = r
                if (g > maxByte) maxByte = g
                if (b > maxByte) maxByte = b
                buffer.put(i, (r - MEAN_R) / STD_R)
                buffer.put(plane + i, (g - MEAN_G) / STD_G)
                buffer.put(2 * plane + i, (b - MEAN_B) / STD_B)
            }
            buffer.rewind()

            // Guard against blank/all-constant tensors.
            if (minByte == maxByte) {
                Diag.warn(TAG, "uniform blank input frame (val=$minByte); skipping inference")
                return null
            }

            val outputName = if (model.outputNames.contains(OUTPUT_NAME)) {
                OUTPUT_NAME
            } else {
                model.outputNames.firstOrNull()
            }
            val probs = model.runFloat(
                buffer,
                longArrayOf(1L, 3L, INPUT_SIZE.toLong(), INPUT_SIZE.toLong()),
                outputName = outputName
            ) ?: return null

            if (probs.size != plane) {
                Diag.warn(TAG, "unexpected FairScan output length=${probs.size}, expected=$plane")
                return null
            }
            for (v in probs) {
                if (!v.isFinite()) {
                    Diag.warn(TAG, "FairScan output contains non-finite value; rejecting")
                    return null
                }
            }

            val extracted = FairScanMaskQuadExtractor.extract(
                probs = probs,
                mw = INPUT_SIZE,
                mh = INPUT_SIZE,
                origW = bitmap.width,
                origH = bitmap.height
            ) ?: return null

            val elapsed = System.currentTimeMillis() - startMs
            Diag.log(
                TAG,
                String.format(
                    java.util.Locale.US,
                    "fairscan ok ms=%d maskScore=%.3f outside=%.3f gap=%.3f",
                    elapsed,
                    extracted.maskScore,
                    extracted.outsideMean,
                    extracted.maskScore - extracted.outsideMean
                )
            )
            DetectionResult(
                quad = extracted.quad,
                maskScore = extracted.maskScore,
                outsideMean = extracted.outsideMean,
                provenance = QuadProvenance.SEGMENTATION_MODEL
            )
        } catch (t: Throwable) {
            Diag.logThrowable(TAG, t)
            null
        } finally {
            resizedRgb.release()
            resizedRgba.release()
            rgba.release()
            ownedArgb?.let { if (!it.isRecycled) it.recycle() }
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
            var bestQuad: Array<FairScanMaskQuadExtractor.Vec2>? = null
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
                        val v = FairScanMaskQuadExtractor.orderQuadCw(
                            Array(4) { i -> FairScanMaskQuadExtractor.Vec2(pts[i].x / scale, pts[i].y / scale) }
                        )
                        if (FairScanMaskQuadExtractor.isConvexQuad(v)) {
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
        const val INPUT_SIZE = 256
        private const val OUTPUT_NAME = "probs"
        private const val CLASSICAL_WORK_EDGE = 512

        private val rgbBytesTl = ThreadLocal.withInitial { ByteArray(INPUT_SIZE * INPUT_SIZE * 3) }
        private val floatBufTl = ThreadLocal.withInitial { FloatBuffer.allocate(INPUT_SIZE * INPUT_SIZE * 3) }

        // Exact ImageNet RGB normalization from FairScan train.py (Albumentations default).
        private const val MEAN_R = 123.675f
        private const val MEAN_G = 116.28f
        private const val MEAN_B = 103.53f
        private const val STD_R = 58.395f
        private const val STD_G = 57.12f
        private const val STD_B = 57.375f
    }
}
