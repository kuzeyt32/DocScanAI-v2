package com.docscanai.v2.imaging

import android.graphics.Bitmap
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import com.docscanai.v2.ml.OnnxModel
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.roundToInt
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point as CvPoint
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Perspective + UVDoc 45x31 single-remap dewarp processor (clean port of proven v1 path).
 *
 * Stage order:
 *  1. Compute homography from `[TL, TR, BR, BL]` to physical-edge-sized page rectangle.
 *  2. If page is not already flat/rectangular and `UVDoc_grid` is available, run single-sample
 *     `Imgproc.remap` combining `H^-1` and the adaptive clamped UVDoc 45x31 grid.
 *  3. Otherwise apply classical curvature fallback (no-op when uncertain) on perspective warp.
 *
 * Image-to-image UVDoc fallback is deliberately omitted (v1 graveyard: 638 MB heap, 0.754x blur).
 */
class PerspectiveDewarpProcessor(
    dewarpGridModelProvider: (() -> OnnxModel?)? = null,
    private val curvature: ClassicalCurvatureCorrector = ClassicalCurvatureCorrector(),
    private val maxLongEdge: Int = MAX_LONG_EDGE
) : DewarpProcessor {

    private val neural = NeuralGridDewarp(modelProvider = null, gridModelProvider = dewarpGridModelProvider)

    private class PerspectiveGeometry(
        val transform: Mat,
        val outW: Int,
        val outH: Int
    )

    override suspend fun dewarp(source: Bitmap, corners: Quad): Bitmap {
        if (source.isRecycled || source.width <= 0 || source.height <= 0) return source
        val start = System.currentTimeMillis()
        Diag.stageEnter("Warp", "${Diag.describe(source)} corners=${corners.points.size}")

        val rgba = Mat()
        var geometry: PerspectiveGeometry? = null
        var perspective: Mat? = null
        var stage: Mat? = null
        try {
            Utils.bitmapToMat(source, rgba)

            geometry = computePerspective(rgba, corners)
            if (geometry == null) {
                Diag.warn("Warp", "perspective geometry invalid; keeping un-warped page")
                Diag.stageExit("Warp", System.currentTimeMillis() - start, "fallback=source")
                return source
            }

            val rectScore = try {
                alreadyRectifiedScore(corners, rgba.cols(), rgba.rows())
            } catch (t: Throwable) {
                Diag.logThrowable("Warp", t)
                0.0
            }
            val alreadyRectified = rectScore >= RECTIFIED_SKIP_THRESHOLD
            Diag.log("Warp", "rectified-score=${fmt4(rectScore)} skipGrid=$alreadyRectified")

            val gridOut = if (!alreadyRectified) {
                neural.dewarpGrid(rgba, geometry.transform, geometry.outW, geometry.outH)
            } else {
                null
            }

            if (gridOut != null) {
                stage = gridOut
                Diag.log("Warp", "stage2 UVDoc 45x31 single-remap applied")
            } else {
                perspective = warpWithGeometry(rgba, geometry)
                if (perspective == null) {
                    Diag.warn("Warp", "perspectiveWarp returned null; keeping un-warped page")
                    Diag.stageExit("Warp", System.currentTimeMillis() - start, "fallback=source")
                    return source
                }
                val curved = curvature.correct(perspective)
                if (curved != null && curved !== perspective) {
                    perspective.release()
                    perspective = null
                    stage = curved
                    Diag.log("Warp", "stage3 classical curvature applied")
                } else {
                    stage = perspective
                    Diag.log("Warp", "perspective homography only")
                }
            }

            // Release full-res source Mat (~48 MB at 12 MP) before allocating output Bitmap.
            rgba.release()
            val out = Bitmap.createBitmap(stage.cols(), stage.rows(), Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(stage, out)
            Diag.stageExit("Warp", System.currentTimeMillis() - start, Diag.describe(out))
            return out
        } catch (t: Throwable) {
            Diag.logThrowable("Warp", t)
            return source
        } finally {
            if (stage !== perspective) stage?.release()
            perspective?.release()
            geometry?.transform?.release()
            rgba.release()
        }
    }

    override fun release() {
        neural.release()
    }

    private fun computePerspective(src: Mat, quad: Quad): PerspectiveGeometry? {
        val srcW = src.cols()
        val srcH = src.rows()
        val pts = quad.points
        if (pts.size != 4 || pts.any { !it.x.isFinite() || !it.y.isFinite() }) return null

        val maxX = (srcW - 1).toDouble()
        val maxY = (srcH - 1).toDouble()
        fun clamp(p: Point) = CvPoint(
            p.x.toDouble().coerceIn(0.0, maxX),
            p.y.toDouble().coerceIn(0.0, maxY)
        )
        val tl = clamp(pts[0])
        val tr = clamp(pts[1])
        val br = clamp(pts[2])
        val bl = clamp(pts[3])

        val areaPoly = MatOfPoint2f(tl, tr, br, bl)
        val area = try {
            abs(Imgproc.contourArea(areaPoly))
        } catch (_: Throwable) {
            0.0
        } finally {
            areaPoly.release()
        }
        if (area < MIN_AREA_FRACTION * srcW.toDouble() * srcH.toDouble()) return null

        val topLen = dist(tl, tr)
        val bottomLen = dist(bl, br)
        val leftLen = dist(tl, bl)
        val rightLen = dist(tr, br)

        var outW = ((topLen + bottomLen) / 2.0).roundToInt().coerceAtLeast(MIN_EDGE)
        var outH = ((leftLen + rightLen) / 2.0).roundToInt().coerceAtLeast(MIN_EDGE)

        val srcPageLong = max(max(topLen, bottomLen), max(leftLen, rightLen))
        var longEdge = max(outW, outH).toDouble()
        if (longEdge > maxLongEdge) {
            val s = maxLongEdge.toDouble() / longEdge
            outW = (outW * s).roundToInt().coerceAtLeast(MIN_EDGE)
            outH = (outH * s).roundToInt().coerceAtLeast(MIN_EDGE)
            longEdge = max(outW, outH).toDouble()
        }
        if (longEdge > srcPageLong) {
            val s = srcPageLong / longEdge
            outW = (outW * s).roundToInt().coerceAtLeast(MIN_EDGE)
            outH = (outH * s).roundToInt().coerceAtLeast(MIN_EDGE)
        }

        val srcM = MatOfPoint2f(tl, tr, br, bl)
        val dstM = MatOfPoint2f(
            CvPoint(0.0, 0.0),
            CvPoint(outW - 1.0, 0.0),
            CvPoint(outW - 1.0, outH - 1.0),
            CvPoint(0.0, outH - 1.0)
        )
        return try {
            PerspectiveGeometry(Imgproc.getPerspectiveTransform(srcM, dstM), outW, outH)
        } catch (t: Throwable) {
            Diag.warn("Warp", "computePerspective failed: ${t.message}")
            null
        } finally {
            srcM.release()
            dstM.release()
        }
    }

    private fun warpWithGeometry(src: Mat, geometry: PerspectiveGeometry): Mat? {
        val out = Mat()
        return try {
            Imgproc.warpPerspective(
                src, out, geometry.transform,
                Size(geometry.outW.toDouble(), geometry.outH.toDouble()),
                Imgproc.INTER_CUBIC, Core.BORDER_REPLICATE
            )
            out
        } catch (t: Throwable) {
            Diag.warn("Warp", "perspectiveWarp failed: ${t.message}")
            out.release()
            null
        }
    }

    private fun alreadyRectifiedScore(quad: Quad, w: Int, h: Int): Double {
        if (w <= 0 || h <= 0) return 0.0
        val p = quad.points
        if (p.size != 4 || p.any { !it.x.isFinite() || !it.y.isFinite() }) return 0.0

        fun d(a: Point, b: Point): Double = hypot((b.x - a.x).toDouble(), (b.y - a.y).toDouble())
        val top = d(p[0], p[1])
        val right = d(p[1], p[2])
        val bottom = d(p[2], p[3])
        val left = d(p[3], p[0])
        val meanV = ((top + bottom) / 2.0).coerceAtLeast(1e-6)
        val meanH = ((left + right) / 2.0).coerceAtLeast(1e-6)
        val ratioDev = max(abs(top - bottom) / meanV, abs(left - right) / meanH)

        fun angleDeg(a: Point, b: Point, c: Point): Double {
            val v1x = (a.x - b.x).toDouble()
            val v1y = (a.y - b.y).toDouble()
            val v2x = (c.x - b.x).toDouble()
            val v2y = (c.y - b.y).toDouble()
            val cos = ((v1x * v2x + v1y * v2y) /
                (hypot(v1x, v1y).coerceAtLeast(1e-6) * hypot(v2x, v2y).coerceAtLeast(1e-6)))
                .coerceIn(-1.0, 1.0)
            return Math.toDegrees(acos(cos))
        }
        val angles = doubleArrayOf(
            angleDeg(p[3], p[0], p[1]),
            angleDeg(p[0], p[1], p[2]),
            angleDeg(p[1], p[2], p[3]),
            angleDeg(p[2], p[3], p[0])
        )
        val maxAngleDev = angles.maxOf { abs(it - 90.0) }

        var area2 = 0.0
        for (i in p.indices) {
            val a = p[i]
            val b = p[(i + 1) % p.size]
            area2 += a.x.toDouble() * b.y.toDouble() - b.x.toDouble() * a.y.toDouble()
        }
        val areaFrac = (abs(area2) / 2.0) / (w.toDouble() * h.toDouble())
        val angleScore = 1.0 - (maxAngleDev / ANGLE_DEV_FULL_DEG).coerceIn(0.0, 1.0)
        val ratioScore = 1.0 - (ratioDev / RATIO_DEV_FULL).coerceIn(0.0, 1.0)
        return (0.45 * angleScore + 0.40 * ratioScore + 0.15 * areaFrac.coerceIn(0.0, 1.0)).coerceIn(0.0, 1.0)
    }

    private fun dist(a: CvPoint, b: CvPoint): Double = hypot(a.x - b.x, a.y - b.y)

    private fun fmt4(v: Double): String = String.format(java.util.Locale.US, "%.4f", v)

    companion object {
        private const val MAX_LONG_EDGE = 2600
        private const val MIN_EDGE = 64
        private const val MIN_AREA_FRACTION = 0.02
        private const val RECTIFIED_SKIP_THRESHOLD = 0.90
        private const val ANGLE_DEV_FULL_DEG = 12.0
        private const val RATIO_DEV_FULL = 0.20
    }
}
