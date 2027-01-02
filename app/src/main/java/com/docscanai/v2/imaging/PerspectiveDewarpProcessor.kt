package com.docscanai.v2.imaging

import android.graphics.Bitmap
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.PageBoundaryCurve
import com.docscanai.v2.data.PageSagitta
import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import com.docscanai.v2.ml.OnnxModel
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point as CvPoint
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Clean DocScan AI v2 geometric rectification & dewarp processor:
 *  1. Computes perspective aspect ratio using Zhang-He focal-length recovery (with safe camera
 *     prior and bounds) so oblique desk shots are never vertically squashed.
 *  2. Always attempts single-remap `UVDoc 45x31` when available; [WarpPolicy.refineGrid] returns
 *     `strength = 0` cleanly for flat or purely tilted pages (zero false bends on crooked crops),
 *     while overhead curved books are no longer skipped by a crude outer-quad gate.
 *  3. Falls back to crisp single-pass `INTER_CUBIC` `warpPerspective` (destructive
 *     `ClassicalCurvatureCorrector` removed).
 */
class PerspectiveDewarpProcessor(
    dewarpGridModelProvider: (() -> OnnxModel?)? = null,
    private val maxLongEdge: Int = MAX_LONG_EDGE
) : DewarpProcessor {

    private val neural = NeuralGridDewarp(gridModelProvider = dewarpGridModelProvider)

    private class PerspectiveGeometry(
        val transform: Mat,
        val outW: Int,
        val outH: Int
    )

    override suspend fun dewarp(source: Bitmap, corners: Quad, sagitta: PageSagitta): Bitmap {
        if (source.isRecycled || source.width <= 0 || source.height <= 0) return source
        val start = System.currentTimeMillis()
        Diag.stageEnter("Warp", "${Diag.describe(source)} corners=${corners.points.size} sag=${String.format(java.util.Locale.US, "%.3f", sagitta.max)}")

        val rgba = Mat()
        var workingSource = source
        var ownedCopy: Bitmap? = null
        var geometry: PerspectiveGeometry? = null
        var stage: Mat? = null
        try {
            if (source.config != Bitmap.Config.ARGB_8888 && source.config != Bitmap.Config.RGB_565) {
                ownedCopy = source.copy(Bitmap.Config.ARGB_8888, false)
                if (ownedCopy != null) workingSource = ownedCopy
            }
            Utils.bitmapToMat(workingSource, rgba)

            geometry = computePerspective(rgba, corners)
            if (geometry == null) {
                Diag.warn("Warp", "perspective geometry invalid; keeping un-warped page")
                Diag.stageExit("Warp", System.currentTimeMillis() - start, "fallback=source")
                return source
            }

            val gridOut = neural.dewarpGrid(rgba, geometry.transform, geometry.outW, geometry.outH, sagitta)
            if (gridOut != null) {
                stage = gridOut
                Diag.log("Warp", "UVDoc 45x31 single-remap applied")
            } else {
                val curve = sagitta.boundaryCurve?.takeIf { it.isCurved() }
                val coonsOut = if (curve != null) {
                    warpWithCoonsCurve(rgba, geometry, curve)
                } else {
                    null
                }
                if (coonsOut != null) {
                    stage = coonsOut
                    Diag.log("Warp", "Coons mask-boundary single-remap applied")
                } else {
                    stage = warpWithGeometry(rgba, geometry)
                    if (stage == null) {
                        Diag.warn("Warp", "perspectiveWarp returned null; keeping un-warped page")
                        Diag.stageExit("Warp", System.currentTimeMillis() - start, "fallback=source")
                        return source
                    }
                    Diag.log("Warp", "perspective homography only")
                }
            }

            rgba.release()
            val out = Bitmap.createBitmap(stage.cols(), stage.rows(), Bitmap.Config.ARGB_8888)
            try {
                Utils.matToBitmap(stage, out)
            } catch (t: Throwable) {
                runCatching { if (!out.isRecycled) out.recycle() }
                throw t
            }
            Diag.stageExit("Warp", System.currentTimeMillis() - start, Diag.describe(out))
            return out
        } catch (t: Throwable) {
            Diag.logThrowable("Warp", t)
            return source
        } finally {
            stage?.release()
            geometry?.transform?.release()
            rgba.release()
            ownedCopy?.let { if (!it.isRecycled) runCatching { it.recycle() } }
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
        val vecs = arrayOf(
            com.docscanai.v2.detection.QuadGeometry.Vec2(tl.x, tl.y),
            com.docscanai.v2.detection.QuadGeometry.Vec2(tr.x, tr.y),
            com.docscanai.v2.detection.QuadGeometry.Vec2(br.x, br.y),
            com.docscanai.v2.detection.QuadGeometry.Vec2(bl.x, bl.y)
        )
        if (!com.docscanai.v2.detection.QuadGeometry.isConvexQuad(vecs)) return null
        val cwVecs = if (com.docscanai.v2.detection.QuadGeometry.signedArea(vecs.toList()) < 0.0) {
            com.docscanai.v2.detection.QuadGeometry.orderQuadCw(vecs)
        } else {
            vecs
        }
        val cwTl = CvPoint(cwVecs[0].x, cwVecs[0].y)
        val cwTr = CvPoint(cwVecs[1].x, cwVecs[1].y)
        val cwBr = CvPoint(cwVecs[2].x, cwVecs[2].y)
        val cwBl = CvPoint(cwVecs[3].x, cwVecs[3].y)

        val clampedQuad = Quad(
            topLeft = Point(cwTl.x.toFloat(), cwTl.y.toFloat()),
            topRight = Point(cwTr.x.toFloat(), cwTr.y.toFloat()),
            bottomRight = Point(cwBr.x.toFloat(), cwBr.y.toFloat()),
            bottomLeft = Point(cwBl.x.toFloat(), cwBl.y.toFloat())
        )
        val (outW, outH) = estimateRectDimensions(clampedQuad, srcW, srcH, maxLongEdge)

        val srcM = MatOfPoint2f(cwTl, cwTr, cwBr, cwBl)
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

    private fun warpWithCoonsCurve(
        original: Mat,
        geometry: PerspectiveGeometry,
        curve: PageBoundaryCurve
    ): Mat? {
        val pageW = geometry.outW
        val pageH = geometry.outH
        val pagePixels = pageW.toLong() * pageH.toLong()
        if (pageW < 3 || pageH < 3 || pagePixels <= 0L || pagePixels > MAX_COONS_PIXELS) return null
        val srcDiag = kotlin.math.ceil(hypot(original.cols().toDouble(), original.rows().toDouble())).toInt()
        if (max(pageW, pageH) > srcDiag) return null

        val grid = CoonsBoundaryDewarp.buildCoonsGrid(curve) ?: return null
        val hInv = Mat()
        val mapXMat = Mat()
        val mapYMat = Mat()
        val dst = Mat()
        var ok = false
        return try {
            val det = Core.invert(geometry.transform, hInv)
            if (!det.isFinite() || det == 0.0) return null
            val hInvArr = DoubleArray(9)
            hInv.get(0, 0, hInvArr)
            if (hInvArr.any { !it.isFinite() }) return null

            val wMax = (pageW - 1).toDouble()
            val hMax = (pageH - 1).toDouble()
            val gCount = grid.cols * grid.rows
            val xSmall = FloatArray(gCount) { i -> (grid.u[i] * wMax).toFloat() }
            val ySmall = FloatArray(gCount) { i -> (grid.v[i] * hMax).toFloat() }

            val pxArr = NeuralGridDewarp.upsampleGridCatmullRom(xSmall, grid.cols, grid.rows, pageW, pageH)
            val pyArr = NeuralGridDewarp.upsampleGridCatmullRom(ySmall, grid.cols, grid.rows, pageW, pageH)
            val srcWMax = (original.cols() - 1).toDouble()
            val srcHMax = (original.rows() - 1).toDouble()
            val nPix = pagePixels.toInt()
            var oobCount = 0

            for (i in 0 until nPix) {
                val px = pxArr[i].toDouble()
                val py = pyArr[i].toDouble()
                val w = hInvArr[6] * px + hInvArr[7] * py + hInvArr[8]
                if (!w.isFinite() || abs(w) < 1e-9) return null
                val ox = (hInvArr[0] * px + hInvArr[1] * py + hInvArr[2]) / w
                val oy = (hInvArr[3] * px + hInvArr[4] * py + hInvArr[5]) / w
                if (!ox.isFinite() || !oy.isFinite()) return null
                if (ox < 0.0 || ox > srcWMax || oy < 0.0 || oy > srcHMax) oobCount++
                pxArr[i] = ox.toFloat()
                pyArr[i] = oy.toFloat()
            }

            if (oobCount.toDouble() / nPix.toDouble() > COONS_MAX_OOB_FRACTION) {
                Diag.warn("Warp", "Coons map OOB fraction exceeded; fallback")
                return null
            }

            val minJac = WarpPolicy.minJacobian(pxArr, pyArr, pageW, pageH)
            Diag.log(
                "Warp",
                "coons out=${pageW}x$pageH dev=${String.format(java.util.Locale.US, "%.4f", grid.maxDeviation)} " +
                    "gridJac=${String.format(java.util.Locale.US, "%.3f", grid.minNormJacobian)} " +
                    "minJac=${String.format(java.util.Locale.US, "%.4f", minJac)}"
            )
            if (!minJac.isFinite() || minJac <= 0.0) {
                Diag.warn("Warp", "Coons map folds (minJac=$minJac); fallback")
                return null
            }

            mapXMat.create(pageH, pageW, CvType.CV_32FC1)
            mapYMat.create(pageH, pageW, CvType.CV_32FC1)
            mapXMat.put(0, 0, pxArr)
            mapYMat.put(0, 0, pyArr)
            Imgproc.remap(original, dst, mapXMat, mapYMat, Imgproc.INTER_CUBIC, Core.BORDER_REPLICATE)
            ok = true
            dst
        } catch (t: Throwable) {
            Diag.logThrowable("Warp", t)
            null
        } finally {
            hInv.release()
            mapXMat.release()
            mapYMat.release()
            if (!ok) dst.release()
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

    companion object {
        private const val MAX_LONG_EDGE = 2600
        private const val MAX_COONS_PIXELS = 2601L * 2601L
        private const val COONS_MAX_OOB_FRACTION = 0.05
        private const val MIN_EDGE = 64
        private const val MIN_AREA_FRACTION = 0.02

        private data class Vec3(val x: Double, val y: Double, val z: Double)

        private fun cross(a: Vec3, b: Vec3): Vec3 = Vec3(
            a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x
        )

        private fun dot(a: Vec3, b: Vec3): Double = a.x * b.x + a.y * b.y + a.z * b.z

        private fun dist(a: Point, b: Point): Double =
            hypot((b.x - a.x).toDouble(), (b.y - a.y).toDouble())

        /**
         * Recovers the true width:height ratio of a photographed rectangle using Zhang & He (2000)
         * focal-length estimation, falling back safely to a typical phone-camera prior (`0.82 * maxDim`)
         * or naive max-edge ratio when the quad is nearly fronto-parallel.
         */
        internal fun estimateRectDimensions(
            quad: Quad,
            srcW: Int,
            srcH: Int,
            maxLongEdge: Int = MAX_LONG_EDGE
        ): Pair<Int, Int> {
            val topLen = dist(quad.topLeft, quad.topRight)
            val bottomLen = dist(quad.bottomLeft, quad.bottomRight)
            val leftLen = dist(quad.topLeft, quad.bottomLeft)
            val rightLen = dist(quad.topRight, quad.bottomRight)
            val maxW = max(topLen, bottomLen).coerceAtLeast(1.0)
            val maxH = max(leftLen, rightLen).coerceAtLeast(1.0)
            val naiveRatio = (maxW / maxH).coerceIn(0.25, 4.0)

            val cx = srcW / 2.0
            val cy = srcH / 2.0
            val m1 = Vec3(quad.topLeft.x - cx, quad.topLeft.y - cy, 1.0)
            val m2 = Vec3(quad.topRight.x - cx, quad.topRight.y - cy, 1.0)
            val m3 = Vec3(quad.bottomLeft.x - cx, quad.bottomLeft.y - cy, 1.0)
            val m4 = Vec3(quad.bottomRight.x - cx, quad.bottomRight.y - cy, 1.0)

            var whRatio = naiveRatio
            val c14 = cross(m1, m4)
            val d2 = dot(cross(m2, m4), m3)
            val d3 = dot(cross(m3, m4), m2)
            if (abs(d2) > 1e-6 && abs(d3) > 1e-6) {
                val k2 = dot(c14, m3) / d2
                val k3 = dot(c14, m2) / d3
                if (k2.isFinite() && k3.isFinite() && k2 in 0.25..4.0 && k3 in 0.25..4.0) {
                    val n2x = k2 * m2.x - m1.x
                    val n2y = k2 * m2.y - m1.y
                    val n3x = k3 * m3.x - m1.x
                    val n3y = k3 * m3.y - m1.y
                    val dk2 = k2 - 1.0
                    val dk3 = k3 - 1.0
                    val maxDim = max(srcW, srcH).toDouble().coerceAtLeast(1.0)
                    val fMin2 = (0.45 * maxDim) * (0.45 * maxDim)
                    val fMax2 = (2.5 * maxDim) * (2.5 * maxDim)
                    val priorF2 = (0.82 * maxDim) * (0.82 * maxDim)

                    val f2 = if (abs(dk2) > 0.025 && abs(dk3) > 0.025) {
                        val est = -(n2x * n3x + n2y * n3y) / (dk2 * dk3)
                        if (est.isFinite() && est in fMin2..fMax2) est else priorF2
                    } else {
                        priorF2
                    }

                    val num = n2x * n2x + n2y * n2y + dk2 * dk2 * f2
                    val den = n3x * n3x + n3y * n3y + dk3 * dk3 * f2
                    if (num > 1e-6 && den > 1e-6) {
                        val recovered = sqrt(num / den)
                        if (recovered.isFinite()) {
                            whRatio = recovered
                                .coerceIn(0.45 * naiveRatio, 2.2 * naiveRatio)
                                .coerceIn(0.35, 2.85)
                        }
                    }
                }
            }

            val longEdge = min(maxLongEdge.toDouble(), max(maxW, maxH)).coerceAtLeast(MIN_EDGE.toDouble())
            val outW: Int
            val outH: Int
            if (whRatio >= 1.0) {
                outW = longEdge.roundToInt().coerceAtLeast(MIN_EDGE)
                outH = (longEdge / whRatio).roundToInt().coerceAtLeast(MIN_EDGE)
            } else {
                outH = longEdge.roundToInt().coerceAtLeast(MIN_EDGE)
                outW = (longEdge * whRatio).roundToInt().coerceAtLeast(MIN_EDGE)
            }
            return outW to outH
        }
    }
}
