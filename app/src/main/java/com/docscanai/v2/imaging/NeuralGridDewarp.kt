package com.docscanai.v2.imaging

import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.PageSagitta
import com.docscanai.v2.ml.OnnxModel
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.max
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Clean single-remap `UVDoc 45x31` grid dewarp stage:
 * - Handles landscape pages / two-page spreads by rotating 90° CW into UVDoc's native portrait
 *   input orientation and rotating the predicted grid 90° CCW back afterwards.
 * - Filters the predicted grid in normalized page coordinates via [WarpPolicy.refineGrid] so
 *   flat pages and linear tilt from slightly crooked crops return `null` (crisp homography only).
 * - Composes the refined normalized grid with `H^-1` and performs ONE `INTER_CUBIC` `remap`
 *   straight from the original full-resolution still.
 */
class NeuralGridDewarp(
    private val gridModelProvider: (() -> OnnxModel?)? = null
) {

    @Volatile private var closed = false
    private val lock = Any()

    /** Marks this dewarp processor closed without closing ServiceLocator's shared [OnnxModel]. */
    fun release() {
        synchronized(lock) {
            closed = true
        }
    }

    /** Delegates lookup to [gridModelProvider] so runtime AI toggles and downloads take effect. */
    private fun resolveGrid(): OnnxModel? {
        if (closed) return null
        return runCatching { gridModelProvider?.invoke() }
            .onFailure { Diag.logThrowable(TAG, it) }
            .getOrNull()
    }

    /**
     * @param original full-resolution still (`CV_8UC4`).
     * @param sourceToPage 3x3 homography mapping original -> rectified page pixels.
     * @param pageW delivered page width at original scale.
     * @param pageH delivered page height at original scale.
     * @return flattened page (`CV_8UC4`), or `null` when flat or on any fallback condition.
     */
    fun dewarpGrid(
        original: Mat,
        sourceToPage: Mat,
        pageW: Int,
        pageH: Int,
        sagitta: PageSagitta = PageSagitta.ZERO
    ): Mat? {
        if (original.empty() || sourceToPage.empty()) return null
        if (pageW < 3 || pageH < 3) return null
        val m = resolveGrid() ?: return null
        val start = System.currentTimeMillis()
        Diag.stageEnter(
            "DewarpGrid",
            "src=${original.cols()}x${original.rows()} page=${pageW}x${pageH} model=${m.file.name}"
        )
        return try {
            val out = runGrid(m, original, sourceToPage, pageW, pageH, sagitta)
            Diag.stageExit(
                "DewarpGrid",
                System.currentTimeMillis() - start,
                "out=" + (out?.let { "${it.cols()}x${it.rows()}" } ?: "null")
            )
            out
        } catch (t: Throwable) {
            Diag.logThrowable("DewarpGrid", t)
            null
        }
    }

    private fun runGrid(
        model: OnnxModel,
        original: Mat,
        sourceToPage: Mat,
        pageW: Int,
        pageH: Int,
        sagitta: PageSagitta
    ): Mat? {
        val inShape = model.inputShape
        val outShape = model.outputShape
        if (inShape == null || inShape.size != 4 || inShape[1] != 3L ||
            inShape[2] <= 0L || inShape[3] <= 0L
        ) {
            Diag.warn("Dewarp", "grid input shape ${shapeString(inShape)} unsupported; fallback")
            return null
        }
        val inH = inShape[2].toInt()
        val inW = inShape[3].toInt()
        if (outShape == null || outShape.size != 4 || outShape[1] != 2L ||
            outShape[2] <= 0L || outShape[3] <= 0L
        ) {
            Diag.warn("Dewarp", "grid output shape ${shapeString(outShape)} unsupported; fallback")
            return null
        }
        val gh = outShape[2].toInt()
        val gw = outShape[3].toInt()
        if (gh < 3 || gw < 3) return null

        val pagePixels = pageW.toLong() * pageH.toLong()
        if (pagePixels <= 0L || pagePixels > MAX_PAGE_PIXELS) {
            Diag.warn("Dewarp", "page ${pageW}x$pageH exceeds map budget; fallback")
            return null
        }
        val outLong = max(pageW, pageH)
        val srcDiag = kotlin.math.ceil(kotlin.math.hypot(original.cols().toDouble(), original.rows().toDouble())).toInt()
        if (outLong > srcDiag) {
            Diag.warn("Dewarp", "output $outLong > source diag $srcDiag; refusing invented pixels")
            return null
        }

        // Rotate landscape pages / spreads 90 deg CW so UVDoc sees its native portrait geometry.
        val isLandscape = pageW > pageH * LANDSCAPE_RATIO_THRESHOLD
        val renderW = if (isLandscape) inH else inW
        val renderH = if (isLandscape) inW else inH

        val scaleM = Mat(3, 3, CvType.CV_64F)
        val emptyMat = Mat()
        val modelM = Mat()
        val rendered = Mat()
        val modelInput = Mat()
        val hInv = Mat()
        val mapXMat = Mat()
        val mapYMat = Mat()
        val dst = Mat()
        var ok = false
        val mL = sagitta.left.let { if (it.isFinite()) it.coerceIn(0.0, 0.18) else 0.0 } + CONTEXT_PAD
        val mR = sagitta.right.let { if (it.isFinite()) it.coerceIn(0.0, 0.18) else 0.0 } + CONTEXT_PAD
        val mT = sagitta.top.let { if (it.isFinite()) it.coerceIn(0.0, 0.18) else 0.0 } + CONTEXT_PAD
        val mB = sagitta.bottom.let { if (it.isFinite()) it.coerceIn(0.0, 0.18) else 0.0 } + CONTEXT_PAD
        val sxScale = 1.0 + mL + mR
        val syScale = 1.0 + mT + mB
        return try {
            // Mask-aware padded homography preserves outward bowed book edges for UVDoc.
            val sx = (renderW - 1).toDouble() / (sxScale * (pageW - 1).coerceAtLeast(1).toDouble())
            val sy = (renderH - 1).toDouble() / (syScale * (pageH - 1).coerceAtLeast(1).toDouble())
            val tx = mL * (renderW - 1).toDouble() / sxScale
            val ty = mT * (renderH - 1).toDouble() / syScale
            scaleM.put(
                0, 0,
                *doubleArrayOf(
                    sx, 0.0, tx,
                    0.0, sy, ty,
                    0.0, 0.0, 1.0
                )
            )
            Core.gemm(scaleM, sourceToPage, 1.0, emptyMat, 0.0, modelM)
            Imgproc.warpPerspective(
                original, rendered, modelM,
                Size(renderW.toDouble(), renderH.toDouble()),
                Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0, 255.0)
            )

            val inputMat = if (isLandscape) {
                Core.rotate(rendered, modelInput, Core.ROTATE_90_CLOCKWISE)
                modelInput
            } else {
                rendered
            }
            if (!inputMat.isContinuous || inputMat.cols() != inW || inputMat.rows() != inH) {
                Diag.warn("Dewarp", "grid input mat invalid; fallback")
                return null
            }

            // RGB [0, 1] NCHW tensor.
            val plane = inW * inH
            val bytes = ByteArray(plane * 4)
            inputMat.get(0, 0, bytes)
            val buffer = FloatBuffer.allocate(3 * plane)
            for (i in 0 until plane) {
                val b = i * 4
                buffer.put(i, (bytes[b].toInt() and 0xFF) / 255f)
                buffer.put(plane + i, (bytes[b + 1].toInt() and 0xFF) / 255f)
                buffer.put(2 * plane + i, (bytes[b + 2].toInt() and 0xFF) / 255f)
            }
            buffer.rewind()

            val out = model.runFloat(
                buffer,
                longArrayOf(1L, 3L, inH.toLong(), inW.toLong()),
                outputName = model.outputNames.firstOrNull()
            ) ?: return null
            // Release model render buffers early to reduce peak native memory.
            rendered.release()
            modelInput.release()

            val expected = 2L * gh.toLong() * gw.toLong()
            if (out.size.toLong() != expected) {
                Diag.warn("Dewarp", "grid output size ${out.size} != $expected; fallback")
                return null
            }

            // Convert [-1, 1] -> [0, 1] normalized coordinates.
            val count = gh * gw
            val uPort = FloatArray(count)
            val vPort = FloatArray(count)
            var minU = Float.MAX_VALUE
            var maxU = -Float.MAX_VALUE
            var minV = Float.MAX_VALUE
            var maxV = -Float.MAX_VALUE
            for (k in 0 until count) {
                val x = out[k]
                val y = out[count + k]
                if (!x.isFinite() || !y.isFinite() || abs(x) > 4f || abs(y) > 4f) {
                    Diag.warn("Dewarp", "grid out of range/non-finite (x=$x y=$y); fallback")
                    return null
                }
                val u = (x + 1f) * 0.5f
                val v = (y + 1f) * 0.5f
                uPort[k] = u
                vPort[k] = v
                if (u < minU) minU = u
                if (u > maxU) maxU = u
                if (v < minV) minV = v
                if (v > maxV) maxV = v
            }
            if ((maxU - minU) < MIN_GRID_SPAN || (maxV - minV) < MIN_GRID_SPAN) {
                Diag.warn("Dewarp", "degenerate grid span; fallback")
                return null
            }

            // Rotate predicted grid 90 deg CCW back to landscape if input was rotated CW.
            val gridCols: Int
            val gridRows: Int
            val uGrid: FloatArray
            val vGrid: FloatArray
            if (isLandscape) {
                gridRows = gw
                gridCols = gh
                val rotated = rotateGridCcw90(uPort, vPort, gw, gh)
                uGrid = rotated.first
                vGrid = rotated.second
            } else {
                gridRows = gh
                gridCols = gw
                uGrid = uPort
                vGrid = vPort
            }

            // Map padded-canvas normalized [0, 1] coords back to nominal quad coordinates.
            val uPage = FloatArray(count) { i -> (sxScale * uGrid[i] - mL).toFloat() }
            val vPage = FloatArray(count) { i -> (syScale * vGrid[i] - mT).toFloat() }

            val refined = WarpPolicy.refineGrid(uPage, vPage, gridCols, gridRows, sagitta)
            val st = refined.stats
            Diag.log(
                "Warp",
                "grid land=$isLandscape mean=${fmt4(st.mean)} p90=${fmt4(st.p90)} " +
                    "max=${fmt4(st.max)} curv=${fmt4(st.curvature)} oob=${fmt2(st.oobFraction)} " +
                    "strength=${fmt2(refined.strength)} clamped=${refined.clampedNodes}"
            )
            if (refined.strength <= 0.0) {
                Diag.log("Warp", "flat or linear tilt -> pure homography")
                return null
            }

            val det = Core.invert(modelM, hInv)
            if (!det.isFinite() || det == 0.0) {
                Diag.warn("Dewarp", "singular homography inversion (det=$det); fallback")
                return null
            }
            val hInvArr = DoubleArray(9)
            hInv.get(0, 0, hInvArr)
            if (hInvArr.any { !it.isFinite() }) {
                Diag.warn("Dewarp", "inverted homography non-finite; fallback")
                return null
            }

            // Convert refined nominal coords back to padded-canvas pixels and compose ONCE with H_model^-1.
            val rwMax = (renderW - 1).toDouble()
            val rhMax = (renderH - 1).toDouble()
            val xPadSmall = FloatArray(count) { i -> (((refined.u[i] + mL) / sxScale) * rwMax).toFloat() }
            val yPadSmall = FloatArray(count) { i -> (((refined.v[i] + mT) / syScale) * rhMax).toFloat() }
            // Exact align_corners=true separable Catmull-Rom (A = -0.5) upsampling with linear
            // boundary extrapolation (reproduces linear grids identically, avoiding OpenCV
            // INTER_CUBIC A = -0.75 sinusoidal derivative oscillation across text).
            val pxArr = upsampleGridCatmullRom(xPadSmall, gridCols, gridRows, pageW, pageH)
            val pyArr = upsampleGridCatmullRom(yPadSmall, gridCols, gridRows, pageW, pageH)
            val nPix = pagePixels.toInt()

            for (i in 0 until nPix) {
                val px = pxArr[i].toDouble()
                val py = pyArr[i].toDouble()
                val w = hInvArr[6] * px + hInvArr[7] * py + hInvArr[8]
                if (!w.isFinite() || abs(w) < 1e-9) {
                    Diag.warn("Dewarp", "singular H_model^-1 sample; fallback")
                    return null
                }
                val ox = (hInvArr[0] * px + hInvArr[1] * py + hInvArr[2]) / w
                val oy = (hInvArr[3] * px + hInvArr[4] * py + hInvArr[5]) / w
                if (!ox.isFinite() || !oy.isFinite()) {
                    Diag.warn("Dewarp", "non-finite composed sample; fallback")
                    return null
                }
                pxArr[i] = ox.toFloat()
                pyArr[i] = oy.toFloat()
            }

            val minJac = WarpPolicy.minJacobian(pxArr, pyArr, pageW, pageH)
            Diag.log("Warp", "uv=grid out=${pageW}x$pageH minJacobian=${fmt4(minJac)}")
            if (!minJac.isFinite() || minJac <= 0.0) {
                Diag.warn("Dewarp", "composed map folds (minJacobian=$minJac); fallback")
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
            Diag.logThrowable("Dewarp", t)
            null
        } finally {
            scaleM.release()
            emptyMat.release()
            modelM.release()
            rendered.release()
            modelInput.release()
            hInv.release()
            mapXMat.release()
            mapYMat.release()
            if (!ok) dst.release()
        }
    }

    private fun shapeString(shape: LongArray?): String =
        shape?.joinToString(prefix = "[", postfix = "]", separator = ",") ?: "null"

    private fun fmt4(v: Double): String =
        if (!v.isFinite()) "-1" else String.format(java.util.Locale.US, "%.4f", v)

    private fun fmt2(v: Double): String =
        if (!v.isFinite()) "0.00" else String.format(java.util.Locale.US, "%.2f", v)

    companion object {
        private const val TAG = "NeuralDewarp"
        private const val MAX_PAGE_PIXELS = 2601L * 2601L
        private const val MIN_GRID_SPAN = 0.10f
        private const val LANDSCAPE_RATIO_THRESHOLD = 1.15
        private const val CONTEXT_PAD = 0.05

        /**
         * Separable Catmull-Rom (`A = -0.5`) 2D upsampler with exact `align_corners = true`
         * mapping and linear boundary extrapolation. Unlike OpenCV's `INTER_CUBIC` (`A = -0.75`),
         * Catmull-Rom reproduces linear coordinate ramps exactly with zero sinusoidal ripple.
         */
        internal fun upsampleGridCatmullRom(
            grid: FloatArray,
            gridCols: Int,
            gridRows: Int,
            pageW: Int,
            pageH: Int
        ): FloatArray {
            require(gridCols >= 2 && gridRows >= 2) { "grid must be at least 2x2" }
            require(pageW >= 1 && pageH >= 1) { "output dimensions must be >= 1" }
            require(grid.size >= gridCols * gridRows) { "grid array too small for ${gridCols}x$gridRows" }

            val uScale = if (pageW > 1) (gridCols - 1).toDouble() / (pageW - 1).toDouble() else 0.0
            val vScale = if (pageH > 1) (gridRows - 1).toDouble() / (pageH - 1).toDouble() else 0.0

            // Precompute horizontal indices and Catmull-Rom (A = -0.5) weights per column.
            val ixArr = IntArray(pageW)
            val hx0 = FloatArray(pageW)
            val hx1 = FloatArray(pageW)
            val hx2 = FloatArray(pageW)
            val hx3 = FloatArray(pageW)
            for (x in 0 until pageW) {
                val u = x * uScale
                val i1 = u.toInt().coerceIn(0, gridCols - 2)
                val t = u - i1
                val t2 = t * t
                val t3 = t2 * t
                ixArr[x] = i1
                hx0[x] = (-0.5 * t3 + t2 - 0.5 * t).toFloat()
                hx1[x] = (1.5 * t3 - 2.5 * t2 + 1.0).toFloat()
                hx2[x] = (-1.5 * t3 + 2.0 * t2 + 0.5 * t).toFloat()
                hx3[x] = (0.5 * t3 - 0.5 * t2).toFloat()
            }

            // Pass 1: horizontal upsampling (gridRows x gridCols -> gridRows x pageW).
            val tmp = FloatArray(gridRows * pageW)
            val lastCol = gridCols - 1
            for (r in 0 until gridRows) {
                val srcOff = r * gridCols
                val dstOff = r * pageW
                val g0 = grid[srcOff]
                val g1 = grid[srcOff + 1]
                val gLast = grid[srcOff + lastCol]
                val gPrev = grid[srcOff + lastCol - 1]
                val extLo = 2f * g0 - g1
                val extHi = 2f * gLast - gPrev
                for (x in 0 until pageW) {
                    val i1 = ixArr[x]
                    val v0 = if (i1 == 0) extLo else grid[srcOff + i1 - 1]
                    val v1 = grid[srcOff + i1]
                    val v2 = grid[srcOff + i1 + 1]
                    val v3 = if (i1 + 2 >= gridCols) extHi else grid[srcOff + i1 + 2]
                    tmp[dstOff + x] = hx0[x] * v0 + hx1[x] * v1 + hx2[x] * v2 + hx3[x] * v3
                }
            }

            // Pass 2: vertical upsampling (gridRows x pageW -> pageH x pageW).
            val out = FloatArray(pageH * pageW)
            val lastRowOff = (gridRows - 1) * pageW
            val prevRowOff = (gridRows - 2) * pageW
            for (y in 0 until pageH) {
                val v = y * vScale
                val r1 = v.toInt().coerceIn(0, gridRows - 2)
                val t = v - r1
                val t2 = t * t
                val t3 = t2 * t
                val w0 = (-0.5 * t3 + t2 - 0.5 * t).toFloat()
                val w1 = (1.5 * t3 - 2.5 * t2 + 1.0).toFloat()
                val w2 = (-1.5 * t3 + 2.0 * t2 + 0.5 * t).toFloat()
                val w3 = (0.5 * t3 - 0.5 * t2).toFloat()

                val off1 = r1 * pageW
                val off2 = (r1 + 1) * pageW
                val outOff = y * pageW

                if (r1 == 0 && r1 + 2 >= gridRows) {
                    for (x in 0 until pageW) {
                        val s1 = tmp[off1 + x]
                        val s2 = tmp[off2 + x]
                        val s0 = 2f * s1 - s2
                        val s3 = 2f * s2 - s1
                        out[outOff + x] = w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3
                    }
                } else if (r1 == 0) {
                    val off3 = (r1 + 2) * pageW
                    for (x in 0 until pageW) {
                        val s1 = tmp[off1 + x]
                        val s2 = tmp[off2 + x]
                        val s0 = 2f * s1 - s2
                        val s3 = tmp[off3 + x]
                        out[outOff + x] = w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3
                    }
                } else if (r1 + 2 >= gridRows) {
                    val off0 = (r1 - 1) * pageW
                    for (x in 0 until pageW) {
                        val s0 = tmp[off0 + x]
                        val s1 = tmp[off1 + x]
                        val s2 = tmp[lastRowOff + x]
                        val s3 = 2f * s2 - tmp[prevRowOff + x]
                        out[outOff + x] = w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3
                    }
                } else {
                    val off0 = (r1 - 1) * pageW
                    val off3 = (r1 + 2) * pageW
                    for (x in 0 until pageW) {
                        out[outOff + x] = w0 * tmp[off0 + x] + w1 * tmp[off1 + x] +
                            w2 * tmp[off2 + x] + w3 * tmp[off3 + x]
                    }
                }
            }
            return out
        }

        /** Rotates a portrait `(gh x gw)` normalized UV grid 90 degrees CCW back to `(gw x gh)` landscape. */
        internal fun rotateGridCcw90(
            uPort: FloatArray,
            vPort: FloatArray,
            gw: Int,
            gh: Int
        ): Pair<FloatArray, FloatArray> {
            val count = gw * gh
            val gridRows = gw
            val gridCols = gh
            val uGrid = FloatArray(count)
            val vGrid = FloatArray(count)
            for (r in 0 until gridRows) {
                for (c in 0 until gridCols) {
                    val srcIdx = c * gw + (gw - 1 - r)
                    val dstIdx = r * gridCols + c
                    uGrid[dstIdx] = vPort[srcIdx]
                    vGrid[dstIdx] = 1f - uPort[srcIdx]
                }
            }
            return uGrid to vGrid
        }
    }
}
