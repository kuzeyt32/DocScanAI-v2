package com.docscanai.v2.imaging

import com.docscanai.v2.core.util.Diag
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
 * Optional neural dewarp stage running the 45×31 `UVDoc_grid` model (`[1,2,Gh,Gw]`).
 *
 * Composes the predicted sampling grid with the 4-corner homography (`H⁻¹`) and performs a single
 * `Imgproc.remap` straight from the original full-resolution still so text stays crisp.
 *
 * The banned image→image UVDoc fallback (638 MB native heap, 0.754× sharpness) was removed.
 */
class NeuralGridDewarp(
    private val gridModelProvider: (() -> OnnxModel?)? = null
) {

    @Volatile private var closed = false
    @Volatile private var gridModel: OnnxModel? = null
    private val lock = Any()

    /** Closes the cached ORT session if held (idempotent). */
    fun release() {
        synchronized(lock) {
            runCatching { gridModel?.close() }
            gridModel = null
            closed = true
        }
    }

    /** Lazy grid model resolution; `null` is NOT latched so runtime downloads/toggles take effect. */
    private fun resolveGrid(): OnnxModel? {
        gridModel?.let { return it }
        if (closed) return null
        synchronized(lock) {
            gridModel?.let { return it }
            if (closed) return null
            val loaded = try {
                gridModelProvider?.invoke()
            } catch (t: Throwable) {
                Diag.logThrowable(TAG, t)
                null
            }
            if (loaded != null) gridModel = loaded
            return loaded
        }
    }

    /**
     * Runs the 45×31 grid model on the perspective-corrected page rendered at the model's fixed
     * input size, composes the grid with [sourceToPage] (`H⁻¹`), applies [WarpPolicy.applyAdaptive],
     * and performs one `Imgproc.remap` directly from [original].
     *
     * @param original full-resolution original still (`CV_8UC4`).
     * @param sourceToPage 3×3 homography original→page pixels (`getPerspectiveTransform(src,rect)`).
     * @param pageW/pageH delivered page size at the original image scale.
     * @return flattened page (`CV_8UC4`), or `null` for any failure so caller keeps homography.
     */
    fun dewarpGrid(
        original: Mat,
        sourceToPage: Mat,
        pageW: Int,
        pageH: Int
    ): Mat? {
        if (original.empty() || sourceToPage.empty()) return null
        if (pageW < 2 || pageH < 2) return null
        val m = resolveGrid() ?: return null
        val start = System.currentTimeMillis()
        Diag.stageEnter(
            "DewarpGrid",
            "src=${original.cols()}x${original.rows()} page=${pageW}x${pageH} model=${m.file.name}"
        )
        return try {
            val out = runGrid(m, original, sourceToPage, pageW, pageH)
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
        pageH: Int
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
        if (gh < 2 || gw < 2) return null

        val scaleM = Mat(3, 3, CvType.CV_64F)
        val emptyMat = Mat()
        val modelM = Mat()
        val pageSmall = Mat()
        val smallX = Mat()
        val smallY = Mat()
        val normX = Mat()
        val normY = Mat()
        val hInv = Mat()
        val dst = Mat()
        var ok = false
        return try {
            // 1) Render the perspective-corrected page at the model's fixed input size directly
            //    from the original still: M' = S · H, S = diag(inW/pageW, inH/pageH, 1).
            val sx = inW.toDouble() / pageW.toDouble()
            val sy = inH.toDouble() / pageH.toDouble()
            scaleM.put(
                0, 0,
                *doubleArrayOf(
                    sx, 0.0, 0.0,
                    0.0, sy, 0.0,
                    0.0, 0.0, 1.0
                )
            )
            Core.gemm(scaleM, sourceToPage, 1.0, emptyMat, 0.0, modelM)
            Imgproc.warpPerspective(
                original, pageSmall, modelM,
                Size(inW.toDouble(), inH.toDouble()),
                Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE
            )
            if (!pageSmall.isContinuous) {
                Diag.warn("Dewarp", "grid page render not continuous; fallback")
                return null
            }

            // 2) RGB [0,1] NCHW, exact 3·H·W elements.
            val plane = inW * inH
            val bytes = ByteArray(plane * 4)
            pageSmall.get(0, 0, bytes)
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

            val expected = 2L * gh.toLong() * gw.toLong()
            if (out.size.toLong() != expected) {
                Diag.warn("Dewarp", "grid output size ${out.size} != $expected; fallback")
                return null
            }

            // 3) Split NCHW [1,2,Gh,Gw]: channel 0 = x, channel 1 = y, both in [-1,1].
            val count = gh * gw
            val gx = FloatArray(count)
            val gy = FloatArray(count)
            var minX = Float.MAX_VALUE
            var maxX = -Float.MAX_VALUE
            var minY = Float.MAX_VALUE
            var maxY = -Float.MAX_VALUE
            for (k in 0 until count) {
                val x = out[k]
                val y = out[count + k]
                if (!x.isFinite() || !y.isFinite()) {
                    Diag.warn("Dewarp", "grid contains non-finite values; fallback")
                    return null
                }
                if (abs(x) > 4f || abs(y) > 4f) {
                    Diag.warn("Dewarp", "grid out of range (x=$x y=$y); fallback")
                    return null
                }
                gx[k] = x
                gy[k] = y
                if (x < minX) minX = x
                if (x > maxX) maxX = x
                if (y < minY) minY = y
                if (y > maxY) maxY = y
            }
            val spanX = maxX - minX
            val spanY = maxY - minY
            if (spanX < MIN_GRID_SPAN || spanY < MIN_GRID_SPAN) {
                Diag.warn("Dewarp", "degenerate grid spanX=$spanX spanY=$spanY; fallback")
                return null
            }

            smallX.create(gh, gw, CvType.CV_32FC1)
            smallY.create(gh, gw, CvType.CV_32FC1)
            smallX.put(0, 0, gx)
            smallY.put(0, 0, gy)

            val pagePixels = pageW.toLong() * pageH.toLong()
            if (pagePixels <= 0L || pagePixels > MAX_PAGE_PIXELS) {
                Diag.warn("Dewarp", "page ${pageW}x$pageH exceeds map budget; fallback")
                return null
            }

            val det = Core.invert(sourceToPage, hInv)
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

            // 4) Upsample 45×31 → delivered page size, then [-1,1] → [0,1] → page pixels.
            val curvature = WarpPolicy.curvature(gx, gy, gw, gh, hInvArr, pageW, pageH)
            val mapX = FloatArray(pagePixels.toInt())
            val mapY = FloatArray(pagePixels.toInt())
            Imgproc.resize(smallX, normX, Size(pageW.toDouble(), pageH.toDouble()), 0.0, 0.0, GRID_EDGE_INTERP)
            Imgproc.resize(smallY, normY, Size(pageW.toDouble(), pageH.toDouble()), 0.0, 0.0, GRID_EDGE_INTERP)
            Core.add(normX, Scalar(1.0), normX)
            Core.multiply(normX, Scalar(0.5), normX)
            Core.add(normY, Scalar(1.0), normY)
            Core.multiply(normY, Scalar(0.5), normY)
            normX.get(0, 0, mapX)
            normY.get(0, 0, mapY)

            val xMax = (pageW - 1).toDouble()
            val yMax = (pageH - 1).toDouble()
            for (i in mapX.indices) {
                val px = mapX[i].toDouble() * xMax
                val py = mapY[i].toDouble() * yMax
                if (!px.isFinite() || !py.isFinite()) {
                    Diag.warn("Dewarp", "grid sample coordinate non-finite; fallback")
                    return null
                }
                mapX[i] = px.toFloat()
                mapY[i] = py.toFloat()
            }

            val applied = WarpPolicy.applyAdaptive(mapX, mapY, pageW, pageH, hInvArr, curvature)
            val st = applied.stats
            Diag.log(
                "Warp",
                "residual rms=${fmt4(st.rms)} mean=${fmt4(st.mean)} " +
                    "max=${fmt4(st.max)} p95=${fmt4(st.p95)} curv=${fmt4(st.curvature)} " +
                    "strength=${fmt2(applied.strength)}" +
                    if (applied.strength <= 0.0) " (flat)" else ""
            )
            if (applied.clampedVectors > 0) {
                Diag.log(
                    "Warp",
                    "clamp vectors=${applied.clampedVectors} limit=${fmt4(WarpPolicy.RESIDUAL_MAX_CLAMP)}"
                )
            }

            // 5) Output geometry sanity: never invent pixels and reject folded sampling maps.
            val outLong = max(pageW, pageH)
            val srcLong = max(original.cols(), original.rows())
            val minJac = WarpPolicy.minJacobian(mapX, mapY, pageW, pageH)
            Diag.log(
                "Warp",
                "out=${pageW}x${pageH} upsampled=${outLong > srcLong} minJacobian=${fmt4(minJac)}"
            )
            if (outLong > srcLong) {
                Diag.warn("Dewarp", "output $outLong > source $srcLong; refusing invented pixels")
                return null
            }
            if (!minJac.isFinite() || minJac <= 0.0) {
                Diag.warn("Dewarp", "composed map folds (minJacobian=$minJac); fallback")
                return null
            }

            normX.put(0, 0, mapX)
            normY.put(0, 0, mapY)

            // 6) Single remap straight from the original still.
            Diag.log(
                "Dewarp",
                "uv=grid model=m2_dewarp_grid out=[1,2,$gh,$gw] " +
                    "map=${pageW}x${pageH} from=${original.cols()}x${original.rows()}"
            )
            Imgproc.remap(original, dst, normX, normY, GRID_REMAP_INTERP, Core.BORDER_REPLICATE)
            ok = true
            dst
        } catch (t: Throwable) {
            Diag.logThrowable("Dewarp", t)
            null
        } finally {
            scaleM.release()
            emptyMat.release()
            modelM.release()
            pageSmall.release()
            smallX.release()
            smallY.release()
            normX.release()
            normY.release()
            hInv.release()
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
        private const val MIN_GRID_SPAN = 0.20f
        private val GRID_EDGE_INTERP = Imgproc.INTER_CUBIC
        private val GRID_REMAP_INTERP = Imgproc.INTER_CUBIC
    }
}
