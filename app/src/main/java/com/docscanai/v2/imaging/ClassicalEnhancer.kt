package com.docscanai.v2.imaging

import android.graphics.Bitmap
import android.util.Log
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.EnhancementMode
import com.docscanai.v2.data.PageEnhanceSettings
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfInt
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Clean deterministic document [Enhancer] focused on crisp `ENHANCED` and legible `B&W`:
 * - `ORIGINAL` / `UNCUT`: unmodified `ARGB_8888` copy.
 * - `ENHANCED`: per-channel morphological illumination + color-temperature normalization
 *   (removes uneven shadows AND warm tungsten / cool shadow casts without `[0.85, 1.18]` clamp
 *   limits, while a `p90` floor protects embedded photos/dark blocks) -> luminance-only LAB
 *   `p02..p92` crisp-white LUT -> optional contrast/gamma -> gentle L*-only unsharp mask.
 * - `BW`: normalized illumination -> Sauvola local binarization (no 3x3 median blur so Turkish
 *   diacritics stay intact) -> subtle 0.35 px anti-alias.
 */
class ClassicalEnhancer : Enhancer {

    override suspend fun enhance(source: Bitmap, settings: PageEnhanceSettings): Bitmap {
        if (source.isRecycled || source.width <= 0 || source.height <= 0) return source
        val start = System.currentTimeMillis()
        Diag.stageEnter("Enhance", "mode=${settings.mode.id} ${Diag.describe(source)}")

        if (settings.mode == EnhancementMode.ORIGINAL || settings.mode == EnhancementMode.UNCUT) {
            val out = source.copy(Bitmap.Config.ARGB_8888, false) ?: source
            Diag.stageExit("Enhance", System.currentTimeMillis() - start, "mode=${settings.mode.id}")
            return out
        }

        val rgba = Mat()
        try {
            Utils.bitmapToMat(source, rgba)
            val initial = Mat()
            Imgproc.cvtColor(rgba, initial, Imgproc.COLOR_RGBA2BGR)
            rgba.release()
            var img = initial
            try {
                if (settings.shadowRemove) {
                    normalizeIllumination(img)
                }

                if (settings.mode == EnhancementMode.BW) {
                    val bw = binarize(img)
                    if (bw != null && bw !== img) {
                        img.release()
                        img = bw
                    }
                } else {
                    polishEnhanced(img, settings)
                }

                val outRgba = Mat()
                val out = Bitmap.createBitmap(img.cols(), img.rows(), Bitmap.Config.ARGB_8888)
                try {
                    Imgproc.cvtColor(img, outRgba, Imgproc.COLOR_BGR2RGBA)
                    Utils.matToBitmap(outRgba, out)
                } finally {
                    outRgba.release()
                }
                Diag.stageExit(
                    "Enhance",
                    System.currentTimeMillis() - start,
                    "mode=${settings.mode.id} ${Diag.describe(out)}"
                )
                return out
            } finally {
                img.release()
            }
        } catch (t: Throwable) {
            Diag.logThrowable("Enhance", t)
            val fallback = source.copy(Bitmap.Config.ARGB_8888, false) ?: source
            Diag.stageExit("Enhance", System.currentTimeMillis() - start, "fallback=copy")
            return fallback
        } finally {
            rgba.release()
        }
    }

    override fun release() = Unit

    /**
     * Per-channel morphological closing + Gaussian background estimation at <=512 px, with a
     * `p90 * 0.38` floor so dark headers and embedded photos are not washed out into gray mud.
     * Dividing each BGR channel by its own illumination estimate removes both cast shadows and
     * spatially varying color temperature in one pass.
     */
    private fun normalizeIllumination(bgr: Mat) {
        val w = bgr.cols()
        val h = bgr.rows()
        if (w < 16 || h < 16) return

        val smallBgr = Mat()
        val smallChannels = ArrayList<Mat>()
        val fullChannels = ArrayList<Mat>()
        val closedS = Mat()
        val bgS = Mat()
        val bgFull = Mat()
        val bgF = Mat()
        val chF = Mat()
        val scale = ILLUM_WORK_EDGE / max(w, h).toDouble()
        val sw = max(16, (w * scale).roundToInt())
        val sh = max(16, (h * scale).roundToInt())
        val kClose = oddKernel((min(sw, sh) / 20).coerceIn(13, 31))
        val kBlur = oddKernel((min(sw, sh) / 14).coerceIn(11, 25))
        val kernel = Imgproc.getStructuringElement(
            Imgproc.MORPH_ELLIPSE,
            Size(kClose.toDouble(), kClose.toDouble())
        )
        try {
            Imgproc.resize(bgr, smallBgr, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            Core.split(smallBgr, smallChannels)
            smallBgr.release()
            Core.split(bgr, fullChannels)
            if (smallChannels.size != 3 || fullChannels.size != 3) return

            for (c in 0 until 3) {
                val chS = smallChannels[c]
                Imgproc.morphologyEx(chS, closedS, Imgproc.MORPH_CLOSE, kernel)
                Imgproc.GaussianBlur(closedS, bgS, Size(kBlur.toDouble(), kBlur.toDouble()), 0.0)
                val p90 = percentileOfGray(bgS, 0.90)
                val floor = max(35.0, p90 * 0.38)
                Core.max(bgS, Scalar(floor), bgS)

                Imgproc.resize(bgS, bgFull, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
                bgFull.convertTo(bgF, CvType.CV_32FC1)
                Core.add(bgF, Scalar(4.0), bgF)

                val ch = fullChannels[c]
                ch.convertTo(chF, CvType.CV_32FC1)
                Core.divide(chF, bgF, chF, ILLUM_TARGET_WHITE)
                chF.convertTo(ch, CvType.CV_8UC1)
            }
            Core.merge(fullChannels, bgr)
        } catch (t: Throwable) {
            Log.w(TAG, "illumination normalization failed", t)
        } finally {
            smallChannels.forEach { runCatching { it.release() } }
            fullChannels.forEach { runCatching { it.release() } }
            kernel.release()
            smallBgr.release()
            closedS.release()
            bgS.release()
            bgFull.release()
            bgF.release()
            chF.release()
        }
    }

    /**
     * Luminance-only (`L*`) crisp-white paper snap, optional contrast/gamma, and gentle unsharp
     * sharpening — preserving original ink/highlighter chroma without CLAHE background mottling.
     */
    private fun polishEnhanced(bgr: Mat, settings: PageEnhanceSettings) {
        val lab = Mat()
        val channels = ArrayList<Mat>()
        val lut = Mat(1, 256, CvType.CV_8UC1)
        val blur = Mat()
        try {
            Imgproc.cvtColor(bgr, lab, Imgproc.COLOR_BGR2Lab)
            Core.split(lab, channels)
            if (channels.isEmpty()) return
            val lCh = channels[0]

            val p02 = percentileOfGray(lCh, 0.02)
            val p92 = percentileOfGray(lCh, 0.92)
            val lo = p02.coerceAtMost(45.0)
            val hi = (p92 - 4.0).coerceIn(210.0, 244.0)
            if (hi > lo + 20.0) {
                val span = hi - lo
                val data = ByteArray(256) { i ->
                    val mapped = when {
                        i <= lo -> 0.0
                        i >= hi -> 255.0
                        else -> 255.0 * ((i - lo) / span).pow(ENHANCED_GAMMA_CURVE)
                    }
                    mapped.roundToInt().coerceIn(0, 255).toByte()
                }
                lut.put(0, 0, data)
                Core.LUT(lCh, lut, lCh)
            }

            if (settings.contrast != 1f) {
                val c = settings.contrast.toDouble()
                lCh.convertTo(lCh, -1, c, 128.0 * (1.0 - c))
            }
            if (settings.gamma != 1f) {
                val inv = 1.0 / settings.gamma.toDouble().coerceAtLeast(1e-3)
                val gammaData = ByteArray(256) { i ->
                    (255.0 * (i / 255.0).pow(inv)).roundToInt().coerceIn(0, 255).toByte()
                }
                lut.put(0, 0, gammaData)
                Core.LUT(lCh, lut, lCh)
            }

            // Gentle luminance-only unsharp mask keeps text crisp without boosting chroma noise.
            Imgproc.GaussianBlur(lCh, blur, Size(0.0, 0.0), SHARPEN_SIGMA)
            Core.addWeighted(lCh, 1.0 + SHARPEN_AMOUNT, blur, -SHARPEN_AMOUNT, 0.0, lCh)

            Core.merge(channels, lab)
            Imgproc.cvtColor(lab, bgr, Imgproc.COLOR_Lab2BGR)
        } catch (t: Throwable) {
            Log.w(TAG, "enhanced polish failed", t)
        } finally {
            channels.forEach { runCatching { it.release() } }
            lab.release()
            lut.release()
            blur.release()
        }
    }

    /** Sauvola local binarization without pre-median blur so fine strokes and diacritics survive. */
    private fun binarize(bgr: Mat): Mat? {
        val gray = Mat()
        val f = Mat()
        val mean = Mat()
        val sq = Mat()
        val sqMean = Mat()
        val mean2 = Mat()
        val variance = Mat()
        val std = Mat()
        val thresh = Mat()
        val bin = Mat()
        val out = Mat()
        val soft = Mat()
        return try {
            Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
            val k = oddKernel((min(gray.cols(), gray.rows()) / 40).coerceIn(15, 101))
            gray.convertTo(f, CvType.CV_32F)
            Imgproc.boxFilter(f, mean, CvType.CV_32F, Size(k.toDouble(), k.toDouble()))
            Core.multiply(f, f, sq)
            Imgproc.boxFilter(sq, sqMean, CvType.CV_32F, Size(k.toDouble(), k.toDouble()))
            Core.multiply(mean, mean, mean2)
            Core.subtract(sqMean, mean2, variance)
            Imgproc.threshold(variance, variance, 0.0, 0.0, Imgproc.THRESH_TOZERO)
            Core.sqrt(variance, std)

            Core.multiply(std, Scalar(SAUVOLA_K / SAUVOLA_R), std)
            Core.add(std, Scalar(1.0 - SAUVOLA_K), std)
            Core.multiply(mean, std, thresh)
            Core.compare(f, thresh, bin, Core.CMP_GT)
            Imgproc.cvtColor(bin, out, Imgproc.COLOR_GRAY2BGR)
            Imgproc.GaussianBlur(out, soft, Size(0.0, 0.0), BW_SOFTEN_SIGMA)
            out.release()
            soft
        } catch (t: Throwable) {
            Log.w(TAG, "binarization failed", t)
            soft.release()
            out.release()
            null
        } finally {
            gray.release()
            f.release()
            mean.release()
            sq.release()
            sqMean.release()
            mean2.release()
            variance.release()
            std.release()
            thresh.release()
            bin.release()
        }
    }

    private fun percentileOfGray(gray: Mat, fraction: Double): Double {
        val total = gray.rows() * gray.cols()
        if (total <= 0) return 0.0
        val hist = Mat()
        val channels = MatOfInt(0)
        val histSize = MatOfInt(256)
        val ranges = MatOfFloat(0f, 256f)
        val mask = Mat()
        return try {
            Imgproc.calcHist(listOf(gray), channels, mask, hist, histSize, ranges)
            val bins = FloatArray(256)
            hist.get(0, 0, bins)
            val target = total * fraction.coerceIn(0.0, 1.0)
            var cumulative = 0.0
            for (i in 0..255) {
                cumulative += bins[i].toDouble()
                if (cumulative >= target) return i.toDouble()
            }
            255.0
        } finally {
            hist.release()
            channels.release()
            histSize.release()
            ranges.release()
            mask.release()
        }
    }

    private fun oddKernel(value: Int): Int {
        val v = value.coerceAtLeast(3)
        return if (v % 2 == 0) v + 1 else v
    }

    companion object {
        private const val TAG = "ClassicalEnhancer"
        private const val ILLUM_WORK_EDGE = 512.0
        private const val ILLUM_TARGET_WHITE = 248.0
        private const val ENHANCED_GAMMA_CURVE = 1.08
        private const val SHARPEN_SIGMA = 1.0
        private const val SHARPEN_AMOUNT = 0.35
        private const val SAUVOLA_K = 0.16
        private const val SAUVOLA_R = 128.0
        private const val BW_SOFTEN_SIGMA = 0.35
    }
}
