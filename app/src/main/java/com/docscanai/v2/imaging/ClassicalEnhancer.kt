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
 * Deterministic classical [Enhancer] ported cleanly from DocScan AI v1 (no dead M3 shadow path):
 *  - `ORIGINAL`: unmodified copy.
 *  - `ENHANCED`: Gaussian flat-field illumination divide -> clamped gray-world WB `[0.85, 1.18]`
 *    -> `0.5/99.5%` auto-levels -> LAB CLAHE (clip 2.0, 8x8) -> optional contrast/gamma -> unsharp.
 *  - `BW`: flat-field + WB + auto-levels -> Sauvola local binarization -> 0.4 px anti-alias.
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
                    val removed = classicalIllumination(img)
                    if (removed != null && removed !== img) {
                        img.release()
                        img = removed
                    }
                }
                grayWorld(img)
                autoLevels(img)

                if (settings.mode == EnhancementMode.BW) {
                    val bw = binarize(img)
                    if (bw != null && bw !== img) {
                        img.release()
                        img = bw
                    }
                } else {
                    applyClahe(img)
                    if (settings.contrast != 1f) {
                        img.convertTo(
                            img, -1, settings.contrast.toDouble(),
                            128.0 * (1.0 - settings.contrast.toDouble())
                        )
                    }
                    if (settings.gamma != 1f) applyGamma(img, settings.gamma)
                    unsharpMask(img)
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
                    "Enhance", System.currentTimeMillis() - start,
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

    private fun classicalIllumination(bgr: Mat): Mat? {
        val gray = Mat()
        val small = Mat()
        val bgSmall = Mat()
        val bg = Mat()
        val bgF = Mat()
        val chF = Mat()
        val channels = ArrayList<Mat>()
        val out = Mat()
        return try {
            val w = bgr.cols()
            val h = bgr.rows()
            Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
            val scale = 512.0 / max(w, h).coerceAtLeast(1)
            val sw = max(16, (w * scale).toInt())
            val sh = max(16, (h * scale).toInt())
            Imgproc.resize(gray, small, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            gray.release()
            val k = oddKernel(max(15, min(sw, sh) / 6))
            Imgproc.GaussianBlur(small, bgSmall, Size(k.toDouble(), k.toDouble()), 0.0)
            small.release()
            Imgproc.resize(bgSmall, bg, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            bgSmall.release()
            // Keep illumination field single-channel CV_32FC1 to cut peak native heap by ~2/3.
            bg.convertTo(bgF, CvType.CV_32FC1)
            bg.release()
            Core.add(bgF, Scalar(8.0), bgF)
            Core.split(bgr, channels)
            for (ch in channels) {
                ch.convertTo(chF, CvType.CV_32FC1)
                Core.divide(chF, bgF, chF, 255.0)
                chF.convertTo(ch, CvType.CV_8UC1)
            }
            Core.merge(channels, out)
            out
        } catch (t: Throwable) {
            Log.w(TAG, "illumination removal failed", t)
            out.release()
            null
        } finally {
            channels.forEach { runCatching { it.release() } }
            gray.release(); small.release(); bgSmall.release(); bg.release()
            bgF.release(); chF.release()
        }
    }

    private fun grayWorld(bgr: Mat) {
        val m = Core.mean(bgr)
        val b = m.`val`[0]
        val g = m.`val`[1]
        val r = m.`val`[2]
        if (b <= 1e-3 || g <= 1e-3 || r <= 1e-3) return
        val target = (b + g + r) / 3.0
        val gains = doubleArrayOf(
            (target / b).coerceIn(0.85, 1.18),
            (target / g).coerceIn(0.85, 1.18),
            (target / r).coerceIn(0.85, 1.18)
        )
        val mv = ArrayList<Mat>()
        Core.split(bgr, mv)
        try {
            for (i in mv.indices) mv[i].convertTo(mv[i], -1, gains[i], 0.0)
            Core.merge(mv, bgr)
        } finally {
            mv.forEach { runCatching { it.release() } }
        }
    }

    private fun autoLevels(bgr: Mat) {
        val total = bgr.rows() * bgr.cols()
        if (total <= 0) return
        val mv = ArrayList<Mat>()
        Core.split(bgr, mv)
        try {
            for (ch in mv) {
                val hist = Mat()
                val channels = MatOfInt(0)
                val histSize = MatOfInt(256)
                val ranges = MatOfFloat(0f, 256f)
                val mask = Mat()
                try {
                    Imgproc.calcHist(listOf(ch), channels, mask, hist, histSize, ranges)
                    val (lo, hi) = percentileBounds(hist, total)
                    if (hi > lo) {
                        val alpha = 255.0 / (hi - lo).toDouble()
                        ch.convertTo(ch, -1, alpha, -lo * alpha)
                    }
                } finally {
                    hist.release(); channels.release(); histSize.release(); ranges.release(); mask.release()
                }
            }
            Core.merge(mv, bgr)
        } finally {
            mv.forEach { runCatching { it.release() } }
        }
    }

    private fun applyClahe(bgr: Mat) {
        val lab = Mat()
        val mv = ArrayList<Mat>()
        try {
            Imgproc.cvtColor(bgr, lab, Imgproc.COLOR_BGR2Lab)
            Core.split(lab, mv)
            if (mv.isNotEmpty()) {
                val clahe = Imgproc.createCLAHE(CLAHE_CLIP, Size(8.0, 8.0))
                clahe.apply(mv[0], mv[0])
            }
            Core.merge(mv, lab)
            Imgproc.cvtColor(lab, bgr, Imgproc.COLOR_Lab2BGR)
        } finally {
            mv.forEach { runCatching { it.release() } }
            lab.release()
        }
    }

    private fun applyGamma(bgr: Mat, gamma: Float) {
        val inv = 1.0 / gamma.toDouble().coerceAtLeast(1e-3)
        val data = ByteArray(256) { i ->
            (255.0 * (i / 255.0).pow(inv)).roundToInt().coerceIn(0, 255).toByte()
        }
        val lut = Mat(1, 256, CvType.CV_8UC1)
        try {
            lut.put(0, 0, data)
            Core.LUT(bgr, lut, bgr)
        } finally {
            lut.release()
        }
    }

    private fun unsharpMask(bgr: Mat) {
        val blur = Mat()
        try {
            Imgproc.GaussianBlur(bgr, blur, Size(0.0, 0.0), 1.2)
            Core.addWeighted(bgr, 1.0 + SHARPEN_AMOUNT, blur, -SHARPEN_AMOUNT, 0.0, bgr)
        } finally {
            blur.release()
        }
    }

    private fun binarize(bgr: Mat): Mat? {
        val gray = Mat()
        val soft = Mat()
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
        return try {
            Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
            Imgproc.medianBlur(gray, gray, 3)
            val k = oddKernel((min(gray.cols(), gray.rows()) / 40).coerceIn(15, 101))
            gray.convertTo(f, CvType.CV_32F)
            Imgproc.boxFilter(f, mean, CvType.CV_32F, Size(k.toDouble(), k.toDouble()))
            Core.multiply(f, f, sq)
            Imgproc.boxFilter(sq, sqMean, CvType.CV_32F, Size(k.toDouble(), k.toDouble()))
            Core.multiply(mean, mean, mean2)
            Core.subtract(sqMean, mean2, variance)
            Imgproc.threshold(variance, variance, 0.0, 0.0, Imgproc.THRESH_TOZERO)
            Core.sqrt(variance, std)

            Core.multiply(std, Scalar(1.0 / SAUVOLA_R), std)
            Core.multiply(std, Scalar(SAUVOLA_K), std)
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
            gray.release(); f.release(); mean.release(); sq.release()
            sqMean.release(); mean2.release(); variance.release(); std.release()
            thresh.release(); bin.release()
        }
    }

    private fun oddKernel(value: Int): Int {
        val v = value.coerceAtLeast(3)
        return if (v % 2 == 0) v + 1 else v
    }

    private fun percentileBounds(hist: Mat, total: Int): Pair<Int, Int> {
        val bins = FloatArray(256)
        hist.get(0, 0, bins)
        val lowTarget = total * LOW_PERCENTILE
        val highTarget = total * HIGH_PERCENTILE
        var cumulative = 0.0
        var lo = 0
        var hi = 255
        var loSet = false
        for (i in 0..255) {
            cumulative += bins[i].toDouble()
            if (!loSet && cumulative >= lowTarget) {
                lo = i
                loSet = true
            }
            if (cumulative >= highTarget) {
                hi = i
                break
            }
        }
        return if (hi <= lo) 0 to 255 else lo to hi
    }

    companion object {
        private const val TAG = "ClassicalEnhancer"
        private const val CLAHE_CLIP = 2.0
        private const val SHARPEN_AMOUNT = 0.5
        private const val SAUVOLA_K = 0.2
        private const val SAUVOLA_R = 128.0
        private const val LOW_PERCENTILE = 0.005
        private const val HIGH_PERCENTILE = 0.995
        private const val BW_SOFTEN_SIGMA = 0.4
    }
}
