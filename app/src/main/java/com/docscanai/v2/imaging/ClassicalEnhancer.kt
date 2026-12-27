package com.docscanai.v2.imaging

import android.graphics.Bitmap
import android.util.Log
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.EnhancementMode
import com.docscanai.v2.data.PageEnhanceSettings
import kotlin.math.hypot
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
 * Deterministic document [Enhancer] featuring:
 * - `ORIGINAL` / `UNCUT`: unmodified `ARGB_8888` copy.
 * - `ENHANCED` (shadowRemove=true): 5-stage CIE `L*a*b*` **Magic Color & Spine-Shadow Engine**:
 *     1. Photo-safe, spine-aware illumination map at 512 px (warm-neutral paper-hue mask +
 *        column-median spine protection + normalized-convolution hole fill + anisotropic
 *        Gaussian + 1-pass Fast Guided Filter).
 *     2. Gain-bounded `L*` shadow-ratio division (`g <= 2.8`).
 *     3. Chroma-protected local paper WB neutralization + selective ink/highlighter boost.
 *     4. Photo-protected tone curve collapsing shadow grain smoothly into crisp white.
 *     5. Gain-damped, edge-gated `L*` unsharp mask (zero background noise amplification).
 *     Full-bleed colored covers / photos (`paperFrac < 0.28`) use a safe gentle contrast bypass.
 * - `BW`: normalized illumination -> Sauvola local binarization (no 3x3 median blur so fine
 *   diacritics survive) -> subtle 0.35 px anti-alias.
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
        var workingSource = source
        var ownedCopy: Bitmap? = null
        try {
            if (source.config != Bitmap.Config.ARGB_8888 && source.config != Bitmap.Config.RGB_565) {
                ownedCopy = source.copy(Bitmap.Config.ARGB_8888, false)
                if (ownedCopy != null) workingSource = ownedCopy
            }
            Utils.bitmapToMat(workingSource, rgba)
            val initial = Mat()
            Imgproc.cvtColor(rgba, initial, Imgproc.COLOR_RGBA2BGR)
            rgba.release()
            var img = initial
            try {
                if (settings.mode == EnhancementMode.BW) {
                    if (settings.shadowRemove) {
                        normalizeIlluminationBgr(img)
                    }
                    val bw = binarize(img)
                    if (bw != null && bw !== img) {
                        img.release()
                        img = bw
                    }
                } else if (settings.shadowRemove) {
                    enhanceMagicColorLab(img, settings)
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
            ownedCopy?.let { if (!it.isRecycled) runCatching { it.recycle() } }
        }
    }

    override fun release() = Unit

    /**
     * 5-stage CIE `L*a*b*` Magic Color & Anisotropic Spine-Aware Fast Guided Filter engine.
     * Modifies [bgr] (`CV_8UC3`) in-place; falls back cleanly on any unexpected error.
     */
    private fun enhanceMagicColorLab(bgr: Mat, settings: PageEnhanceSettings) {
        val w = bgr.cols()
        val h = bgr.rows()
        if (w < 32 || h < 32) {
            polishEnhanced(bgr, settings)
            return
        }

        val labU8 = Mat()
        val labF = Mat()
        val labCh = ArrayList<Mat>()
        val labS = Mat()
        val labSCh = ArrayList<Mat>()
        val lClose = Mat()
        val aMed = Mat()
        val bMed = Mat()
        val meanL = Mat()
        val sqL = Mat()
        val sqMeanL = Mat()
        val varL = Mat()
        val stdL = Mat()
        val mPaperS = Mat()
        val mPaperFull = Mat()
        val numF = Mat()
        val denF = Mat()
        val bFill = Mat()
        val lCleanBg = Mat()
        val bAniso = Mat()
        val illumBS = Mat()
        val bL = Mat()
        val baS = Mat()
        val bbS = Mat()
        val ba = Mat()
        val bb = Mat()
        val denC = Mat()
        val numA = Mat()
        val numB = Mat()
        val mPh = Mat()
        val mNonPaperFull = Mat()
        val lBlur = Mat()
        val kTxtMat = Imgproc.getStructuringElement(
            Imgproc.MORPH_ELLIPSE,
            Size(
                oddKernel((min(w, h) * (ILLUM_WORK_EDGE / max(w, h)) / 34.0).roundToInt().coerceIn(9, 15)).toDouble(),
                oddKernel((min(w, h) * (ILLUM_WORK_EDGE / max(w, h)) / 34.0).roundToInt().coerceIn(9, 15)).toDouble()
            )
        )
        val kDil = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0))
        val mNonPaperU8 = Mat()
        val mNonPaperDil = Mat()

        try {
            Imgproc.cvtColor(bgr, labU8, Imgproc.COLOR_BGR2Lab)
            labU8.convertTo(labF, CvType.CV_32FC3)
            Core.split(labF, labCh)
            if (labCh.size != 3) return
            val lFullMat = labCh[0]
            val aFullMat = labCh[1]
            val bFullMat = labCh[2]
            Core.multiply(lFullMat, Scalar(1.0 / 255.0), lFullMat)
            Core.subtract(aFullMat, Scalar(128.0), aFullMat)
            Core.subtract(bFullMat, Scalar(128.0), bFullMat)

            val scale = ILLUM_WORK_EDGE / max(w, h).toDouble()
            val sw = max(32, (w * scale).roundToInt())
            val sh = max(32, (h * scale).roundToInt())
            Imgproc.resize(labF, labS, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            Core.split(labS, labSCh)
            val lS = labSCh[0]
            val aS = labSCh[1]
            val bS = labSCh[2]
            Core.multiply(lS, Scalar(1.0 / 255.0), lS)
            Core.subtract(aS, Scalar(128.0), aS)
            Core.subtract(bS, Scalar(128.0), bS)

            Imgproc.morphologyEx(lS, lClose, Imgproc.MORPH_CLOSE, kTxtMat)
            Imgproc.medianBlur(aS, aMed, 5)
            Imgproc.medianBlur(bS, bMed, 5)

            // Local luminance std at 512 px distinguishes textured dark photos from smooth spine troughs.
            val ks9 = Size(9.0, 9.0)
            Imgproc.boxFilter(lS, meanL, CvType.CV_32F, ks9)
            Core.multiply(lS, lS, sqL)
            Imgproc.boxFilter(sqL, sqMeanL, CvType.CV_32F, ks9)
            Core.multiply(meanL, meanL, varL)
            Core.subtract(sqMeanL, varL, varL)
            Imgproc.threshold(varL, varL, 0.0, 0.0, Imgproc.THRESH_TOZERO)
            Core.sqrt(varL, stdL)

            val nSmall = sw * sh
            val lCloseArr = FloatArray(nSmall)
            val aMedArr = FloatArray(nSmall)
            val bMedArr = FloatArray(nSmall)
            val stdArr = FloatArray(nSmall)
            lClose.get(0, 0, lCloseArr)
            aMed.get(0, 0, aMedArr)
            bMed.get(0, 0, bMedArr)
            stdL.get(0, 0, stdArr)

            val p85Close = percentileOfFloat(lCloseArr, 0.85)
            // Column-wise median protects smooth vertical book spine shadows inside the paper mask.
            val colMed = FloatArray(sw)
            val colScratch = FloatArray(sh)
            for (x in 0 until sw) {
                for (y in 0 until sh) colScratch[y] = lCloseArr[y * sw + x]
                colScratch.sort()
                colMed[x] = colScratch[sh / 2]
            }

            val nonPaperBytes = ByteArray(nSmall)
            for (y in 0 until sh) {
                val rowOff = y * sw
                for (x in 0 until sw) {
                    val i = rowOff + x
                    val am = aMedArr[i]
                    val bm = bMedArr[i]
                    // Warm-neutral paper-hue check (excludes green/red/blue/vivid yellow covers).
                    val isColor = am < PAPER_A_MIN || am > PAPER_A_MAX || bm < PAPER_B_MIN || bm > PAPER_B_MAX
                    val isDarkBlock = lCloseArr[i] < 0.52f * p85Close && (stdArr[i] > 0.04f || isColor)
                    val isSpineTrough = !isColor && kotlin.math.abs(lCloseArr[i] - colMed[x]) < 0.12f
                    nonPaperBytes[i] = if ((isColor || isDarkBlock) && !isSpineTrough) 255.toByte() else 0.toByte()
                }
            }
            mNonPaperU8.create(sh, sw, CvType.CV_8UC1)
            mNonPaperU8.put(0, 0, nonPaperBytes)
            Imgproc.dilate(mNonPaperU8, mNonPaperDil, kDil)
            val dilBytes = ByteArray(nSmall)
            mNonPaperDil.get(0, 0, dilBytes)
            val paperArr = FloatArray(nSmall) { i -> if (dilBytes[i].toInt() == 0) 1f else 0f }
            val paperFrac = paperArr.sum() / nSmall.toFloat()

            // Full-bleed dark/colored cover or photo safe bypass (NO white-paper division).
            if (paperFrac < COLOR_COVER_BYPASS_FRAC) {
                applySafeCoverContrast(labU8, bgr, settings)
                return
            }

            mPaperS.create(sh, sw, CvType.CV_32FC1)
            mPaperS.put(0, 0, paperArr)

            // Normalized convolution hole fill across photos/figures.
            val sigF = max(4.0, 0.05 * min(sw, sh))
            Core.multiply(lClose, mPaperS, numF)
            Imgproc.GaussianBlur(numF, numF, Size(0.0, 0.0), sigF)
            Imgproc.GaussianBlur(mPaperS, denF, Size(0.0, 0.0), sigF)
            Core.add(denF, Scalar(1e-5), denF)
            Core.divide(numF, denF, bFill)

            val bFillArr = FloatArray(nSmall)
            bFill.get(0, 0, bFillArr)
            val cleanBgArr = FloatArray(nSmall) { i ->
                val mp = paperArr[i]
                mp * lCloseArr[i] + (1f - mp) * bFillArr[i]
            }
            lCleanBg.create(sh, sw, CvType.CV_32FC1)
            lCleanBg.put(0, 0, cleanBgArr)

            // Anisotropic spine-aware smoothing + 1-pass Fast Guided Filter.
            val sigX = max(2.0, 0.012 * sw)
            val sigY = max(4.0, 0.040 * sh)
            Imgproc.GaussianBlur(lCleanBg, bAniso, Size(0.0, 0.0), sigX, sigY)
            fastGuidedFilter(lCleanBg, bAniso, illumBS, radius = 10, eps = 0.025 * 0.025)

            val bSArr = FloatArray(nSmall)
            illumBS.get(0, 0, bSArr)
            val p90B = percentileOfFloat(bSArr, 0.90)
            val bFloor = max(0.24f, 0.36f * p90B)
            Core.max(illumBS, Scalar(bFloor.toDouble()), illumBS)
            Imgproc.resize(illumBS, bL, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)

            // Spatially varying paper tint (Ba, Bb) estimated strictly on verified paper pixels.
            val sigC = max(4.0, 0.06 * min(sw, sh))
            Imgproc.GaussianBlur(mPaperS, denC, Size(0.0, 0.0), sigC)
            Core.add(denC, Scalar(1e-5), denC)
            Core.multiply(aS, mPaperS, numA)
            Imgproc.GaussianBlur(numA, numA, Size(0.0, 0.0), sigC)
            Core.divide(numA, denC, baS)
            Core.max(baS, Scalar(-28.0), baS)
            Core.min(baS, Scalar(28.0), baS)

            Core.multiply(bS, mPaperS, numB)
            Imgproc.GaussianBlur(numB, numB, Size(0.0, 0.0), sigC)
            Core.divide(numB, denC, bbS)
            Core.max(bbS, Scalar(-28.0), bbS)
            Core.min(bbS, Scalar(28.0), bbS)

            Imgproc.resize(baS, ba, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            Imgproc.resize(bbS, bb, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            Imgproc.resize(mPaperS, mPaperFull, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)

            // Feathered photo mask for gentle blending on embedded figures.
            val invPaperArr = FloatArray(nSmall) { i -> 1f - paperArr[i] }
            mNonPaperFull.create(sh, sw, CvType.CV_32FC1)
            mNonPaperFull.put(0, 0, invPaperArr)
            Imgproc.resize(mNonPaperFull, mPh, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            mNonPaperFull.release()
            Imgproc.GaussianBlur(mPh, mPh, Size(0.0, 0.0), 4.0)

            val nFull = w * h
            val lArr = FloatArray(nFull)
            val aArr = FloatArray(nFull)
            val bArr = FloatArray(nFull)
            val bLArr = FloatArray(nFull)
            val baArr = FloatArray(nFull)
            val bbArr = FloatArray(nFull)
            val mpFullArr = FloatArray(nFull)
            val mPhArr = FloatArray(nFull)
            lFullMat.get(0, 0, lArr)
            aFullMat.get(0, 0, aArr)
            bFullMat.get(0, 0, bArr)
            bL.get(0, 0, bLArr); bL.release()
            ba.get(0, 0, baArr); ba.release()
            bb.get(0, 0, bbArr); bb.release()
            mPaperFull.get(0, 0, mpFullArr); mPaperFull.release()
            mPh.get(0, 0, mPhArr); mPh.release()

            // Stage 2 & 3 (in-place): Gain-bounded shadow-ratio division + chroma-protected Magic Color WB.
            // Store per-pixel lDiv in a compact reuse array only until Stage 4 finishes.
            val gArr = FloatArray(nFull)
            val wNeuArr = FloatArray(nFull)
            val lOrigArr = lArr.copyOf()

            for (i in 0 until nFull) {
                val g = min(2.8f, 0.97f / (bLArr[i] + 0.015f))
                val lDiv = (lOrigArr[i] * g).coerceIn(0f, 1f)
                gArr[i] = g
                lArr[i] = lDiv

                val mp = mpFullArr[i]
                val wBg = smoothstep(0.82f, 0.93f, lDiv) * mp
                val dC = hypot((aArr[i] - baArr[i]).toDouble(), (bArr[i] - bbArr[i]).toDouble()).toFloat()
                val wNeu = wBg * (1f - smoothstep(7f, 18f, dC))
                wNeuArr[i] = wNeu

                val alphaWb = 0.65f + 0.35f * wNeu
                val a1 = aArr[i] - alphaWb * baArr[i]
                val b1 = bArr[i] - alphaWb * bbArr[i]
                val c1 = hypot(a1.toDouble(), b1.toDouble()).toFloat()
                val beta = (1f - 0.85f * wNeu) * (1f + MAGIC_COLOR_SAT_BOOST * mp * smoothstep(10f, 26f, c1))
                aArr[i] = (128f + beta * a1).coerceIn(0f, 255f)
                bArr[i] = (128f + beta * b1).coerceIn(0f, 255f)
            }

            // Stage 4 (in-place on lArr): Photo-protected tone curve with smooth shadow-grain white snap.
            val pLo = min(0.18f, percentileOfFloatStrided(lArr, 0.015, step = 4))
            val paperSample = FloatArray(nFull / 8 + 16)
            var sampleCount = 0
            var idx = 0
            while (idx < nFull && sampleCount < paperSample.size) {
                if (mpFullArr[idx] > 0.5f) paperSample[sampleCount++] = lArr[idx]
                idx += 8
            }
            val pHiRaw = if (sampleCount > 100) {
                java.util.Arrays.sort(paperSample, 0, sampleCount)
                paperSample[((sampleCount - 1) * 0.88).toInt().coerceIn(0, sampleCount - 1)]
            } else {
                percentileOfFloatStrided(lArr, 0.90, step = 4)
            }
            val pHi = (pHiRaw - 0.025f).coerceIn(0.84f, 0.94f)
            val span = max(0.05f, pHi - pLo)

            val invGamma = if (settings.gamma != 1f) 1.0 / settings.gamma.toDouble().coerceAtLeast(1e-3) else 1.0
            val cScale = settings.contrast

            for (i in 0 until nFull) {
                val lDiv = lArr[i]
                val t = ((lDiv - pLo) / span).coerceIn(0f, 1f)
                val tGamma = t.toDouble().pow(ENHANCED_GAMMA_CURVE).toFloat()
                val snapW = smoothstep(0.85f, 0.96f, t) * wNeuArr[i]
                val lDoc = tGamma * (1f - snapW) + snapW * (tGamma * 0.15f + 0.85f)
                val ph = mPhArr[i]
                var lt = (1f - ph) * lDoc + ph * lDiv
                if (cScale != 1f) {
                    lt = ((lt - 0.5f) * cScale + 0.5f).coerceIn(0f, 1f)
                }
                if (invGamma != 1.0) {
                    lt = lt.toDouble().pow(invGamma).toFloat().coerceIn(0f, 1f)
                }
                lArr[i] = lt
            }

            // Stage 5 (in-place on lArr): Gain-damped, edge-gated L*-only unsharp mask.
            val lToneMat = lFullMat
            lToneMat.put(0, 0, lArr)
            Imgproc.GaussianBlur(lToneMat, lBlur, Size(0.0, 0.0), MAGIC_SHARPEN_SIGMA)
            val lBlurArr = lOrigArr // reuse buffer safely (no longer needed)
            lBlur.get(0, 0, lBlurArr)

            for (i in 0 until nFull) {
                val wSharp = (1f - wNeuArr[i]) * min(1f, 1.4f / max(gArr[i], 1e-4f))
                lArr[i] = ((lArr[i] + MAGIC_SHARPEN_AMOUNT * wSharp * (lArr[i] - lBlurArr[i])) * 255f)
                    .coerceIn(0f, 255f)
            }

            lFullMat.put(0, 0, lArr)
            aFullMat.put(0, 0, aArr)
            bFullMat.put(0, 0, bArr)
            Core.merge(labCh, labF)
            labF.convertTo(labU8, CvType.CV_8UC3)
            Imgproc.cvtColor(labU8, bgr, Imgproc.COLOR_Lab2BGR)
        } catch (t: Throwable) {
            Log.w(TAG, "magic color enhancement failed, falling back to polish", t)
            polishEnhanced(bgr, settings)
        } finally {
            labCh.forEach { runCatching { it.release() } }
            labSCh.forEach { runCatching { it.release() } }
            releaseAll(
                labU8, labF, labS, lClose, aMed, bMed, meanL, sqL, sqMeanL, varL, stdL,
                mPaperS, mPaperFull, numF, denF, bFill, lCleanBg, bAniso, illumBS, bL,
                baS, bbS, ba, bb, denC, numA, numB, mPh, mNonPaperFull, lBlur, kTxtMat, kDil, mNonPaperU8, mNonPaperDil
            )
        }
    }

    /** Gentle L*-only contrast/unsharp bypass for full-bleed colored covers or photos. */
    private fun applySafeCoverContrast(labU8: Mat, bgr: Mat, settings: PageEnhanceSettings) {
        val channels = ArrayList<Mat>()
        val lut = Mat(1, 256, CvType.CV_8UC1)
        val blur = Mat()
        try {
            Core.split(labU8, channels)
            if (channels.isEmpty()) return
            val lCh = channels[0]
            val p02 = percentileOfGray(lCh, 0.02)
            val p98 = percentileOfGray(lCh, 0.98)
            if (p98 > p02 + 25.0) {
                val span = p98 - p02
                val data = ByteArray(256) { i ->
                    ((i - p02) / span * 255.0).roundToInt().coerceIn(0, 255).toByte()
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
            Imgproc.GaussianBlur(lCh, blur, Size(0.0, 0.0), MAGIC_SHARPEN_SIGMA)
            Core.addWeighted(lCh, 1.20, blur, -0.20, 0.0, lCh)
            Core.merge(channels, labU8)
            Imgproc.cvtColor(labU8, bgr, Imgproc.COLOR_Lab2BGR)
        } finally {
            channels.forEach { runCatching { it.release() } }
            releaseAll(lut, blur)
        }
    }

    /** 1-pass Fast Guided Filter on `CV_32FC1` mats using 4 box filters. */
    private fun fastGuidedFilter(guide: Mat, src: Mat, dst: Mat, radius: Int, eps: Double) {
        val ks = Size((2 * radius + 1).toDouble(), (2 * radius + 1).toDouble())
        val meanI = Mat()
        val meanP = Mat()
        val ip = Mat()
        val meanIp = Mat()
        val covIp = Mat()
        val ii = Mat()
        val meanIi = Mat()
        val varI = Mat()
        val a = Mat()
        val b = Mat()
        val meanA = Mat()
        val meanB = Mat()
        try {
            Imgproc.boxFilter(guide, meanI, CvType.CV_32F, ks)
            Imgproc.boxFilter(src, meanP, CvType.CV_32F, ks)
            Core.multiply(guide, src, ip)
            Imgproc.boxFilter(ip, meanIp, CvType.CV_32F, ks)
            Core.multiply(meanI, meanP, covIp)
            Core.subtract(meanIp, covIp, covIp)

            Core.multiply(guide, guide, ii)
            Imgproc.boxFilter(ii, meanIi, CvType.CV_32F, ks)
            Core.multiply(meanI, meanI, varI)
            Core.subtract(meanIi, varI, varI)
            Imgproc.threshold(varI, varI, 0.0, 0.0, Imgproc.THRESH_TOZERO)
            Core.add(varI, Scalar(eps), varI)
            Core.divide(covIp, varI, a)

            Core.multiply(a, meanI, b)
            Core.subtract(meanP, b, b)
            Imgproc.boxFilter(a, meanA, CvType.CV_32F, ks)
            Imgproc.boxFilter(b, meanB, CvType.CV_32F, ks)
            Core.multiply(meanA, guide, dst)
            Core.add(dst, meanB, dst)
        } finally {
            releaseAll(meanI, meanP, ip, meanIp, covIp, ii, meanIi, varI, a, b, meanA, meanB)
        }
    }

    /** Per-channel morphological closing + Gaussian background normalization (used by B&W). */
    private fun normalizeIlluminationBgr(bgr: Mat) {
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
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(kClose.toDouble(), kClose.toDouble()))
        try {
            Imgproc.resize(bgr, smallBgr, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            Core.split(smallBgr, smallChannels)
            smallBgr.release()
            Core.split(bgr, fullChannels)
            if (smallChannels.size != 3 || fullChannels.size != 3) return
            for (c in 0 until 3) {
                Imgproc.morphologyEx(smallChannels[c], closedS, Imgproc.MORPH_CLOSE, kernel)
                Imgproc.GaussianBlur(closedS, bgS, Size(kBlur.toDouble(), kBlur.toDouble()), 0.0)
                val p90 = percentileOfGray(bgS, 0.90)
                Core.max(bgS, Scalar(max(35.0, p90 * 0.38)), bgS)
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
            releaseAll(kernel, smallBgr, closedS, bgS, bgFull, bgF, chF)
        }
    }

    /** Luminance-only crisp-white stretch used when `shadowRemove == false` or as fallback. */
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
            Imgproc.GaussianBlur(lCh, blur, Size(0.0, 0.0), SHARPEN_SIGMA)
            Core.addWeighted(lCh, 1.0 + SHARPEN_AMOUNT, blur, -SHARPEN_AMOUNT, 0.0, lCh)
            Core.merge(channels, lab)
            Imgproc.cvtColor(lab, bgr, Imgproc.COLOR_Lab2BGR)
        } catch (t: Throwable) {
            Log.w(TAG, "enhanced polish failed", t)
        } finally {
            channels.forEach { runCatching { it.release() } }
            releaseAll(lab, lut, blur)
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
            releaseAll(gray, f, mean, sq, sqMean, mean2, variance, std, thresh, bin)
        }
    }

    private fun smoothstep(e0: Float, e1: Float, x: Float): Float {
        val t = ((x - e0) / max(1e-6f, e1 - e0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    private fun percentileOfFloat(arr: FloatArray, fraction: Double): Float {
        if (arr.isEmpty()) return 0f
        val copy = arr.copyOf()
        copy.sort()
        return copy[((copy.size - 1) * fraction.coerceIn(0.0, 1.0)).toInt().coerceIn(0, copy.lastIndex)]
    }

    private fun percentileOfFloatStrided(arr: FloatArray, fraction: Double, step: Int): Float {
        if (arr.isEmpty()) return 0f
        val count = (arr.size + step - 1) / step
        val sample = FloatArray(count)
        var j = 0
        var i = 0
        while (i < arr.size && j < count) {
            sample[j++] = arr[i]
            i += step
        }
        sample.sort()
        return sample[((j - 1) * fraction.coerceIn(0.0, 1.0)).toInt().coerceIn(0, j - 1)]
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
            releaseAll(hist, channels, histSize, ranges, mask)
        }
    }

    private fun oddKernel(value: Int): Int {
        val v = value.coerceAtLeast(3)
        return if (v % 2 == 0) v + 1 else v
    }

    private fun releaseAll(vararg mats: Mat?) {
        for (m in mats) {
            if (m != null) runCatching { m.release() }
        }
    }

    companion object {
        private const val TAG = "ClassicalEnhancer"
        private const val ILLUM_WORK_EDGE = 512.0
        private const val ILLUM_TARGET_WHITE = 248.0
        private const val ENHANCED_GAMMA_CURVE = 1.08
        private const val SHARPEN_SIGMA = 1.0
        private const val SHARPEN_AMOUNT = 0.35
        private const val MAGIC_SHARPEN_SIGMA = 0.85
        private const val MAGIC_SHARPEN_AMOUNT = 0.25f
        private const val MAGIC_COLOR_SAT_BOOST = 0.25f
        private const val COLOR_COVER_BYPASS_FRAC = 0.28f
        private const val PAPER_A_MIN = -4.0f
        private const val PAPER_A_MAX = 12.0f
        private const val PAPER_B_MIN = -8.0f
        private const val PAPER_B_MAX = 32.0f
        private const val SAUVOLA_K = 0.16
        private const val SAUVOLA_R = 128.0
        private const val BW_SOFTEN_SIGMA = 0.35
    }
}
