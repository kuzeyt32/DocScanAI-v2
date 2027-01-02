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
import kotlin.math.sqrt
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
            var img = Mat()
            try {
                Imgproc.cvtColor(rgba, img, Imgproc.COLOR_RGBA2BGR)
                rgba.release()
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
                try {
                    val out = Bitmap.createBitmap(img.cols(), img.rows(), Bitmap.Config.ARGB_8888)
                    Imgproc.cvtColor(img, outRgba, Imgproc.COLOR_BGR2RGBA)
                    Utils.matToBitmap(outRgba, out)
                    Diag.stageExit(
                        "Enhance",
                        System.currentTimeMillis() - start,
                        "mode=${settings.mode.id} ${Diag.describe(out)}"
                    )
                    return out
                } finally {
                    outRgba.release()
                }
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
        val numF = Mat()
        val denF = Mat()
        val bFill = Mat()
        val lCleanBg = Mat()
        val bAniso = Mat()
        val illumBS = Mat()
        val baS = Mat()
        val bbS = Mat()
        val denC = Mat()
        val numA = Mat()
        val numB = Mat()
        val mPhS = Mat()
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
            val scale = ILLUM_WORK_EDGE / max(w, h).toDouble()
            val sw = max(32, (w * scale).roundToInt())
            val sh = max(32, (h * scale).roundToInt())
            val labSU8 = Mat()
            try {
                Imgproc.resize(labU8, labSU8, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                labSU8.convertTo(labS, CvType.CV_32FC3)
            } finally {
                labSU8.release()
            }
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
            // Column- and row-wise medians protect both vertical and horizontal book spine shadows.
            val colMed = FloatArray(sw)
            val colScratch = FloatArray(sh)
            for (x in 0 until sw) {
                for (y in 0 until sh) colScratch[y] = lCloseArr[y * sw + x]
                colScratch.sort()
                colMed[x] = colScratch[sh / 2]
            }
            val rowMed = FloatArray(sh)
            val rowScratch = FloatArray(sw)
            for (y in 0 until sh) {
                val off = y * sw
                System.arraycopy(lCloseArr, off, rowScratch, 0, sw)
                rowScratch.sort()
                rowMed[y] = rowScratch[sw / 2]
            }

            val nonPaperBytes = ByteArray(nSmall)
            for (y in 0 until sh) {
                val rowOff = y * sw
                val rMed = rowMed[y]
                for (x in 0 until sw) {
                    val i = rowOff + x
                    val am = aMedArr[i]
                    val bm = bMedArr[i]
                    // Warm-neutral paper-hue check (excludes green/red/blue/vivid yellow covers).
                    val isColor = am < PAPER_A_MIN || am > PAPER_A_MAX || bm < PAPER_B_MIN || bm > PAPER_B_MAX
                    val isDarkBlock = lCloseArr[i] < 0.52f * p85Close && (stdArr[i] > 0.04f || isColor)
                    val isSpineTrough = !isColor &&
                        (kotlin.math.abs(lCloseArr[i] - colMed[x]) < 0.12f ||
                            kotlin.math.abs(lCloseArr[i] - rMed) < 0.12f)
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

            // Full-bleed dark/colored cover or photo safe bypass (NO white-paper division or full-res float alloc).
            if (paperFrac < COLOR_COVER_BYPASS_FRAC) {
                applySafeCoverContrast(labU8, bgr, settings)
                return
            }

            labU8.convertTo(labF, CvType.CV_32FC3)
            labU8.release()
            Core.split(labF, labCh)
            labF.release()
            if (labCh.size != 3) return
            val lFullMat = labCh[0]
            val aFullMat = labCh[1]
            val bFullMat = labCh[2]
            Core.multiply(lFullMat, Scalar(1.0 / 255.0), lFullMat)
            Core.subtract(aFullMat, Scalar(128.0), aFullMat)
            Core.subtract(bFullMat, Scalar(128.0), bFullMat)

            mPaperS.create(sh, sw, CvType.CV_32FC1)
            mPaperS.put(0, 0, paperArr)

            // Paper-only mean luminance & chroma prior (prevents zero-support black craters/color-cast seams in large photos).
            var paperSumL = 0.0
            var paperCnt = 0
            for (i in 0 until nSmall) {
                if (paperArr[i] > 0.5f) {
                    paperSumL += lCloseArr[i].toDouble()
                    paperCnt++
                }
            }
            val paperMeanL = if (paperCnt > 0) paperSumL / paperCnt.toDouble() else p85Close.toDouble()

            // Normalized convolution hole fill across photos/figures.
            val sigF = max(4.0, 0.05 * min(sw, sh))
            Core.multiply(lClose, mPaperS, numF)
            Imgproc.GaussianBlur(numF, numF, Size(0.0, 0.0), sigF)
            Core.add(numF, Scalar(1e-4 * paperMeanL), numF)
            Imgproc.GaussianBlur(mPaperS, denF, Size(0.0, 0.0), sigF)
            Core.add(denF, Scalar(1e-4), denF)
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
            illumBS.get(0, 0, bSArr)

            // Spatially varying paper tint (Ba, Bb) estimated strictly on verified paper pixels.
            val aSArr = FloatArray(nSmall)
            val bSChromaArr = FloatArray(nSmall)
            aS.get(0, 0, aSArr)
            bS.get(0, 0, bSChromaArr)
            var paperSumA = 0.0
            var paperSumB = 0.0
            var paperCntC = 0
            for (i in 0 until nSmall) {
                if (paperArr[i] > 0.5f) {
                    paperSumA += aSArr[i].toDouble()
                    paperSumB += bSChromaArr[i].toDouble()
                    paperCntC++
                }
            }
            val paperMeanA = if (paperCntC > 0) paperSumA / paperCntC.toDouble() else 0.0
            val paperMeanB = if (paperCntC > 0) paperSumB / paperCntC.toDouble() else 0.0

            val sigC = max(4.0, 0.06 * min(sw, sh))
            Imgproc.GaussianBlur(mPaperS, denC, Size(0.0, 0.0), sigC)
            Core.add(denC, Scalar(1e-4), denC)
            Core.multiply(aS, mPaperS, numA)
            Imgproc.GaussianBlur(numA, numA, Size(0.0, 0.0), sigC)
            Core.add(numA, Scalar(1e-4 * paperMeanA), numA)
            Core.divide(numA, denC, baS)
            Core.max(baS, Scalar(-28.0), baS)
            Core.min(baS, Scalar(28.0), baS)

            Core.multiply(bS, mPaperS, numB)
            Imgproc.GaussianBlur(numB, numB, Size(0.0, 0.0), sigC)
            Core.add(numB, Scalar(1e-4 * paperMeanB), numB)
            Core.divide(numB, denC, bbS)
            Core.max(bbS, Scalar(-28.0), bbS)
            Core.min(bbS, Scalar(28.0), bbS)

            val baSArr = FloatArray(nSmall)
            val bbSArr = FloatArray(nSmall)
            baS.get(0, 0, baSArr)
            bbS.get(0, 0, bbSArr)

            // Feather photo mask at 512 px scale to avoid full-res allocation & blur.
            val invPaperArr = FloatArray(nSmall) { i -> 1f - paperArr[i] }
            mPhS.create(sh, sw, CvType.CV_32FC1)
            mPhS.put(0, 0, invPaperArr)
            val sigPhS = max(0.8, 4.0 * sw.toDouble() / w.toDouble())
            Imgproc.GaussianBlur(mPhS, mPhS, Size(0.0, 0.0), sigPhS)
            val mPhSArr = FloatArray(nSmall)
            mPhS.get(0, 0, mPhSArr)

            // Precompute bilinear lookup tables to sample all 5 small maps inline without full-res mats.
            val x0Lut = IntArray(w)
            val x1Lut = IntArray(w)
            val wxLut = FloatArray(w)
            val xScale = (sw - 1).coerceAtLeast(0).toFloat() / (w - 1).coerceAtLeast(1).toFloat()
            for (x in 0 until w) {
                val fx = x * xScale
                val ix = fx.toInt().coerceIn(0, (sw - 1).coerceAtLeast(0))
                x0Lut[x] = ix
                x1Lut[x] = (ix + 1).coerceAtMost((sw - 1).coerceAtLeast(0))
                wxLut[x] = fx - ix
            }
            val y0Lut = IntArray(h)
            val y1Lut = IntArray(h)
            val wyLut = FloatArray(h)
            val yScale = (sh - 1).coerceAtLeast(0).toFloat() / (h - 1).coerceAtLeast(1).toFloat()
            for (y in 0 until h) {
                val fy = y * yScale
                val iy = fy.toInt().coerceIn(0, (sh - 1).coerceAtLeast(0))
                y0Lut[y] = iy
                y1Lut[y] = (iy + 1).coerceAtMost((sh - 1).coerceAtLeast(0))
                wyLut[y] = fy - iy
            }

            val nFull = w * h
            val lArr = FloatArray(nFull)
            val aArr = FloatArray(nFull)
            val bArr = FloatArray(nFull)
            lFullMat.get(0, 0, lArr)
            aFullMat.get(0, 0, aArr)
            bFullMat.get(0, 0, bArr)

            // Stage 2 & 3 (in-place): Gain-bounded shadow-ratio division + chroma-protected Magic Color WB.
            val wNeuBytes = ByteArray(nFull)
            for (y in 0 until h) {
                val rowOff = y * w
                val r0 = y0Lut[y] * sw
                val r1 = y1Lut[y] * sw
                val wy = wyLut[y]
                val invWy = 1f - wy
                for (x in 0 until w) {
                    val i = rowOff + x
                    val x0 = x0Lut[x]
                    val x1 = x1Lut[x]
                    val wx = wxLut[x]
                    val invWx = 1f - wx

                    val bLVal = sampleBilinear(bSArr, r0, r1, x0, x1, wx, invWx, wy, invWy)
                    val g = min(2.8f, 0.97f / (bLVal + 0.015f))
                    val lDiv = (lArr[i] * g).coerceIn(0f, 1f)
                    lArr[i] = lDiv

                    val mp = sampleBilinear(paperArr, r0, r1, x0, x1, wx, invWx, wy, invWy)
                    val baVal = sampleBilinear(baSArr, r0, r1, x0, x1, wx, invWx, wy, invWy)
                    val bbVal = sampleBilinear(bbSArr, r0, r1, x0, x1, wx, invWx, wy, invWy)

                    val wBg = smoothstep(0.82f, 0.93f, lDiv) * mp
                    val da = aArr[i] - baVal
                    val db = bArr[i] - bbVal
                    val dC = sqrt(da * da + db * db)
                    val wNeu = wBg * (1f - smoothstep(7f, 18f, dC))
                    wNeuBytes[i] = (wNeu * 255f).roundToInt().coerceIn(0, 255).toByte()

                    val alphaWb = 0.65f + 0.35f * wNeu
                    val a1 = aArr[i] - alphaWb * baVal
                    val b1 = bArr[i] - alphaWb * bbVal
                    val c1 = sqrt(a1 * a1 + b1 * b1)
                    val beta = (1f - 0.85f * wNeu) * (1f + MAGIC_COLOR_SAT_BOOST * mp * smoothstep(10f, 26f, c1))
                    aArr[i] = (128f + beta * a1).coerceIn(0f, 255f)
                    bArr[i] = (128f + beta * b1).coerceIn(0f, 255f)
                }
            }

            // Stage 4 (in-place on lArr): O(N) 1024-bin histogram percentiles + smooth white snap.
            val histBins = 1024
            val allHist = IntArray(histBins)
            val paperHist = IntArray(histBins)
            var allCount = 0
            var paperCount = 0
            for (y in 0 until h step 2) {
                val rowOff = y * w
                val r0 = y0Lut[y] * sw
                var x = 0
                while (x < w) {
                    val bin = (lArr[rowOff + x] * (histBins - 1)).toInt().coerceIn(0, histBins - 1)
                    allHist[bin]++
                    allCount++
                    if (paperArr[r0 + x0Lut[x]] > 0.5f) {
                        paperHist[bin]++
                        paperCount++
                    }
                    x += 2
                }
            }
            fun histPct(hist: IntArray, count: Int, frac: Double): Float {
                if (count <= 0) return 0f
                val target = (count * frac).toInt().coerceIn(0, count - 1)
                var acc = 0
                for (b in 0 until histBins) {
                    acc += hist[b]
                    if (acc > target) return b.toFloat() / (histBins - 1).toFloat()
                }
                return 1f
            }
            val pLo = min(0.18f, histPct(allHist, allCount, 0.015))
            val pHiRaw = if (paperCount > 100) {
                histPct(paperHist, paperCount, 0.88)
            } else {
                histPct(allHist, allCount, 0.90)
            }
            val pHi = (pHiRaw - 0.025f).coerceIn(0.84f, 0.94f)
            val span = max(0.05f, pHi - pLo)

            val toneLut = buildGammaLut(ENHANCED_GAMMA_CURVE)
            val invGamma = if (settings.gamma != 1f) 1.0 / settings.gamma.toDouble().coerceAtLeast(1e-3) else 1.0
            val userGammaLut = if (invGamma != 1.0) buildGammaLut(invGamma) else null
            val cScale = settings.contrast

            for (y in 0 until h) {
                val rowOff = y * w
                val r0 = y0Lut[y] * sw
                val r1 = y1Lut[y] * sw
                val wy = wyLut[y]
                val invWy = 1f - wy
                for (x in 0 until w) {
                    val i = rowOff + x
                    val lDiv = lArr[i]
                    val t = ((lDiv - pLo) / span).coerceIn(0f, 1f)
                    val tGamma = evalGammaLut(toneLut, t)
                    val wNeu = (wNeuBytes[i].toInt() and 0xFF) / 255f
                    val snapW = smoothstep(0.85f, 0.96f, t) * wNeu
                    val lDoc = tGamma * (1f - snapW) + snapW * (tGamma * 0.15f + 0.85f)
                    val ph = sampleBilinear(mPhSArr, r0, r1, x0Lut[x], x1Lut[x], wxLut[x], 1f - wxLut[x], wy, invWy)
                    var lt = (1f - ph) * lDoc + ph * lDiv
                    if (cScale != 1f) {
                        lt = ((lt - 0.5f) * cScale + 0.5f).coerceIn(0f, 1f)
                    }
                    if (userGammaLut != null) {
                        lt = evalGammaLut(userGammaLut, lt)
                    }
                    lArr[i] = lt
                }
            }

            // Stage 5 (in-place on lArr, 64-row contiguous strip reads): Gain-damped, edge-gated L*-only unsharp mask.
            lFullMat.put(0, 0, lArr)
            Imgproc.GaussianBlur(lFullMat, lBlur, Size(0.0, 0.0), MAGIC_SHARPEN_SIGMA)
            val stripH = 64
            val stripBuf = FloatArray(w * stripH)
            var yBase = 0
            while (yBase < h) {
                val curH = min(stripH, h - yBase)
                val stripMat = lBlur.rowRange(yBase, yBase + curH)
                try {
                    stripMat.get(0, 0, stripBuf)
                } finally {
                    stripMat.release()
                }
                for (sy in 0 until curH) {
                    val y = yBase + sy
                    val rowOff = y * w
                    val blurOff = sy * w
                    val r0 = y0Lut[y] * sw
                    val r1 = y1Lut[y] * sw
                    val wy = wyLut[y]
                    val invWy = 1f - wy
                    for (x in 0 until w) {
                        val i = rowOff + x
                        val wNeu = (wNeuBytes[i].toInt() and 0xFF) / 255f
                        val bLVal = sampleBilinear(bSArr, r0, r1, x0Lut[x], x1Lut[x], wxLut[x], 1f - wxLut[x], wy, invWy)
                        val g = min(2.8f, 0.97f / (bLVal + 0.015f))
                        val wSharp = (1f - wNeu) * min(1f, 1.4f / max(g, 1e-4f))
                        lArr[i] = ((lArr[i] + MAGIC_SHARPEN_AMOUNT * wSharp * (lArr[i] - stripBuf[blurOff + x])) * 255f)
                            .coerceIn(0f, 255f)
                    }
                }
                yBase += curH
            }

            lFullMat.put(0, 0, lArr)
            aFullMat.put(0, 0, aArr)
            bFullMat.put(0, 0, bArr)
            labF.create(h, w, CvType.CV_32FC3)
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
                mPaperS, numF, denF, bFill, lCleanBg, bAniso, illumBS,
                baS, bbS, denC, numA, numB, mPhS, lBlur, kTxtMat, kDil, mNonPaperU8, mNonPaperDil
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

    /** Sauvola local binarization with dark-region floor so solid black headings/logos/QR never hollow out. */
    private fun binarize(bgr: Mat): Mat? {
        val gray = Mat()
        val f = Mat()
        val mean = Mat()
        val work = Mat()
        val work2 = Mat()
        val darkMask = Mat()
        val bin = Mat()
        val out = Mat()
        val soft = Mat()
        return try {
            Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
            val k = oddKernel((min(gray.cols(), gray.rows()) / 40).coerceIn(15, 101))
            val ks = Size(k.toDouble(), k.toDouble())
            gray.convertTo(f, CvType.CV_32F)
            gray.release()
            Imgproc.boxFilter(f, mean, CvType.CV_32F, ks)
            // Compute local variance in-place reusing `work` and `work2` (halves B&W native heap).
            Core.multiply(f, f, work)
            Imgproc.boxFilter(work, work, CvType.CV_32F, ks)
            Core.multiply(mean, mean, work2)
            Core.subtract(work, work2, work)
            work2.release()
            Imgproc.threshold(work, work, 0.0, 0.0, Imgproc.THRESH_TOZERO)
            Core.sqrt(work, work) // work = std

            Core.multiply(work, Scalar(SAUVOLA_K / SAUVOLA_R), work)
            Core.add(work, Scalar(1.0 - SAUVOLA_K), work)
            Core.multiply(mean, work, work) // work = raw Sauvola threshold
            mean.release()
            Core.max(work, Scalar(SAUVOLA_DARK_FLOOR.toDouble()), work)
            Core.compare(f, work, bin, Core.CMP_GT)
            work.release()
            // Force genuinely dark ink/logos/QR interiors to pure black.
            Core.compare(f, Scalar(SAUVOLA_BLACK_CLAMP.toDouble()), darkMask, Core.CMP_LE)
            f.release()
            bin.setTo(Scalar(0.0), darkMask)
            darkMask.release()
            Imgproc.cvtColor(bin, out, Imgproc.COLOR_GRAY2BGR)
            bin.release()
            Imgproc.GaussianBlur(out, soft, Size(0.0, 0.0), BW_SOFTEN_SIGMA)
            out.release()
            soft
        } catch (t: Throwable) {
            Log.w(TAG, "binarization failed", t)
            soft.release()
            out.release()
            null
        } finally {
            releaseAll(gray, f, mean, work, work2, darkMask, bin)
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
        internal const val SAUVOLA_DARK_FLOOR = 48.0f
        internal const val SAUVOLA_BLACK_CLAMP = 42.0f
        private const val BW_SOFTEN_SIGMA = 0.35
        internal const val GAMMA_LUT_SIZE = 4096

        /** Bilinearly samples a compact `[sw x sh]` map using precomputed row/column indices & weights. */
        internal fun sampleBilinear(
            arr: FloatArray,
            r0: Int,
            r1: Int,
            x0: Int,
            x1: Int,
            wx: Float,
            invWx: Float,
            wy: Float,
            invWy: Float
        ): Float {
            val top = arr[r0 + x0] * invWx + arr[r0 + x1] * wx
            val bot = arr[r1 + x0] * invWx + arr[r1 + x1] * wx
            return top * invWy + bot * wy
        }

        /** Builds a 4096-entry gamma LUT for fast linear-interpolated `[0, 1]` curve evaluation. */
        internal fun buildGammaLut(exponent: Double): FloatArray {
            val maxIdx = GAMMA_LUT_SIZE - 1
            return FloatArray(GAMMA_LUT_SIZE) { i ->
                (i.toDouble() / maxIdx.toDouble()).pow(exponent).toFloat().coerceIn(0f, 1f)
            }
        }

        /** Evaluates [lut] at [x] (`[0, 1]`) with linear interpolation. */
        internal fun evalGammaLut(lut: FloatArray, x: Float): Float {
            val maxIdx = lut.lastIndex
            val pos = (x.coerceIn(0f, 1f)) * maxIdx
            val i0 = pos.toInt().coerceIn(0, maxIdx)
            val i1 = (i0 + 1).coerceAtMost(maxIdx)
            val f = pos - i0
            return lut[i0] * (1f - f) + lut[i1] * f
        }

        /** Sauvola local threshold with minimum luminance floor preventing solid-black hollowing. */
        internal fun sauvolaThresholdWithFloor(
            mean: Float,
            std: Float,
            k: Float = SAUVOLA_K.toFloat(),
            r: Float = SAUVOLA_R.toFloat(),
            floor: Float = SAUVOLA_DARK_FLOOR
        ): Float {
            val raw = mean * (1f + k * (std / r - 1f))
            return max(raw, floor)
        }
    }
}
