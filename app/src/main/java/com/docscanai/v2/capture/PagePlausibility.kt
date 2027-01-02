package com.docscanai.v2.capture

import android.graphics.Bitmap
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import com.docscanai.v2.detection.DetectionResult
import com.docscanai.v2.detection.QuadProvenance
import java.util.Locale
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.exp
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
 * Segmentation-aware page-ness gate for DocScan AI v2.
 *
 * - **`SEGMENTATION_MODEL` (FairScan FP32 ONNX):** uses mask probability confidence
 *   (`maskScore >= 0.65`, separation `maskScore - outsideMean >= 0.38`) with relaxed geometry
 *   bounds (`45°..135°`, coverage `0.05..0.97`). For **auto-capture**, additionally verifies
 *   either modest document text structure OR very high confident mask + uniform paper interior.
 * - **`CLASSICAL_FALLBACK` (AI toggle OFF):** preserves v1's strict geometry (`55°..125°`),
 *   `score >= 0.55`, `text >= 0.30`, and `coherence >= 0.38` for live auto-capture.
 */
object PagePlausibility {

    const val THRESHOLD: Double = 0.55
    const val FALLBACK_COHERENCE_MIN: Double = 0.38
    const val TEXT_FLOOR: Double = 0.30

    private const val SEG_MIN_COV = 0.05
    private const val SEG_MAX_COV = 0.97
    private const val SEG_MIN_CORNER_DEG = 45.0
    private const val SEG_MAX_CORNER_DEG = 135.0
    private const val SEG_PASS_MASK_SCORE = 0.65
    private const val SEG_PASS_GAP = 0.38
    private const val SEG_AUTO_MASK_SCORE = 0.72
    private const val SEG_AUTO_TEXT_MIN = 0.22
    private const val SEG_AUTO_COHERENCE_MIN = 0.30

    private const val WORK_EDGE = 480
    private const val RECT_LONG_EDGE = 300
    private const val INTERIOR_MARGIN = 0.07
    private const val PAPER_ASPECT = 1.41
    private const val ASPECT_SIGMA = 0.55

    private const val W_COVERAGE = 0.12
    private const val W_ASPECT = 0.08
    private const val W_ANGLE = 0.08
    private const val W_CONVEX = 0.04
    private const val W_PAPER = 0.14
    private const val W_TEXT = 0.48
    private const val W_EDGE = 0.06

    data class Result(
        val passed: Boolean,
        val score: Double,
        val paperScore: Double = 0.0,
        val textScore: Double = 0.0,
        val edgeScore: Double = 0.0,
        val coverageFrac: Double = 0.0,
        val lineCoherence: Double = 0.0,
        val maskScore: Double = 0.0,
        val outsideMean: Double = 0.0,
        val provenance: QuadProvenance = QuadProvenance.UNKNOWN,
        val autoCaptureEligible: Boolean = false
    ) {
        fun logLine(id: String): String = String.format(
            Locale.US,
            "id=%s prov=%s score=%.3f mask=%.3f out=%.3f cov=%.3f paper=%.3f text=%.3f coh=%.3f auto=%b pass=%b",
            id, provenance.name, score, maskScore, outsideMean, coverageFrac, paperScore, textScore,
            lineCoherence, autoCaptureEligible, passed
        )
    }

    fun evaluate(
        source: Bitmap,
        quad: Quad,
        id: String = "frame",
        detection: DetectionResult? = null,
        requireLineProof: Boolean = true,
        runContentAnalysis: Boolean = true
    ): Result {
        val prov = detection?.provenance ?: QuadProvenance.UNKNOWN
        val result = try {
            evaluateInternal(source, quad, detection, prov, requireLineProof, runContentAnalysis)
        } catch (t: Throwable) {
            Diag.logThrowable("Gate", t)
            Result(passed = false, score = 0.0, provenance = prov)
        }
        Diag.log("Gate", result.logLine(id))
        return result
    }

    private fun evaluateInternal(
        source: Bitmap,
        quad: Quad,
        detection: DetectionResult?,
        provenance: QuadProvenance,
        requireLineProof: Boolean,
        runContentAnalysis: Boolean
    ): Result {
        if (source.isRecycled || source.width <= 0 || source.height <= 0) {
            return Result(passed = false, score = 0.0, provenance = provenance)
        }
        val pts = quad.points
        if (pts.size != 4 || pts.any { !it.x.isFinite() || !it.y.isFinite() }) {
            return Result(passed = false, score = 0.0, provenance = provenance)
        }

        val convex = isConvex(pts)
        val selfInt = selfIntersects(pts)
        val angles = interiorAngles(pts)
        val minAng = angles.minOrNull() ?: 0.0
        val maxAng = angles.maxOrNull() ?: 0.0
        val coverageFrac = polygonArea(pts) / (source.width.toDouble() * source.height.toDouble())

        if (provenance == QuadProvenance.SEGMENTATION_MODEL && detection != null) {
            val validGeom = convex && !selfInt &&
                coverageFrac in SEG_MIN_COV..SEG_MAX_COV &&
                minAng >= SEG_MIN_CORNER_DEG && maxAng <= SEG_MAX_CORNER_DEG
            val gap = detection.maskScore - detection.outsideMean
            // Allow high-confidence pages even when outsideMean is raised by an adjacent spiral page or tight close-up.
            val passed = validGeom && (
                (detection.maskScore >= SEG_PASS_MASK_SCORE && gap >= SEG_PASS_GAP) ||
                    detection.maskScore >= 0.82
                )
            if (!passed) {
                return Result(
                    passed = false,
                    score = detection.maskScore,
                    coverageFrac = coverageFrac,
                    maskScore = detection.maskScore,
                    outsideMean = detection.outsideMean,
                    provenance = provenance,
                    autoCaptureEligible = false
                )
            }
            if (!runContentAnalysis) {
                return Result(
                    passed = true,
                    score = detection.maskScore,
                    coverageFrac = coverageFrac,
                    maskScore = detection.maskScore,
                    outsideMean = detection.outsideMean,
                    provenance = provenance,
                    autoCaptureEligible = detection.maskScore >= SEG_AUTO_MASK_SCORE
                )
            }
            val content = analyseContent(source, quad)
            val autoOk = detection.maskScore >= SEG_AUTO_MASK_SCORE &&
                (content.text >= SEG_AUTO_TEXT_MIN || content.coherence >= SEG_AUTO_COHERENCE_MIN)
            return Result(
                passed = true,
                score = detection.maskScore,
                paperScore = content.paper,
                textScore = content.text,
                edgeScore = content.edge,
                coverageFrac = coverageFrac,
                lineCoherence = content.coherence,
                maskScore = detection.maskScore,
                outsideMean = detection.outsideMean,
                provenance = provenance,
                autoCaptureEligible = autoOk
            )
        }

        // Strict classical fallback path (ported from v1)
        val angleScore = when {
            minAng >= MIN_CORNER_DEG && maxAng <= MAX_CORNER_DEG -> 1.0
            else -> {
                val dev = max(max(0.0, MIN_CORNER_DEG - minAng), max(0.0, maxAng - MAX_CORNER_DEG))
                (1.0 - dev / ANGLE_FALLOFF_DEG).coerceIn(0.0, 1.0)
            }
        }
        val sideH = (dist(quad.topLeft, quad.topRight) + dist(quad.bottomLeft, quad.bottomRight)) / 2.0
        val sideV = (dist(quad.topLeft, quad.bottomLeft) + dist(quad.topRight, quad.bottomRight)) / 2.0
        val aspectRatio = if (min(sideH, sideV) <= 1e-6) 99.0 else max(sideH, sideV) / min(sideH, sideV)
        val aspectScore = exp(-0.5 * sq((aspectRatio - PAPER_ASPECT) / ASPECT_SIGMA)).coerceIn(0.0, 1.0)
        val coverageScore = when {
            coverageFrac < MIN_COV || coverageFrac > MAX_COV -> 0.0
            coverageFrac < FULL_COV_LO -> (coverageFrac - MIN_COV) / (FULL_COV_LO - MIN_COV)
            coverageFrac <= FULL_COV_HI -> 1.0
            else -> (MAX_COV - coverageFrac) / (MAX_COV - FULL_COV_HI)
        }.coerceIn(0.0, 1.0)

        if (!convex || selfInt || minAng < MIN_CORNER_DEG || maxAng > MAX_CORNER_DEG) {
            return Result(passed = false, score = 0.0, coverageFrac = coverageFrac, provenance = provenance)
        }

        val content = analyseContent(source, quad)
        val score = (
            W_COVERAGE * coverageScore + W_ASPECT * aspectScore + W_ANGLE * angleScore +
                W_CONVEX * 1.0 + W_PAPER * content.paper + W_TEXT * content.text + W_EDGE * content.edge
            ).coerceIn(0.0, 1.0)
        val isGuessed = provenance == QuadProvenance.CLASSICAL_FALLBACK
        val lineOk = !requireLineProof || !isGuessed || content.coherence >= FALLBACK_COHERENCE_MIN
        val passed = score >= THRESHOLD && content.text >= TEXT_FLOOR && lineOk
        val autoEligible = passed && (!isGuessed || content.coherence >= FALLBACK_COHERENCE_MIN)
        return Result(
            passed = passed,
            score = score,
            paperScore = content.paper,
            textScore = content.text,
            edgeScore = content.edge,
            coverageFrac = coverageFrac,
            lineCoherence = content.coherence,
            provenance = provenance,
            autoCaptureEligible = autoEligible
        )
    }

    private data class Content(val paper: Double, val text: Double, val edge: Double, val coherence: Double)
    private data class GlyphBox(val x: Int, val y: Int, val w: Int, val h: Int) {
        val cy: Double get() = y + h / 2.0
    }

    private fun analyseContent(source: Bitmap, quad: Quad): Content {
        val longEdge = max(source.width, source.height)
        val scale = if (longEdge > WORK_EDGE) WORK_EDGE.toDouble() / longEdge else 1.0
        val ww = (source.width * scale).roundToInt().coerceAtLeast(1)
        val wh = (source.height * scale).roundToInt().coerceAtLeast(1)

        var workOwned: Bitmap? = null
        var argbOwned: Bitmap? = null
        val rgba = Mat()
        try {
            val scaled = if (scale < 1.0) Bitmap.createScaledBitmap(source, ww, wh, true).also { workOwned = it } else source
            val argb = if (scaled.config == Bitmap.Config.ARGB_8888) scaled else scaled.copy(Bitmap.Config.ARGB_8888, false)?.also { argbOwned = it } ?: scaled
            val wq = Quad(
                Point((quad.topLeft.x * scale).toFloat(), (quad.topLeft.y * scale).toFloat()),
                Point((quad.topRight.x * scale).toFloat(), (quad.topRight.y * scale).toFloat()),
                Point((quad.bottomRight.x * scale).toFloat(), (quad.bottomRight.y * scale).toFloat()),
                Point((quad.bottomLeft.x * scale).toFloat(), (quad.bottomLeft.y * scale).toFloat())
            )
            Utils.bitmapToMat(argb, rgba)
            return analyseRectifiedInterior(rgba, wq)
        } finally {
            rgba.release()
            argbOwned?.let { if (!it.isRecycled) it.recycle() }
            workOwned?.let { if (!it.isRecycled) it.recycle() }
        }
    }

    private fun analyseRectifiedInterior(rgba: Mat, quad: Quad): Content {
        val pageW = (dist(quad.topLeft, quad.topRight) + dist(quad.bottomLeft, quad.bottomRight)) / 2.0
        val pageH = (dist(quad.topLeft, quad.bottomLeft) + dist(quad.topRight, quad.bottomRight)) / 2.0
        if (pageW < 8.0 || pageH < 8.0) return Content(0.0, 0.0, 0.0, 0.0)

        val s = RECT_LONG_EDGE / max(pageW, pageH)
        val pw = (pageW * s).roundToInt().coerceIn(16, RECT_LONG_EDGE)
        val ph = (pageH * s).roundToInt().coerceIn(16, RECT_LONG_EDGE)

        val srcPts = MatOfPoint2f(
            CvPoint(quad.topLeft.x.toDouble(), quad.topLeft.y.toDouble()),
            CvPoint(quad.topRight.x.toDouble(), quad.topRight.y.toDouble()),
            CvPoint(quad.bottomRight.x.toDouble(), quad.bottomRight.y.toDouble()),
            CvPoint(quad.bottomLeft.x.toDouble(), quad.bottomLeft.y.toDouble())
        )
        val dstPts = MatOfPoint2f(
            CvPoint(0.0, 0.0), CvPoint((pw - 1).toDouble(), 0.0),
            CvPoint((pw - 1).toDouble(), (ph - 1).toDouble()), CvPoint(0.0, (ph - 1).toDouble())
        )
        val rectColor = Mat()
        val rectGray = Mat()
        var transform: Mat? = null
        try {
            transform = Imgproc.getPerspectiveTransform(srcPts, dstPts)
            Imgproc.warpPerspective(rgba, rectColor, transform, Size(pw.toDouble(), ph.toDouble()), Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE)
            Imgproc.cvtColor(rectColor, rectGray, Imgproc.COLOR_RGBA2GRAY)

            val iy0 = (ph * INTERIOR_MARGIN).roundToInt().coerceIn(0, ph - 8)
            val ix0 = (pw * INTERIOR_MARGIN).roundToInt().coerceIn(0, pw - 8)
            val iy1 = (ph - (ph * INTERIOR_MARGIN).roundToInt()).coerceIn(iy0 + 8, ph)
            val ix1 = (pw - (pw * INTERIOR_MARGIN).roundToInt()).coerceIn(ix0 + 8, pw)
            val roiGray = rectGray.submat(iy0, iy1, ix0, ix1)
            val edges = Mat()
            val ink = Mat()
            val labels = Mat()
            val stats = Mat()
            val centroids = Mat()
            val profileMat = Mat()
            try {
                val rows = roiGray.rows()
                val cols = roiGray.cols()
                val bins = IntArray(HIST_BINS)
                val bytes = ByteArray(rows * cols)
                roiGray.get(0, 0, bytes)
                for (v in bytes) bins[((v.toInt() and 0xFF) * HIST_BINS / 256).coerceIn(0, HIST_BINS - 1)]++
                var modeBin = 0
                var modeCnt = 0
                for (i in bins.indices) if (bins[i] > modeCnt) { modeCnt = bins[i]; modeBin = i }
                var peakCnt = 0
                for (i in max(0, modeBin - 1)..min(HIST_BINS - 1, modeBin + 1)) peakCnt += bins[i]
                val peakFrac = peakCnt.toDouble() / (rows * cols).toDouble()
                val modeCenter = (modeBin + 0.5) * 256.0 / HIST_BINS
                fun pct(frac: Double): Double {
                    var acc = 0
                    val target = (rows * cols * frac).toInt()
                    for (i in bins.indices) {
                        acc += bins[i]
                        if (acc >= target) return (i + 0.5) * 256.0 / HIST_BINS
                    }
                    return 255.0
                }
                val p10 = pct(0.10)
                val p50 = pct(0.50)
                val p90 = pct(0.90)
                val spread = (p90 - p10).coerceAtLeast(6.0)
                val modeScore = ((peakFrac - PEAK_LO) / (PEAK_HI - PEAK_LO)).coerceIn(0.0, 1.0)
                val contrastScore = (((modeCenter - p10) / spread - INK_CONTRAST_LO) / (INK_CONTRAST_HI - INK_CONTRAST_LO)).coerceIn(0.0, 1.0)
                var inkCnt = 0
                val inkCut = p50 - 0.45 * spread
                for (i in bins.indices) if ((i + 0.5) * 256.0 / HIST_BINS < inkCut) inkCnt += bins[i]
                val inkBand = (1.0 - abs(inkCnt.toDouble() / (rows * cols) - INK_FRAC_MID) / INK_FRAC_TOL).coerceIn(0.0, 1.0)
                val paper = (0.45 * modeScore + 0.35 * contrastScore + 0.20 * inkBand).coerceIn(0.0, 1.0)

                Imgproc.Canny(roiGray, edges, CANNY_LO, CANNY_HI)
                val edge = edgeBandScore(Core.countNonZero(edges).toDouble() / (rows * cols).toDouble())

                Imgproc.adaptiveThreshold(roiGray, ink, 255.0, Imgproc.ADAPTIVE_THRESH_MEAN_C, Imgproc.THRESH_BINARY_INV, ADAPT_BLOCK, ADAPT_C)
                Core.reduce(ink, profileMat, 1, Core.REDUCE_SUM, CvType.CV_32S)
                val hSums = IntArray(rows)
                profileMat.get(0, 0, hSums)
                val hProfile = DoubleArray(rows) { hSums[it] / 255.0 }
                val colProfileMat = Mat()
                val vProfile = try {
                    Core.reduce(ink, colProfileMat, 0, Core.REDUCE_SUM, CvType.CV_32S)
                    val vSums = IntArray(cols)
                    colProfileMat.get(0, 0, vSums)
                    DoubleArray(cols) { vSums[it] / 255.0 }
                } finally {
                    colProfileMat.release()
                }
                val boxes = collectGlyphs(ink, labels, stats, centroids)
                val text = max(textStructureScore(hProfile, boxes.size), textStructureScore(vProfile, boxes.size))
                val coh = max(lineCoherenceAxis(boxes, cols, horizontal = true), lineCoherenceAxis(boxes, rows, horizontal = false))
                return Content(paper, text, edge, coh)
            } finally {
                profileMat.release(); centroids.release(); stats.release()
                labels.release(); ink.release(); edges.release(); roiGray.release()
            }
        } finally {
            transform?.release()
            srcPts.release(); dstPts.release(); rectColor.release(); rectGray.release()
        }
    }

    private fun collectGlyphs(ink: Mat, labels: Mat, stats: Mat, centroids: Mat): List<GlyphBox> {
        val count = Imgproc.connectedComponentsWithStats(ink, labels, stats, centroids, 8, CvType.CV_32S)
        if (count <= 1) return emptyList()
        val maxWidth = (ink.cols() * 0.5).toInt()
        val out = ArrayList<GlyphBox>()
        val row = IntArray(5)
        for (i in 1 until count) {
            stats.get(i, 0, row)
            val x = row[0]; val y = row[1]; val w = row[2]; val h = row[3]; val area = row[4]
            if (w < 2 || h < 2 || w > maxWidth) continue
            if (area < GLYPH_MIN_AREA || area > GLYPH_MAX_AREA || w > GLYPH_MAX_W || h > GLYPH_MAX_H) continue
            out.add(GlyphBox(x, y, w, h))
        }
        return out
    }

    private fun lineCoherenceAxis(boxes: List<GlyphBox>, spanDenom: Int, horizontal: Boolean): Double {
        if (boxes.size < LINE_MIN_GLYPHS || spanDenom <= 0) return 0.0
        val thick: (GlyphBox) -> Double = if (horizontal) ({ it.h.toDouble() }) else ({ it.w.toDouble() })
        val cross: (GlyphBox) -> Double = if (horizontal) ({ it.cy }) else ({ it.x + it.w / 2.0 })
        val alongStart: (GlyphBox) -> Double = if (horizontal) ({ it.x.toDouble() }) else ({ it.y.toDouble() })
        val alongEnd: (GlyphBox) -> Double = if (horizontal) ({ (it.x + it.w).toDouble() }) else ({ (it.y + it.h).toDouble() })

        val medianT = median(boxes.map(thick)).coerceAtLeast(1.0)
        val sorted = boxes.sortedBy(cross)
        val lines = ArrayList<MutableList<GlyphBox>>()
        var current = ArrayList<GlyphBox>()
        var sumCross = 0.0
        for (box in sorted) {
            val c = cross(box)
            val centre = if (current.isEmpty()) c else sumCross / current.size
            if (current.isNotEmpty() && abs(c - centre) > LINE_CENTRE_TOL * medianT) {
                lines.add(current); current = ArrayList(); sumCross = 0.0
            }
            current.add(box); sumCross += c
        }
        if (current.isNotEmpty()) lines.add(current)

        val scored = ArrayList<DoubleArray>()
        for (line in lines) {
            if (line.size < LINE_MIN_GLYPHS_PER_LINE) continue
            val thicks = line.map(thick)
            val meanT = thicks.average()
            if (meanT < 1.0) continue
            val hUni = (1.0 - (stdDev(thicks, meanT) / meanT) / LINE_HEIGHT_CV_MAX).coerceIn(0.0, 1.0)
            val centres = line.map(cross)
            val meanC = centres.average()
            val baseScore = (1.0 - (stdDev(centres, meanC) / meanT) / LINE_BASELINE_SPREAD_MAX).coerceIn(0.0, 1.0)
            val span = (line.maxOf(alongEnd) - line.minOf(alongStart)) / spanDenom
            val spanScore = ((span - LINE_SPAN_LO) / (LINE_SPAN_HI - LINE_SPAN_LO)).coerceIn(0.0, 1.0)
            val sc = 0.45 * hUni + 0.30 * baseScore + 0.25 * spanScore
            if (sc >= LINE_MIN_SCORE) scored.add(doubleArrayOf(sc, meanC, span))
        }
        if (scored.isEmpty()) return 0.0
        val best = scored.sortedByDescending { it[0] }.take(LINE_COUNT_TARGET)
        val spanMed = median(best.map { it[2] })
        if (best.size < LINE_MIN_ACCEPTED || spanMed < LINE_SPAN_PROOF_MIN) return 0.0
        val spacingScore = if (best.size >= 3) {
            val c = best.map { it[1] }.sorted()
            val gaps = (1 until c.size).map { c[it] - c[it - 1] }
            val mg = gaps.average()
            if (mg <= 1.0) 0.0 else (1.0 - stdDev(gaps, mg) / mg / LINE_SPACING_CV_MAX).coerceIn(0.0, 1.0)
        } else 0.2
        return ((best.size / LINE_COUNT_TARGET.toDouble()) * (0.72 * best.map { it[0] }.average() + 0.28 * spacingScore)).coerceIn(0.0, 1.0)
    }

    private fun textStructureScore(profile: DoubleArray, glyphs: Int): Double {
        val n = profile.size
        if (n < 16 || glyphs <= 0) return 0.0
        val mean = profile.average()
        if (mean <= 0.5) return 0.0
        var varSum = 0.0
        for (v in profile) varSum += sq(v - mean)
        val cvScore = (((sqrt(varSum / n) / mean) - CV_LO) / (CV_HI - CV_LO)).coerceIn(0.0, 1.0)
        var peaks = 0
        var lastPeak = -PEAK_SEPARATION
        for (i in 2 until n - 2) {
            val v = profile[i]
            if (v > mean * PEAK_RATIO && v >= profile[i - 1] && v >= profile[i + 1] &&
                v >= profile[i - 2] && v >= profile[i + 2] && i - lastPeak >= PEAK_SEPARATION
            ) {
                peaks++; lastPeak = i
            }
        }
        val peakScore = (peaks / PEAK_TARGET).coerceIn(0.0, 1.0)
        val bandScore = ((profile.count { it > mean * BAND_RATIO }.toDouble() / n - BAND_LO) / (BAND_HI - BAND_LO)).coerceIn(0.0, 1.0)
        val corrScore = ((maxAutocorrelation(profile, mean) - CORR_LO) / (CORR_HI - CORR_LO)).coerceIn(0.0, 1.0)
        val projection = (0.30 * cvScore + 0.25 * peakScore + 0.25 * bandScore + 0.20 * corrScore).coerceIn(0.0, 1.0)
        return ((glyphs / GLYPH_TARGET).coerceIn(0.0, 1.0) * (0.55 + 0.45 * projection)).coerceIn(0.0, 1.0)
    }

    private fun maxAutocorrelation(profile: DoubleArray, mean: Double): Double {
        val n = profile.size
        val maxLag = min(MAX_LAG, n / 3)
        if (maxLag < 3) return 0.0
        var best = 0.0
        for (lag in 3..maxLag) {
            var sxy = 0.0; var sxx = 0.0; var syy = 0.0
            for (i in 0 until n - lag) {
                val x = profile[i] - mean; val y = profile[i + lag] - mean
                sxy += x * y; sxx += x * x; syy += y * y
            }
            if (sxx > 1e-9 && syy > 1e-9) best = max(best, sxy / sqrt(sxx * syy))
        }
        return best
    }

    private fun edgeBandScore(frac: Double): Double = when {
        frac < EDGE_MIN_LO || frac > EDGE_MAX_HI -> 0.0
        frac < EDGE_MIN_HI -> (frac - EDGE_MIN_LO) / (EDGE_MIN_HI - EDGE_MIN_LO)
        frac <= EDGE_MAX_LO -> 1.0
        else -> (EDGE_MAX_HI - frac) / (EDGE_MAX_HI - EDGE_MAX_LO)
    }.coerceIn(0.0, 1.0)

    private fun median(values: List<Double>): Double {
        val s = values.sorted()
        val m = s.size / 2
        return if (s.size % 2 == 1) s[m] else (s[m - 1] + s[m]) / 2.0
    }

    private fun stdDev(values: List<Double>, mean: Double): Double =
        if (values.isEmpty()) 0.0 else sqrt(values.sumOf { sq(it - mean) } / values.size)

    private fun dist(a: Point, b: Point): Double = sqrt(sq((a.x - b.x).toDouble()) + sq((a.y - b.y).toDouble()))
    private fun sq(v: Double): Double = v * v

    private fun polygonArea(pts: List<Point>): Double {
        var sum = 0.0
        for (i in pts.indices) {
            val a = pts[i]; val b = pts[(i + 1) % pts.size]
            sum += a.x.toDouble() * b.y.toDouble() - b.x.toDouble() * a.y.toDouble()
        }
        return abs(sum) / 2.0
    }

    private fun interiorAngles(pts: List<Point>): List<Double> =
        pts.indices.map { i ->
            val p = pts[(i + 3) % 4]; val c = pts[i]; val n = pts[(i + 1) % 4]
            val v1x = (p.x - c.x).toDouble(); val v1y = (p.y - c.y).toDouble()
            val v2x = (n.x - c.x).toDouble(); val v2y = (n.y - c.y).toDouble()
            val n1 = sqrt(v1x * v1x + v1y * v1y); val n2 = sqrt(v2x * v2x + v2y * v2y)
            if (n1 <= 1e-9 || n2 <= 1e-9) 0.0 else Math.toDegrees(acos(((v1x * v2x + v1y * v2y) / (n1 * n2)).coerceIn(-1.0, 1.0)))
        }

    private fun isConvex(pts: List<Point>): Boolean {
        if (pts.size != 4) return false
        var pos = 0; var neg = 0
        for (i in 0..3) {
            val a = pts[i]; val b = pts[(i + 1) % 4]; val c = pts[(i + 2) % 4]
            val cr = (b.x - a.x).toDouble() * (c.y - b.y).toDouble() - (b.y - a.y).toDouble() * (c.x - b.x).toDouble()
            if (cr > 1e-6) pos++ else if (cr < -1e-6) neg++
        }
        return pos == 4 || neg == 4
    }

    private fun selfIntersects(pts: List<Point>): Boolean =
        segmentsIntersect(pts[0], pts[1], pts[2], pts[3]) || segmentsIntersect(pts[1], pts[2], pts[3], pts[0])

    private fun segmentsIntersect(a: Point, b: Point, c: Point, d: Point): Boolean {
        fun o(p: Point, q: Point, r: Point) = (q.x - p.x).toDouble() * (r.y - p.y).toDouble() - (q.y - p.y).toDouble() * (r.x - p.x).toDouble()
        val o1 = o(a, b, c); val o2 = o(a, b, d); val o3 = o(c, d, a); val o4 = o(c, d, b)
        return (o1 > 1e-9 && o2 < -1e-9 || o1 < -1e-9 && o2 > 1e-9) &&
            (o3 > 1e-9 && o4 < -1e-9 || o3 < -1e-9 && o4 > 1e-9)
    }

    private const val MIN_CORNER_DEG = 55.0
    private const val MAX_CORNER_DEG = 125.0
    private const val ANGLE_FALLOFF_DEG = 35.0
    private const val MIN_COV = 0.10
    private const val FULL_COV_LO = 0.20
    private const val FULL_COV_HI = 0.85
    private const val MAX_COV = 0.97
    private const val HIST_BINS = 32
    private const val PEAK_LO = 0.12
    private const val PEAK_HI = 0.45
    private const val INK_CONTRAST_LO = 0.35
    private const val INK_CONTRAST_HI = 0.75
    private const val INK_FRAC_MID = 0.08
    private const val INK_FRAC_TOL = 0.16
    private const val CANNY_LO = 50.0
    private const val CANNY_HI = 150.0
    private const val ADAPT_BLOCK = 25
    private const val ADAPT_C = 10.0
    private const val GLYPH_MIN_AREA = 4
    private const val GLYPH_MAX_AREA = 600
    private const val GLYPH_MAX_W = 60
    private const val GLYPH_MAX_H = 45
    private const val GLYPH_TARGET = 50.0
    private const val LINE_MIN_GLYPHS = 8
    private const val LINE_MIN_GLYPHS_PER_LINE = 3
    private const val LINE_HEIGHT_CV_MAX = 0.55
    private const val LINE_BASELINE_SPREAD_MAX = 0.45
    private const val LINE_SPAN_LO = 0.20
    private const val LINE_SPAN_HI = 0.75
    private const val LINE_MIN_SCORE = 0.55
    private const val LINE_MIN_ACCEPTED = 3
    private const val LINE_SPAN_PROOF_MIN = 0.45
    private const val LINE_COUNT_TARGET = 5
    private const val LINE_CENTRE_TOL = 0.55
    private const val LINE_SPACING_CV_MAX = 0.90
    private const val CV_LO = 0.35
    private const val CV_HI = 0.95
    private const val PEAK_RATIO = 1.6
    private const val PEAK_SEPARATION = 3
    private const val PEAK_TARGET = 8.0
    private const val BAND_RATIO = 1.25
    private const val BAND_LO = 0.12
    private const val BAND_HI = 0.37
    private const val MAX_LAG = 48
    private const val CORR_LO = 0.25
    private const val CORR_HI = 0.60
    private const val EDGE_MIN_LO = 0.005
    private const val EDGE_MIN_HI = 0.030
    /**
     * Returns true when `>= 2` corners of [quad] lie within [marginFrac] of the frame border
     * (indicating the document edge is clipped by the camera frame so auto-capture should wait).
     */
    internal fun isQuadClippedAtBorder(
        quad: Quad,
        width: Int,
        height: Int,
        marginFrac: Float = 0.015f
    ): Boolean {
        if (width <= 0 || height <= 0) return false
        val mx = width * marginFrac
        val my = height * marginFrac
        var borderCorners = 0
        for (p in quad.points) {
            if (p.x <= mx || p.x >= width - mx || p.y <= my || p.y >= height - my) {
                borderCorners++
            }
        }
        return borderCorners >= 2
    }

    private const val EDGE_MAX_LO = 0.160
    private const val EDGE_MAX_HI = 0.350
}
