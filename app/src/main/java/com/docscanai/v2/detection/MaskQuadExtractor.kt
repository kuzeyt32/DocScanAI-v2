/*
 * Apache-2.0 clean-room mask-to-quad extractor for DocScan AI v2.
 * Replaces FairScan's GPL-3.0 ContourOrientation extractor for future Play Store builds.
 */
package com.docscanai.v2.detection

import com.docscanai.v2.data.PageSagitta
import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import com.docscanai.v2.detection.QuadGeometry.Vec2
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point as CvPoint
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Clean-room Apache-2.0 probability-mask-to-quad extractor combining:
 *  1. Morphological open/close cleanup on the primary connected component.
 *  2. Greedy minimum-area circumscribing quadrilateral (MEQ) for curved book enclosure.
 *  3. Multi-epsilon convex hull RDP seeds + IRLS Huber TLS refit with outward bow shift.
 *  4. Asymmetric Soft-Mask Coverage-IoU arbitration (`fnPenalty = 1.6`).
 */
object MaskQuadExtractor {

    private val CAPTURE_THRESHOLDS = doubleArrayOf(0.50, 0.70, 0.80, 0.90)
    private val LIVE_THRESHOLDS = doubleArrayOf(0.50, 0.75)
    private const val MIN_AREA_RATIO = 0.02
    private const val BOUNDS_MARGIN_FRAC = 0.12
    private const val SCORE_MAX_EDGE = 256
    private const val FN_PENALTY = 1.6

    data class ExtractedQuad(
        val quad: Quad,
        val maskScore: Double,
        val outsideMean: Double,
        val sagitta: PageSagitta = PageSagitta.ZERO
    )

    fun extract(
        probs: FloatArray,
        mw: Int,
        mh: Int,
        origW: Int,
        origH: Int,
        fastLive: Boolean = false
    ): ExtractedQuad? {
        if (mw < 4 || mh < 4 || origW < 4 || origH < 4) return null
        val count = mw * mh
        if (probs.size < count) return null

        val probBytes = ByteArray(count) { i ->
            val v = probs[i]
            val p = if (v.isFinite()) v.coerceIn(0f, 1f) else 0f
            (p * 255f).roundToInt().coerceIn(0, 255).toByte()
        }

        var probU8: Mat? = null
        var probSmooth: Mat? = null
        var kOpen: Mat? = null
        var kClose: Mat? = null
        var binU8: Mat? = null
        var cleaned: Mat? = null
        var scratchPoly: Mat? = null
        val scoreW = if (mw > SCORE_MAX_EDGE) SCORE_MAX_EDGE else mw
        val scoreH = if (mh > SCORE_MAX_EDGE) SCORE_MAX_EDGE else mh
        val scoreSx = scoreW.toDouble() / mw.toDouble()
        val scoreSy = scoreH.toDouble() / mh.toDouble()
        val scratchMask = ByteArray(scoreW * scoreH)
        var bestInsideMean = 0.0
        var bestOutsideMean = 0.0
        try {
            val pU8 = Mat(mh, mw, CvType.CV_8UC1).also { probU8 = it }
            val pSmooth = Mat().also { probSmooth = it }
            val ko = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(if (mw >= 512) 5.0 else 3.0, if (mw >= 512) 5.0 else 3.0)).also { kOpen = it }
            val kc = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0)).also { kClose = it }
            val bU8 = Mat().also { binU8 = it }
            val cln = Mat().also { cleaned = it }
            val scoreProbs: FloatArray = if (scoreW != mw || scoreH != mh) {
                val fullProbMat = Mat(mh, mw, CvType.CV_32FC1)
                val scoreProbsMat = Mat()
                try {
                    fullProbMat.put(0, 0, probs)
                    Imgproc.resize(fullProbMat, scoreProbsMat, Size(scoreW.toDouble(), scoreH.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                    FloatArray(scoreW * scoreH).also { scoreProbsMat.get(0, 0, it) }
                } finally {
                    fullProbMat.release()
                    scoreProbsMat.release()
                }
            } else {
                probs
            }
            val sPoly = Mat(scoreH, scoreW, CvType.CV_8UC1).also { scratchPoly = it }

            pU8.put(0, 0, probBytes)
            Imgproc.GaussianBlur(pU8, pSmooth, Size(3.0, 3.0), 0.0)

            var bestQuadMask: Array<Vec2>? = null
            var bestContourMask: Array<Vec2>? = null
            var bestScore = 0.0

            val thresholds = if (fastLive) LIVE_THRESHOLDS else CAPTURE_THRESHOLDS
            for (thr in thresholds) {
                Imgproc.threshold(pSmooth, bU8, thr * 255.0, 255.0, Imgproc.THRESH_BINARY)
                Imgproc.morphologyEx(bU8, cln, Imgproc.MORPH_OPEN, ko)
                Imgproc.morphologyEx(cln, cln, Imgproc.MORPH_CLOSE, kc)
                val contour = biggestContour(cln) ?: continue
                val hull = convexHullPoints(contour) ?: continue

                val candidates = ArrayList<Array<Vec2>>(4)
                val meq = QuadGeometry.greedyCircumscribingQuad(hull)
                if (meq != null) {
                    candidates.add(meq)
                    if (!fastLive) {
                        QuadGeometry.refitQuadHuberOuter(contour, meq, borderW = mw, borderH = mh)
                            ?.let { candidates.add(it) }
                    }
                }
                hullApproxQuad(hull)?.let { seed ->
                    candidates.add(seed)
                    if (!fastLive) {
                        QuadGeometry.refitQuadHuberOuter(contour, seed, borderW = mw, borderH = mh)
                            ?.let { candidates.add(it) }
                    }
                }

                for (cand in candidates) {
                    val clamped = clampNearBounds(cand, mw, mh, BOUNDS_MARGIN_FRAC) ?: continue
                    val ordered = QuadGeometry.orderQuadCw(clamped)
                    if (!QuadGeometry.isConvexQuad(ordered)) continue
                    fillScratchMask(ordered, scoreSx, scoreSy, sPoly, scratchMask)
                    val score = QuadGeometry.asymmetricSoftIou(scratchMask, scoreProbs, MIN_AREA_RATIO, FN_PENALTY)
                    if (score > bestScore) {
                        bestScore = score
                        bestQuadMask = ordered
                        bestContourMask = contour
                        val stats = maskStatsFromBuffer(scratchMask, scoreProbs)
                        bestInsideMean = stats.first
                        bestOutsideMean = stats.second
                    }
                }
            }

            if (bestQuadMask == null) {
                Imgproc.threshold(pSmooth, bU8, 0.50 * 255.0, 255.0, Imgproc.THRESH_BINARY)
                Imgproc.morphologyEx(bU8, cln, Imgproc.MORPH_OPEN, ko)
                Imgproc.morphologyEx(cln, cln, Imgproc.MORPH_CLOSE, kc)
                val contour = biggestContour(cln)
                if (contour != null && contour.size >= 3) {
                    bestQuadMask = minAreaRectClamped(contour, mw, mh)
                    bestContourMask = contour
                }
            }

            val finalMask = bestQuadMask?.let { clampNearBounds(it, mw, mh, BOUNDS_MARGIN_FRAC) } ?: return null
            val orderedMask = QuadGeometry.orderQuadCw(finalMask)

            val scaleX = origW.toDouble() / mw.toDouble()
            val scaleY = origH.toDouble() / mh.toDouble()
            val maxOx = (origW - 1).toDouble()
            val maxOy = (origH - 1).toDouble()
            // Positive anisotropic scaling preserves CW order so vertex indices stay aligned with sagitta.
            val origPts = Array(4) { i ->
                Vec2(
                    ((orderedMask[i].x + 0.5) * scaleX - 0.5).coerceIn(0.0, maxOx),
                    ((orderedMask[i].y + 0.5) * scaleY - 0.5).coerceIn(0.0, maxOy)
                )
            }
            if (QuadGeometry.polygonArea(origPts) < MIN_AREA_RATIO * origW.toDouble() * origH.toDouble() ||
                !QuadGeometry.isConvexQuad(origPts)
            ) {
                return null
            }

            val sagitta = bestContourMask?.let { computeSagitta(it, orderedMask, computeCurve = !fastLive) } ?: PageSagitta.ZERO

            val (insideMean, outsideMean) = if (bestInsideMean > 0.0) {
                bestInsideMean to bestOutsideMean
            } else {
                fillScratchMask(orderedMask, scoreSx, scoreSy, sPoly, scratchMask)
                maskStatsFromBuffer(scratchMask, scoreProbs)
            }
            return ExtractedQuad(
                quad = Quad(
                    topLeft = Point(origPts[0].x.toFloat(), origPts[0].y.toFloat()),
                    topRight = Point(origPts[1].x.toFloat(), origPts[1].y.toFloat()),
                    bottomRight = Point(origPts[2].x.toFloat(), origPts[2].y.toFloat()),
                    bottomLeft = Point(origPts[3].x.toFloat(), origPts[3].y.toFloat())
                ),
                maskScore = insideMean,
                outsideMean = outsideMean,
                sagitta = sagitta
            )
        } finally {
            scratchPoly?.release()
            probU8?.release()
            probSmooth?.release()
            kOpen?.release()
            kClose?.release()
            binU8?.release()
            cleaned?.release()
        }
    }

    private fun biggestContour(binU8: Mat): Array<Vec2>? {
        val padded = Mat()
        val hierarchy = Mat()
        val contours = ArrayList<MatOfPoint>()
        return try {
            Core.copyMakeBorder(binU8, padded, 1, 1, 1, 1, Core.BORDER_CONSTANT, Scalar(0.0))
            Imgproc.findContours(padded, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_NONE)
            var best: MatOfPoint? = null
            var bestArea = -1.0
            for (c in contours) {
                val a = abs(Imgproc.contourArea(c))
                if (a > bestArea) {
                    bestArea = a
                    best = c
                }
            }
            val pts = best?.toArray() ?: return null
            if (pts.isEmpty()) null else Array(pts.size) { i -> Vec2(pts[i].x - 1.0, pts[i].y - 1.0) }
        } finally {
            padded.release()
            hierarchy.release()
            contours.forEach { it.release() }
        }
    }

    private fun convexHullPoints(contour: Array<Vec2>): Array<Vec2>? {
        val ptsMat = MatOfPoint(*Array(contour.size) { i -> CvPoint(contour[i].x, contour[i].y) })
        val hullIdx = MatOfInt()
        val hull2f = MatOfPoint2f()
        val approx = MatOfPoint2f()
        return try {
            Imgproc.convexHull(ptsMat, hullIdx)
            val idx = hullIdx.toArray()
            if (idx.size < 4) return null
            val rawHull = Array(idx.size) { i -> CvPoint(contour[idx[i]].x, contour[idx[i]].y) }
            hull2f.fromArray(*rawHull)
            val peri = Imgproc.arcLength(hull2f, true)
            if (peri <= 1e-6) return null
            Imgproc.approxPolyDP(hull2f, approx, 0.004 * peri, true)
            val simp = approx.toArray()
            if (simp.size >= 4) Array(simp.size) { i -> Vec2(simp[i].x, simp[i].y) }
            else Array(rawHull.size) { i -> Vec2(rawHull[i].x, rawHull[i].y) }
        } finally {
            approx.release()
            hull2f.release()
            hullIdx.release()
            ptsMat.release()
        }
    }

    private fun hullApproxQuad(hull: Array<Vec2>): Array<Vec2>? {
        if (hull.size < 4) return null
        val h2f = MatOfPoint2f(*Array(hull.size) { i -> CvPoint(hull[i].x, hull[i].y) })
        val approx = MatOfPoint2f()
        return try {
            val peri = Imgproc.arcLength(h2f, true)
            if (peri <= 1e-6) return null
            for (eps in doubleArrayOf(0.015, 0.03, 0.05, 0.08)) {
                Imgproc.approxPolyDP(h2f, approx, eps * peri, true)
                val pts = approx.toArray()
                if (pts.size == 4) return Array(4) { i -> Vec2(pts[i].x, pts[i].y) }
            }
            null
        } finally {
            approx.release()
            h2f.release()
        }
    }

    private fun minAreaRectClamped(contour: Array<Vec2>, mw: Int, mh: Int): Array<Vec2>? {
        val mat = MatOfPoint2f(*Array(contour.size) { i -> CvPoint(contour[i].x, contour[i].y) })
        return try {
            val box = arrayOfNulls<CvPoint>(4)
            Imgproc.minAreaRect(mat).points(box)
            val maxX = (mw - 1).toDouble()
            val maxY = (mh - 1).toDouble()
            Array(4) { i ->
                val p = box[i] ?: return null
                Vec2(p.x.coerceIn(0.0, maxX), p.y.coerceIn(0.0, maxY))
            }
        } finally {
            mat.release()
        }
    }

    private fun clampNearBounds(pts: Array<Vec2>, mw: Int, mh: Int, marginFrac: Double): Array<Vec2>? {
        val mx = marginFrac * mw
        val my = marginFrac * mh
        val maxX = (mw - 1).toDouble()
        val maxY = (mh - 1).toDouble()
        return Array(pts.size) { i ->
            val p = pts[i]
            if (!p.x.isFinite() || !p.y.isFinite()) return null
            if (p.x < -mx || p.x > mw + mx || p.y < -my || p.y > mh + my) return null
            Vec2(p.x.coerceIn(0.0, maxX), p.y.coerceIn(0.0, maxY))
        }
    }

    private fun fillScratchMask(
        quad: Array<Vec2>,
        sx: Double,
        sy: Double,
        poly: Mat,
        outMask: ByteArray
    ) {
        poly.setTo(Scalar(0.0))
        val maxPx = (poly.cols() - 1).coerceAtLeast(0)
        val maxPy = (poly.rows() - 1).coerceAtLeast(0)
        val mop = MatOfPoint(*Array(4) { i ->
            CvPoint(
                ((quad[i].x + 0.5) * sx - 0.5).roundToInt().coerceIn(0, maxPx).toDouble(),
                ((quad[i].y + 0.5) * sy - 0.5).roundToInt().coerceIn(0, maxPy).toDouble()
            )
        })
        try {
            Imgproc.fillPoly(poly, listOf(mop), Scalar(1.0))
            poly.get(0, 0, outMask)
        } finally {
            mop.release()
        }
    }

    private fun maskStatsFromBuffer(mask: ByteArray, probs: FloatArray): Pair<Double, Double> {
        var inSum = 0.0
        var inCnt = 0
        var outSum = 0.0
        var outCnt = 0
        for (i in mask.indices) {
            val v = probs[i]
            val p = if (v.isFinite()) v.coerceIn(0f, 1f).toDouble() else 0.0
            if (mask[i].toInt() != 0) {
                inSum += p; inCnt++
            } else {
                outSum += p; outCnt++
            }
        }
        return (if (inCnt > 0) inSum / inCnt else 0.0) to (if (outCnt > 0) outSum / outCnt else 0.0)
    }

    private fun computeSagitta(
        contour: Array<Vec2>,
        quadCw: Array<Vec2>,
        computeCurve: Boolean
    ): PageSagitta {
        if (contour.size < 4 || quadCw.size != 4) return PageSagitta.ZERO
        val srcM = MatOfPoint2f(*Array(4) { i -> CvPoint(quadCw[i].x, quadCw[i].y) })
        val dstM = MatOfPoint2f(CvPoint(0.0, 0.0), CvPoint(1.0, 0.0), CvPoint(1.0, 1.0), CvPoint(0.0, 1.0))
        var hMat: Mat? = null
        return try {
            val hTransform = Imgproc.getPerspectiveTransform(srcM, dstM)
            hMat = hTransform
            val h = DoubleArray(9)
            hTransform.get(0, 0, h)
            val uArr = if (computeCurve) DoubleArray(contour.size) else null
            val vArr = if (computeCurve) DoubleArray(contour.size) else null
            var validCount = 0
            var minU = 0.0; var maxU = 1.0; var minV = 0.0; var maxV = 1.0
            for (p in contour) {
                val w = h[6] * p.x + h[7] * p.y + h[8]
                if (!w.isFinite() || abs(w) < 1e-9) continue
                val u = (h[0] * p.x + h[1] * p.y + h[2]) / w
                val v = (h[3] * p.x + h[4] * p.y + h[5]) / w
                if (!u.isFinite() || !v.isFinite()) continue
                if (u < minU) minU = u
                if (u > maxU) maxU = u
                if (v < minV) minV = v
                if (v > maxV) maxV = v
                if (uArr != null && vArr != null) {
                    uArr[validCount] = u
                    vArr[validCount] = v
                    validCount++
                }
            }
            val curve = if (uArr != null && vArr != null && validCount >= 32) {
                val uTrim = if (validCount == uArr.size) uArr else uArr.copyOf(validCount)
                val vTrim = if (validCount == vArr.size) vArr else vArr.copyOf(validCount)
                com.docscanai.v2.imaging.CoonsBoundaryDewarp.extractBoundaryCurve(uTrim, vTrim)
            } else {
                null
            }
            PageSagitta(
                left = max(0.0, -minU).coerceAtMost(0.18),
                right = max(0.0, maxU - 1.0).coerceAtMost(0.18),
                top = max(0.0, -minV).coerceAtMost(0.18),
                bottom = max(0.0, maxV - 1.0).coerceAtMost(0.18),
                boundaryCurve = curve
            )
        } catch (_: Throwable) {
            PageSagitta.ZERO
        } finally {
            hMat?.release(); srcM.release(); dstM.release()
        }
    }
}
