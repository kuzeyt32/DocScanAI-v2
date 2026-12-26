/*
 * Copyright 2025 Pierre-Yves Nicolas (upstream FairScan ContourOrientation algorithm)
 * Adapted for DocScan AI v2 under the GNU General Public License v3.0 (GPL-3.0).
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the
 * GNU General Public License as published by the Free Software Foundation, either version 3 of
 * the License, or (at your option) any later version. See assets/licenses/FAIRSCAN_GPL3_LICENSE.txt.
 */
package com.docscanai.v2.detection

import com.docscanai.v2.data.PageSagitta
import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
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
 * Faithful Kotlin + OpenCV port of FairScan's `Mode.CAPTURE` multi-threshold
 * `ContourOrientation` probability-mask-to-quad extractor.
 *
 * Pure-geometry functions (`orderQuadCw`, `isConvexQuad`, `polygonArea`,
 * `findQuadFromContourOrientation`, `fitLine`, `intersectLines`) are exposed as `internal` so
 * JVM unit tests can exercise them directly without loading native OpenCV.
 */
object FairScanMaskQuadExtractor {

    private val CAPTURE_THRESHOLDS = doubleArrayOf(0.50, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
    private val LIVE_THRESHOLDS = doubleArrayOf(0.50, 0.70, 0.80, 0.85, 0.90)
    private const val MIN_AREA_RATIO = 0.02
    private const val BOUNDS_MARGIN_FRAC = 0.03

    data class ExtractedQuad(
        val quad: Quad,
        val maskScore: Double,
        val outsideMean: Double,
        val sagitta: PageSagitta = PageSagitta.ZERO
    )

    internal data class Vec2(val x: Double, val y: Double)
    internal data class Line2D(val point: Vec2, val dir: Vec2)
    private data class Segment(val start: Int, val end: Int, val angle: Double, val length: Double)

    /**
     * Extracts the best convex 4-corner quad from a flattened probability map `[mh * mw]` in
     * `[0, 1]` and scales it to `(origW, origH)` pixel coordinates.
     */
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

        val probBytes = ByteArray(count)
        for (i in 0 until count) {
            val v = probs[i]
            val p = if (v.isFinite()) v.coerceIn(0f, 1f) else 0f
            probBytes[i] = (p * 255f).roundToInt().coerceIn(0, 255).toByte()
        }

        val probU8 = Mat(mh, mw, CvType.CV_8UC1)
        val probSmooth = Mat()
        val kClose = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0))
        val binU8 = Mat()
        val closed = Mat()
        try {
            var totalProb = 0.0
            for (i in 0 until count) {
                val v = probs[i]
                if (v.isFinite()) totalProb += v.coerceIn(0f, 1f).toDouble()
            }

            probU8.put(0, 0, probBytes)
            Imgproc.GaussianBlur(probU8, probSmooth, Size(3.0, 3.0), 0.0)

            val scaleX = origW.toDouble() / mw.toDouble()
            val scaleY = origH.toDouble() / mh.toDouble()

            var bestQuadMask: Array<Vec2>? = null
            var bestContourMask: Array<Vec2>? = null
            var bestScore = 0.0

            val thresholds = if (fastLive) LIVE_THRESHOLDS else CAPTURE_THRESHOLDS
            for (thr in thresholds) {
                Imgproc.threshold(probSmooth, binU8, thr * 255.0, 255.0, Imgproc.THRESH_BINARY)
                Imgproc.morphologyEx(binU8, closed, Imgproc.MORPH_CLOSE, kClose)
                val contour = biggestContour(closed) ?: continue

                val scaledContour = Array(contour.size) { idx ->
                    Vec2(contour[idx].x * scaleX, contour[idx].y * scaleY)
                }

                val candidates = ArrayList<Array<Vec2>>(3)
                findQuadFromContourOrientation(
                    scaledContour,
                    maxAngleVarRad = Math.toRadians(5.0),
                    mergeAngleRad = Math.toRadians(7.0)
                )?.let { qOrig ->
                    candidates.add(Array(4) { idx -> Vec2(qOrig[idx].x / scaleX, qOrig[idx].y / scaleY) })
                }
                findQuadFromContourOrientation(
                    scaledContour,
                    maxAngleVarRad = Math.toRadians(10.0),
                    mergeAngleRad = Math.toRadians(14.0)
                )?.let { qCurved ->
                    candidates.add(Array(4) { idx -> Vec2(qCurved[idx].x / scaleX, qCurved[idx].y / scaleY) })
                }
                convexHullApproxQuad(contour)?.let { candidates.add(it) }

                for (qMask in candidates) {
                    val clamped = clampNearBounds(qMask, mw, mh, BOUNDS_MARGIN_FRAC) ?: continue
                    val ordered = orderQuadCw(clamped)
                    if (!isConvexQuad(ordered)) continue
                    val score = softIouAgainstProbMap(ordered, probs, totalProb, mw, mh, MIN_AREA_RATIO)
                    if (score > bestScore) {
                        bestScore = score
                        bestQuadMask = ordered
                        bestContourMask = contour
                    }
                }
            }

            if (bestQuadMask == null) {
                val contour = biggestContour(probU8)
                if (contour != null && contour.size >= 3) {
                    bestQuadMask = minAreaRectClamped(contour, mw, mh)
                    bestContourMask = contour
                }
            }

            val finalMask = bestQuadMask?.let { clampNearBounds(it, mw, mh, BOUNDS_MARGIN_FRAC) } ?: return null
            val sagitta = bestContourMask?.let { computeSagitta(it, orderQuadCw(finalMask)) } ?: PageSagitta.ZERO

            val origPts = orderQuadCw(Array(4) { idx ->
                Vec2(finalMask[idx].x * scaleX, finalMask[idx].y * scaleY)
            })
            val area = polygonArea(origPts)
            if (area < MIN_AREA_RATIO * origW.toDouble() * origH.toDouble() || !isConvexQuad(origPts)) {
                return null
            }

            val (insideMean, outsideMean) = computeMaskInsideOutsideStats(finalMask, probs, mw, mh)
            val quad = Quad(
                topLeft = Point(origPts[0].x.toFloat(), origPts[0].y.toFloat()),
                topRight = Point(origPts[1].x.toFloat(), origPts[1].y.toFloat()),
                bottomRight = Point(origPts[2].x.toFloat(), origPts[2].y.toFloat()),
                bottomLeft = Point(origPts[3].x.toFloat(), origPts[3].y.toFloat())
            )
            return ExtractedQuad(quad = quad, maskScore = insideMean, outsideMean = outsideMean, sagitta = sagitta)
        } finally {
            probU8.release()
            probSmooth.release()
            kClose.release()
            binU8.release()
            closed.release()
        }
    }

    /**
     * Extracts the largest external contour directly from the binary mask with a 1-pixel zero
     * border so frame-touching pages stay cleanly closed (no Canny reflection break).
     */
    private fun biggestContour(srcU8: Mat): Array<Vec2>? {
        val bw = Mat()
        val k = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(3.0, 3.0))
        val closed = Mat()
        val opened = Mat()
        val blurred = Mat()
        val smoothedBw = Mat()
        val padded = Mat()
        val hierarchy = Mat()
        val contours = ArrayList<MatOfPoint>()
        return try {
            Imgproc.threshold(srcU8, bw, 128.0, 255.0, Imgproc.THRESH_BINARY)
            Imgproc.morphologyEx(bw, closed, Imgproc.MORPH_CLOSE, k)
            Imgproc.morphologyEx(closed, opened, Imgproc.MORPH_OPEN, k)
            Imgproc.GaussianBlur(opened, blurred, Size(3.0, 3.0), 0.0)
            Imgproc.threshold(blurred, smoothedBw, 128.0, 255.0, Imgproc.THRESH_BINARY)
            Core.copyMakeBorder(smoothedBw, padded, 1, 1, 1, 1, Core.BORDER_CONSTANT, Scalar(0.0))
            Imgproc.findContours(padded, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_NONE)
            if (contours.isEmpty()) return null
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
            bw.release()
            k.release()
            closed.release()
            opened.release()
            blurred.release()
            smoothedBw.release()
            padded.release()
            hierarchy.release()
            for (c in contours) c.release()
        }
    }

    private fun minAreaRectClamped(polygon: Array<Vec2>, mw: Int, mh: Int): Array<Vec2>? {
        if (polygon.size < 3) return null
        val mat = MatOfPoint2f(*Array(polygon.size) { i -> CvPoint(polygon[i].x, polygon[i].y) })
        return try {
            val rect = Imgproc.minAreaRect(mat)
            val box = arrayOfNulls<CvPoint>(4)
            rect.points(box)
            val maxX = (mw - 1).toDouble().coerceAtLeast(0.0)
            val maxY = (mh - 1).toDouble().coerceAtLeast(0.0)
            Array(4) { i ->
                val p = box[i] ?: return null
                Vec2(p.x.coerceIn(0.0, maxX), p.y.coerceIn(0.0, maxY))
            }
        } finally {
            mat.release()
        }
    }

    private fun rasterizeMask(quadMask: Array<Vec2>, mw: Int, mh: Int): ByteArray {
        val poly = Mat(mh, mw, CvType.CV_8UC1, Scalar(0.0))
        val mop = MatOfPoint(
            *Array(4) { i -> CvPoint(quadMask[i].x.roundToInt().toDouble(), quadMask[i].y.roundToInt().toDouble()) }
        )
        return try {
            Imgproc.fillPoly(poly, listOf(mop), Scalar(1.0))
            val out = ByteArray(mw * mh)
            poly.get(0, 0, out)
            out
        } finally {
            mop.release()
            poly.release()
        }
    }

    private fun softIouAgainstProbMap(
        quadMask: Array<Vec2>,
        probs: FloatArray,
        totalProb: Double,
        mw: Int,
        mh: Int,
        minAreaRatio: Double
    ): Double {
        val mask = rasterizeMask(quadMask, mw, mh)
        return softIouScore(mask, probs, totalProb, minAreaRatio)
    }

    internal fun softIouScore(
        mask: ByteArray,
        probs: FloatArray,
        totalProb: Double,
        minAreaRatio: Double
    ): Double {
        if (mask.isEmpty() || probs.size < mask.size) return 0.0
        var tp = 0.0
        var fp = 0.0
        var insideCount = 0
        for (i in mask.indices) {
            if (mask[i].toInt() != 0) {
                val raw = probs[i]
                val p = if (raw.isFinite()) raw.coerceIn(0f, 1f).toDouble() else 0.0
                tp += p
                fp += 1.0 - p
                insideCount++
            }
        }
        if (insideCount == 0) return 0.0
        val areaRatio = insideCount.toDouble() / mask.size.toDouble()
        if (areaRatio < minAreaRatio) return 0.0
        val denom = totalProb + fp
        return if (denom <= 1e-6) 0.0 else tp / denom
    }

    private fun convexHullApproxQuad(contourMask: Array<Vec2>): Array<Vec2>? {
        if (contourMask.size < 4) return null
        val ptsMat = MatOfPoint(
            *Array(contourMask.size) { i ->
                CvPoint(contourMask[i].x, contourMask[i].y)
            }
        )
        val hullIdx = MatOfInt()
        val hull2f = MatOfPoint2f()
        val approx = MatOfPoint2f()
        return try {
            Imgproc.convexHull(ptsMat, hullIdx)
            val indices = hullIdx.toArray()
            if (indices.size < 4) return null
            val hullPts = Array(indices.size) { i ->
                val src = contourMask[indices[i]]
                CvPoint(src.x, src.y)
            }
            hull2f.fromArray(*hullPts)
            val peri = Imgproc.arcLength(hull2f, true)
            if (peri <= 1e-6) return null
            val epsilons = doubleArrayOf(0.02, 0.03, 0.04, 0.05, 0.07, 0.09, 0.12)
            for (eps in epsilons) {
                Imgproc.approxPolyDP(hull2f, approx, eps * peri, true)
                val pts = approx.toArray()
                if (pts.size == 4) {
                    return Array(4) { i -> Vec2(pts[i].x, pts[i].y) }
                }
            }
            null
        } finally {
            approx.release()
            hull2f.release()
            hullIdx.release()
            ptsMat.release()
        }
    }

    private fun computeSagitta(contour: Array<Vec2>, quadCw: Array<Vec2>): PageSagitta {
        if (contour.size < 4 || quadCw.size != 4) return PageSagitta.ZERO
        val srcM = MatOfPoint2f(*Array(4) { i -> CvPoint(quadCw[i].x, quadCw[i].y) })
        val dstM = MatOfPoint2f(CvPoint(0.0, 0.0), CvPoint(1.0, 0.0), CvPoint(1.0, 1.0), CvPoint(0.0, 1.0))
        val hMat = Imgproc.getPerspectiveTransform(srcM, dstM)
        return try {
            val h = DoubleArray(9)
            hMat.get(0, 0, h)
            var minU = 0.0
            var maxU = 1.0
            var minV = 0.0
            var maxV = 1.0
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
            }
            PageSagitta(
                left = max(0.0, -minU).coerceAtMost(0.18),
                right = max(0.0, maxU - 1.0).coerceAtMost(0.18),
                top = max(0.0, -minV).coerceAtMost(0.18),
                bottom = max(0.0, maxV - 1.0).coerceAtMost(0.18)
            )
        } catch (_: Throwable) {
            PageSagitta.ZERO
        } finally {
            hMat.release()
            srcM.release()
            dstM.release()
        }
    }

    private fun computeMaskInsideOutsideStats(
        quadMask: Array<Vec2>,
        probs: FloatArray,
        mw: Int,
        mh: Int
    ): Pair<Double, Double> {
        val mask = rasterizeMask(quadMask, mw, mh)
        var inSum = 0.0
        var inCnt = 0
        var outSum = 0.0
        var outCnt = 0
        for (i in mask.indices) {
            val raw = probs[i]
            val p = if (raw.isFinite()) raw.coerceIn(0f, 1f).toDouble() else 0.0
            if (mask[i].toInt() != 0) {
                inSum += p
                inCnt++
            } else {
                outSum += p
                outCnt++
            }
        }
        val inMean = if (inCnt > 0) inSum / inCnt else 0.0
        val outMean = if (outCnt > 0) outSum / outCnt else 0.0
        return inMean to outMean
    }

    /**
     * Rejects quads with non-finite points or corners far outside `[0..mw, 0..mh]`, and clamps
     * minor extrapolated overhangs (up to [marginFrac]) cleanly onto the mask frame.
     */
    private fun clampNearBounds(pts: Array<Vec2>, mw: Int, mh: Int, marginFrac: Double): Array<Vec2>? {
        val marginX = marginFrac * mw
        val marginY = marginFrac * mh
        val maxX = (mw - 1).toDouble().coerceAtLeast(0.0)
        val maxY = (mh - 1).toDouble().coerceAtLeast(0.0)
        return Array(pts.size) { i ->
            val p = pts[i]
            if (!p.x.isFinite() || !p.y.isFinite()) return null
            if (p.x < -marginX || p.x > mw + marginX || p.y < -marginY || p.y > mh + marginY) return null
            Vec2(p.x.coerceIn(0.0, maxX), p.y.coerceIn(0.0, maxY))
        }
    }

    /**
     * One bounded Newton step along the FP32 probability gradient to shift integer mask contour
     * points onto the continuous `probs(x, y) == targetProb` isocontour.
     */
    internal fun refineContourSubpixel(
        contour: Array<Vec2>,
        probs: FloatArray,
        mw: Int,
        mh: Int,
        targetProb: Double
    ): Array<Vec2> {
        if (mw < 3 || mh < 3 || probs.size < mw * mh) return contour
        return Array(contour.size) { i ->
            val p = contour[i]
            val ix = p.x.roundToInt()
            val iy = p.y.roundToInt()
            if (ix <= 0 || ix >= mw - 1 || iy <= 0 || iy >= mh - 1) {
                p
            } else {
                val c = probs[iy * mw + ix]
                val l = probs[iy * mw + (ix - 1)]
                val r = probs[iy * mw + (ix + 1)]
                val u = probs[(iy - 1) * mw + ix]
                val d = probs[(iy + 1) * mw + ix]
                if (!c.isFinite() || !l.isFinite() || !r.isFinite() || !u.isFinite() || !d.isFinite()) {
                    p
                } else {
                    val gx = (r - l) * 0.5
                    val gy = (d - u) * 0.5
                    val g2 = gx * gx + gy * gy
                    if (g2 > 1e-4) {
                        val step = ((targetProb - c) / g2).coerceIn(-0.75, 0.75)
                        Vec2(
                            (p.x + step * gx).coerceIn(0.0, (mw - 1).toDouble()),
                            (p.y + step * gy).coerceIn(0.0, (mh - 1).toDouble())
                        )
                    } else {
                        p
                    }
                }
            }
        }
    }

    // --- Pure Kotlin Geometry Helpers (JVM Unit-Testable) ------------------------------------

    internal fun findQuadFromContourOrientation(
        contour: Array<Vec2>,
        smoothWindow: Int = 5,
        maxAngleVarRad: Double = Math.toRadians(5.0),
        mergeAngleRad: Double = Math.toRadians(7.0),
        minSideLengthRatio: Double = 0.03
    ): Array<Vec2>? {
        val n = contour.size
        if (n < 20) return null
        val angles = computeSmoothedAngles(contour, smoothWindow)

        var perimeter = 0.0
        val cum = DoubleArray(n + 1)
        for (i in 0 until n) {
            val a = contour[i]
            val b = contour[(i + 1) % n]
            val d = hypot(b.x - a.x, b.y - a.y)
            perimeter += d
            cum[i + 1] = perimeter
        }
        if (perimeter <= 1e-6) return null
        val minLength = perimeter * minSideLengthRatio

        fun segLen(s: Int, e: Int): Double =
            if (e >= s) cum[e] - cum[s] else (cum[n] - cum[s]) + cum[e]

        val startIndex = findBestStartIndex(angles)
        var start = startIndex
        var refAngle = angles[startIndex]
        val segments = ArrayList<Segment>()
        for (steps in 1..n) {
            val idx = (startIndex + steps) % n
            if (steps < n && angleDiff(angles[idx], refAngle) < maxAngleVarRad) {
                refAngle = angleMean(refAngle, angles[idx])
            } else {
                val len = segLen(start, idx)
                if (len >= minLength) {
                    segments.add(Segment(start, idx, refAngle, len))
                }
                start = idx
                refAngle = angles[idx]
            }
        }
        if (segments.isEmpty()) return null

        val mergedList: MutableList<Segment> = if (segments.size > 4) {
            val merged = ArrayList<Segment>()
            var cur = segments[0]
            for (i in 1 until segments.size) {
                val seg = segments[i]
                if (angleDiff(seg.angle, cur.angle) < mergeAngleRad) {
                    cur = Segment(cur.start, seg.end, angleMean(cur.angle, seg.angle), cur.length + seg.length)
                } else {
                    merged.add(cur)
                    cur = seg
                }
            }
            merged.add(cur)
            if (merged.size > 4 && angleDiff(merged.first().angle, merged.last().angle) < mergeAngleRad) {
                val last = merged.removeAt(merged.lastIndex)
                val first = merged[0]
                merged[0] = Segment(
                    last.start,
                    first.end,
                    angleMean(last.angle, first.angle),
                    last.length + first.length
                )
            }
            merged
        } else {
            segments.toMutableList()
        }

        val minSepRad = Math.toRadians(25.0)
        val selected = ArrayList<Segment>(4)
        for (seg in mergedList.sortedByDescending { it.length }) {
            if (selected.all { angleDiff(seg.angle, it.angle) >= minSepRad }) {
                selected.add(seg)
                if (selected.size == 4) break
            }
        }
        if (selected.size != 4) return null
        selected.sortBy { it.start }

        val lines = ArrayList<Line2D>(4)
        for (seg in selected) {
            val pts = ArrayList<Vec2>()
            if (seg.start < seg.end) {
                for (i in seg.start until seg.end) pts.add(contour[i])
            } else {
                for (i in seg.start until n) pts.add(contour[i])
                for (i in 0 until seg.end) pts.add(contour[i])
            }
            if (pts.size < 2) return null
            lines.add(fitLine(pts))
        }

        return Array(4) { i ->
            val p = intersectLines(lines[i], lines[(i + 1) % 4]) ?: return null
            if (!p.x.isFinite() || !p.y.isFinite()) return null
            p
        }
    }

    internal fun orderQuadCw(pts: Array<Vec2>): Array<Vec2> {
        require(pts.size == 4) { "Expected 4 points, got ${pts.size}" }
        val tl = pts.minBy { it.x + it.y }
        val br = pts.maxBy { it.x + it.y }
        val tr = pts.minBy { it.y - it.x }
        val bl = pts.maxBy { it.y - it.x }
        val ordered = arrayOf(tl, tr, br, bl)
        val unique = ordered.map { Pair((it.x * 1000.0).roundToInt(), (it.y * 1000.0).roundToInt()) }.toSet()
        if (unique.size == 4) return ordered

        val cx = pts.sumOf { it.x } / 4.0
        val cy = pts.sumOf { it.y } / 4.0
        val sorted = pts.sortedBy { atan2(it.y - cy, it.x - cx) }.toTypedArray()
        val tlIdx = sorted.indices.minBy { sorted[it].x + sorted[it].y }
        return Array(4) { i -> sorted[(tlIdx + i) % 4] }
    }

    internal fun isConvexQuad(pts: Array<Vec2>): Boolean {
        if (pts.size != 4) return false
        var pos = 0
        var neg = 0
        for (i in 0 until 4) {
            val a = pts[i]
            val b = pts[(i + 1) % 4]
            val c = pts[(i + 2) % 4]
            val cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x)
            if (cross > 1e-6) pos++ else if (cross < -1e-6) neg++
        }
        return pos == 4 || neg == 4
    }

    internal fun polygonArea(pts: Array<Vec2>): Double {
        if (pts.size < 3) return 0.0
        var sum = 0.0
        for (i in pts.indices) {
            val a = pts[i]
            val b = pts[(i + 1) % pts.size]
            sum += a.x * b.y - b.x * a.y
        }
        return 0.5 * abs(sum)
    }

    internal fun fitLine(points: List<Vec2>): Line2D {
        val cx = points.sumOf { it.x } / points.size.toDouble()
        val cy = points.sumOf { it.y } / points.size.toDouble()
        var xx = 0.0
        var xy = 0.0
        var yy = 0.0
        for (p in points) {
            val dx = p.x - cx
            val dy = p.y - cy
            xx += dx * dx
            xy += dx * dy
            yy += dy * dy
        }
        val theta = 0.5 * atan2(2.0 * xy, xx - yy)
        return Line2D(Vec2(cx, cy), Vec2(cos(theta), sin(theta)))
    }

    internal fun intersectLines(l1: Line2D, l2: Line2D): Vec2? {
        val x1 = l1.point.x
        val y1 = l1.point.y
        val x2 = x1 + l1.dir.x
        val y2 = y1 + l1.dir.y
        val x3 = l2.point.x
        val y3 = l2.point.y
        val x4 = x3 + l2.dir.x
        val y4 = y3 + l2.dir.y
        val denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if (abs(denom) < 1e-6) return null
        val det12 = x1 * y2 - y1 * x2
        val det34 = x3 * y4 - y3 * x4
        val px = (det12 * (x3 - x4) - (x1 - x2) * det34) / denom
        val py = (det12 * (y3 - y4) - (y1 - y2) * det34) / denom
        return Vec2(px, py)
    }

    private fun computeSmoothedAngles(contour: Array<Vec2>, window: Int): DoubleArray {
        val n = contour.size
        val cosA = DoubleArray(n)
        val sinA = DoubleArray(n)
        for (i in 0 until n) {
            val prev = contour[(i - 1 + n) % n]
            val next = contour[(i + 1) % n]
            val ang = atan2(next.y - prev.y, next.x - prev.x)
            cosA[i] = cos(ang)
            sinA[i] = sin(ang)
        }
        val out = DoubleArray(n)
        for (i in 0 until n) {
            var sx = 0.0
            var sy = 0.0
            for (k in -window..window) {
                val j = (i + k + n * 4) % n
                sx += cosA[j]
                sy += sinA[j]
            }
            out[i] = atan2(sy, sx)
        }
        return out
    }

    private fun findBestStartIndex(angles: DoubleArray): Int {
        val n = angles.size
        var maxIdx = 0
        var maxDiff = -1.0
        for (i in 0 until n) {
            val d = angleDiff(angles[i], angles[(i + 1) % n])
            if (d > maxDiff) {
                maxDiff = d
                maxIdx = i
            }
        }
        return (maxIdx + 1) % n
    }

    private fun normalizeAngle(a: Double): Double {
        var v = a
        while (v <= -Math.PI) v += 2.0 * Math.PI
        while (v > Math.PI) v -= 2.0 * Math.PI
        return v
    }

    private fun angleDiff(a: Double, b: Double): Double = abs(normalizeAngle(a - b))

    private fun angleMean(a: Double, b: Double): Double =
        atan2(sin(a) + sin(b), cos(a) + cos(b))
}
