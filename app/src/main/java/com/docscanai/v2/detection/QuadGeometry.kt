/*
 * Apache-2.0 clean-room computational geometry primitives for DocScan AI v2.
 * Zero GPL-3.0 or FairScan ContourOrientation code.
 */
package com.docscanai.v2.detection

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Clean-room Apache-2.0 geometry helpers for turning binary/probability page masks into
 * curved-book-safe convex quadrilaterals:
 * - [greedyCircumscribingQuad]: `O(m log m)` greedy minimum-area enclosing quadrilateral (MEQ)
 *   that mathematically encloses bowed book edges without slicing top/bottom text.
 * - [refitQuadHuberOuter]: 3-iteration IRLS Huber TLS side refit with `quantile_0.96` outward
 *   sagitta shift so flat edges stay sub-pixel tight while curved spines ride the outer tangent.
 * - [asymmetricSoftIou]: foreground-preserving soft-Jaccard scorer (`fnPenalty = 1.6`).
 */
object QuadGeometry {

    data class Vec2(val x: Double, val y: Double)

    /** Line in Hesse normal form with unit outward normal: `nx * x + ny * y = d`. */
    data class NormalLine(val nx: Double, val ny: Double, val d: Double)

    fun orderQuadCw(pts: Array<Vec2>): Array<Vec2> {
        require(pts.size == 4) { "Expected 4 points, got ${pts.size}" }
        val tl = pts.minBy { it.x + it.y }
        val br = pts.maxBy { it.x + it.y }
        val tr = pts.minBy { it.y - it.x }
        val bl = pts.maxBy { it.y - it.x }
        val ordered = arrayOf(tl, tr, br, bl)
        val unique = ordered.map {
            Pair((it.x * 1000.0).roundToInt(), (it.y * 1000.0).roundToInt())
        }.toSet()
        if (unique.size == 4) return ordered

        val cx = pts.sumOf { it.x } / 4.0
        val cy = pts.sumOf { it.y } / 4.0
        val sorted = pts.sortedBy { atan2(it.y - cy, it.x - cx) }.toTypedArray()
        val tlIdx = sorted.indices.minBy { sorted[it].x + sorted[it].y }
        return Array(4) { i -> sorted[(tlIdx + i) % 4] }
    }

    fun isConvexQuad(pts: Array<Vec2>): Boolean {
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

    fun polygonArea(pts: Array<Vec2>): Double {
        if (pts.size < 3) return 0.0
        var sum = 0.0
        for (i in pts.indices) {
            val a = pts[i]
            val b = pts[(i + 1) % pts.size]
            sum += a.x * b.y - b.x * a.y
        }
        return 0.5 * abs(sum)
    }

    fun signedArea(pts: List<Vec2>): Double {
        if (pts.size < 3) return 0.0
        var sum = 0.0
        for (i in pts.indices) {
            val a = pts[i]
            val b = pts[(i + 1) % pts.size]
            sum += a.x * b.y - b.x * a.y
        }
        return 0.5 * sum
    }

    fun interiorAnglesDeg(quadCw: Array<Vec2>): DoubleArray {
        val out = DoubleArray(4)
        for (i in 0 until 4) {
            val p = quadCw[(i + 3) % 4]
            val c = quadCw[i]
            val n = quadCw[(i + 1) % 4]
            val v1x = p.x - c.x
            val v1y = p.y - c.y
            val v2x = n.x - c.x
            val v2y = n.y - c.y
            val den = hypot(v1x, v1y) * hypot(v2x, v2y)
            val cosA = if (den > 1e-9) ((v1x * v2x + v1y * v2y) / den).coerceIn(-1.0, 1.0) else 1.0
            out[i] = Math.toDegrees(acos(cosA))
        }
        return out
    }

    fun intersectRays(p1: Vec2, d1: Vec2, p2: Vec2, d2: Vec2): Vec2? {
        val det = d1.x * d2.y - d1.y * d2.x
        if (abs(det) < 1e-9) return null
        val t = ((p2.x - p1.x) * d2.y - (p2.y - p1.y) * d2.x) / det
        return Vec2(p1.x + t * d1.x, p1.y + t * d1.y)
    }

    fun intersectNormalLines(l1: NormalLine, l2: NormalLine): Vec2? {
        val det = l1.nx * l2.ny - l1.ny * l2.nx
        if (abs(det) < 1e-9) return null
        val x = (l1.d * l2.ny - l2.d * l1.ny) / det
        val y = (l1.nx * l2.d - l2.nx * l1.d) / det
        return if (x.isFinite() && y.isFinite()) Vec2(x, y) else null
    }

    /**
     * Greedy minimum-area circumscribing quadrilateral (MEQ) from a convex hull polygon.
     * Iteratively removes the edge whose adjacent extended support lines form the smallest
     * outward triangle, guaranteeing 100% enclosure of all hull vertices.
     */
    fun greedyCircumscribingQuad(hullPts: Array<Vec2>): Array<Vec2>? {
        if (hullPts.size < 4) return null
        if (hullPts.size == 4) return orderQuadCw(hullPts)
        val verts = hullPts.toMutableList()
        // Enforce CCW winding in standard (x right, y down) coordinates -> signedArea > 0.
        if (signedArea(verts) < 0.0) verts.reverse()

        while (verts.size > 4) {
            val m = verts.size
            var bestArea = Double.POSITIVE_INFINITY
            var bestIdx = -1
            var bestPt: Vec2? = null

            for (i in 0 until m) {
                val a = verts[(i - 1 + m) % m]
                val b = verts[i]
                val c = verts[(i + 1) % m]
                val d = verts[(i + 2) % m]
                val dPrev = Vec2(b.x - a.x, b.y - a.y)
                val dNext = Vec2(c.x - d.x, c.y - d.y)
                val pExt = intersectRays(a, dPrev, d, dNext) ?: continue
                // Require intersection on the outward half-plane of edge (b -> c).
                val ex = c.x - b.x
                val ey = c.y - b.y
                val crossOut = ex * (pExt.y - b.y) - ey * (pExt.x - b.x)
                if (crossOut >= -1e-6) continue
                val triArea = 0.5 * abs(crossOut)
                if (triArea.isFinite() && triArea < bestArea) {
                    bestArea = triArea
                    bestIdx = i
                    bestPt = pExt
                }
            }
            if (bestIdx < 0 || bestPt == null) break
            val nxt = (bestIdx + 1) % verts.size
            if (nxt > bestIdx) {
                verts[bestIdx] = bestPt
                verts.removeAt(nxt)
            } else {
                verts[bestIdx] = bestPt
                verts.removeAt(0)
            }
        }
        return if (verts.size == 4) orderQuadCw(verts.toTypedArray()) else null
    }

    /**
     * Refines a seed CW quad against the raw contour via 3-iteration IRLS Huber TLS per side.
     * When outward bow (sagitta `quantile_0.96`) exceeds `1.2%` of side length, shifts the line
     * outward to ride the outer tangent so bowed curved book edges are never sliced.
     */
    fun refitQuadHuberOuter(
        contour: Array<Vec2>,
        seedCw: Array<Vec2>,
        borderW: Int? = null,
        borderH: Int? = null,
        huberDelta: Double = 2.0,
        bowTriggerRatio: Double = 0.012
    ): Array<Vec2>? {
        if (contour.size < 16 || seedCw.size != 4) return null
        val ordered = orderQuadCw(seedCw)
        val cx = ordered.sumOf { it.x } / 4.0
        val cy = ordered.sumOf { it.y } / 4.0

        val buckets = Array(4) { ArrayList<Vec2>() }
        val edgeLengths = DoubleArray(4) { i ->
            val a = ordered[i]
            val b = ordered[(i + 1) % 4]
            hypot(b.x - a.x, b.y - a.y)
        }

        val step = if (contour.size > 512) max(1, contour.size / 512) else 1
        var ci = 0
        while (ci < contour.size) {
            val p = contour[ci]
            ci += step
            if (borderW != null && borderH != null) {
                if (p.x <= 2.0 || p.x >= borderW - 3.0 || p.y <= 2.0 || p.y >= borderH - 3.0) {
                    continue
                }
            }
            var bestEdge = -1
            var bestDist = Double.POSITIVE_INFINITY
            var bestT = 0.0
            for (i in 0 until 4) {
                val a = ordered[i]
                val b = ordered[(i + 1) % 4]
                val dx = b.x - a.x
                val dy = b.y - a.y
                val len2 = dx * dx + dy * dy
                if (len2 < 1e-6) continue
                val t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2
                val tc = t.coerceIn(0.0, 1.0)
                val dist = hypot(p.x - (a.x + tc * dx), p.y - (a.y + tc * dy))
                if (dist < bestDist) {
                    bestDist = dist
                    bestEdge = i
                    bestT = t
                }
            }
            if (bestEdge >= 0 && bestT in 0.08..0.92) {
                buckets[bestEdge].add(p)
            }
        }

        val lines = Array(4) { i ->
            val a = ordered[i]
            val b = ordered[(i + 1) % 4]
            val seedLine = orientedNormalLine(a, b, cx, cy)
            val pts = buckets[i]
            if (pts.size < 4) {
                seedLine
            } else {
                val fitted = fitHuberNormalLine(pts, seedLine, cx, cy, huberDelta)
                // Compute signed outward residuals: positive means outside the mean line (curved bow).
                val residuals = DoubleArray(pts.size) { j ->
                    fitted.nx * pts[j].x + fitted.ny * pts[j].y - fitted.d
                }.also { it.sort() }
                val q96 = residuals[((residuals.size - 1) * 0.96).toInt().coerceIn(0, residuals.lastIndex)]
                if (q96 > bowTriggerRatio * max(1.0, edgeLengths[i])) {
                    NormalLine(fitted.nx, fitted.ny, fitted.d + q96)
                } else {
                    fitted
                }
            }
        }

        val corners = Array(4) { i ->
            intersectNormalLines(lines[(i + 3) % 4], lines[i]) ?: return null
        }
        return if (isConvexQuad(corners)) orderQuadCw(corners) else null
    }

    /**
     * Asymmetric soft-mask coverage IoU: penalizes slicing foreground (`P * (1 - M)`) by
     * [fnPenalty] relative to background margin (`(1 - P) * M`).
     */
    fun asymmetricSoftIou(
        mask: ByteArray,
        probs: FloatArray,
        minAreaRatio: Double,
        fnPenalty: Double = 1.6
    ): Double {
        if (mask.isEmpty() || probs.size < mask.size) return 0.0
        var tp = 0.0
        var fn = 0.0
        var fp = 0.0
        var insideCount = 0
        for (i in mask.indices) {
            val raw = probs[i]
            val p = if (raw.isFinite()) raw.coerceIn(0f, 1f).toDouble() else 0.0
            if (mask[i].toInt() != 0) {
                tp += p
                fp += 1.0 - p
                insideCount++
            } else {
                fn += p
            }
        }
        if (insideCount == 0) return 0.0
        if (insideCount.toDouble() / mask.size.toDouble() < minAreaRatio) return 0.0
        val denom = tp + fnPenalty * fn + fp
        return if (denom <= 1e-6) 0.0 else tp / denom
    }

    private fun orientedNormalLine(a: Vec2, b: Vec2, cx: Double, cy: Double): NormalLine {
        val ex = b.x - a.x
        val ey = b.y - a.y
        val len = max(1e-9, hypot(ex, ey))
        var nx = -ey / len
        var ny = ex / len
        var d = nx * a.x + ny * a.y
        if (nx * cx + ny * cy > d) {
            // Normal points inward; flip so outward side is positive.
            nx = -nx
            ny = -ny
            d = -d
        }
        return NormalLine(nx, ny, d)
    }

    private fun fitHuberNormalLine(
        pts: List<Vec2>,
        seed: NormalLine,
        cx: Double,
        cy: Double,
        delta: Double
    ): NormalLine {
        var weights = DoubleArray(pts.size) { 1.0 }
        var cur = seed
        repeat(3) {
            var wSum = 0.0
            var mx = 0.0
            var my = 0.0
            for (i in pts.indices) {
                val wi = weights[i]
                wSum += wi
                mx += wi * pts[i].x
                my += wi * pts[i].y
            }
            if (wSum <= 1e-9) return cur
            mx /= wSum
            my /= wSum

            var xx = 0.0
            var xy = 0.0
            var yy = 0.0
            for (i in pts.indices) {
                val wi = weights[i]
                val dx = pts[i].x - mx
                val dy = pts[i].y - my
                xx += wi * dx * dx
                xy += wi * dx * dy
                yy += wi * dy * dy
            }
            val theta = 0.5 * atan2(2.0 * xy, xx - yy)
            var nx = -sin(theta)
            var ny = cos(theta)
            var d = nx * mx + ny * my
            if (nx * cx + ny * cy > d) {
                nx = -nx
                ny = -ny
                d = -d
            }
            cur = NormalLine(nx, ny, d)
            weights = DoubleArray(pts.size) { i ->
                val r = abs(cur.nx * pts[i].x + cur.ny * pts[i].y - cur.d)
                if (r <= delta) 1.0 else delta / r
            }
        }
        return cur
    }
}
