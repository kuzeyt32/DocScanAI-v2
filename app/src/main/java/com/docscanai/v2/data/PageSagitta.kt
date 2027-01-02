package com.docscanai.v2.data

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Smooth sampled 4-edge contour curve in the rectified unit-square (`[0, 1] x [0, 1]`)
 * coordinate frame produced by the straight 4-corner quad homography.
 *
 * - `top[i]`: `v` coordinate along `u = i / (N - 1)` (nominal `0.0`).
 * - `bottom[i]`: `v` coordinate along `u = i / (N - 1)` (nominal `1.0`).
 * - `left[i]`: `u` coordinate along `v = i / (N - 1)` (nominal `0.0`).
 * - `right[i]`: `u` coordinate along `v = i / (N - 1)` (nominal `1.0`).
 */
data class PageBoundaryCurve(
    val top: List<Float>,
    val bottom: List<Float>,
    val left: List<Float>,
    val right: List<Float>
) {
    fun isValid(): Boolean {
        val n = top.size
        if (n < 5 || bottom.size != n || left.size != n || right.size != n) return false
        for (i in 0 until n) {
            val t = top[i]
            val b = bottom[i]
            val l = left[i]
            val r = right[i]
            if (!t.isFinite() || !b.isFinite() || !l.isFinite() || !r.isFinite()) return false
            if (t < -0.16f || t > 0.16f) return false
            if (b < 0.84f || b > 1.16f) return false
            if (l < -0.16f || l > 0.16f) return false
            if (r < 0.84f || r > 1.16f) return false
            if (b - t < 0.55f || r - l < 0.55f) return false
        }
        return true
    }

    fun maxDeviation(): Float {
        if (!isValid()) return 0f
        var maxDev = 0f
        for (i in top.indices) {
            maxDev = max(maxDev, abs(top[i]))
            maxDev = max(maxDev, abs(bottom[i] - 1f))
            maxDev = max(maxDev, abs(left[i]))
            maxDev = max(maxDev, abs(right[i] - 1f))
        }
        return maxDev
    }

    fun rmsDeviation(): Float {
        if (!isValid()) return 0f
        val n = top.size
        var sumSq = 0.0
        for (i in 0 until n) {
            val dt = top[i].toDouble()
            val db = bottom[i].toDouble() - 1.0
            val dl = left[i].toDouble()
            val dr = right[i].toDouble() - 1.0
            sumSq += dt * dt + db * db + dl * dl + dr * dr
        }
        return sqrt(sumSq / (4.0 * n)).toFloat()
    }

    fun maxBow(): Float {
        if (!isValid()) return 0f
        val edges = arrayOf(top, bottom, left, right)
        val n = top.size
        val denom = (n - 1).toFloat()
        var best = 0f
        for (edge in edges) {
            val start = edge.first()
            val end = edge.last()
            for (i in 1 until n - 1) {
                val t = i.toFloat() / denom
                val chord = (1f - t) * start + t * end
                best = max(best, abs(edge[i] - chord))
            }
        }
        return best
    }

    fun isCurved(): Boolean =
        isValid() && (maxBow() >= 0.012f || (maxDeviation() >= 0.020f && rmsDeviation() >= 0.007f))
}

/**
 * Outward bow (sagitta) of a segmented page contour beyond its straight 4-corner quad,
 * expressed as fractions of the rectified page width/height (`[0.0, 0.18]`), optionally
 * paired with a smooth analytic [boundaryCurve] for Coons-patch curved-book rectification.
 */
data class PageSagitta(
    val left: Double = 0.0,
    val right: Double = 0.0,
    val top: Double = 0.0,
    val bottom: Double = 0.0,
    val boundaryCurve: PageBoundaryCurve? = null
) {
    val max: Double get() = maxOf(left, right, top, bottom)

    companion object {
        val ZERO = PageSagitta()
    }
}
