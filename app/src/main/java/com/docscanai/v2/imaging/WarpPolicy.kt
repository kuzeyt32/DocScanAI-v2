package com.docscanai.v2.imaging

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Adaptive residual policy for the 45×31 UVDoc grid dewarp (`raw` upsampled grid path).
 *
 * - At or below [RESIDUAL_FLAT_MEAN] (1.5% of page diagonal) the page is flat → strength 0
 *   (pure homography only).
 * - Linear ramp from 0 at 1.5% to 1.0 at [RESIDUAL_FULL_MEAN] (5%).
 * - Every residual vector is length-clamped to [RESIDUAL_MAX_CLAMP] (6% of diagonal) before
 *   strength scaling so a diverged grid cannot fold or tear the page.
 *
 * Dead smoothed-surface experiments (`bicubic`, `poly2`, `poly3`, `debugFitOverride`,
 * `invert3x3`) were removed after H16 measured `raw` as the winner.
 */
object WarpPolicy {

    const val RESIDUAL_FLAT_MEAN = 0.015
    const val RESIDUAL_FULL_MEAN = 0.05
    const val RESIDUAL_MAX_CLAMP = 0.06

    private const val HIST_BINS = 4096
    private const val HIST_MAX = 0.5
    private const val STRIDE_MIN_PIXELS = 250_000L
    private const val COARSE_STRIDE = 2

    data class ResidualStats(
        val mean: Double,
        val max: Double,
        val p95: Double,
        val curvature: Double,
        val rms: Double = 0.0
    )

    data class Applied(
        val stats: ResidualStats,
        val strength: Double,
        val clampedVectors: Int,
        val maxAppliedFraction: Double
    )

    fun strengthFor(meanFraction: Double): Double {
        if (!meanFraction.isFinite()) return 0.0
        if (meanFraction <= RESIDUAL_FLAT_MEAN) return 0.0
        if (meanFraction >= RESIDUAL_FULL_MEAN) return 1.0
        return (meanFraction - RESIDUAL_FLAT_MEAN) /
            (RESIDUAL_FULL_MEAN - RESIDUAL_FLAT_MEAN)
    }

    /** Applies the adaptive residual clamp/blend in place to a page-resolution sampling map. */
    fun applyAdaptive(
        gridPageX: FloatArray,
        gridPageY: FloatArray,
        pageW: Int,
        pageH: Int,
        hInv: DoubleArray,
        curvature: Double = 0.0
    ): Applied {
        require(pageW >= 2 && pageH >= 2) { "page must be at least 2x2" }
        require(hInv.size == 9) { "hInv must be a 3x3 row-major matrix" }
        val count = pageW * pageH
        require(gridPageX.size >= count && gridPageY.size >= count) {
            "map arrays must hold at least $count samples"
        }

        val diag = max(1.0, hypot(pageW.toDouble(), pageH.toDouble()))

        // Pass 1: residual statistics (sampled; the field is low-frequency).
        val stride = if (count.toLong() > STRIDE_MIN_PIXELS) COARSE_STRIDE else 1
        var sum = 0.0
        var sumSq = 0.0
        var maxFrac = 0.0
        var samples = 0L
        val hist = IntArray(HIST_BINS)
        for (y in 0 until pageH) {
            if (y % stride != 0) continue
            var w = hInv[7] * y + hInv[8]
            var nx = hInv[1] * y + hInv[2]
            var ny = hInv[4] * y + hInv[5]
            for (x in 0 until pageW) {
                if (x % stride == 0) {
                    val i = y * pageW + x
                    if (w.isFinite() && abs(w) > 1e-9) {
                        val pureX = nx / w
                        val pureY = ny / w
                        val gx = gridPageX[i].toDouble()
                        val gy = gridPageY[i].toDouble()
                        if (gx.isFinite() && gy.isFinite()) {
                            val gw = hInv[6] * gx + hInv[7] * gy + hInv[8]
                            if (gw.isFinite() && abs(gw) > 1e-9) {
                                val gOrigX = (hInv[0] * gx + hInv[1] * gy + hInv[2]) / gw
                                val gOrigY = (hInv[3] * gx + hInv[4] * gy + hInv[5]) / gw
                                val frac = hypot(gOrigX - pureX, gOrigY - pureY) / diag
                                if (frac.isFinite()) {
                                    sum += frac
                                    sumSq += frac * frac
                                    if (frac > maxFrac) maxFrac = frac
                                    val bin = min(
                                        HIST_BINS - 1,
                                        max(0, (frac / HIST_MAX * (HIST_BINS - 1)).toInt())
                                    )
                                    hist[bin]++
                                    samples++
                                }
                            }
                        }
                    }
                }
                w += hInv[6]
                nx += hInv[0]
                ny += hInv[3]
            }
        }

        val mean = if (samples == 0L) 0.0 else sum / samples.toDouble()
        val rms = if (samples == 0L) 0.0 else sqrt(sumSq / samples.toDouble())
        val p95 = percentile(hist, samples)
        val stats = ResidualStats(mean, maxFrac, p95, curvature, rms)
        val strength = strengthFor(mean)

        // Pass 2: write the final original-pixel sampling map.
        val maxDisp = RESIDUAL_MAX_CLAMP * diag
        var clamped = 0
        var maxApplied = 0.0
        for (row in 0 until pageH) {
            val yd = row.toDouble()
            var w = hInv[7] * yd + hInv[8]
            var nx = hInv[1] * yd + hInv[2]
            var ny = hInv[4] * yd + hInv[5]
            val dw = hInv[6]
            val dnx = hInv[0]
            val dny = hInv[3]
            var col = 0
            while (col < pageW) {
                val i = row * pageW + col
                var pureX = 0.0
                var pureY = 0.0
                if (w.isFinite() && abs(w) > 1e-9) {
                    pureX = nx / w
                    pureY = ny / w
                }
                var finalX = pureX
                var finalY = pureY
                if (strength > 0.0 && pureX.isFinite() && pureY.isFinite()) {
                    val gx = gridPageX[i].toDouble()
                    val gy = gridPageY[i].toDouble()
                    if (gx.isFinite() && gy.isFinite()) {
                        val gw = hInv[6] * gx + hInv[7] * gy + hInv[8]
                        if (gw.isFinite() && abs(gw) > 1e-9) {
                            val gOrigX = (hInv[0] * gx + hInv[1] * gy + hInv[2]) / gw
                            val gOrigY = (hInv[3] * gx + hInv[4] * gy + hInv[5]) / gw
                            var dx = gOrigX - pureX
                            var dy = gOrigY - pureY
                            val mag = hypot(dx, dy)
                            if (mag.isFinite() && mag > maxDisp) {
                                val s = maxDisp / mag
                                dx *= s
                                dy *= s
                                clamped++
                            }
                            finalX = pureX + strength * dx
                            finalY = pureY + strength * dy
                        }
                    }
                }
                if (finalX.isFinite() && finalY.isFinite()) {
                    gridPageX[i] = finalX.toFloat()
                    gridPageY[i] = finalY.toFloat()
                    val applied = hypot(finalX - pureX, finalY - pureY) / diag
                    if (applied.isFinite() && applied > maxApplied) maxApplied = applied
                } else {
                    gridPageX[i] = pureX.toFloat()
                    gridPageY[i] = pureY.toFloat()
                }
                w += dw
                nx += dnx
                ny += dny
                col++
            }
        }

        return Applied(stats, strength, clamped, maxApplied)
    }

    /**
     * Minimum Jacobian determinant of the sampling map (sampled on interior nodes).
     * Non-positive values indicate a fold/inversion and cause the caller to fall back.
     */
    fun minJacobian(mapX: FloatArray, mapY: FloatArray, pageW: Int, pageH: Int): Double {
        if (pageW < 3 || pageH < 3) return 1.0
        val count = pageW * pageH
        if (mapX.size < count || mapY.size < count) return Double.NaN
        val stride = max(1, min(pageW, pageH) / 64)
        var minDet = Double.POSITIVE_INFINITY
        var y = stride
        while (y < pageH - stride) {
            var x = stride
            while (x < pageW - stride) {
                val i = y * pageW + x
                val inv = 1.0 / (2.0 * stride)
                val dxx = (mapX[i + stride] - mapX[i - stride]) * inv
                val dxy = (mapX[i + stride * pageW] - mapX[i - stride * pageW]) * inv
                val dyx = (mapY[i + stride] - mapY[i - stride]) * inv
                val dyy = (mapY[i + stride * pageW] - mapY[i - stride * pageW]) * inv
                val det = dxx * dyy - dxy * dyx
                if (det.isFinite() && det < minDet) minDet = det
                x += stride
            }
            y += stride
        }
        return if (minDet.isFinite()) minDet else Double.NaN
    }

    /** Mean absolute second difference of normalized residual magnitude over interior grid nodes. */
    fun curvature(
        gridX: FloatArray,
        gridY: FloatArray,
        gw: Int,
        gh: Int,
        hInv: DoubleArray,
        pageW: Int,
        pageH: Int
    ): Double {
        if (gw < 3 || gh < 3 || gridX.size < gw * gh || gridY.size < gw * gh) return 0.0
        val diag = max(1.0, hypot(pageW.toDouble(), pageH.toDouble()))
        val xMax = (pageW - 1).toDouble()
        val yMax = (pageH - 1).toDouble()
        val field = DoubleArray(gw * gh)
        for (row in 0 until gh) {
            val nominalY = row.toDouble() / (gh - 1) * yMax
            for (col in 0 until gw) {
                val k = row * gw + col
                val nominalX = col.toDouble() / (gw - 1) * xMax
                val gx = (gridX[k].toDouble() + 1.0) * 0.5 * xMax
                val gy = (gridY[k].toDouble() + 1.0) * 0.5 * yMax
                val pw = hInv[6] * nominalX + hInv[7] * nominalY + hInv[8]
                val gww = hInv[6] * gx + hInv[7] * gy + hInv[8]
                if (abs(pw) < 1e-9 || abs(gww) < 1e-9) {
                    field[k] = 0.0
                    continue
                }
                val pOrigX = (hInv[0] * nominalX + hInv[1] * nominalY + hInv[2]) / pw
                val pOrigY = (hInv[3] * nominalX + hInv[4] * nominalY + hInv[5]) / pw
                val gOrigX = (hInv[0] * gx + hInv[1] * gy + hInv[2]) / gww
                val gOrigY = (hInv[3] * gx + hInv[4] * gy + hInv[5]) / gww
                field[k] = hypot(gOrigX - pOrigX, gOrigY - pOrigY) / diag
            }
        }
        var sum = 0.0
        var n = 0
        for (row in 1 until gh - 1) {
            for (col in 1 until gw - 1) {
                val k = row * gw + col
                val dxx = abs(field[k - 1] - 2.0 * field[k] + field[k + 1])
                val dyy = abs(field[k - gw] - 2.0 * field[k] + field[k + gw])
                sum += dxx + dyy
                n++
            }
        }
        return if (n == 0) 0.0 else sum / n
    }

    private fun percentile(hist: IntArray, samples: Long): Double {
        if (samples <= 0L) return 0.0
        val target = samples * 0.95
        var cumulative = 0.0
        for (bin in hist.indices) {
            cumulative += hist[bin]
            if (cumulative >= target) {
                return (bin + 0.5) / (HIST_BINS - 1) * HIST_MAX
            }
        }
        return HIST_MAX
    }
}
