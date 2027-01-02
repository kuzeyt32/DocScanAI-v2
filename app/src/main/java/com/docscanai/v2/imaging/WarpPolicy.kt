package com.docscanai.v2.imaging

import com.docscanai.v2.data.PageSagitta
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.tanh

/**
 * Clean normalized-space (`[0, 1] x [0, 1]`) residual policy for the `UVDoc` 45x31 grid.
 *
 * Key design properties (fixing the crooked-crop -> broken-dewarp cascade):
 * - Measures **true non-linear curvature** (2nd finite difference of displacement) so pure
 *   translation, scaling, or linear tilt from a slightly crooked crop yields `strength = 0`.
 * - Smooth `tanh` soft-clamping eliminates C0 shear kinks at the displacement limit.
 * - Gentle corner anchoring keeps page corners pinned to the quad while allowing the curved
 *   interior/spine to flatten smoothly.
 * - Strictly clamps output coordinates to `[0, 1]` so UVDoc never pulls desk pixels inside.
 */
object WarpPolicy {

    const val CURVATURE_FLOOR = 0.0026
    const val CURVATURE_FULL = 0.0065
    const val P90_FLAT = 0.018
    const val P90_FULL = 0.070
    const val MAX_DISP = 0.075
    const val MAX_DISP_PADDED = 0.14
    private const val PADDED_SAGITTA_MIN = 0.015
    const val MAX_OOB_FRACTION = 0.25

    private const val OOB_MARGIN = 0.04
    private const val OOB_MARGIN_PADDED = 0.08
    private const val SAGITTA_BOUND_EXTRA = 0.015
    private const val CORNER_RADIUS = 0.12
    private const val CORNER_RADIUS_PADDED = 0.08
    private const val CORNER_MIN_WEIGHT = 0.35
    private const val CORNER_MIN_WEIGHT_PADDED = 0.15

    data class ResidualStats(
        val mean: Double,
        val p90: Double,
        val max: Double,
        val curvature: Double,
        val oobFraction: Double
    )

    data class RefinedGrid(
        val u: FloatArray,
        val v: FloatArray,
        val stats: ResidualStats,
        val strength: Double,
        val clampedNodes: Int
    )

    /**
     * Refines a normalized `[0, 1]` UVDoc sampling grid of shape `[gh, gw]` (row-major).
     * When the grid is flat, purely linearly tilted, or wildly out-of-bounds, returns an exact
     * identity grid with `strength = 0.0` so the caller uses crisp single-pass homography.
     */
    fun refineGrid(
        uGrid: FloatArray,
        vGrid: FloatArray,
        gw: Int,
        gh: Int,
        sagitta: PageSagitta = PageSagitta.ZERO
    ): RefinedGrid {
        val count = gw * gh
        require(gw >= 3 && gh >= 3) { "grid must be at least 3x3" }
        require(uGrid.size >= count && vGrid.size >= count) { "grid arrays must hold at least $count nodes" }

        fun Double.cleanSagitta(): Double = if (isFinite()) coerceIn(0.0, 0.18) else 0.0
        val sLeft = sagitta.left.cleanSagitta()
        val sRight = sagitta.right.cleanSagitta()
        val sTop = sagitta.top.cleanSagitta()
        val sBottom = sagitta.bottom.cleanSagitta()
        val padded = maxOf(sLeft, sRight, sTop, sBottom) >= PADDED_SAGITTA_MIN
        val uMinBound = if (padded) -sLeft - SAGITTA_BOUND_EXTRA else 0.0
        val uMaxBound = if (padded) 1.0 + sRight + SAGITTA_BOUND_EXTRA else 1.0
        val vMinBound = if (padded) -sTop - SAGITTA_BOUND_EXTRA else 0.0
        val vMaxBound = if (padded) 1.0 + sBottom + SAGITTA_BOUND_EXTRA else 1.0
        val oobLoU = if (padded) -sLeft - OOB_MARGIN_PADDED else -OOB_MARGIN
        val oobHiU = if (padded) 1.0 + sRight + OOB_MARGIN_PADDED else 1.0 + OOB_MARGIN
        val oobLoV = if (padded) -sTop - OOB_MARGIN_PADDED else -OOB_MARGIN
        val oobHiV = if (padded) 1.0 + sBottom + OOB_MARGIN_PADDED else 1.0 + OOB_MARGIN
        val maxDisp = if (padded) MAX_DISP_PADDED else MAX_DISP
        val cornerRadius = if (padded) CORNER_RADIUS_PADDED else CORNER_RADIUS
        val cornerMinWeight = if (padded) CORNER_MIN_WEIGHT_PADDED else CORNER_MIN_WEIGHT

        val du = DoubleArray(count)
        val dv = DoubleArray(count)
        val mags = DoubleArray(count)
        val uDen = (gw - 1).toDouble()
        val vDen = (gh - 1).toDouble()

        var oobCount = 0
        var magSum = 0.0
        var maxMag = 0.0
        for (row in 0 until gh) {
            val v0 = row.toDouble() / vDen
            for (col in 0 until gw) {
                val k = row * gw + col
                val u0 = col.toDouble() / uDen
                val u = uGrid[k].toDouble()
                val v = vGrid[k].toDouble()
                if (!u.isFinite() || !v.isFinite() ||
                    u < oobLoU || u > oobHiU ||
                    v < oobLoV || v > oobHiV
                ) {
                    oobCount++
                }
                val dx = if (u.isFinite()) u - u0 else 0.0
                val dy = if (v.isFinite()) v - v0 else 0.0
                du[k] = dx
                dv[k] = dy
                val m = hypot(dx, dy)
                mags[k] = m
                magSum += m
                if (m > maxMag) maxMag = m
            }
        }

        val oobFraction = oobCount.toDouble() / count.toDouble()
        val meanMag = magSum / count.toDouble()
        val sortedMags = mags.copyOf().also { it.sort() }
        val p90Idx = ((count - 1) * 0.90).toInt().coerceIn(0, count - 1)
        val p90Mag = sortedMags[p90Idx]

        // Mean absolute second finite difference over interior nodes (0 for any affine/linear tilt).
        var curvSum = 0.0
        var curvN = 0
        for (row in 1 until gh - 1) {
            for (col in 1 until gw - 1) {
                val k = row * gw + col
                val d2ux = du[k - 1] - 2.0 * du[k] + du[k + 1]
                val d2vx = dv[k - 1] - 2.0 * dv[k] + dv[k + 1]
                val d2uy = du[k - gw] - 2.0 * du[k] + du[k + gw]
                val d2vy = dv[k - gw] - 2.0 * dv[k] + dv[k + gw]
                curvSum += hypot(d2ux, d2vx) + hypot(d2uy, d2vy)
                curvN++
            }
        }
        val curvature = if (curvN == 0) 0.0 else curvSum / curvN.toDouble()
        val stats = ResidualStats(meanMag, p90Mag, maxMag, curvature, oobFraction)

        val strength = if (oobFraction > MAX_OOB_FRACTION ||
            !curvature.isFinite() || curvature <= CURVATURE_FLOOR ||
            !p90Mag.isFinite() || p90Mag <= P90_FLAT
        ) {
            0.0
        } else {
            val curvFactor = ((curvature - CURVATURE_FLOOR) / (CURVATURE_FULL - CURVATURE_FLOOR))
                .coerceIn(0.0, 1.0)
            val magFactor = ((p90Mag - P90_FLAT) / (P90_FULL - P90_FLAT))
                .coerceIn(0.0, 1.0)
            curvFactor * magFactor
        }

        val uOut = FloatArray(count)
        val vOut = FloatArray(count)
        var clamped = 0

        for (row in 0 until gh) {
            val v0 = row.toDouble() / vDen
            for (col in 0 until gw) {
                val k = row * gw + col
                val u0 = col.toDouble() / uDen
                if (strength <= 0.0) {
                    uOut[k] = u0.toFloat()
                    vOut[k] = v0.toFloat()
                    continue
                }

                var dx = du[k]
                var dy = dv[k]
                val m = hypot(dx, dy)
                if (m > 1e-9) {
                    val mSoft = maxDisp * tanh(m / maxDisp)
                    if (m > maxDisp) clamped++
                    val s = mSoft / m
                    dx *= s
                    dy *= s
                }

                val cornerDist = min(
                    min(hypot(u0, v0), hypot(1.0 - u0, v0)),
                    min(hypot(u0, 1.0 - v0), hypot(1.0 - u0, 1.0 - v0))
                )
                val anchor = cornerMinWeight +
                    (1.0 - cornerMinWeight) * (cornerDist / cornerRadius).coerceIn(0.0, 1.0)

                val uFinal = (u0 + strength * anchor * dx).coerceIn(uMinBound, uMaxBound)
                val vFinal = (v0 + strength * anchor * dy).coerceIn(vMinBound, vMaxBound)
                uOut[k] = uFinal.toFloat()
                vOut[k] = vFinal.toFloat()
            }
        }

        return RefinedGrid(
            u = uOut,
            v = vOut,
            stats = stats,
            strength = strength,
            clampedNodes = clamped
        )
    }

    /**
     * Minimum local Jacobian determinant of the sampling map (1-px forward differences sampled
     * on a stride grid that includes all 4 borders). Non-positive values indicate a fold/inversion
     * or collapsed edge strip and cause the caller to fall back.
     */
    fun minJacobian(mapX: FloatArray, mapY: FloatArray, pageW: Int, pageH: Int): Double {
        if (pageW < 3 || pageH < 3) return 1.0
        val count = pageW * pageH
        if (mapX.size < count || mapY.size < count) return Double.NaN
        val stride = max(1, min(pageW, pageH) / 64)
        val maxY = pageH - 2
        val maxX = pageW - 2
        var minDet = Double.POSITIVE_INFINITY
        var y = 0
        while (true) {
            val rowOff = y * pageW
            var x = 0
            while (true) {
                val i = rowOff + x
                val dxx = mapX[i + 1].toDouble() - mapX[i].toDouble()
                val dxy = mapX[i + pageW].toDouble() - mapX[i].toDouble()
                val dyx = mapY[i + 1].toDouble() - mapY[i].toDouble()
                val dyy = mapY[i + pageW].toDouble() - mapY[i].toDouble()
                val det = dxx * dyy - dxy * dyx
                if (!det.isFinite()) return Double.NaN
                if (det < minDet) minDet = det
                if (x >= maxX) break
                x = min(x + stride, maxX)
            }
            if (y >= maxY) break
            y = min(y + stride, maxY)
        }
        return if (minDet.isFinite()) minDet else Double.NaN
    }
}
