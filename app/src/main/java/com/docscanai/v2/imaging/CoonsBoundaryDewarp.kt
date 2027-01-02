package com.docscanai.v2.imaging

import com.docscanai.v2.data.PageBoundaryCurve
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Pure-Kotlin analytic Bilinear Coons-Patch boundary extractor and grid builder.
 *
 * When UVDoc (`Tier 1`) is unavailable or falls back, this `Tier 2` rectifier:
 *  1. Sorts contour points cyclically around the unit-square center and splits them cleanly at
 *     the 4 physical corners (zero adjacent-edge corner stealing).
 *  2. Bins each physical arc uniformly and smooths deviations with an outlier-resistant
 *     Whittaker penalized second-difference smoother `(W + lambda D2^T D2) y = W y_obs`
 *     (zero Runge overshoot in empty bins or corners; asymmetric IRLS Huber weights suppress
 *     side thumbs while tracking barrel bow, MEQ corner dips, and open-book W/M spine curves).
 *  3. Clamps every fitted station strictly to the observed edge envelope (`[minObs - 0.005, maxObs + 0.005]`)
 *     and `[-0.12, +0.12]`, then builds a fold-checked Bilinear Coons-Patch grid.
 */
object CoonsBoundaryDewarp {

    const val DEFAULT_SAMPLES = 25
    const val GRID_COLS = 31
    const val GRID_ROWS = 45

    private const val MIN_CONTOUR_PTS = 32
    private const val MIN_POPULATED_FRAC = 0.60
    private const val MAX_DEVIATION = 0.12
    private const val ENVELOPE_PAD = 0.005
    private const val CORNER_MAX_DEV = 0.15
    private const val MIN_EDGE_SPAN = 0.70
    private const val MIN_NORM_JACOBIAN = 0.25

    private const val TOP_BOT_LAMBDA = 1.5
    private const val TOP_BOT_HUBER = 0.010
    private const val TOP_BOT_OUT_WEIGHT = 1.3
    private const val TOP_BOT_IN_WEIGHT = 0.9
    private const val TOP_BOT_ITERS = 3

    private const val SIDE_LAMBDA = 40.0
    private const val SIDE_HUBER = 0.008
    private const val SIDE_OUT_WEIGHT = 2.0
    private const val SIDE_IN_WEIGHT = 0.25
    private const val SIDE_ITERS = 4

    data class CoonsGrid(
        val u: FloatArray,
        val v: FloatArray,
        val cols: Int,
        val rows: Int,
        val maxDeviation: Double,
        val minNormJacobian: Double
    )

    private data class CyclicPoint(val u: Double, val v: Double, val angle: Double)

    /**
     * Extracts a smooth [PageBoundaryCurve] from unit-square-projected contour points `(uPts, vPts)`.
     * Returns `null` when the contour is too sparse, flat, improperly ordered, or malformed.
     */
    fun extractBoundaryCurve(
        uPts: DoubleArray,
        vPts: DoubleArray,
        nSamples: Int = DEFAULT_SAMPLES
    ): PageBoundaryCurve? {
        if (nSamples < 5 || uPts.size != vPts.size || uPts.size < MIN_CONTOUR_PTS) return null

        val ring = ArrayList<CyclicPoint>(uPts.size)
        for (i in uPts.indices) {
            val u = uPts[i]
            val v = vPts[i]
            if (!u.isFinite() || !v.isFinite()) continue
            if (u < -0.20 || u > 1.20 || v < -0.20 || v > 1.20) continue
            ring.add(CyclicPoint(u, v, atan2(v - 0.5, u - 0.5)))
        }
        val m = ring.size
        if (m < MIN_CONTOUR_PTS) return null

        // Standard (x right, y down) atan2 increases clockwise:
        // TL (~-3pi/4) -> Top -> TR (~-pi/4) -> Right -> BR (~+pi/4) -> Bottom -> BL (~+3pi/4) -> Left -> TL
        ring.sortBy { it.angle }

        fun nearestCorner(tu: Double, tv: Double): Int {
            var bestIdx = 0
            var bestD = Double.POSITIVE_INFINITY
            for (i in 0 until m) {
                val d = hypot(ring[i].u - tu, ring[i].v - tv)
                if (d < bestD) {
                    bestD = d
                    bestIdx = i
                }
            }
            return bestIdx
        }

        val idxTL = nearestCorner(0.0, 0.0)
        val idxTR = nearestCorner(1.0, 0.0)
        val idxBR = nearestCorner(1.0, 1.0)
        val idxBL = nearestCorner(0.0, 1.0)

        val dTR = (idxTR - idxTL + m) % m
        val dBR = (idxBR - idxTL + m) % m
        val dBL = (idxBL - idxTL + m) % m
        if (!(dTR in 1 until dBR && dBR < dBL && dBL < m)) return null

        val topBins = Array(nSamples) { ArrayList<Double>() }
        val rightBins = Array(nSamples) { ArrayList<Double>() }
        val botBins = Array(nSamples) { ArrayList<Double>() }
        val leftBins = Array(nSamples) { ArrayList<Double>() }

        for (step in 0..dTR) {
            val pt = ring[(idxTL + step) % m]
            topBins[binIndex(pt.u, nSamples)].add(pt.v)
        }
        for (step in dTR..dBR) {
            val pt = ring[(idxTL + step) % m]
            rightBins[binIndex(pt.v, nSamples)].add(pt.u)
        }
        for (step in dBR..dBL) {
            val pt = ring[(idxTL + step) % m]
            botBins[binIndex(pt.u, nSamples)].add(pt.v)
        }
        for (step in dBL..m) {
            val pt = ring[(idxTL + step) % m]
            leftBins[binIndex(pt.v, nSamples)].add(pt.u)
        }

        val minBins = (MIN_POPULATED_FRAC * nSamples).toInt().coerceAtLeast(3)
        val topDev = smoothEdgeWhittaker(
            bins = topBins,
            quantile = 0.20,
            nominal = 0.0,
            outwardSign = -1.0,
            minBins = minBins,
            lambda = TOP_BOT_LAMBDA,
            huberDelta = TOP_BOT_HUBER,
            outWeight = TOP_BOT_OUT_WEIGHT,
            inWeight = TOP_BOT_IN_WEIGHT,
            iters = TOP_BOT_ITERS
        ) ?: return null

        val botDev = smoothEdgeWhittaker(
            bins = botBins,
            quantile = 0.80,
            nominal = 1.0,
            outwardSign = 1.0,
            minBins = minBins,
            lambda = TOP_BOT_LAMBDA,
            huberDelta = TOP_BOT_HUBER,
            outWeight = TOP_BOT_OUT_WEIGHT,
            inWeight = TOP_BOT_IN_WEIGHT,
            iters = TOP_BOT_ITERS
        ) ?: return null

        val leftDev = smoothEdgeWhittaker(
            bins = leftBins,
            quantile = 0.20,
            nominal = 0.0,
            outwardSign = -1.0,
            minBins = minBins,
            lambda = SIDE_LAMBDA,
            huberDelta = SIDE_HUBER,
            outWeight = SIDE_OUT_WEIGHT,
            inWeight = SIDE_IN_WEIGHT,
            iters = SIDE_ITERS
        ) ?: return null

        val rightDev = smoothEdgeWhittaker(
            bins = rightBins,
            quantile = 0.80,
            nominal = 1.0,
            outwardSign = 1.0,
            minBins = minBins,
            lambda = SIDE_LAMBDA,
            huberDelta = SIDE_HUBER,
            outWeight = SIDE_OUT_WEIGHT,
            inWeight = SIDE_IN_WEIGHT,
            iters = SIDE_ITERS
        ) ?: return null

        val curve = PageBoundaryCurve(
            top = topDev.map { it.toFloat() },
            bottom = botDev.map { (1.0 + it).toFloat() },
            left = leftDev.map { it.toFloat() },
            right = rightDev.map { (1.0 + it).toFloat() }
        )
        return if (curve.isCurved()) curve else null
    }

    /**
     * Evaluates the exact Bilinear Coons Patch grid over `(rows x cols)` in unit-square space
     * from a validated [PageBoundaryCurve]. Returns `null` if corners fail to converge, spans
     * collapse, or any cell Jacobian falls below [MIN_NORM_JACOBIAN].
     */
    fun buildCoonsGrid(
        curve: PageBoundaryCurve,
        cols: Int = GRID_COLS,
        rows: Int = GRID_ROWS
    ): CoonsGrid? {
        if (!curve.isCurved() || cols < 3 || rows < 3) return null

        fun evalEdge(vals: List<Float>, coord: Double): Double {
            val n = vals.size
            val p = coord.coerceIn(0.0, 1.0) * (n - 1)
            val i0 = p.toInt().coerceIn(0, n - 2)
            val f = p - i0
            return vals[i0].toDouble() * (1.0 - f) + vals[i0 + 1].toDouble() * f
        }

        fun evalTop(u: Double) = evalEdge(curve.top, u)
        fun evalBot(u: Double) = evalEdge(curve.bottom, u)
        fun evalLeft(v: Double) = evalEdge(curve.left, v)
        fun evalRight(v: Double) = evalEdge(curve.right, v)

        fun solveCorner(uInit: Double, vInit: Double, uFn: (Double) -> Double, vFn: (Double) -> Double): Pair<Double, Double> {
            var u = uInit
            var v = vInit
            repeat(8) {
                u = uFn(v)
                v = vFn(u)
            }
            return u to v
        }

        val (u00, v00) = solveCorner(0.0, 0.0, ::evalLeft, ::evalTop)
        val (u10, v10) = solveCorner(1.0, 0.0, ::evalRight, ::evalTop)
        val (u01, v01) = solveCorner(0.0, 1.0, ::evalLeft, ::evalBot)
        val (u11, v11) = solveCorner(1.0, 1.0, ::evalRight, ::evalBot)

        if (!u00.isFinite() || !v00.isFinite() || !u10.isFinite() || !v10.isFinite() ||
            !u01.isFinite() || !v01.isFinite() || !u11.isFinite() || !v11.isFinite()
        ) {
            return null
        }

        if (abs(u00) > CORNER_MAX_DEV || abs(v00) > CORNER_MAX_DEV ||
            abs(u10 - 1.0) > CORNER_MAX_DEV || abs(v10) > CORNER_MAX_DEV ||
            abs(u01) > CORNER_MAX_DEV || abs(v01 - 1.0) > CORNER_MAX_DEV ||
            abs(u11 - 1.0) > CORNER_MAX_DEV || abs(v11 - 1.0) > CORNER_MAX_DEV
        ) {
            return null
        }

        if (u10 - u00 < MIN_EDGE_SPAN || u11 - u01 < MIN_EDGE_SPAN ||
            v01 - v00 < MIN_EDGE_SPAN || v11 - v10 < MIN_EDGE_SPAN
        ) {
            return null
        }

        val count = rows * cols
        val uGrid = FloatArray(count)
        val vGrid = FloatArray(count)
        val cDen = (cols - 1).toDouble()
        val rDen = (rows - 1).toDouble()

        for (r in 0 until rows) {
            val t = r.toDouble() / rDen
            val omT = 1.0 - t
            val vL = omT * v00 + t * v01
            val uL = evalLeft(vL)
            val vR = omT * v10 + t * v11
            val uR = evalRight(vR)

            for (c in 0 until cols) {
                val s = c.toDouble() / cDen
                val omS = 1.0 - s

                val uT = omS * u00 + s * u10
                val vT = evalTop(uT)
                val uB = omS * u01 + s * u11
                val vB = evalBot(uB)

                val bU = omS * omT * u00 + s * omT * u10 + omS * t * u01 + s * t * u11
                val bV = omS * omT * v00 + s * omT * v10 + omS * t * v01 + s * t * v11

                val u = omT * uT + t * uB + omS * uL + s * uR - bU
                val v = omT * vT + t * vB + omS * vL + s * vR - bV
                if (!u.isFinite() || !v.isFinite()) return null

                val idx = r * cols + c
                uGrid[idx] = u.toFloat()
                vGrid[idx] = v.toFloat()
            }
        }

        val nominalCellArea = 1.0 / (cDen * rDen)
        var minNormJac = Double.POSITIVE_INFINITY
        for (r in 0 until rows - 1) {
            for (c in 0 until cols - 1) {
                val k = r * cols + c
                val dudc = uGrid[k + 1].toDouble() - uGrid[k].toDouble()
                val dvdc = vGrid[k + 1].toDouble() - vGrid[k].toDouble()
                val dudr = uGrid[k + cols].toDouble() - uGrid[k].toDouble()
                val dvdr = vGrid[k + cols].toDouble() - vGrid[k].toDouble()
                val normJac = (dudc * dvdr - dudr * dvdc) / nominalCellArea
                if (!normJac.isFinite()) return null
                if (normJac < minNormJac) minNormJac = normJac
            }
        }
        if (!minNormJac.isFinite() || minNormJac < MIN_NORM_JACOBIAN) return null

        return CoonsGrid(
            u = uGrid,
            v = vGrid,
            cols = cols,
            rows = rows,
            maxDeviation = curve.maxDeviation().toDouble(),
            minNormJacobian = minNormJac
        )
    }

    private fun binIndex(coord: Double, nSamples: Int): Int {
        val pos = coord.coerceIn(0.0, 1.0) * (nSamples - 1)
        return pos.roundToInt().coerceIn(0, nSamples - 1)
    }

    /**
     * Smooths binned edge deviations using a Whittaker penalized second-difference smoother
     * `(W + lambda D2^T D2) y = W y_obs` with asymmetric IRLS Huber weights and strict
     * observed-data envelope clamping to prevent endpoint overshoot.
     */
    private fun smoothEdgeWhittaker(
        bins: Array<ArrayList<Double>>,
        quantile: Double,
        nominal: Double,
        outwardSign: Double,
        minBins: Int,
        lambda: Double,
        huberDelta: Double,
        outWeight: Double,
        inWeight: Double,
        iters: Int
    ): DoubleArray? {
        val n = bins.size
        val yObs = DoubleArray(n)
        val populated = BooleanArray(n)
        var count = 0
        var minObs = Double.POSITIVE_INFINITY
        var maxObs = Double.NEGATIVE_INFINITY

        for (i in 0 until n) {
            val vals = bins[i]
            if (vals.isEmpty()) continue
            vals.sort()
            val qIdx = ((vals.size - 1) * quantile).toInt().coerceIn(0, vals.lastIndex)
            val dev = vals[qIdx] - nominal
            if (!dev.isFinite()) continue
            yObs[i] = dev
            populated[i] = true
            count++
            if (dev < minObs) minObs = dev
            if (dev > maxObs) maxObs = dev
        }
        if (count < minBins || !minObs.isFinite() || !maxObs.isFinite()) return null

        val weights = DoubleArray(n) { i -> if (populated[i]) 1.0 else 0.0 }
        var fitted = DoubleArray(n)
        val d2Weights = doubleArrayOf(1.0, -2.0, 1.0)

        repeat(iters) {
            val a = Array(n) { DoubleArray(n) }
            val b = DoubleArray(n)

            // Data fidelity diagonal W and RHS W * y_obs.
            for (i in 0 until n) {
                a[i][i] = weights[i] + 1e-6
                if (populated[i]) {
                    b[i] = weights[i] * yObs[i]
                }
            }

            // Second-difference smoothness penalty: lambda * D2^T * D2.
            for (k in 1 until n - 1) {
                for (di in 0..2) {
                    val r = k - 1 + di
                    val wr = lambda * d2Weights[di]
                    for (dj in 0..2) {
                        val c = k - 1 + dj
                        a[r][c] += wr * d2Weights[dj]
                    }
                }
            }

            fitted = solveLinearSystem(a, b) ?: return null

            for (i in 0 until n) {
                if (!populated[i]) continue
                val residual = yObs[i] - fitted[i]
                val absR = abs(residual)
                val huberW = if (absR <= huberDelta) 1.0 else huberDelta / absR
                val asymW = if (residual * outwardSign > 0.0) outWeight else inWeight
                weights[i] = huberW * asymW
            }
        }

        val envLo = (minObs - ENVELOPE_PAD).coerceAtLeast(-MAX_DEVIATION)
        val envHi = (maxObs + ENVELOPE_PAD).coerceAtMost(MAX_DEVIATION)
        return DoubleArray(n) { i ->
            fitted[i].coerceIn(envLo, envHi).coerceIn(-MAX_DEVIATION, MAX_DEVIATION)
        }
    }

    /** Gaussian elimination with partial pivoting for small dense systems (`n <= 25`). */
    private fun solveLinearSystem(matrix: Array<DoubleArray>, rhs: DoubleArray): DoubleArray? {
        val n = rhs.size
        val a = Array(n) { r -> matrix[r].copyOf() }
        val b = rhs.copyOf()

        for (col in 0 until n) {
            var pivotRow = col
            var pivotVal = abs(a[col][col])
            for (r in col + 1 until n) {
                val v = abs(a[r][col])
                if (v > pivotVal) {
                    pivotVal = v
                    pivotRow = r
                }
            }
            if (!pivotVal.isFinite() || pivotVal < 1e-12) return null
            if (pivotRow != col) {
                val tmpRow = a[col]; a[col] = a[pivotRow]; a[pivotRow] = tmpRow
                val tmpB = b[col]; b[col] = b[pivotRow]; b[pivotRow] = tmpB
            }
            val diag = a[col][col]
            for (r in col + 1 until n) {
                val factor = a[r][col] / diag
                a[r][col] = 0.0
                for (c in col + 1 until n) {
                    a[r][c] -= factor * a[col][c]
                }
                b[r] -= factor * b[col]
            }
        }

        val x = DoubleArray(n)
        for (r in n - 1 downTo 0) {
            var sum = b[r]
            for (c in r + 1 until n) sum -= a[r][c] * x[c]
            val diag = a[r][r]
            if (abs(diag) < 1e-12 || !diag.isFinite()) return null
            x[r] = sum / diag
            if (!x[r].isFinite()) return null
        }
        return x
    }
}
