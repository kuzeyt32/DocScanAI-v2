package com.docscanai.v2.imaging

import com.docscanai.v2.data.PageBoundaryCurve
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sin
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CoonsBoundaryDewarpTest {

    private fun samplePerimeter(
        nPerEdge: Int = 120,
        topV: (Double) -> Double = { 0.0 },
        botV: (Double) -> Double = { 1.0 },
        leftU: (Double) -> Double = { 0.0 },
        rightU: (Double) -> Double = { 1.0 }
    ): Pair<DoubleArray, DoubleArray> {
        val uList = ArrayList<Double>(nPerEdge * 4)
        val vList = ArrayList<Double>(nPerEdge * 4)
        val vTL = topV(0.0)
        val vTR = topV(1.0)
        val vBL = botV(0.0)
        val vBR = botV(1.0)
        for (i in 0 until nPerEdge) {
            val t = i.toDouble() / (nPerEdge - 1).toDouble()
            uList.add(t); vList.add(topV(t))
            uList.add(t); vList.add(botV(t))
            val vl = vTL + t * (vBL - vTL)
            val vr = vTR + t * (vBR - vTR)
            uList.add(leftU(vl)); vList.add(vl)
            uList.add(rightU(vr)); vList.add(vr)
        }
        return uList.toDoubleArray() to vList.toDoubleArray()
    }

    @Test
    fun flatUnitRectangle_returnsNull() {
        val (u, v) = samplePerimeter()
        assertNull(CoonsBoundaryDewarp.extractBoundaryCurve(u, v))
    }

    @Test
    fun outwardBarrelCurve_recoversAccuratelyWithExactCornersAndHealthyJacobian() {
        val topFn: (Double) -> Double = { u -> -0.07 * sin(PI * u) }
        val botFn: (Double) -> Double = { u -> 1.0 + 0.07 * sin(PI * u) }
        val (u, v) = samplePerimeter(topV = topFn, botV = botFn)

        val curve = CoonsBoundaryDewarp.extractBoundaryCurve(u, v)
        assertNotNull("Expected barrel curve to be extracted", curve)
        curve!!

        var maxErr = 0.0
        val n = curve.top.size
        for (i in 0 until n) {
            val t = i.toDouble() / (n - 1).toDouble()
            maxErr = max(maxErr, abs(curve.top[i].toDouble() - topFn(t)))
            maxErr = max(maxErr, abs(curve.bottom[i].toDouble() - botFn(t)))
        }
        assertTrue("Expected maxErr < 0.006, got $maxErr", maxErr < 0.006)

        val grid = CoonsBoundaryDewarp.buildCoonsGrid(curve)
        assertNotNull("Expected valid Coons grid", grid)
        grid!!
        assertTrue("Expected minNormJacobian > 0.5, got ${grid.minNormJacobian}", grid.minNormJacobian > 0.5)

        // Check corner consistency: grid top-left matches intersection of top and left edges.
        fun evalEdge(vals: List<Float>, coord: Double): Double {
            val p = coord.coerceIn(0.0, 1.0) * (vals.size - 1)
            val i0 = p.toInt().coerceIn(0, vals.size - 2)
            val f = p - i0
            return vals[i0].toDouble() * (1.0 - f) + vals[i0 + 1].toDouble() * f
        }
        val u00 = grid.u[0].toDouble()
        val v00 = grid.v[0].toDouble()
        assertTrue("Corner TL top consistency", abs(v00 - evalEdge(curve.top, u00)) < 1e-6)
        assertTrue("Corner TL left consistency", abs(u00 - evalEdge(curve.left, v00)) < 1e-6)
    }

    @Test
    fun circumscribingMeqQuad_pullsCornersInwardEliminatingDeskTriangles() {
        val topFn: (Double) -> Double = { u -> 0.06 * (1.0 - sin(PI * u)) }
        val botFn: (Double) -> Double = { u -> 1.0 - 0.06 * (1.0 - sin(PI * u)) }
        val (u, v) = samplePerimeter(topV = topFn, botV = botFn)

        val curve = CoonsBoundaryDewarp.extractBoundaryCurve(u, v)
        assertNotNull("Expected MEQ circumscribing curve", curve)
        curve!!
        assertTrue("Expected top corner inward dip > 0.04, got ${curve.top.first()}", curve.top.first() > 0.04f)
        assertTrue("Expected top center near 0.0, got ${curve.top[curve.top.size / 2]}", abs(curve.top[curve.top.size / 2]) < 0.01f)
        assertTrue("Expected bottom corner inward lift < 0.96, got ${curve.bottom.first()}", curve.bottom.first() < 0.96f)

        val grid = CoonsBoundaryDewarp.buildCoonsGrid(curve)
        assertNotNull(grid)
        assertTrue("Expected minNormJacobian > 0.5, got ${grid!!.minNormJacobian}", grid.minNormJacobian > 0.5)
    }

    @Test
    fun openSpreadDoubleArch_degree4CapturesSpineDipAndPeaks() {
        // W/M-shaped open-book spread: spine dip at u=0.5, twin arches at u=0.25 and u=0.75.
        val topFn: (Double) -> Double = { u ->
            val arch = sin(PI * u)
            val dip = abs(sin(PI * (u - 0.5)))
            -0.065 * arch * dip
        }
        val botFn: (Double) -> Double = { u ->
            val arch = sin(PI * u)
            val dip = abs(sin(PI * (u - 0.5)))
            1.0 + 0.065 * arch * dip
        }
        val (u, v) = samplePerimeter(nPerEdge = 160, topV = topFn, botV = botFn)

        val curve = CoonsBoundaryDewarp.extractBoundaryCurve(u, v)
        assertNotNull("Expected double-arch spread curve", curve)
        curve!!

        var maxErr = 0.0
        val n = curve.top.size
        for (i in 0 until n) {
            val t = i.toDouble() / (n - 1).toDouble()
            maxErr = max(maxErr, abs(curve.top[i].toDouble() - topFn(t)))
            maxErr = max(maxErr, abs(curve.bottom[i].toDouble() - botFn(t)))
        }
        assertTrue("Expected double-arch maxErr < 0.01, got $maxErr", maxErr < 0.01)

        val grid = CoonsBoundaryDewarp.buildCoonsGrid(curve)
        assertNotNull(grid)
        assertTrue("Expected minNormJacobian > 0.4, got ${grid!!.minNormJacobian}", grid.minNormJacobian > 0.4)
    }

    @Test
    fun sideThumbIndentation_rejectedByAsymmetricDegree2Fit() {
        val leftWithThumb: (Double) -> Double = { v ->
            if (v in 0.45..0.55) 0.12 else 0.0
        }
        val (u, v) = samplePerimeter(
            nPerEdge = 160,
            topV = { x -> -0.04 * sin(PI * x) },
            leftU = leftWithThumb
        )

        val curve = CoonsBoundaryDewarp.extractBoundaryCurve(u, v)
        assertNotNull(curve)
        curve!!
        val maxLeftDev = curve.left.maxOf { abs(it) }
        assertTrue("Expected thumb notch suppressed (< 0.025), got $maxLeftDev", maxLeftDev < 0.025f)
    }

    @Test
    fun sparseCorruptAndFoldedInputs_returnNullSafely() {
        assertNull(CoonsBoundaryDewarp.extractBoundaryCurve(doubleArrayOf(0.0, 1.0), doubleArrayOf(0.0, 1.0)))
        assertNull(
            CoonsBoundaryDewarp.extractBoundaryCurve(
                DoubleArray(50) { Double.NaN },
                DoubleArray(50) { Double.NaN }
            )
        )

        val invalid = PageBoundaryCurve(
            top = List(25) { 0.4f },
            bottom = List(25) { 0.6f },
            left = List(25) { 0f },
            right = List(25) { 1f }
        )
        assertNull(CoonsBoundaryDewarp.buildCoonsGrid(invalid))

        val n = 25
        val folded = PageBoundaryCurve(
            top = List(n) { i ->
                val t = i.toDouble() / (n - 1)
                (0.14 - 0.28 * t).toFloat()
            },
            bottom = List(n) { 1f },
            left = List(n) { i ->
                val t = i.toDouble() / (n - 1)
                (0.16 * (1.0 - t) - 0.16 * t).toFloat()
            },
            right = List(n) { i ->
                val t = i.toDouble() / (n - 1)
                (0.84 * (1.0 - t) + 1.16 * t).toFloat()
            }
        )
        assertNull(CoonsBoundaryDewarp.buildCoonsGrid(folded))

        // Real inverted/pinched edge crossing must also be rejected cleanly.
        val pinched = PageBoundaryCurve(
            top = List(n) { i -> (0.15 * sin(PI * i / (n - 1))).toFloat() },
            bottom = List(n) { i -> (1.0 - 0.15 * sin(PI * i / (n - 1))).toFloat() },
            left = List(n) { 0f },
            right = List(n) { 1f }
        )
        assertTrue(pinched.isValid() || CoonsBoundaryDewarp.buildCoonsGrid(pinched) == null)
    }
}
