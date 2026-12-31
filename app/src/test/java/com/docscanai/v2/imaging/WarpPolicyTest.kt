package com.docscanai.v2.imaging

import com.docscanai.v2.data.PageSagitta
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class WarpPolicyTest {

    private val gw = 11
    private val gh = 15

    private fun identityGrid(): Pair<FloatArray, FloatArray> {
        val u = FloatArray(gw * gh)
        val v = FloatArray(gw * gh)
        for (r in 0 until gh) {
            val v0 = r.toFloat() / (gh - 1)
            for (c in 0 until gw) {
                val u0 = c.toFloat() / (gw - 1)
                val k = r * gw + c
                u[k] = u0
                v[k] = v0
            }
        }
        return u to v
    }

    @Test
    fun flatGrid_returnsZeroStrengthIdentity() {
        val (u, v) = identityGrid()
        val refined = WarpPolicy.refineGrid(u, v, gw, gh)
        assertEquals(0.0, refined.strength, 0.0)
        assertEquals(0.0, refined.stats.curvature, 1e-6)
    }

    @Test
    fun pureLinearTilt_fromCrookedCrop_returnsZeroStrength() {
        val (u, v) = identityGrid()
        // Add a strong linear shift + shear (affine tilt, zero curvature).
        for (r in 0 until gh) {
            val v0 = r.toDouble() / (gh - 1)
            for (c in 0 until gw) {
                val u0 = c.toDouble() / (gw - 1)
                val k = r * gw + c
                u[k] = (u0 + 0.04 * (v0 - 0.5) + 0.02).toFloat()
                v[k] = (v0 - 0.03 * (u0 - 0.5)).toFloat()
            }
        }
        val refined = WarpPolicy.refineGrid(u, v, gw, gh)
        assertEquals(0.0, refined.strength, 0.0)
    }

    @Test
    fun curvedBookGrid_activatesAndClampsStrictlyInsideUnitSquare() {
        val (u, v) = identityGrid()
        // Smooth arch typical of an open book spine/page bow.
        for (r in 0 until gh) {
            val v0 = r.toDouble() / (gh - 1)
            for (c in 0 until gw) {
                val u0 = c.toDouble() / (gw - 1)
                val k = r * gw + c
                val arch = 0.065 * sin(Math.PI * u0) * (0.4 + 0.6 * sin(Math.PI * v0))
                v[k] = (v0 + arch).toFloat()
            }
        }
        val refined = WarpPolicy.refineGrid(u, v, gw, gh)
        assertTrue("Expected positive dewarp strength, got ${refined.strength}", refined.strength > 0.2)
        assertTrue(refined.u.all { it in 0f..1f && it.isFinite() })
        assertTrue(refined.v.all { it in 0f..1f && it.isFinite() })
    }

    @Test
    fun wildlyOutOfBoundsGrid_returnsZeroStrength() {
        val (u, v) = identityGrid()
        for (i in u.indices) {
            u[i] = 1.4f
            v[i] = -0.3f
        }
        val refined = WarpPolicy.refineGrid(u, v, gw, gh)
        assertEquals(0.0, refined.strength, 0.0)
        assertTrue(refined.stats.oobFraction > WarpPolicy.MAX_OOB_FRACTION)
    }

    @Test
    fun curvedBookGridWithSagitta_recoversBowedMarginWithinMaskBounds() {
        val (u, v) = identityGrid()
        val sagitta = PageSagitta(top = 0.04, bottom = 0.04)
        for (r in 0 until gh) {
            val v0 = r.toDouble() / (gh - 1)
            for (c in 0 until gw) {
                val u0 = c.toDouble() / (gw - 1)
                val k = r * gw + c
                // Strong top/bottom outward bow typical of an open thick book.
                val arch = 0.06 * sin(Math.PI * u0) * (if (v0 < 0.5) -1.0 else 1.0)
                v[k] = (v0 + arch).toFloat()
            }
        }
        val refined = WarpPolicy.refineGrid(u, v, gw, gh, sagitta)
        assertTrue("Expected positive dewarp strength, got ${refined.strength}", refined.strength > 0.2)
        val minV = refined.v.minOrNull() ?: 0f
        val maxV = refined.v.maxOrNull() ?: 0f
        assertTrue("Expected top sagitta recovery < 0.0, got $minV", minV < 0f)
        assertTrue("Expected bottom sagitta recovery > 1.0, got $maxV", maxV > 1f)
        assertTrue("Expected top clamp >= -0.055, got $minV", minV >= -0.055f)
        assertTrue("Expected bottom clamp <= 1.055, got $maxV", maxV <= 1.055f)
    }

    @Test
    fun tinyNoiseSagitta_staysInFlatMode() {
        val (u, v) = identityGrid()
        val noise = PageSagitta(left = 0.005, right = 0.004, top = 0.002, bottom = 0.003)
        for (r in 0 until gh) {
            val v0 = r.toDouble() / (gh - 1)
            for (c in 0 until gw) {
                val u0 = c.toDouble() / (gw - 1)
                val k = r * gw + c
                val arch = 0.06 * sin(Math.PI * u0) * (if (v0 < 0.5) -1.0 else 1.0)
                v[k] = (v0 + arch).toFloat()
            }
        }
        val refined = WarpPolicy.refineGrid(u, v, gw, gh, noise)
        val minV = refined.v.minOrNull() ?: 0f
        val maxV = refined.v.maxOrNull() ?: 0f
        assertTrue("Flat mode must keep minV >= 0.0, got $minV", minV >= 0f)
        assertTrue("Flat mode must keep maxV <= 1.0, got $maxV", maxV <= 1f)
    }

    @Test
    fun malformedSagitta_sanitizedWithoutThrowing() {
        val (u, v) = identityGrid()
        val bad = PageSagitta(
            left = -2.0,
            right = Double.NaN,
            top = 0.9,
            bottom = Double.POSITIVE_INFINITY
        )
        val refined = WarpPolicy.refineGrid(u, v, gw, gh, bad)
        assertTrue(refined.u.all { it.isFinite() })
        assertTrue(refined.v.all { it.isFinite() })
    }

    @Test
    fun minJacobian_detectsIdentityScaleFoldMirrorAndInvalid() {
        val w = 200
        val h = 200
        val idX = FloatArray(w * h) { i -> (i % w).toFloat() }
        val idY = FloatArray(w * h) { i -> (i / w).toFloat() }
        assertEquals(1.0, WarpPolicy.minJacobian(idX, idY, w, h), 1e-4)

        val scX = FloatArray(w * h) { i -> (i % w) * 1.5f }
        val scY = FloatArray(w * h) { i -> (i / w) * 1.5f }
        assertEquals(2.25, WarpPolicy.minJacobian(scX, scY, w, h), 1e-3)

        val mirX = FloatArray(w * h) { i -> (w - 1 - (i % w)).toFloat() }
        assertTrue(WarpPolicy.minJacobian(mirX, idY, w, h) < 0.0)

        val foldY = idY.copyOf()
        for (y in 96..104) {
            for (x in 0 until w) {
                foldY[y * w + x] = (200 - y).toFloat()
            }
        }
        assertTrue(WarpPolicy.minJacobian(idX, foldY, w, h) <= 0.0)

        assertTrue(WarpPolicy.minJacobian(FloatArray(4), FloatArray(4), w, h).isNaN())
        assertEquals(1.0, WarpPolicy.minJacobian(idX, idY, 2, 2), 1e-6)
    }

    @Test
    fun alignCornersInverseMatrix_mapsExactPageCorners() {
        val gridCols = 31
        val gridRows = 45
        val pageW = 1800
        val pageH = 2600
        val m = NeuralGridDewarp.alignCornersInverseMatrix(gridCols, gridRows, pageW, pageH)
        assertEquals(0.0, m[0] * 0 + m[1] * 0 + m[2], 1e-9)
        assertEquals(0.0, m[3] * 0 + m[4] * 0 + m[5], 1e-9)
        assertEquals((gridCols - 1).toDouble(), m[0] * (pageW - 1) + m[2], 1e-6)
        assertEquals((gridRows - 1).toDouble(), m[4] * (pageH - 1) + m[5], 1e-6)
    }

    @Test
    fun rotateGridCcw90_mapsPortraitCornersToLandscape() {
        val gw = 3
        val gh = 4
        val uPort = FloatArray(gw * gh) { idx -> (idx % gw).toFloat() / (gw - 1) }
        val vPort = FloatArray(gw * gh) { idx -> (idx / gw).toFloat() / (gh - 1) }
        val (uLand, vLand) = NeuralGridDewarp.rotateGridCcw90(uPort, vPort, gw, gh)
        // Top-left (0, 0) in landscape corresponds to top-right (gw-1, 0) in CW-rotated portrait.
        assertEquals(0f, uLand[0], 1e-6f)
        assertEquals(0f, vLand[0], 1e-6f)
        // Bottom-right (gridCols-1, gridRows-1) -> (1, 1).
        assertEquals(1f, uLand[gw * gh - 1], 1e-6f)
        assertEquals(1f, vLand[gw * gh - 1], 1e-6f)
    }
}
