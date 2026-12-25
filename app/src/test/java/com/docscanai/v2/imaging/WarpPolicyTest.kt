package com.docscanai.v2.imaging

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
}
