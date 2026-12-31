package com.docscanai.v2.imaging

import kotlin.math.abs
import kotlin.math.pow
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ClassicalEnhancerTest {

    @Test
    fun gammaLut_matchesDoublePowWithinTolerance() {
        for (exp in doubleArrayOf(1.08, 0.7, 1.8)) {
            val lut = ClassicalEnhancer.buildGammaLut(exp)
            for (i in 0..200) {
                val x = i / 200f
                val got = ClassicalEnhancer.evalGammaLut(lut, x)
                val expected = x.toDouble().pow(exp).toFloat()
                assertTrue(
                    "LUT mismatch at exp=$exp x=$x: got=$got expected=$expected",
                    abs(got - expected) < 5e-4f
                )
            }
        }
    }

    @Test
    fun sampleBilinear_interpolatesCornersAndCenter() {
        val map = floatArrayOf(
            0f, 10f,
            20f, 30f
        )
        assertEquals(0f, ClassicalEnhancer.sampleBilinear(map, 0, 2, 0, 1, 0f, 1f, 0f, 1f), 1e-6f)
        assertEquals(10f, ClassicalEnhancer.sampleBilinear(map, 0, 2, 0, 1, 1f, 0f, 0f, 1f), 1e-6f)
        assertEquals(20f, ClassicalEnhancer.sampleBilinear(map, 0, 2, 0, 1, 0f, 1f, 1f, 0f), 1e-6f)
        assertEquals(30f, ClassicalEnhancer.sampleBilinear(map, 0, 2, 0, 1, 1f, 0f, 1f, 0f), 1e-6f)
        assertEquals(15f, ClassicalEnhancer.sampleBilinear(map, 0, 2, 0, 1, 0.5f, 0.5f, 0.5f, 0.5f), 1e-6f)
    }

    @Test
    fun sauvolaThresholdWithFloor_preventsHollowSolidBlack() {
        // Uniform dark region (e.g. inside a black heading or QR finder square): mean=25, std=0.
        // Without a floor, raw Sauvola is 25 * 0.84 = 21 < 25, falsely turning the pixel WHITE.
        val thresh = ClassicalEnhancer.sauvolaThresholdWithFloor(mean = 25f, std = 0f)
        assertTrue("Expected threshold ($thresh) > 25 so dark interior stays BLACK", thresh > 25f)
        assertEquals(ClassicalEnhancer.SAUVOLA_DARK_FLOOR, thresh, 1e-5f)

        // Bright textured paper: threshold behaves like normal Sauvola (> floor).
        val paperThresh = ClassicalEnhancer.sauvolaThresholdWithFloor(mean = 220f, std = 18f)
        assertTrue("Expected paper threshold > floor, got $paperThresh", paperThresh > 180f)
    }
}
