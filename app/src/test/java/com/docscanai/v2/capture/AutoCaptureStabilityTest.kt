package com.docscanai.v2.capture

import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AutoCaptureStabilityTest {

    private fun quad(left: Float, top: Float, right: Float, bottom: Float) = Quad(
        topLeft = Point(left, top),
        topRight = Point(right, top),
        bottomRight = Point(right, bottom),
        bottomLeft = Point(left, bottom)
    )

    private val q = quad(100f, 100f, 400f, 600f)
    private val qHalfOverlap = quad(200f, 100f, 500f, 600f)
    private val qFar = quad(700f, 900f, 1000f, 1400f)

    @Test
    fun threeConsistentPassingQuads_fireOnThirdOnly() {
        val stability = AutoCaptureStability(requiredFrames = 3, minIou = 0.85)
        val d1 = stability.update(q)
        assertEquals(1, d1.stableCount)
        assertFalse(d1.fire)

        val d2 = stability.update(q)
        assertEquals(2, d2.stableCount)
        assertFalse(d2.fire)

        val d3 = stability.update(q)
        assertEquals(3, d3.stableCount)
        assertTrue(d3.fire)
        assertEquals(1.0, d3.iou, 1e-9)
    }

    @Test
    fun twoPassingThenOneFailing_neverFires() {
        val stability = AutoCaptureStability(requiredFrames = 3, minIou = 0.85)
        assertFalse(stability.update(q).fire)
        assertFalse(stability.update(q).fire)

        val failed = stability.update(null)
        assertEquals(0, failed.stableCount)
        assertFalse(failed.fire)

        val restart = stability.update(q)
        assertEquals(1, restart.stableCount)
        assertFalse(restart.fire)
    }

    @Test
    fun quadJumpWithIouHalf_neverFires() {
        assertEquals(0.5, AutoCaptureStability.iouOf(q, qHalfOverlap), 0.02)
        val stability = AutoCaptureStability(requiredFrames = 3, minIou = 0.85)
        assertFalse(stability.update(q).fire)
        assertFalse(stability.update(q).fire)

        val jumped = stability.update(qHalfOverlap)
        assertEquals(1, jumped.stableCount)
        assertFalse(jumped.fire)
        assertEquals(0.5, jumped.iou, 0.02)
    }

    @Test
    fun iouOf_identicalIsOne_andDisjointIsZero() {
        assertEquals(1.0, AutoCaptureStability.iouOf(q, q), 1e-9)
        assertEquals(0.0, AutoCaptureStability.iouOf(q, qFar), 1e-9)
    }

    @Test
    fun reset_clearsTheWindow() {
        val stability = AutoCaptureStability(requiredFrames = 3, minIou = 0.85)
        stability.update(q)
        stability.update(q)
        assertEquals(2, stability.stableCount)
        stability.reset()
        assertEquals(0, stability.stableCount)
        assertFalse(stability.update(q).fire)
    }

    @Test
    fun nonFiniteQuad_returnsZeroIouAndResetsStability() {
        val nanQuad = Quad(
            topLeft = Point(Float.NaN, 100f),
            topRight = Point(400f, 100f),
            bottomRight = Point(400f, 600f),
            bottomLeft = Point(100f, 600f)
        )
        val infQuad = Quad(
            topLeft = Point(Float.POSITIVE_INFINITY, 100f),
            topRight = Point(400f, 100f),
            bottomRight = Point(400f, 600f),
            bottomLeft = Point(100f, 600f)
        )
        assertEquals(0.0, AutoCaptureStability.iouOf(q, nanQuad), 0.0)
        assertEquals(0.0, AutoCaptureStability.iouOf(q, infQuad), 0.0)

        val stability = AutoCaptureStability(requiredFrames = 3, minIou = 0.85)
        assertFalse(stability.update(q).fire)
        assertFalse(stability.update(q).fire)
        val afterNan = stability.update(nanQuad)
        assertEquals(0.0, afterNan.iou, 0.0)
        assertEquals(1, afterNan.stableCount)
        assertFalse(afterNan.fire)
    }
}
