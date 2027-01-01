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
    fun twoPassingThenOneNullGrace_holdsThenTwoNullsReset() {
        val stability = AutoCaptureStability(requiredFrames = 3, minIou = 0.85)
        assertFalse(stability.update(q).fire)
        assertFalse(stability.update(q).fire)

        // Single missed frame keeps the stability window alive without firing.
        val graced = stability.update(null)
        assertEquals(2, graced.stableCount)
        assertFalse(graced.fire)

        // Second consecutive miss clears the window completely.
        val reset = stability.update(null)
        assertEquals(0, reset.stableCount)
        assertFalse(reset.fire)

        val restart = stability.update(q)
        assertEquals(1, restart.stableCount)
        assertFalse(restart.fire)
    }

    @Test
    fun slowDriftFromAnchor_resetsWindow() {
        val stability = AutoCaptureStability(requiredFrames = 4, minIou = 0.85)
        val q0 = quad(100f, 100f, 400f, 600f)
        val q1 = quad(120f, 100f, 420f, 600f) // ~0.875 vs q0
        val q2 = quad(140f, 100f, 440f, 600f) // ~0.875 vs q1, but ~0.76 vs q0!
        assertEquals(1, stability.update(q0).stableCount)
        assertEquals(2, stability.update(q1).stableCount)
        val drifted = stability.update(q2)
        assertEquals(1, drifted.stableCount)
        assertFalse(drifted.fire)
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
