package com.docscanai.v2.detection

import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class QuadKalmanFilterTest {

    private fun rectQuad(l: Float, t: Float, r: Float, b: Float) = Quad(
        topLeft = Point(l, t),
        topRight = Point(r, t),
        bottomRight = Point(r, b),
        bottomLeft = Point(l, b)
    )

    @Test
    fun firstMeasurement_initializesExactQuad() {
        val kf = QuadKalmanFilter()
        val m = rectQuad(0.1f, 0.2f, 0.9f, 0.8f)
        val out = kf.update(m, timestampMs = 100L)
        assertNotNull(out)
        assertEquals(0.1f, out!!.topLeft.x, 1e-5f)
        assertEquals(0.8f, out.bottomRight.y, 1e-5f)
    }

    @Test
    fun smallJitter_isSmoothedBelowRawDelta() {
        val kf = QuadKalmanFilter()
        val base = rectQuad(0.1f, 0.1f, 0.9f, 0.9f)
        kf.update(base, timestampMs = 0L)
        // Stabilize covariance slightly across a few steady frames
        var t = 33L
        repeat(4) {
            kf.update(base, timestampMs = t)
            t += 33L
        }
        val jittered = rectQuad(0.12f, 0.10f, 0.92f, 0.90f)
        val filtered = kf.update(jittered, timestampMs = t)!!
        val rawDelta = abs(jittered.topLeft.x - base.topLeft.x)
        val filteredDelta = abs(filtered.topLeft.x - base.topLeft.x)
        assertTrue(
            "expected filtered delta $filteredDelta < raw delta $rawDelta",
            filteredDelta < rawDelta
        )
    }

    @Test
    fun sharpJumpLowIou_hardResetsImmediately() {
        val kf = QuadKalmanFilter()
        val first = rectQuad(0.05f, 0.05f, 0.40f, 0.40f)
        kf.update(first, timestampMs = 0L)
        val jumped = rectQuad(0.55f, 0.55f, 0.95f, 0.95f)
        val out = kf.update(jumped, timestampMs = 40L)!!
        assertEquals(jumped.topLeft.x, out.topLeft.x, 1e-5f)
        assertEquals(jumped.bottomRight.y, out.bottomRight.y, 1e-5f)
    }

    @Test
    fun missedFrames_holdBrieflyThenClearAfterTolerance() {
        val kf = QuadKalmanFilter(lostFrameTolerance = 5)
        val q = rectQuad(0.2f, 0.2f, 0.8f, 0.8f)
        kf.update(q, timestampMs = 0L)

        // 1..4 consecutive misses still return predicted quad
        for (i in 1..4) {
            assertNotNull("miss $i should still hold quad", kf.update(null, timestampMs = i * 40L))
        }
        // 5th consecutive miss clears tracking state
        assertNull("5th miss should clear quad", kf.update(null, timestampMs = 200L))
        assertNull(kf.currentQuad)
    }

    @Test
    fun nonFiniteQuad_isTreatedAsMissWithoutPoisoningState() {
        val kf = QuadKalmanFilter(lostFrameTolerance = 5)
        val q = rectQuad(0.2f, 0.2f, 0.8f, 0.8f)
        kf.update(q, timestampMs = 0L)

        val nanQuad = Quad(
            topLeft = Point(Float.NaN, 0.2f),
            topRight = Point(0.8f, 0.2f),
            bottomRight = Point(0.8f, 0.8f),
            bottomLeft = Point(0.2f, 0.8f)
        )
        val out = kf.update(nanQuad, timestampMs = 40L)
        assertNotNull(out)
        assertTrue(out!!.points.all { it.x.isFinite() && it.y.isFinite() })
    }

    @Test
    fun cyclicCornerIndexFlip_near45Deg_doesNotTwistOrCollapseQuad() {
        val kf = QuadKalmanFilter()
        // Near-square diamond rotated ~45 deg inside [0, 1]
        val base = Quad(
            topLeft = Point(0.50f, 0.20f),
            topRight = Point(0.80f, 0.50f),
            bottomRight = Point(0.50f, 0.80f),
            bottomLeft = Point(0.20f, 0.50f)
        )
        kf.update(base, timestampMs = 0L)
        // Simulate 1-step cyclic index shift from orderQuadCw jitter (same polygon!)
        val shifted = Quad(
            topLeft = Point(0.20f, 0.50f),
            topRight = Point(0.50f, 0.20f),
            bottomRight = Point(0.80f, 0.50f),
            bottomLeft = Point(0.50f, 0.80f)
        )
        val out = kf.update(shifted, timestampMs = 33L)!!
        // Corner 0 must stay near (0.50, 0.20), NOT jump toward (0.20, 0.50) midpoint!
        assertEquals(0.50f, out.topLeft.x, 0.02f)
        assertEquals(0.20f, out.topLeft.y, 0.02f)
        assertEquals(0.80f, out.topRight.x, 0.02f)
        assertEquals(0.50f, out.topRight.y, 0.02f)
    }

    @Test
    fun stationaryQuadWithJitterAndDroppedFrames_doesNotDriftOutward() {
        val kf = QuadKalmanFilter(lostFrameTolerance = 5)
        val base = rectQuad(0.15f, 0.20f, 0.85f, 0.80f)
        var t = 0L
        var last: Quad? = kf.update(base, timestampMs = t)
        for (frame in 1..30) {
            t += 180L
            val measured = if (frame % 7 == 0 || frame % 7 == 1) {
                null
            } else {
                val sign = if (frame % 2 == 0) 1f else -1f
                val j = 0.006f * sign
                rectQuad(
                    0.15f + j,
                    0.20f - j,
                    0.85f + j,
                    0.80f - j
                )
            }
            last = kf.update(measured, timestampMs = t)
            assertNotNull("frame $frame should stay tracked", last)
            for (i in 0 until 4) {
                val p = last!!.points[i]
                val b = base.points[i]
                assertTrue(
                    "corner $i drifted at frame $frame: got ($p) vs base ($b)",
                    abs(p.x - b.x) < 0.025f && abs(p.y - b.y) < 0.025f
                )
            }
        }
    }

    @Test
    fun nanConfidenceAndOutOfBoundsSnap_stayFiniteAndClamped() {
        val kf = QuadKalmanFilter()
        val oob = rectQuad(-0.1f, -0.05f, 1.15f, 1.08f)
        val first = kf.update(oob, timestampMs = 0L, confidence = Float.NaN)!!
        assertTrue(first.points.all { it.x in 0f..1f && it.y in 0f..1f && it.x.isFinite() && it.y.isFinite() })

        val next = kf.update(rectQuad(0.05f, 0.05f, 0.95f, 0.95f), timestampMs = 33L, confidence = Float.NaN)!!
        assertTrue(next.points.all { it.x in 0f..1f && it.y in 0f..1f && it.x.isFinite() && it.y.isFinite() })
    }
}
