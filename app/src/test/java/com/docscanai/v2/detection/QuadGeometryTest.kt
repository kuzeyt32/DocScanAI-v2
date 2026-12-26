package com.docscanai.v2.detection

import com.docscanai.v2.detection.QuadGeometry.Vec2
import kotlin.math.abs
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class QuadGeometryTest {

    @Test
    fun orderQuadCw_and_convexity_onRotatedTrapezoid() {
        val shuffled = arrayOf(Vec2(180.0, 200.0), Vec2(30.0, 40.0), Vec2(20.0, 190.0), Vec2(160.0, 30.0))
        val ordered = QuadGeometry.orderQuadCw(shuffled)
        assertTrue(QuadGeometry.isConvexQuad(ordered))
        assertEquals(30.0, ordered[0].x, 1e-6)
        assertEquals(160.0, ordered[1].x, 1e-6)
        assertEquals(180.0, ordered[2].x, 1e-6)
        assertEquals(20.0, ordered[3].x, 1e-6)
    }

    @Test
    fun greedyCircumscribingQuad_enclosesCurvedOctagonWithoutSlicing() {
        // Rectangle with bowed top & bottom midpoints (classic curved open-book hull).
        val hull = arrayOf(
            Vec2(50.0, 50.0),
            Vec2(125.0, 34.0), // bowed top edge
            Vec2(200.0, 50.0),
            Vec2(208.0, 125.0),
            Vec2(200.0, 200.0),
            Vec2(125.0, 216.0), // bowed bottom edge
            Vec2(50.0, 200.0),
            Vec2(42.0, 125.0)
        )
        val meq = QuadGeometry.greedyCircumscribingQuad(hull)
        assertNotNull(meq)
        meq!!
        assertTrue(QuadGeometry.isConvexQuad(meq))
        val meqArea = QuadGeometry.polygonArea(meq)
        assertTrue("MEQ must enclose hull area", meqArea >= QuadGeometry.polygonArea(hull) - 1.0)
        // Verify every hull point lies on or inside the MEQ (CW orientation).
        for (p in hull) {
            for (i in 0 until 4) {
                val a = meq[i]
                val b = meq[(i + 1) % 4]
                val cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)
                assertTrue("Hull point $p sliced outside edge $i (cross=$cross)", cross >= -1e-2)
            }
        }
    }

    @Test
    fun refitQuadHuberOuter_staysTightOnFlatAndShiftsOutwardOnCurvedBow() {
        val pts = ArrayList<Vec2>()
        for (i in 0..40) {
            val t = i / 40.0
            val x = 50.0 + 150.0 * t
            val bow = 14.0 * sin(Math.PI * t)
            pts.add(Vec2(x, 60.0 - bow)) // top edge bows UP
            pts.add(Vec2(x, 200.0))      // flat bottom edge
        }
        for (i in 1 until 40) {
            val y = 60.0 + 140.0 * (i / 40.0)
            pts.add(Vec2(50.0, y))
            pts.add(Vec2(200.0, y))
        }
        val seed = arrayOf(Vec2(50.0, 60.0), Vec2(200.0, 60.0), Vec2(200.0, 200.0), Vec2(50.0, 200.0))
        val refit = QuadGeometry.refitQuadHuberOuter(pts.toTypedArray(), seed)
        assertNotNull(refit)
        refit!!
        assertTrue("Top edge must shift upward to clear curved bow: ${refit[0].y}", refit[0].y <= 51.0)
        assertTrue("Flat bottom edge must stay tight: ${refit[3].y}", abs(refit[3].y - 200.0) <= 3.0)
    }

    @Test
    fun asymmetricSoftIou_prefersEnclosingOverSlicing() {
        val probs = FloatArray(100)
        for (i in 0 until 50) probs[i] = 1f
        // Slice 5 foreground pixels (mask covers 45 fg, misses 5 fg)
        val sliced = ByteArray(100) { i -> if (i < 45) 1 else 0 }
        // Enclose all 50 foreground pixels + 5 background pixels
        val enclosed = ByteArray(100) { i -> if (i < 55) 1 else 0 }
        val sSliced = QuadGeometry.asymmetricSoftIou(sliced, probs, minAreaRatio = 0.05, fnPenalty = 1.6)
        val sEnclosed = QuadGeometry.asymmetricSoftIou(enclosed, probs, minAreaRatio = 0.05, fnPenalty = 1.6)
        assertTrue("Expected enclosing ($sEnclosed) > slicing ($sSliced)", sEnclosed > sSliced)
    }
}
