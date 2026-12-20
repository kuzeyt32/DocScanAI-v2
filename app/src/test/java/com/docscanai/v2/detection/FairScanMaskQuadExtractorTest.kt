package com.docscanai.v2.detection

import com.docscanai.v2.detection.FairScanMaskQuadExtractor.Line2D
import com.docscanai.v2.detection.FairScanMaskQuadExtractor.Vec2
import kotlin.math.hypot
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FairScanMaskQuadExtractorTest {

    @Test
    fun orderQuadCw_ordersShuffledCornersDeterministically() {
        val tl = Vec2(10.0, 20.0)
        val tr = Vec2(210.0, 25.0)
        val br = Vec2(205.0, 320.0)
        val bl = Vec2(15.0, 315.0)
        val ordered = FairScanMaskQuadExtractor.orderQuadCw(arrayOf(br, tl, bl, tr))
        assertEquals(tl.x, ordered[0].x, 1e-6)
        assertEquals(tr.x, ordered[1].x, 1e-6)
        assertEquals(br.x, ordered[2].x, 1e-6)
        assertEquals(bl.x, ordered[3].x, 1e-6)
    }

    @Test
    fun isConvexQuad_acceptsConvexAndRejectsCrossedOrConcave() {
        val convex = arrayOf(Vec2(0.0, 0.0), Vec2(100.0, 0.0), Vec2(95.0, 120.0), Vec2(5.0, 115.0))
        val bowtie = arrayOf(Vec2(0.0, 0.0), Vec2(100.0, 100.0), Vec2(100.0, 0.0), Vec2(0.0, 100.0))
        val concave = arrayOf(Vec2(0.0, 0.0), Vec2(100.0, 0.0), Vec2(35.0, 35.0), Vec2(0.0, 100.0))
        assertTrue(FairScanMaskQuadExtractor.isConvexQuad(convex))
        assertFalse(FairScanMaskQuadExtractor.isConvexQuad(bowtie))
        assertFalse(FairScanMaskQuadExtractor.isConvexQuad(concave))
    }

    @Test
    fun intersectLines_exactIntersectionAndParallelReturnsNull() {
        val horizontal = Line2D(Vec2(0.0, 50.0), Vec2(1.0, 0.0))
        val vertical = Line2D(Vec2(120.0, 0.0), Vec2(0.0, 1.0))
        val pt = FairScanMaskQuadExtractor.intersectLines(horizontal, vertical)
        assertNotNull(pt)
        assertEquals(120.0, pt!!.x, 1e-6)
        assertEquals(50.0, pt.y, 1e-6)

        val parallel = Line2D(Vec2(0.0, 80.0), Vec2(1.0, 0.0))
        assertNull(FairScanMaskQuadExtractor.intersectLines(horizontal, parallel))
    }

    @Test
    fun findQuadFromContourOrientation_recoversSyntheticRectangleCorners() {
        val expected = arrayOf(
            Vec2(100.0, 80.0),
            Vec2(500.0, 80.0),
            Vec2(500.0, 620.0),
            Vec2(100.0, 620.0)
        )
        val contour = samplePolygonContour(expected, pointsPerEdge = 60)
        val found = FairScanMaskQuadExtractor.findQuadFromContourOrientation(contour)
        assertNotNull("Expected valid quad from synthetic rectangle contour", found)
        val ordered = FairScanMaskQuadExtractor.orderQuadCw(found!!)
        for (i in 0 until 4) {
            val err = hypot(ordered[i].x - expected[i].x, ordered[i].y - expected[i].y)
            assertTrue("Corner $i error $err px >= 2.0 px", err < 2.0)
        }
    }

    private fun samplePolygonContour(corners: Array<Vec2>, pointsPerEdge: Int): Array<Vec2> {
        val pts = ArrayList<Vec2>(corners.size * pointsPerEdge)
        for (i in corners.indices) {
            val a = corners[i]
            val b = corners[(i + 1) % corners.size]
            for (s in 0 until pointsPerEdge) {
                val t = s.toDouble() / pointsPerEdge.toDouble()
                pts.add(Vec2(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t))
            }
        }
        return pts.toTypedArray()
    }
}
