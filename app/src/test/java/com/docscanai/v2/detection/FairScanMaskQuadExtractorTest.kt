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

    @Test
    fun softIouScore_prefersFullPageOverSmallerDiagonalCut() {
        val side = 100
        val total = side * side
        val probs = FloatArray(total)
        val fullMask = ByteArray(total)
        val cutMask = ByteArray(total)
        var totalProb = 0.0

        // Full page occupies x in [20, 80), y in [10, 90) with soft border confidence (0.85 on leftmost 12 cols).
        for (y in 10 until 90) {
            for (x in 20 until 80) {
                val idx = y * side + x
                val p = if (x < 32) 0.85f else 0.99f
                probs[idx] = p
                totalProb += p.toDouble()
                fullMask[idx] = 1
                // Smaller diagonal-cut quad misses 20%+ of the left side, keeping only ultra-high-prob core.
                if (x >= 32 + (90 - y) / 8) {
                    cutMask[idx] = 1
                }
            }
        }

        val fullScore = FairScanMaskQuadExtractor.softIouScore(fullMask, probs, totalProb, minAreaRatio = 0.02)
        val cutScore = FairScanMaskQuadExtractor.softIouScore(cutMask, probs, totalProb, minAreaRatio = 0.02)
        assertTrue(
            "Expected full-page Soft IoU ($fullScore) > cut-quad Soft IoU ($cutScore)",
            fullScore > cutScore + 0.15
        )
    }

    @Test
    fun findQuadFromContourOrientation_handlesCurvedSpineWithWiderToleranceAndWrapMerge() {
        val expected = arrayOf(
            Vec2(100.0, 80.0),
            Vec2(500.0, 80.0),
            Vec2(500.0, 620.0),
            Vec2(100.0, 620.0)
        )
        val pts = ArrayList<Vec2>(240)
        val steps = 60
        // Top, right, bottom straight edges
        for (i in 0 until 3) {
            val a = expected[i]
            val b = expected[i + 1]
            for (s in 0 until steps) {
                val t = s.toDouble() / steps.toDouble()
                pts.add(Vec2(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t))
            }
        }
        // Left spine edge gently bowed outward (sin curve ~22 px max bulge)
        val bl = expected[3]
        val tl = expected[0]
        for (s in 0 until steps) {
            val t = s.toDouble() / steps.toDouble()
            val bow = -22.0 * kotlin.math.sin(Math.PI * t)
            pts.add(Vec2(bl.x + (tl.x - bl.x) * t + bow, bl.y + (tl.y - bl.y) * t))
        }

        val found = FairScanMaskQuadExtractor.findQuadFromContourOrientation(
            pts.toTypedArray(),
            maxAngleVarRad = Math.toRadians(10.0),
            mergeAngleRad = Math.toRadians(14.0)
        )
        assertNotNull("Expected valid quad with curved left spine under wider tolerance", found)
        val ordered = FairScanMaskQuadExtractor.orderQuadCw(found!!)
        assertTrue(FairScanMaskQuadExtractor.isConvexQuad(ordered))
        for (i in 0 until 4) {
            val err = hypot(ordered[i].x - expected[i].x, ordered[i].y - expected[i].y)
            assertTrue("Corner $i error $err px >= 30.0 px", err < 30.0)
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

    @Test
    fun refineContourSubpixel_movesContourTowardTargetIsoContour() {
        val mw = 16
        val mh = 16
        val probs = FloatArray(mw * mh)
        // Smooth horizontal ramp crossing 0.70 at x = 8.4
        for (y in 0 until mh) {
            for (x in 0 until mw) {
                probs[y * mw + x] = ((x - 7.0) / 2.0).toFloat().coerceIn(0f, 1f)
            }
        }
        val integerPt = arrayOf(Vec2(8.0, 8.0))
        val refined = FairScanMaskQuadExtractor.refineContourSubpixel(integerPt, probs, mw, mh, targetProb = 0.70)
        val beforeErr = kotlin.math.abs(integerPt[0].x - 8.4)
        val afterErr = kotlin.math.abs(refined[0].x - 8.4)
        assertTrue("Expected refined error ($afterErr) < integer error ($beforeErr)", afterErr < beforeErr)
    }
}
