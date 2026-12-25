package com.docscanai.v2.imaging

import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import kotlin.math.abs
import org.junit.Assert.assertTrue
import org.junit.Test

class PerspectiveGeometryTest {

    @Test
    fun frontalA4Quad_recoversAccurateAspectRatio() {
        val quad = Quad(
            topLeft = Point(1000f, 500f),
            topRight = Point(2000f, 500f),
            bottomRight = Point(2000f, 1914f),
            bottomLeft = Point(1000f, 1914f)
        )
        val (w, h) = PerspectiveDewarpProcessor.estimateRectDimensions(quad, srcW = 3000, srcH = 4000)
        val ratio = h.toDouble() / w.toDouble()
        assertTrue("Expected A4 ratio ~1.414, got $ratio (${w}x$h)", abs(ratio - 1.414) < 0.04)
    }

    @Test
    fun obliqueTiltedA4Quad_recoversUnSquashedHeight() {
        // Simulated 40-deg forward-tilted A4 page: top edge narrowed by perspective,
        // vertical edges foreshortened relative to bottom width.
        val quad = Quad(
            topLeft = Point(820f, 900f),
            topRight = Point(2180f, 900f),
            bottomRight = Point(2550f, 2500f),
            bottomLeft = Point(450f, 2500f)
        )
        val naiveH = 1600.0
        val naiveW = (1360.0 + 2100.0) / 2.0
        val naiveRatio = naiveH / naiveW // ~0.92 (visibly squashed!)

        val (w, h) = PerspectiveDewarpProcessor.estimateRectDimensions(quad, srcW = 3000, srcH = 4000)
        val recoveredRatio = h.toDouble() / w.toDouble()
        assertTrue(
            "Expected recovered ratio ($recoveredRatio, ${w}x$h) taller than naive ($naiveRatio)",
            recoveredRatio > naiveRatio + 0.15
        )
    }
}
