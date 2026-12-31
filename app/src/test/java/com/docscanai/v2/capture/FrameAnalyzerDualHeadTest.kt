package com.docscanai.v2.capture

import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FrameAnalyzerDualHeadTest {

    @Test
    fun rejectsNonDocumentsForLiveAndAuto() {
        // open_wardrobe max rotation doc_prob
        assertEquals(false to false, FrameAnalyzer.evaluateDualHeadGate(0.0986f, 0.95))
        // sock_on_desk max rotation doc_prob
        assertEquals(false to false, FrameAnalyzer.evaluateDualHeadGate(0.3957f, 0.95))
    }

    @Test
    fun acceptsBorderlineDocProbForLiveOnly() {
        assertEquals(true to false, FrameAnalyzer.evaluateDualHeadGate(0.45f, 0.92))
        assertEquals(true to false, FrameAnalyzer.evaluateDualHeadGate(0.54f, 0.92))
    }

    @Test
    fun acceptsRealDocumentsForLiveAndAuto() {
        assertEquals(true to true, FrameAnalyzer.evaluateDualHeadGate(0.9009f, 0.92))
        assertEquals(true to true, FrameAnalyzer.evaluateDualHeadGate(0.9902f, 0.92))
    }

    @Test
    fun rejectsAutoWhenMaskScoreBelowMinimum() {
        assertEquals(
            true to false,
            FrameAnalyzer.evaluateDualHeadGate(0.99f, FrameAnalyzer.DOC_GATE_MASK_AUTO_MIN - 0.01)
        )
    }

    @Test
    fun isQuadClippedAtBorder_blocksPartialEdgeOnly() {
        val centered = Quad(
            topLeft = Point(100f, 100f),
            topRight = Point(860f, 100f),
            bottomRight = Point(860f, 620f),
            bottomLeft = Point(100f, 620f)
        )
        assertFalse(PagePlausibility.isQuadClippedAtBorder(centered, 960, 720))

        // Only 1 corner touching border is still tolerated.
        val oneCorner = centered.copy(topLeft = Point(4f, 100f))
        assertFalse(PagePlausibility.isQuadClippedAtBorder(oneCorner, 960, 720))

        // 2 corners along left edge clipped by frame -> must pause auto-capture (MOVE_BACK).
        val leftClipped = Quad(
            topLeft = Point(2f, 100f),
            topRight = Point(700f, 100f),
            bottomRight = Point(700f, 620f),
            bottomLeft = Point(3f, 620f)
        )
        assertTrue(PagePlausibility.isQuadClippedAtBorder(leftClipped, 960, 720))
    }
}
