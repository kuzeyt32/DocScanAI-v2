package com.docscanai.v2.capture

import org.junit.Assert.assertEquals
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
}
