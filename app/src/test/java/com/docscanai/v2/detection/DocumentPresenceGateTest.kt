package com.docscanai.v2.detection

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DocumentPresenceGateTest {

    private val posPrompts = arrayOf(
        floatArrayOf(1f, 0f, 0f, 0f),
        floatArrayOf(0.8f, 0.6f, 0f, 0f)
    )
    private val negPrompts = arrayOf(
        floatArrayOf(0f, 0f, 1f, 0f),
        floatArrayOf(0f, 0f, 0.8f, 0.6f)
    )

    @Test
    fun scoreEmbedding_documentVectorPassesLiveAndAuto() {
        val doc = floatArrayOf(0.95f, 0.30f, 0.05f, 0.02f)
        val score = DocumentPresenceGate.scoreEmbedding(doc, posPrompts, negPrompts)
        assertTrue("Expected positive live gate: $score", score.isDocumentLive)
        assertTrue("Expected positive auto gate: $score", score.isDocumentAuto)
        assertTrue(score.top2Margin > 0.5f)
        assertTrue(score.bestPosSim > score.bestNegSim)
    }

    @Test
    fun scoreEmbedding_nonDocumentVectorFailsLiveAndAuto() {
        val wardrobe = floatArrayOf(0.03f, 0.02f, 0.94f, 0.32f)
        val score = DocumentPresenceGate.scoreEmbedding(wardrobe, posPrompts, negPrompts)
        assertFalse("Expected wardrobe rejected live: $score", score.isDocumentLive)
        assertFalse("Expected wardrobe rejected auto: $score", score.isDocumentAuto)
        assertTrue(score.top2Margin < -0.5f)
        assertTrue(score.bestNegSim > score.bestPosSim)
    }

    @Test
    fun scoreEmbedding_unnormalizedVectorMatchesNormalized() {
        val unit = floatArrayOf(0.6f, 0.8f, 0f, 0f)
        val scaled = floatArrayOf(6f, 8f, 0f, 0f)
        val s1 = DocumentPresenceGate.scoreEmbedding(unit, posPrompts, negPrompts)
        val s2 = DocumentPresenceGate.scoreEmbedding(scaled, posPrompts, negPrompts)
        assertEquals(s1.top2Margin, s2.top2Margin, 1e-5f)
        assertEquals(s1.maxMargin, s2.maxMargin, 1e-5f)
        assertEquals(s1.bestPosSim, s2.bestPosSim, 1e-5f)
        assertEquals(s1.bestNegSim, s2.bestNegSim, 1e-5f)
    }

    @Test
    fun scoreEmbedding_zeroVectorDegradesToNonDocument() {
        val zero = floatArrayOf(0f, 0f, 0f, 0f)
        val score = DocumentPresenceGate.scoreEmbedding(zero, posPrompts, negPrompts)
        assertFalse(score.isDocumentLive)
        assertFalse(score.isDocumentAuto)
        assertEquals(-1f, score.top2Margin, 1e-6f)
    }
}
