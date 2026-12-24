package com.docscanai.v2.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Test

class ScanSessionRepositoryTest {

    private fun samplePage(id: String, order: Int = 0) = ScannedPage(
        id = id,
        imageFile = "/tmp/$id.jpg",
        order = order
    )

    @Test
    fun clearPreservesEnhancementModeAndRotatesSessionId() {
        val repo = ScanSessionRepository()
        val oldSessionId = repo.document.value.sessionId
        repo.setEnhancementMode(EnhancementMode.BW)
        repo.addPage(samplePage("p1"))
        repo.addPage(samplePage("p2"))

        repo.clear()

        val cleared = repo.document.value
        assertEquals(0, cleared.pageCount)
        assertEquals(EnhancementMode.BW, cleared.enhancementMode)
        assertNotEquals(oldSessionId, cleared.sessionId)
    }

    @Test
    fun reorderPagesPreservesConcurrentlyAddedPagesAndDeduplicatesIds() {
        val repo = ScanSessionRepository()
        repo.addPage(samplePage("p1"))
        repo.addPage(samplePage("p2"))
        repo.addPage(samplePage("p3"))

        // Caller had a stale snapshot missing p3 and duplicated p2.
        repo.reorderPages(listOf("p2", "p1", "p2"))

        val pages = repo.document.value.pages
        assertEquals(listOf("p2", "p1", "p3"), pages.map { it.id })
        assertEquals(listOf(0, 1, 2), pages.map { it.order })
    }
}
