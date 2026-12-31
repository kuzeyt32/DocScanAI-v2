package com.docscanai.v2.data

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Test

class ScanSessionRepositoryTest {

    @Test
    fun addRemoveReorder_maintainsContiguousOrderIndices() {
        val repo = ScanSessionRepository()
        val p1 = ScannedPage(id = "a", imageFile = "/tmp/a.jpg", order = 0)
        val p2 = ScannedPage(id = "b", imageFile = "/tmp/b.jpg", order = 0)
        val p3 = ScannedPage(id = "c", imageFile = "/tmp/c.jpg", order = 0)
        repo.addPage(p1)
        repo.addPage(p2)
        repo.addPage(p3)
        assertEquals(listOf(0, 1, 2), repo.document.value.pages.map { it.order })

        repo.reorderPages(listOf("c", "a", "b"))
        assertEquals(listOf("c", "a", "b"), repo.document.value.pages.map { it.id })
        assertEquals(listOf(0, 1, 2), repo.document.value.pages.map { it.order })

        repo.removePage("a")
        assertEquals(listOf("c", "b"), repo.document.value.pages.map { it.id })
        assertEquals(listOf(0, 1), repo.document.value.pages.map { it.order })
    }

    @Test
    fun restoreWithoutStore_preservesExistingCapturedPages() = runBlocking {
        val repo = ScanSessionRepository()
        repo.addPage(ScannedPage(id = "live1", imageFile = "/tmp/live1.jpg", order = 0))
        repo.restore()
        assertEquals(listOf("live1"), repo.document.value.pages.map { it.id })
    }
}
