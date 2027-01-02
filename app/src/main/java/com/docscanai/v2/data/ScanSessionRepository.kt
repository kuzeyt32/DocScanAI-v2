package com.docscanai.v2.data

import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * Session-scoped holder for the current [ScanDocument], mirrored to [SessionStore] so captured
 * pages survive rotation and process death.
 */
class ScanSessionRepository(
    private val sessionStore: SessionStore? = null
) {

    private val _document = MutableStateFlow(ScanDocument())
    val document: StateFlow<ScanDocument> = _document.asStateFlow()
    private val restored = AtomicBoolean(false)
    private val persistMutex = Mutex()

    fun addPage(page: ScannedPage) {
        _document.update { doc ->
            doc.copy(pages = (doc.pages + page).reindex())
        }
    }

    fun updatePage(pageId: String, transform: (ScannedPage) -> ScannedPage) {
        _document.update { doc ->
            doc.copy(pages = doc.pages.map { if (it.id == pageId) transform(it) else it })
        }
    }

    fun removePage(pageId: String) {
        _document.update { doc ->
            doc.copy(pages = doc.pages.filterNot { it.id == pageId }.reindex())
        }
    }

    fun reorderPages(orderedIds: List<String>) {
        _document.update { doc ->
            val byId = doc.pages.associateBy { it.id }
            val seen = HashSet<String>(orderedIds.size)
            val reordered = ArrayList<ScannedPage>(doc.pages.size)
            for (id in orderedIds) {
                if (seen.add(id)) byId[id]?.let { reordered.add(it) }
            }
            for (page in doc.pages) {
                if (seen.add(page.id)) reordered.add(page)
            }
            doc.copy(pages = reordered.reindex())
        }
    }

    fun setEnhancementMode(mode: EnhancementMode) {
        _document.update { it.copy(enhancementMode = mode) }
    }

    fun clear() {
        _document.update { ScanDocument(enhancementMode = it.enhancementMode) }
    }

    /**
     * Restores the last persisted [ScanDocument] from [SessionStore] (process-death recovery).
     * Runs at most once per process so warm Activity relaunches never overwrite live state.
     */
    suspend fun restore() {
        if (!restored.compareAndSet(false, true)) return
        val store = sessionStore ?: return
        var sanitized = false
        try {
            persistMutex.withLock {
                store.load()?.let { loaded ->
                    val existingPages = withContext(Dispatchers.IO) {
                        loaded.pages.mapNotNull { page ->
                            val img = File(page.imageFile)
                            if (!img.isFile || img.length() <= 0L) {
                                sanitized = true
                                return@mapNotNull null
                            }
                            val validRaw = page.rawFile?.takeIf { p ->
                                File(p).let { f -> f.isFile && f.length() > 0L }
                            }
                            val validThumb = page.thumbnailFile?.takeIf { p ->
                                File(p).let { f -> f.isFile && f.length() > 0L }
                            }
                            if (validRaw != page.rawFile || validThumb != page.thumbnailFile) {
                                sanitized = true
                                page.copy(rawFile = validRaw, thumbnailFile = validThumb)
                            } else {
                                page
                            }
                        }.reindex()
                    }
                    _document.update { current ->
                        if (current.pages.isEmpty()) {
                            loaded.copy(pages = existingPages)
                        } else {
                            // Preserve any pages captured before restore completed without dropping persisted pages.
                            val existingIds = current.pages.mapTo(HashSet()) { it.id }
                            val restoredExtras = existingPages.filterNot { it.id in existingIds }
                            if (restoredExtras.isNotEmpty()) sanitized = true
                            val merged = (restoredExtras + current.pages).reindex()
                            current.copy(pages = merged)
                        }
                    }
                    if (sanitized) store.save(_document.value)
                }
            }
        } catch (ce: CancellationException) {
            restored.set(false)
            throw ce
        }
    }

    /** Persists the current [ScanDocument] metadata via [SessionStore] serially. */
    suspend fun persist() {
        val store = sessionStore ?: return
        persistMutex.withLock {
            store.save(_document.value)
        }
    }

    private fun List<ScannedPage>.reindex(): List<ScannedPage> =
        mapIndexed { index, page -> page.copy(order = index) }
}
