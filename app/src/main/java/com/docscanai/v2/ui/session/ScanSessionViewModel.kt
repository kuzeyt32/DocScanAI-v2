package com.docscanai.v2.ui.session

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.docscanai.v2.capture.ScanPipeline
import com.docscanai.v2.core.di.ServiceLocator
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.EnhancementMode
import com.docscanai.v2.data.PageEnhanceSettings
import com.docscanai.v2.data.Quad
import com.docscanai.v2.data.ScanDocument
import com.docscanai.v2.data.ScanSessionRepository
import com.docscanai.v2.data.ScannedPage
import com.docscanai.v2.data.SettingsRepository
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.FlowPreview
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.debounce
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Shared session ViewModel for Camera / Review / Viewer / Edit / Export.
 * Supports manual 4-corner drag re-crop via [reCropWithCorners].
 */
@OptIn(FlowPreview::class)
class ScanSessionViewModel(
    private val repository: ScanSessionRepository,
    private val settingsRepository: SettingsRepository,
    private val pipeline: ScanPipeline
) : ViewModel() {

    val document: StateFlow<ScanDocument> = repository.document

    private val _isProcessing = MutableStateFlow(false)
    val isProcessing: StateFlow<Boolean> = _isProcessing.asStateFlow()

    private val _processingError = MutableStateFlow<String?>(null)
    val processingError: StateFlow<String?> = _processingError.asStateFlow()

    fun clearProcessingError() {
        _processingError.value = null
    }

    init {
        viewModelScope.launch {
            repository.restore()
            withContext(Dispatchers.IO) {
                runCatching { pipeline.pruneOrphanSessions(repository.document.value.sessionId) }
            }
            repository.document.debounce(PERSIST_DEBOUNCE_MS).collect { repository.persist() }
        }
        viewModelScope.launch {
            settingsRepository.enhancementMode.collect { mode ->
                if (mode != repository.document.value.enhancementMode) {
                    repository.setEnhancementMode(mode)
                }
            }
        }
    }

    /** Processes a captured still using full-still FairScan detection (or optional manual quad). */
    suspend fun processCapture(source: Bitmap, manualQuadOverride: Quad? = null): ScannedPage? {
        _isProcessing.value = true
        _processingError.value = null
        val start = System.currentTimeMillis()
        runCatching { ServiceLocator.logModelPresence() }
        return try {
            val session = repository.document.value
            val settings = PageEnhanceSettings(mode = session.enhancementMode)
            val page = pipeline.process(
                sessionId = session.sessionId,
                source = source,
                manualQuadOverride = manualQuadOverride,
                enhancement = settings
            )
            repository.addPage(page)
            Diag.log("ViewModel", "processCapture done page=${page.id.take(8)} in ${System.currentTimeMillis() - start}ms")
            page
        } catch (t: Throwable) {
            Diag.logThrowable("ViewModel", t)
            _processingError.value = "Processing failed — page kept as raw. [${t.message ?: t.javaClass.simpleName}]"
            null
        } finally {
            _isProcessing.value = false
        }
    }

    /** Updates a single page's enhancement mode (`Uncut` / `Original` / `Enhanced` / `B&W`) without changing other pages. */
    suspend fun setPageEnhancementMode(pageId: String, mode: EnhancementMode): ScannedPage? {
        val page = repository.document.value.pages.firstOrNull { it.id == pageId } ?: return null
        val rawPath = page.rawFile ?: page.imageFile
        val bitmap = withContext(Dispatchers.IO) {
            runCatching { BitmapFactory.decodeFile(rawPath) }.getOrNull()
        } ?: return null
        return try {
            val session = repository.document.value
            val reprocessed = pipeline.process(
                sessionId = session.sessionId,
                source = bitmap,
                manualQuadOverride = page.corners,
                enhancement = page.enhancement.copy(mode = mode),
                saveRaw = false
            )
            val updated = page.copy(
                imageFile = reprocessed.imageFile,
                thumbnailFile = reprocessed.thumbnailFile,
                enhancement = reprocessed.enhancement,
                corners = page.corners
            )
            repository.updatePage(pageId) { updated }
            updated
        } catch (t: Throwable) {
            Diag.logThrowable("ViewModel", t)
            _processingError.value = "Mode change failed. [${t.message ?: t.javaClass.simpleName}]"
            null
        } finally {
            runCatching { if (!bitmap.isRecycled) bitmap.recycle() }
        }
    }

    /** Re-warps and enhances an existing page using explicit user-dragged [corners]. */
    suspend fun reCropWithCorners(pageId: String, corners: Quad): ScannedPage? {
        val page = repository.document.value.pages.firstOrNull { it.id == pageId } ?: return null
        val rawPath = page.rawFile ?: page.imageFile
        val bitmap = withContext(Dispatchers.IO) {
            runCatching { BitmapFactory.decodeFile(rawPath) }.getOrNull()
        } ?: return null
        return try {
            val session = repository.document.value
            val targetMode = if (page.enhancement.mode == EnhancementMode.UNCUT) EnhancementMode.ORIGINAL else page.enhancement.mode
            val reprocessed = pipeline.process(
                sessionId = session.sessionId,
                source = bitmap,
                manualQuadOverride = corners,
                enhancement = page.enhancement.copy(mode = targetMode),
                saveRaw = false
            )
            val updated = page.copy(
                imageFile = reprocessed.imageFile,
                thumbnailFile = reprocessed.thumbnailFile,
                corners = corners,
                enhancement = reprocessed.enhancement
            )
            repository.updatePage(pageId) { updated }
            updated
        } catch (t: Throwable) {
            Diag.logThrowable("ViewModel", t)
            _processingError.value = "Re-crop failed. [${t.message ?: t.javaClass.simpleName}]"
            null
        } finally {
            runCatching { if (!bitmap.isRecycled) bitmap.recycle() }
        }
    }

    /**
     * Re-runs enhancement from the raw capture.
     *
     * When [redetect] is `false`, preserves existing user/detected corners. When `true` ("Auto"),
     * re-runs FairScan on the full raw image (switching `UNCUT` to `ORIGINAL` so the crop is visible).
     */
    suspend fun reEnhance(pageId: String, redetect: Boolean = false): ScannedPage? {
        val page = repository.document.value.pages.firstOrNull { it.id == pageId } ?: return null
        val rawPath = page.rawFile ?: page.imageFile
        val bitmap = withContext(Dispatchers.IO) {
            runCatching { BitmapFactory.decodeFile(rawPath) }.getOrNull()
        } ?: return null
        return try {
            val session = repository.document.value
            val targetMode = if (redetect && page.enhancement.mode == EnhancementMode.UNCUT) EnhancementMode.ORIGINAL else page.enhancement.mode
            val settings = page.enhancement.copy(mode = targetMode)
            val override = if (redetect) null else page.corners
            val reprocessed = pipeline.process(
                sessionId = session.sessionId,
                source = bitmap,
                manualQuadOverride = override,
                enhancement = settings,
                saveRaw = false
            )
            val updated = page.copy(
                imageFile = reprocessed.imageFile,
                thumbnailFile = reprocessed.thumbnailFile,
                enhancement = reprocessed.enhancement,
                corners = reprocessed.corners
            )
            repository.updatePage(pageId) { updated }
            updated
        } catch (t: Throwable) {
            Diag.logThrowable("ViewModel", t)
            _processingError.value = "Processing failed — page kept as raw. [${t.message ?: t.javaClass.simpleName}]"
            null
        } finally {
            runCatching { if (!bitmap.isRecycled) bitmap.recycle() }
        }
    }

    fun removePage(pageId: String) {
        val page = repository.document.value.pages.firstOrNull { it.id == pageId }
        repository.removePage(pageId)
        if (page != null) {
            viewModelScope.launch(Dispatchers.IO) {
                listOfNotNull(page.imageFile, page.rawFile, page.thumbnailFile).forEach {
                    runCatching { File(it).delete() }
                }
            }
        }
    }

    fun reorderPages(orderedIds: List<String>) = repository.reorderPages(orderedIds)

    fun setEnhancementMode(mode: EnhancementMode) {
        repository.setEnhancementMode(mode)
        viewModelScope.launch { settingsRepository.setEnhancementMode(mode) }
    }

    fun rotatePage(pageId: String, deltaDegrees: Int) = repository.updatePage(pageId) { page ->
        page.copy(rotationDegrees = ((page.rotationDegrees + deltaDegrees) % 360 + 360) % 360)
    }

    fun clear() {
        val sessionId = repository.document.value.sessionId
        viewModelScope.launch {
            repository.clear()
            repository.persist()
            withContext(Dispatchers.IO) { pipeline.deleteSession(sessionId) }
        }
    }

    companion object {
        private const val PERSIST_DEBOUNCE_MS = 400L

        val Factory: ViewModelProvider.Factory = object : ViewModelProvider.Factory {
            @Suppress("UNCHECKED_CAST")
            override fun <T : ViewModel> create(modelClass: Class<T>): T =
                ScanSessionViewModel(
                    repository = ServiceLocator.scanSessionRepository,
                    settingsRepository = ServiceLocator.settingsRepository,
                    pipeline = ServiceLocator.pipeline
                ) as T
        }
    }
}
