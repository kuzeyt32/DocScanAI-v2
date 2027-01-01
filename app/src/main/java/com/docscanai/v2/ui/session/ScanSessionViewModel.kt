package com.docscanai.v2.ui.session

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.docscanai.v2.capture.CaptureTelemetry
import com.docscanai.v2.capture.ScanPipeline
import com.docscanai.v2.core.di.ServiceLocator
import com.docscanai.v2.core.util.BitmapUtils
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.EnhancementMode
import com.docscanai.v2.data.PageEnhanceSettings
import com.docscanai.v2.data.Quad
import com.docscanai.v2.data.ScanDocument
import com.docscanai.v2.data.ScanSessionRepository
import com.docscanai.v2.data.ScannedPage
import com.docscanai.v2.data.SettingsRepository
import java.io.File
import java.util.UUID
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * Shared session ViewModel for Camera / Review / Viewer / Edit / Export.
 * Supports manual 4-corner drag re-crop via [reCropWithCorners].
 */
class ScanSessionViewModel(
    private val repository: ScanSessionRepository,
    private val settingsRepository: SettingsRepository,
    private val pipeline: ScanPipeline
) : ViewModel() {

    val document: StateFlow<ScanDocument> = repository.document

    private val pendingCounter = AtomicInteger(0)
    private val captureQueueMutex = Mutex()
    private val activeCaptureJobs = java.util.Collections.synchronizedSet(HashSet<kotlinx.coroutines.Job>())
    private val _pendingCount = MutableStateFlow(0)
    val pendingCount: StateFlow<Int> = _pendingCount.asStateFlow()

    private val _isProcessing = MutableStateFlow(false)
    val isProcessing: StateFlow<Boolean> = _isProcessing.asStateFlow()

    private fun incrementPending() {
        val count = pendingCounter.incrementAndGet()
        _pendingCount.value = count
        _isProcessing.value = count > 0
    }

    private fun decrementPending() {
        val count = pendingCounter.decrementAndGet().coerceAtLeast(0)
        _pendingCount.value = count
        _isProcessing.value = count > 0
    }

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
                runCatching {
                    val spool = ServiceLocator.captureSpoolDir
                    val cutoff = System.currentTimeMillis() - STALE_SPOOL_AGE_MS
                    spool.listFiles()?.forEach { f ->
                        if (f.isFile && f.lastModified() < cutoff) f.delete()
                    }
                }
            }
            launch {
                settingsRepository.trainingVaultEnabled.collect { enabled ->
                    ServiceLocator.trainingVaultEnabled = enabled
                }
            }
            settingsRepository.enhancementMode.collect { mode ->
                if (mode != repository.document.value.enhancementMode) {
                    repository.setEnhancementMode(mode)
                }
            }
        }
    }

    private fun persistNow() {
        viewModelScope.launch { repository.persist() }
    }

    /**
     * Queues a disk-spooled JPEG capture on [viewModelScope] so up to many shots can queue up
     * while decoding **at most one** full-resolution [Bitmap] in RAM at a time. Always deletes
     * [spoolFile] when finished.
     */
    fun enqueueCaptureFile(
        spoolFile: File,
        manualQuadOverride: Quad? = null,
        onComplete: ((ScannedPage?) -> Unit)? = null
    ) {
        val session = repository.document.value
        val settings = PageEnhanceSettings(mode = session.enhancementMode)
        incrementPending()
        _processingError.value = null
        val start = System.currentTimeMillis()
        val queuedAtMs = System.currentTimeMillis()
        runCatching { ServiceLocator.logModelPresence() }
        lateinit var launchedJob: kotlinx.coroutines.Job
        launchedJob = viewModelScope.launch(start = CoroutineStart.ATOMIC) {
            var result: ScannedPage? = null
            var telemetry = CaptureTelemetry()
            try {
                captureQueueMutex.withLock {
                    val queueWaitMs = System.currentTimeMillis() - queuedAtMs
                    if (repository.document.value.sessionId != session.sessionId) {
                        return@withLock
                    }
                    val tDecode = System.currentTimeMillis()
                    val source = withContext(Dispatchers.IO) {
                        BitmapUtils.decodeBoundedFile(spoolFile.absolutePath, 4096)
                    }
                    val decodeMs = System.currentTimeMillis() - tDecode
                    if (source == null) {
                        if (repository.document.value.sessionId == session.sessionId) {
                            _processingError.value = "Failed to decode captured photo."
                        }
                        return@withLock
                    }
                    try {
                        val page = pipeline.process(
                            sessionId = session.sessionId,
                            source = source,
                            manualQuadOverride = manualQuadOverride,
                            enhancement = settings,
                            onTelemetry = { telemetry = it }
                        )
                        if (repository.document.value.sessionId != session.sessionId) {
                            withContext(Dispatchers.IO) {
                                listOfNotNull(page.imageFile, page.rawFile, page.thumbnailFile).forEach {
                                    runCatching { File(it).delete() }
                                }
                            }
                        } else {
                            // Surface the new page + thumbnail immediately before Vault JPEG re-encoding.
                            repository.addPage(page)
                            repository.persist()
                            result = page
                            val tVault = System.currentTimeMillis()
                            if (ServiceLocator.trainingVaultEnabled) {
                                withContext(Dispatchers.IO) {
                                    ServiceLocator.trainingVault.recordCapture(
                                        pageId = page.id,
                                        sessionId = session.sessionId,
                                        rawBitmap = source,
                                        enhancementMode = settings.mode.id,
                                        modelQuad = page.corners ?: BitmapUtils.fullFrameQuad(source.width, source.height),
                                        maskScore = telemetry.maskScore,
                                        outsideMean = telemetry.outsideMean,
                                        provenance = telemetry.provenance,
                                        telemetry = telemetry
                                    )
                                }
                            }
                            val vaultMs = System.currentTimeMillis() - tVault
                            Diag.log(
                                "ViewModel",
                                "enqueueCaptureFile done page=${page.id.take(8)} qWait=${queueWaitMs}ms decode=${decodeMs}ms vault=${vaultMs}ms tot=${System.currentTimeMillis() - start}ms"
                            )
                        }
                    } finally {
                        runCatching { if (!source.isRecycled) source.recycle() }
                    }
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (t: Throwable) {
                Diag.logThrowable("ViewModel", t)
                if (repository.document.value.sessionId == session.sessionId) {
                    _processingError.value = "Processing failed — page kept as raw. [${t.message ?: t.javaClass.simpleName}]"
                }
            } finally {
                activeCaptureJobs.remove(launchedJob)
                withContext(NonCancellable + Dispatchers.IO) {
                    runCatching { spoolFile.delete() }
                }
                decrementPending()
                onComplete?.invoke(result)
            }
        }
        activeCaptureJobs.add(launchedJob)
    }

    /**
     * Queues a captured still on [viewModelScope] so processing continues even while the user
     * shoots the next page or switches to Review. Always recycles [source] in `finally`.
     */
    fun enqueueCapture(
        source: Bitmap,
        manualQuadOverride: Quad? = null,
        onComplete: ((ScannedPage?) -> Unit)? = null
    ) {
        val session = repository.document.value
        val settings = PageEnhanceSettings(mode = session.enhancementMode)
        incrementPending()
        _processingError.value = null
        val start = System.currentTimeMillis()
        runCatching { ServiceLocator.logModelPresence() }
        viewModelScope.launch(start = CoroutineStart.ATOMIC) {
            var result: ScannedPage? = null
            var telemetry = CaptureTelemetry()
            try {
                val page = pipeline.process(
                    sessionId = session.sessionId,
                    source = source,
                    manualQuadOverride = manualQuadOverride,
                    enhancement = settings,
                    onTelemetry = { telemetry = it }
                )
                if (repository.document.value.sessionId != session.sessionId) {
                    withContext(Dispatchers.IO) {
                        listOfNotNull(page.imageFile, page.rawFile, page.thumbnailFile).forEach {
                            runCatching { File(it).delete() }
                        }
                    }
                } else {
                    if (ServiceLocator.trainingVaultEnabled) {
                        withContext(Dispatchers.IO) {
                            ServiceLocator.trainingVault.recordCapture(
                                pageId = page.id,
                                sessionId = session.sessionId,
                                rawBitmap = source,
                                enhancementMode = settings.mode.id,
                                modelQuad = page.corners ?: BitmapUtils.fullFrameQuad(source.width, source.height),
                                maskScore = telemetry.maskScore,
                                outsideMean = telemetry.outsideMean,
                                provenance = telemetry.provenance,
                                telemetry = telemetry
                            )
                        }
                    }
                    repository.addPage(page)
                    repository.persist()
                    Diag.log("ViewModel", "enqueueCapture done page=${page.id.take(8)} in ${System.currentTimeMillis() - start}ms")
                    result = page
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (t: Throwable) {
                Diag.logThrowable("ViewModel", t)
                _processingError.value = "Processing failed — page kept as raw. [${t.message ?: t.javaClass.simpleName}]"
            } finally {
                runCatching { if (!source.isRecycled) source.recycle() }
                decrementPending()
                onComplete?.invoke(result)
            }
        }
    }

    /** Processes a captured still using full-still Stage-2/FairScan detection (or optional manual quad). */
    suspend fun processCapture(source: Bitmap, manualQuadOverride: Quad? = null): ScannedPage? {
        incrementPending()
        _processingError.value = null
        val start = System.currentTimeMillis()
        runCatching { ServiceLocator.logModelPresence() }
        return try {
            val session = repository.document.value
            val settings = PageEnhanceSettings(mode = session.enhancementMode)
            var telemetry = CaptureTelemetry()
            val page = pipeline.process(
                sessionId = session.sessionId,
                source = source,
                manualQuadOverride = manualQuadOverride,
                enhancement = settings,
                onTelemetry = { telemetry = it }
            )
            if (repository.document.value.sessionId != session.sessionId) {
                withContext(Dispatchers.IO) {
                    listOfNotNull(page.imageFile, page.rawFile, page.thumbnailFile).forEach {
                        runCatching { File(it).delete() }
                    }
                }
                return null
            }
            if (ServiceLocator.trainingVaultEnabled) {
                withContext(Dispatchers.IO) {
                    ServiceLocator.trainingVault.recordCapture(
                        pageId = page.id,
                        sessionId = session.sessionId,
                        rawBitmap = source,
                        enhancementMode = settings.mode.id,
                        modelQuad = page.corners ?: BitmapUtils.fullFrameQuad(source.width, source.height),
                        maskScore = telemetry.maskScore,
                        outsideMean = telemetry.outsideMean,
                        provenance = telemetry.provenance,
                        telemetry = telemetry
                    )
                }
            }
            repository.addPage(page)
            repository.persist()
            Diag.log("ViewModel", "processCapture done page=${page.id.take(8)} in ${System.currentTimeMillis() - start}ms")
            page
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            Diag.logThrowable("ViewModel", t)
            _processingError.value = "Processing failed — page kept as raw. [${t.message ?: t.javaClass.simpleName}]"
            null
        } finally {
            decrementPending()
        }
    }

    /** Updates a single page's enhancement mode (`Uncut` / `Original` / `Enhanced` / `B&W`) without changing other pages. */
    suspend fun setPageEnhancementMode(pageId: String, mode: EnhancementMode): ScannedPage? {
        val page = repository.document.value.pages.firstOrNull { it.id == pageId } ?: return null
        return reprocessPage(
            pageId = pageId,
            targetMode = mode,
            // Avoid double-cropping when rawFile is absent and page.imageFile is already cropped.
            quadOverride = if (page.rawFile != null) page.corners else null,
            useFullFrameWhenNull = (page.rawFile == null && mode != EnhancementMode.UNCUT),
            updateCornersFromResult = false,
            errorPrefix = "Mode change failed."
        )
    }

    /** Re-warps and enhances an existing page using explicit user-dragged [corners]. */
    suspend fun reCropWithCorners(pageId: String, corners: Quad): ScannedPage? {
        val page = repository.document.value.pages.firstOrNull { it.id == pageId } ?: return null
        val targetMode = if (page.enhancement.mode == EnhancementMode.UNCUT) EnhancementMode.ORIGINAL else page.enhancement.mode
        val updated = reprocessPage(
            pageId = pageId,
            targetMode = targetMode,
            quadOverride = corners,
            updateCornersFromResult = false,
            errorPrefix = "Re-crop failed."
        )
        if (updated != null && ServiceLocator.trainingVaultEnabled) {
            withContext(Dispatchers.IO) {
                val rawPath = page.rawFile ?: page.imageFile
                val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                BitmapFactory.decodeFile(rawPath, opts)
                if (opts.outWidth > 0 && opts.outHeight > 0) {
                    ServiceLocator.trainingVault.recordManualCorrection(
                        pageId = pageId,
                        origWidth = opts.outWidth,
                        origHeight = opts.outHeight,
                        correctedQuad = corners
                    )
                }
            }
        }
        return updated
    }

    /**
     * Re-runs enhancement from the raw capture.
     *
     * When [redetect] is `false`, preserves existing user/detected corners. When `true` ("Auto"),
     * re-runs FairScan on the full raw image (switching `UNCUT` to `ORIGINAL` so the crop is visible).
     */
    suspend fun reEnhance(pageId: String, redetect: Boolean = false): ScannedPage? {
        val page = repository.document.value.pages.firstOrNull { it.id == pageId } ?: return null
        val targetMode = if (redetect && page.enhancement.mode == EnhancementMode.UNCUT) EnhancementMode.ORIGINAL else page.enhancement.mode
        return reprocessPage(
            pageId = pageId,
            targetMode = targetMode,
            quadOverride = if (redetect || page.rawFile == null) null else page.corners,
            sagittaOverride = if (redetect) com.docscanai.v2.data.PageSagitta.ZERO else page.sagitta,
            useFullFrameWhenNull = (!redetect && page.rawFile == null && targetMode != EnhancementMode.UNCUT),
            updateCornersFromResult = redetect,
            errorPrefix = "Processing failed — page kept as raw."
        )
    }

    private suspend fun reprocessPage(
        pageId: String,
        targetMode: EnhancementMode,
        quadOverride: Quad?,
        updateCornersFromResult: Boolean,
        errorPrefix: String,
        useFullFrameWhenNull: Boolean = false,
        sagittaOverride: com.docscanai.v2.data.PageSagitta = com.docscanai.v2.data.PageSagitta.ZERO
    ): ScannedPage? {
        val page = repository.document.value.pages.firstOrNull { it.id == pageId } ?: return null
        val rawPath = page.rawFile ?: page.imageFile
        val decodedInfo = withContext(Dispatchers.IO) {
            val bounds = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
            android.graphics.BitmapFactory.decodeFile(rawPath, bounds)
            val exifOrient = runCatching {
                androidx.exifinterface.media.ExifInterface(rawPath)
                    .getAttributeInt(
                        androidx.exifinterface.media.ExifInterface.TAG_ORIENTATION,
                        androidx.exifinterface.media.ExifInterface.ORIENTATION_NORMAL
                    )
            }.getOrDefault(androidx.exifinterface.media.ExifInterface.ORIENTATION_NORMAL)
            val swap = exifOrient == androidx.exifinterface.media.ExifInterface.ORIENTATION_ROTATE_90 ||
                exifOrient == androidx.exifinterface.media.ExifInterface.ORIENTATION_ROTATE_270 ||
                exifOrient == androidx.exifinterface.media.ExifInterface.ORIENTATION_TRANSPOSE ||
                exifOrient == androidx.exifinterface.media.ExifInterface.ORIENTATION_TRANSVERSE
            val rawW = if (swap) bounds.outHeight else bounds.outWidth
            val rawH = if (swap) bounds.outWidth else bounds.outHeight
            val bmp = BitmapUtils.decodeBoundedFile(rawPath, maxLongEdge = 4096) ?: return@withContext null
            Triple(bmp, rawW, rawH)
        } ?: return null
        val bitmap = decodedInfo.first
        val origW = if (decodedInfo.second > 0) decodedInfo.second else bitmap.width
        val origH = if (decodedInfo.third > 0) decodedInfo.third else bitmap.height
        val downscaled = bitmap.width != origW || bitmap.height != origH
        val toWorkX = if (downscaled) bitmap.width.toFloat() / origW.toFloat() else 1f
        val toWorkY = if (downscaled) bitmap.height.toFloat() / origH.toFloat() else 1f
        val effectiveOverride = quadOverride ?: if (useFullFrameWhenNull) {
            BitmapUtils.fullFrameQuad(origW, origH)
        } else {
            null
        }
        val scaledOverride = effectiveOverride?.let { q ->
            if (!downscaled) q else Quad(
                topLeft = com.docscanai.v2.data.Point(q.topLeft.x * toWorkX, q.topLeft.y * toWorkY),
                topRight = com.docscanai.v2.data.Point(q.topRight.x * toWorkX, q.topRight.y * toWorkY),
                bottomRight = com.docscanai.v2.data.Point(q.bottomRight.x * toWorkX, q.bottomRight.y * toWorkY),
                bottomLeft = com.docscanai.v2.data.Point(q.bottomLeft.x * toWorkX, q.bottomLeft.y * toWorkY)
            )
        }
        return try {
            val session = repository.document.value
            val reprocessed = pipeline.process(
                sessionId = session.sessionId,
                source = bitmap,
                manualQuadOverride = scaledOverride,
                sagittaOverride = sagittaOverride,
                enhancement = page.enhancement.copy(mode = targetMode),
                saveRaw = false
            )
            val outFile = File(reprocessed.imageFile)
            if (!outFile.isFile || outFile.length() == 0L) {
                withContext(Dispatchers.IO) {
                    reprocessed.thumbnailFile?.let { runCatching { File(it).delete() } }
                }
                _processingError.value = "$errorPrefix [Output file missing]"
                return null
            }
            val currentDoc = repository.document.value
            if (currentDoc.sessionId != session.sessionId || currentDoc.pages.none { it.id == pageId }) {
                withContext(Dispatchers.IO) {
                    listOfNotNull(reprocessed.imageFile, reprocessed.thumbnailFile).forEach {
                        runCatching { File(it).delete() }
                    }
                }
                return null
            }
            val oldImageFile = page.imageFile
            val oldThumbFile = page.thumbnailFile
            val restoredCorners = if (updateCornersFromResult) {
                reprocessed.corners?.let { c ->
                    if (!downscaled) c else Quad(
                        topLeft = com.docscanai.v2.data.Point(c.topLeft.x / toWorkX, c.topLeft.y / toWorkY),
                        topRight = com.docscanai.v2.data.Point(c.topRight.x / toWorkX, c.topRight.y / toWorkY),
                        bottomRight = com.docscanai.v2.data.Point(c.bottomRight.x / toWorkX, c.bottomRight.y / toWorkY),
                        bottomLeft = com.docscanai.v2.data.Point(c.bottomLeft.x / toWorkX, c.bottomLeft.y / toWorkY)
                    )
                }
            } else {
                quadOverride ?: page.corners
            }
            repository.updatePage(pageId) { current ->
                current.copy(
                    imageFile = reprocessed.imageFile,
                    thumbnailFile = reprocessed.thumbnailFile,
                    enhancement = reprocessed.enhancement,
                    corners = restoredCorners,
                    sagitta = if (updateCornersFromResult) reprocessed.sagitta else current.sagitta
                )
            }
            repository.persist()
            withContext(Dispatchers.IO) {
                if (page.rawFile != null && oldImageFile != page.rawFile && oldImageFile != reprocessed.imageFile) {
                    runCatching { File(oldImageFile).delete() }
                }
                if (oldThumbFile != null && oldThumbFile != reprocessed.thumbnailFile) {
                    runCatching { File(oldThumbFile).delete() }
                }
            }
            repository.document.value.pages.firstOrNull { it.id == pageId }
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            Diag.logThrowable("ViewModel", t)
            _processingError.value = "$errorPrefix [${t.message ?: t.javaClass.simpleName}]"
            null
        } finally {
            runCatching { if (!bitmap.isRecycled) bitmap.recycle() }
        }
    }

    fun removePage(pageId: String) {
        val page = repository.document.value.pages.firstOrNull { it.id == pageId }
        repository.removePage(pageId)
        viewModelScope.launch {
            repository.persist()
            if (page != null) {
                withContext(Dispatchers.IO) {
                    if (ServiceLocator.trainingVaultEnabled) {
                        ServiceLocator.trainingVault.recordUserDeleted(pageId)
                    }
                    listOfNotNull(page.imageFile, page.rawFile, page.thumbnailFile).forEach {
                        runCatching { File(it).delete() }
                    }
                }
            }
        }
    }

    fun reorderPages(orderedIds: List<String>) {
        repository.reorderPages(orderedIds)
        persistNow()
    }

    fun setEnhancementMode(mode: EnhancementMode) {
        repository.setEnhancementMode(mode)
        viewModelScope.launch {
            repository.persist()
            settingsRepository.setEnhancementMode(mode)
        }
    }

    fun rotatePage(pageId: String, deltaDegrees: Int) {
        repository.updatePage(pageId) { page ->
            page.copy(rotationDegrees = ((page.rotationDegrees + deltaDegrees) % 360 + 360) % 360)
        }
        persistNow()
    }

    fun clear() {
        val oldSessionId = repository.document.value.sessionId
        val toCancel = synchronized(activeCaptureJobs) { activeCaptureJobs.toList() }
        toCancel.forEach { it.cancel() }
        repository.clear()
        _processingError.value = null
        viewModelScope.launch {
            repository.persist()
            captureQueueMutex.withLock {
                withContext(Dispatchers.IO) { pipeline.deleteSession(oldSessionId) }
            }
        }
    }

    companion object {
        const val CAPTURE_SPOOL_DIR = "capture_spool"
        private const val STALE_SPOOL_AGE_MS = 10L * 60L * 1000L

        fun createCaptureSpoolFile(context: Context): File {
            val dir = File(context.cacheDir, CAPTURE_SPOOL_DIR)
            if (!dir.exists()) dir.mkdirs()
            return File(dir, "${UUID.randomUUID()}.jpg")
        }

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
