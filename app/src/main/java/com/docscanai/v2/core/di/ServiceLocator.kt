package com.docscanai.v2.core.di

import android.content.Context
import android.util.Log
import java.io.File
import com.docscanai.v2.capture.ScanPipeline
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.ScanSessionRepository
import com.docscanai.v2.data.SessionStore
import com.docscanai.v2.data.SettingsRepository
import com.docscanai.v2.data.TrainingVault
import com.docscanai.v2.detection.DocumentPresenceGate
import com.docscanai.v2.detection.FairScanPageDetector
import com.docscanai.v2.detection.PageDetector
import com.docscanai.v2.imaging.ClassicalEnhancer
import com.docscanai.v2.imaging.DewarpProcessor
import com.docscanai.v2.imaging.Enhancer
import com.docscanai.v2.imaging.PerspectiveDewarpProcessor
import com.docscanai.v2.ml.OnnxModel
import com.docscanai.v2.ml.OrtSessionFactory
import com.docscanai.v2.models.ModelDownloadManager
import com.docscanai.v2.models.ModelRegistry
import com.docscanai.v2.pdf.AndroidPdfExporter
import com.docscanai.v2.pdf.PdfExporter
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import org.opencv.android.OpenCVLoader

/**
 * Clean manual DI container for DocScan AI v2.
 *
 * - FairScan v1.2.0 FP32 ONNX is bundled in APK assets and extracted atomically on first use.
 * - UVDoc 45x31 grid is an optional one-time download.
 * - Both ONNX sessions run on deterministic plain CPU EP (`allowXnnpack = false`).
 */
object ServiceLocator {

    private const val TAG = "ServiceLocator"

    @Volatile
    private var applicationContext: Context? = null

    @Volatile
    var neuralProcessingEnabled: Boolean = true

    @Volatile
    var trainingVaultEnabled: Boolean = com.docscanai.v2.BuildConfig.ALLOW_TRAINING_VAULT

    @Volatile
    var stage2UseXnnpack: Boolean = false

    fun init(context: Context) {
        applicationContext = context.applicationContext
    }

    private fun requireContext(): Context =
        applicationContext ?: error("ServiceLocator.init(Application) must be called before use")

    private val openCvReady = AtomicBoolean(false)

    fun ensureOpenCv(): Boolean {
        if (openCvReady.get()) return true
        synchronized(openCvReady) {
            if (openCvReady.get()) return true
            val ok = try {
                OpenCVLoader.initLocal()
            } catch (t: Throwable) {
                Log.e(TAG, "OpenCV native load failed", t)
                false
            }
            openCvReady.set(ok)
            return ok
        }
    }

    private val frameExecutor: ExecutorService by lazy {
        Executors.newSingleThreadExecutor { r -> Thread(r, "docscan-frame") }
    }
    val frameDispatcher: CoroutineDispatcher by lazy { frameExecutor.asCoroutineDispatcher() }

    val settingsRepository: SettingsRepository by lazy { SettingsRepository(requireContext()) }
    val trainingVault: TrainingVault by lazy { TrainingVault(requireContext()) }
    val sessionStore: SessionStore by lazy { SessionStore(requireContext()) }
    val scanSessionRepository: ScanSessionRepository by lazy { ScanSessionRepository(sessionStore) }
    val pdfExporter: PdfExporter by lazy { AndroidPdfExporter(requireContext()) }
    val captureSpoolDir: File get() = File(requireContext().cacheDir, "capture_spool")

    /** Deterministic plain CPU EP factory (mandatory for dynamic-shape UVDoc). */
    val deterministicCpuFactory: OrtSessionFactory by lazy {
        OrtSessionFactory(deterministicCompute = true, allowXnnpack = false)
    }

    /** Fast XNNPACK+CPU EP factory (2 threads) for live 256 segmentation to limit contention with Stage-2. */
    val liveFastCpuFactory: OrtSessionFactory by lazy {
        OrtSessionFactory(intraOpThreads = 2, deterministicCompute = false, allowXnnpack = true)
    }

    /** Plain CPU EP factory for ConvNeXt-Small 640 Stage-2 (avoids XNNPACK<->CPU transpose ping-pong). */
    val stage2PlainCpuFactory: OrtSessionFactory by lazy {
        OrtSessionFactory(deterministicCompute = false, allowXnnpack = false)
    }

    /** Fast XNNPACK+CPU EP factory strictly for static-shape segmentation/gate models. */
    val staticFastCpuFactory: OrtSessionFactory by lazy {
        OrtSessionFactory(deterministicCompute = false, allowXnnpack = true)
    }

    val modelRegistry: ModelRegistry by lazy { ModelRegistry() }
    val modelDownloadManager: ModelDownloadManager by lazy {
        ModelDownloadManager(requireContext(), modelRegistry)
    }

    private val modelLock = ReentrantLock()
    @Volatile private var cachedFairScanModel: OnnxModel? = null
    @Volatile private var cachedStage2Model: OnnxModel? = null
    @Volatile private var cachedDewarpGridModel: OnnxModel? = null
    @Volatile private var cachedDocGateModel: OnnxModel? = null
    private val lastLiveFailMs = AtomicLong(0L)
    private val lastStage2FailMs = AtomicLong(0L)
    private val docGateModelFailed = AtomicBoolean(false)
    private const val MODEL_RETRY_COOLDOWN_MS = 30_000L

    private fun isInCooldown(lastFailMs: Long): Boolean =
        lastFailMs > 0L && (System.currentTimeMillis() - lastFailMs) < MODEL_RETRY_COOLDOWN_MS

    val fairScanModel: OnnxModel?
        get() {
            cachedFairScanModel?.let { return it }
            if (isInCooldown(lastLiveFailMs.get())) return null
            return modelLock.withLock {
                cachedFairScanModel ?: if (isInCooldown(lastLiveFailMs.get())) {
                    null
                } else {
                    createFairScanModel()?.also {
                        cachedFairScanModel = it
                        lastLiveFailMs.set(0L)
                    } ?: run { lastLiveFailMs.set(System.currentTimeMillis()); null }
                }
            }
        }

    private fun createFairScanModel(): OnnxModel? {
        ensureOpenCv()
        val liveFile = modelDownloadManager.ensureBundledModel(
            assetPath = ModelRegistry.BUNDLED_LIVE_STUDENT_ASSET_PATH,
            destDirName = ModelRegistry.BUNDLED_LIVE_STUDENT_DIR,
            fileName = ModelRegistry.BUNDLED_LIVE_STUDENT_FILE_NAME
        ) ?: return null
        return try {
            OnnxModel.load(liveFastCpuFactory, liveFile)?.also {
                Diag.log(TAG, "LiveStudent 256 W16 ONNX loaded bytes=${liveFile.length()} inputs=${it.inputNames} outputs=${it.outputNames}")
            }
        } catch (t: Throwable) {
            Diag.logThrowable(TAG, t)
            null
        }
    }

    val stage2Model: OnnxModel?
        get() {
            cachedStage2Model?.let { return it }
            if (isInCooldown(lastStage2FailMs.get())) return null
            return modelLock.withLock {
                cachedStage2Model ?: if (isInCooldown(lastStage2FailMs.get())) {
                    null
                } else {
                    createStage2Model()?.also {
                        cachedStage2Model = it
                        lastStage2FailMs.set(0L)
                    } ?: run { lastStage2FailMs.set(System.currentTimeMillis()); null }
                }
            }
        }

    /** Closes cached Stage-2 session outside [modelLock] so next capture reloads with updated [stage2UseXnnpack]. */
    fun reloadStage2Model() {
        val old = modelLock.withLock {
            val cur = cachedStage2Model
            cachedStage2Model = null
            lastStage2FailMs.set(0L)
            cur
        }
        old?.let { runCatching { it.close() } }
        Diag.log(TAG, "Stage-2 invalidated for reload (stage2UseXnnpack=$stage2UseXnnpack)")
    }

    private fun createStage2Model(): OnnxModel? {
        ensureOpenCv()
        val file = modelDownloadManager.ensureBundledModel(
            assetPath = ModelRegistry.BUNDLED_STAGE2_ASSET_PATH,
            destDirName = ModelRegistry.BUNDLED_STAGE2_DIR,
            fileName = ModelRegistry.BUNDLED_STAGE2_FILE_NAME
        ) ?: return null
        val factory = if (stage2UseXnnpack) staticFastCpuFactory else stage2PlainCpuFactory
        return try {
            OnnxModel.load(factory, file)?.also {
                Diag.log(
                    TAG,
                    "Stage-2 ONNX loaded file=${file.name} bytes=${file.length()} useXnnpack=$stage2UseXnnpack shape=${it.inputShape?.contentToString()} inputs=${it.inputNames} outputs=${it.outputNames}"
                )
            }
        } catch (t: Throwable) {
            Diag.logThrowable(TAG, t)
            null
        }
    }

    val dewarpGridModel: OnnxModel?
        get() = cachedDewarpGridModel ?: modelLock.withLock {
            cachedDewarpGridModel ?: createDewarpGridModel()?.also { cachedDewarpGridModel = it }
        }

    private fun createDewarpGridModel(): OnnxModel? {
        ensureOpenCv()
        val spec = modelRegistry.byId(ModelRegistry.ID_M2_DEWARP_GRID) ?: return null
        if (!modelDownloadManager.isModelAvailable(spec.id)) return null
        val file = modelDownloadManager.modelFile(spec)
        return try {
            OnnxModel.load(deterministicCpuFactory, file)
        } catch (t: Throwable) {
            Diag.warn(TAG, "Failed to load UVDoc grid model", t)
            null
        }
    }

    val docGateModel: OnnxModel?
        get() {
            cachedDocGateModel?.let { return it }
            if (docGateModelFailed.get()) return null
            return modelLock.withLock {
                cachedDocGateModel ?: if (docGateModelFailed.get()) {
                    null
                } else {
                    createDocGateModel()?.also { cachedDocGateModel = it }
                        ?: run { docGateModelFailed.set(true); null }
                }
            }
        }

    private fun createDocGateModel(): OnnxModel? {
        ensureOpenCv()
        val file = modelDownloadManager.ensureBundledModel(
            assetPath = ModelRegistry.BUNDLED_DOC_GATE_ASSET_PATH,
            destDirName = ModelRegistry.BUNDLED_DOC_GATE_DIR,
            fileName = ModelRegistry.BUNDLED_DOC_GATE_FILE_NAME
        ) ?: return null
        return try {
            OnnxModel.load(staticFastCpuFactory, file)?.also {
                Diag.log(TAG, "MobileCLIP2-S0 W16 ONNX loaded bytes=${file.length()} inputs=${it.inputNames} outputs=${it.outputNames}")
            }
        } catch (t: Throwable) {
            Diag.logThrowable(TAG, t)
            null
        }
    }

    val documentPresenceGate: DocumentPresenceGate by lazy {
        ensureOpenCv()
        DocumentPresenceGate(requireContext()) {
            if (!neuralProcessingEnabled || fairScanModel?.outputNames?.contains("doc_prob") == true) {
                null
            } else {
                docGateModel
            }
        }
    }

    suspend fun warmFairScanModel(): Long = withContext(frameDispatcher) {
        if (!neuralProcessingEnabled) return@withContext 0L
        val t0 = System.currentTimeMillis()
        val liveModel = runCatching { fairScanModel }.getOrNull()
        val fsOk = liveModel != null
        val fsDt = System.currentTimeMillis() - t0
        val hasBuiltInDocHead = liveModel?.outputNames?.contains("doc_prob") == true
        if (hasBuiltInDocHead) {
            Diag.log(TAG, "Prewarm liveStudent ok=$fsOk tookMs=${fsDt} | builtInDocHead=true (MobileCLIP2 skipped)")
            return@withContext fsDt
        }
        val t1 = System.currentTimeMillis()
        val dgOk = runCatching { docGateModel != null }.getOrDefault(false)
        val dgDt = System.currentTimeMillis() - t1
        Diag.log(TAG, "Prewarm fairScan ok=$fsOk tookMs=${fsDt} | docGate ok=$dgOk tookMs=${dgDt}")
        fsDt + dgDt
    }

    val pageDetector: PageDetector by lazy {
        ensureOpenCv()
        FairScanPageDetector(
            modelProvider = { if (neuralProcessingEnabled) fairScanModel else null },
            stage2ModelProvider = { if (neuralProcessingEnabled) stage2Model else null }
        )
    }

    val dewarpProcessor: DewarpProcessor by lazy {
        ensureOpenCv()
        PerspectiveDewarpProcessor(
            dewarpGridModelProvider = { if (neuralProcessingEnabled) dewarpGridModel else null }
        )
    }

    val enhancer: Enhancer by lazy {
        ensureOpenCv()
        ClassicalEnhancer()
    }

    val pipeline: ScanPipeline by lazy {
        ScanPipeline(requireContext(), pageDetector, dewarpProcessor, enhancer)
    }

    /** Frees heavy post-capture ONNX sessions under memory pressure without blocking active loads/UI. */
    fun releaseHeavyModels() {
        if (!modelLock.tryLock()) return
        val oldStage2: OnnxModel?
        val oldDewarp: OnnxModel?
        try {
            oldStage2 = cachedStage2Model
            cachedStage2Model = null
            oldDewarp = cachedDewarpGridModel
            cachedDewarpGridModel = null
        } finally {
            modelLock.unlock()
        }
        oldStage2?.let { runCatching { it.close() } }
        oldDewarp?.let { runCatching { it.close() } }
        Diag.log(TAG, "Released heavy models (stage2, uvdoc) under memory pressure")
    }

    fun modelPresenceSummary(): String = runCatching {
        "liveStudentLoaded=${cachedFairScanModel != null} " +
            "liveStudentCooldown=${isInCooldown(lastLiveFailMs.get())} " +
            "stage2Loaded=${cachedStage2Model != null} " +
            "stage2UseXnnpack=$stage2UseXnnpack " +
            "uvDocGridDownloaded=${modelDownloadManager.isModelAvailable(ModelRegistry.ID_M2_DEWARP_GRID)} " +
            "neuralEnabled=$neuralProcessingEnabled"
    }.getOrElse { "modelPresence=<error>" }

    fun logModelPresence() {
        Diag.log("Models", modelPresenceSummary())
    }
}
