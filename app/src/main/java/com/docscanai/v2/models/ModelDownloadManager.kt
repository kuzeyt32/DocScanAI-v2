package com.docscanai.v2.models

import android.content.Context
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.workDataOf
import com.docscanai.v2.core.util.Diag
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

enum class ModelState { MISSING, DOWNLOADING, VERIFYING, READY, FAILED }

enum class ModelFailure { NONE, NOT_CONFIGURED, SIZE_MISMATCH, SHA_MISMATCH, IO }

data class ModelStatus(
    val modelId: String,
    val state: ModelState,
    val bytesDownloaded: Long = 0L,
    val totalBytes: Long = 0L,
    val error: String? = null,
    val failure: ModelFailure = ModelFailure.NONE
) {
    val progress: Float
        get() = if (totalBytes > 0L) {
            (bytesDownloaded.toDouble() / totalBytes.toDouble()).toFloat().coerceIn(0f, 1f)
        } else {
            0f
        }
}

internal object ModelDownloadProgressBus {
    private val _statuses = MutableStateFlow<Map<String, ModelStatus>>(emptyMap())
    val statuses: StateFlow<Map<String, ModelStatus>> = _statuses.asStateFlow()

    fun update(status: ModelStatus) {
        _statuses.update { it + (status.modelId to status) }
    }

    fun clearInFlight() {
        _statuses.update { current ->
            current.filterValues { it.state != ModelState.DOWNLOADING && it.state != ModelState.VERIFYING }
        }
    }
}

/**
 * Manages optional downloaded models (UVDoc 45x31 grid) and atomic extraction of bundled APK
 * asset models (FairScan v1.2.0 FP32 ONNX).
 */
class ModelDownloadManager(
    private val context: Context,
    private val registry: ModelRegistry
) {

    private val bundledLock = Any()

    val statuses: StateFlow<Map<String, ModelStatus>> get() = ModelDownloadProgressBus.statuses

    fun isModelAvailable(modelId: String): Boolean {
        val spec = registry.byId(modelId) ?: return false
        val dir = modelDir(spec)
        if (!File(dir, "meta.json").isFile) return false
        return spec.allFiles().all { f ->
            val file = File(dir, f.name)
            file.isFile && file.length() > 0L && (f.bytes <= 0L || file.length() == f.bytes)
        }
    }

    /**
     * Atomically extracts a bundled asset model to `filesDir/models/<destDirName>/<fileName>` if
     * missing or size-mismatched with the asset length. Uses a `.part` temp file + rename.
     */
    fun ensureBundledModel(assetPath: String, destDirName: String, fileName: String): File? =
        synchronized(bundledLock) {
            // Prune obsolete extracted directories from older app versions.
            val modelsRoot = File(context.filesDir, MODELS_DIR)
            for (obsolete in listOf("fairscan_v12_fp32", "mobileclip2_s0_w16", "stage2_convnext_small_640_w16")) {
                val oldDir = File(modelsRoot, obsolete)
                if (oldDir.exists()) runCatching { oldDir.deleteRecursively() }
            }
            val destDir = File(modelsRoot, destDirName)
            if (!destDir.exists() && !destDir.mkdirs()) {
                Diag.warn(TAG, "failed to create bundled model dir: ${destDir.absolutePath}")
                return null
            }
            val dest = File(destDir, fileName)
            val stampFile = File(destDir, "$fileName.stamp")
            val expectedSize = try {
                context.assets.openFd(assetPath).use { it.length }
            } catch (_: Throwable) {
                -1L
            }
            val pkgLastUpdate = try {
                context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime
            } catch (_: Throwable) {
                0L
            }
            val expectedStamp = "$pkgLastUpdate:$expectedSize"
            val stampMatches = runCatching { stampFile.isFile && stampFile.readText() == expectedStamp }.getOrDefault(false)
            if (dest.isFile && dest.length() > 0L && (expectedSize <= 0L || dest.length() == expectedSize) && stampMatches) {
                return dest
            }
            val part = File(destDir, "$fileName.part")
            return try {
                if (part.exists()) part.delete()
                context.assets.open(assetPath).use { input ->
                    FileOutputStream(part).use { output ->
                        val buf = ByteArray(64 * 1024)
                        while (true) {
                            val n = input.read(buf)
                            if (n == -1) break
                            output.write(buf, 0, n)
                        }
                        output.flush()
                    }
                }
                if (part.length() <= 0L || (expectedSize > 0L && part.length() != expectedSize)) {
                    Diag.warn(TAG, "bundled asset size mismatch for $assetPath: got=${part.length()} expected=$expectedSize")
                    part.delete()
                    return null
                }
                if (dest.exists()) dest.delete()
                if (!part.renameTo(dest)) {
                    part.copyTo(dest, overwrite = true)
                    part.delete()
                }
                runCatching { stampFile.writeText(expectedStamp) }
                Diag.log(TAG, "extracted bundled model $assetPath -> ${dest.absolutePath} (${dest.length()} bytes)")
                dest
            } catch (t: Throwable) {
                Diag.logThrowable(TAG, t)
                runCatching { part.delete() }
                null
            }
        }

    fun enqueueDownload(
        modelIds: List<String> = registry.downloadableSpecs.map { it.id },
        replace: Boolean = false
    ) {
        if (modelIds.isEmpty()) return
        val request = OneTimeWorkRequestBuilder<ModelDownloadWorker>()
            .setInputData(workDataOf(ModelDownloadWorker.KEY_MODEL_IDS to modelIds.toTypedArray()))
            .setConstraints(
                Constraints.Builder()
                    .setRequiredNetworkType(NetworkType.CONNECTED)
                    .build()
            )
            .setBackoffCriteria(BackoffPolicy.EXPONENTIAL, 30, TimeUnit.SECONDS)
            .addTag(WORK_TAG)
            .build()

        val policy = if (replace) ExistingWorkPolicy.REPLACE else ExistingWorkPolicy.KEEP
        WorkManager.getInstance(context).enqueueUniqueWork(WORK_NAME, policy, request)
    }

    fun cancelDownload() {
        WorkManager.getInstance(context).cancelUniqueWork(WORK_NAME)
        ModelDownloadProgressBus.clearInFlight()
    }

    fun modelDir(spec: ModelSpec): File =
        File(File(context.filesDir, MODELS_DIR), spec.id)

    fun modelFile(spec: ModelSpec): File = File(modelDir(spec), spec.fileName)

    companion object {
        private const val TAG = "ModelDownloadManager"
        const val MODELS_DIR = "models"
        const val WORK_NAME = "model_download"
        const val WORK_TAG = "model_download"
    }
}
