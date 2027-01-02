package com.docscanai.v2.data

import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import com.docscanai.v2.capture.CaptureTelemetry
import com.docscanai.v2.core.util.BitmapUtils
import com.docscanai.v2.core.util.Diag
import java.io.File
import java.io.FileOutputStream
import org.json.JSONArray
import org.json.JSONObject

/**
 * Private on-device active-learning vault stored under `Android/data/<pkg>/files/training_vault/`.
 *
 * - Writes `.nomedia` on init so captured samples never appear in the Android Gallery.
 * - Survives Review "Delete all" and stays cleanly pullable via `adb pull` even on release APKs.
 * - Auto-prunes oldest `.jpg` / `.json` pairs beyond [MAX_VAULT_ITEMS].
 */
class TrainingVault(private val context: Context) {

    private val lock = Any()

    private fun vaultDir(): File? {
        val base = context.getExternalFilesDir(VAULT_DIR_NAME)
            ?: File(context.filesDir, VAULT_DIR_NAME)
        if (!base.exists() && !base.mkdirs()) return null
        val noMedia = File(base, ".nomedia")
        if (!noMedia.exists()) runCatching { noMedia.createNewFile() }
        return base
    }

    /** Records a captured raw frame (capped <= 2048 px) and model telemetry JSON atomically. */
    fun recordCapture(
        pageId: String,
        sessionId: String,
        rawBitmap: Bitmap,
        enhancementMode: String,
        modelQuad: Quad,
        maskScore: Double,
        outsideMean: Double,
        provenance: String,
        telemetry: CaptureTelemetry? = null
    ) {
        if (rawBitmap.isRecycled || pageId.isBlank()) return
        synchronized(lock) {
            runCatching {
                val dir = vaultDir() ?: return
                val jpgFile = File(dir, "$pageId.jpg")
                val tmpJpg = File(dir, "$pageId.jpg.tmp")
                val origW = rawBitmap.width
                val origH = rawBitmap.height
                val longEdge = maxOf(origW, origH)
                val scaled = if (longEdge > MAX_LONG_EDGE) {
                    val scale = MAX_LONG_EDGE.toFloat() / longEdge.toFloat()
                    val nw = (origW * scale).toInt().coerceAtLeast(1)
                    val nh = (origH * scale).toInt().coerceAtLeast(1)
                    Bitmap.createScaledBitmap(rawBitmap, nw, nh, true)
                } else {
                    rawBitmap
                }
                try {
                    FileOutputStream(tmpJpg).use { out ->
                        val ok = scaled.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, out)
                        if (!ok) {
                            tmpJpg.delete()
                            return
                        }
                    }
                    if (tmpJpg.length() <= 0L) {
                        tmpJpg.delete()
                        return
                    }
                    if (!tmpJpg.renameTo(jpgFile)) {
                        tmpJpg.copyTo(jpgFile, overwrite = true)
                        tmpJpg.delete()
                    }
                } finally {
                    if (tmpJpg.exists()) runCatching { tmpJpg.delete() }
                    if (scaled !== rawBitmap && !scaled.isRecycled) {
                        runCatching { scaled.recycle() }
                    }
                }

                val w = origW.coerceAtLeast(1).toFloat()
                val h = origH.coerceAtLeast(1).toFloat()
                val quadNorm = quadToNormJson(modelQuad, w, h)
                val obj = JSONObject()
                    .put("page_id", pageId)
                    .put("session_id", sessionId)
                    .put("captured_at_ms", System.currentTimeMillis())
                    .put("orig_width", origW)
                    .put("orig_height", origH)
                    .put("enhancement_mode", enhancementMode)
                    .put("mask_score", maskScore)
                    .put("outside_mean", outsideMean)
                    .put("provenance", provenance)
                    .put("manually_corrected", false)
                    .put("user_deleted", false)
                    .put("model_quad_norm", quadNorm)
                    .put("final_quad_norm", quadNorm)
                    .put("device_model", Build.MODEL ?: "")
                if (telemetry != null && telemetry.totalMs > 0L) {
                    obj.put(
                        "timings",
                        JSONObject()
                            .put("model_label", telemetry.modelLabel)
                            .put("load_ms", telemetry.loadMs)
                            .put("prep_ms", telemetry.prepMs)
                            .put("infer_ms", telemetry.inferMs)
                            .put("post_ms", telemetry.postMs)
                            .put("plausibility_ms", telemetry.plausibilityMs)
                            .put("detect_ms", telemetry.detectMs)
                            .put("warp_ms", telemetry.warpMs)
                            .put("enhance_ms", telemetry.enhanceMs)
                            .put("store_ms", telemetry.storeMs)
                            .put("total_ms", telemetry.totalMs)
                    )
                }

                val jsonFile = File(dir, "$pageId.json")
                val tmpJson = File(dir, "$pageId.json.tmp")
                tmpJson.writeText(obj.toString(2))
                if (!tmpJson.renameTo(jsonFile)) {
                    tmpJson.copyTo(jsonFile, overwrite = true)
                    tmpJson.delete()
                }
                pruneIfNeeded(dir)
            }.onFailure { t ->
                Diag.warn(TAG, "recordCapture failed: ${t.message}")
            }
        }
    }

    /** Flags an existing vault record as manually corrected (Priority-1 hard example). */
    fun recordManualCorrection(
        pageId: String,
        origWidth: Int,
        origHeight: Int,
        correctedQuad: Quad
    ) {
        if (pageId.isBlank() || origWidth <= 0 || origHeight <= 0) return
        synchronized(lock) {
            runCatching {
                val dir = vaultDir() ?: return
                val jsonFile = File(dir, "$pageId.json")
                if (!jsonFile.isFile) return
                val obj = JSONObject(jsonFile.readText())
                val quadNorm = quadToNormJson(correctedQuad, origWidth.toFloat(), origHeight.toFloat())
                obj.put("manually_corrected", true)
                obj.put("final_quad_norm", quadNorm)
                obj.put("corrected_at_ms", System.currentTimeMillis())
                val tmpJson = File(dir, "$pageId.json.tmp")
                tmpJson.writeText(obj.toString(2))
                if (!tmpJson.renameTo(jsonFile)) {
                    tmpJson.copyTo(jsonFile, overwrite = true)
                    tmpJson.delete()
                }
            }.onFailure { t ->
                Diag.warn(TAG, "recordManualCorrection failed: ${t.message}")
            }
        }
    }

    /** Marks a single-deleted page so vault triage ignores blurry/accidental captures by default. */
    fun recordUserDeleted(pageId: String) {
        if (pageId.isBlank()) return
        synchronized(lock) {
            runCatching {
                val dir = vaultDir() ?: return
                val jsonFile = File(dir, "$pageId.json")
                if (!jsonFile.isFile) return
                val obj = JSONObject(jsonFile.readText())
                obj.put("user_deleted", true)
                obj.put("deleted_at_ms", System.currentTimeMillis())
                val tmpJson = File(dir, "$pageId.json.tmp")
                tmpJson.writeText(obj.toString(2))
                if (!tmpJson.renameTo(jsonFile)) {
                    tmpJson.copyTo(jsonFile, overwrite = true)
                    tmpJson.delete()
                }
            }.onFailure { t ->
                Diag.warn(TAG, "recordUserDeleted failed: ${t.message}")
            }
        }
    }

    private fun pruneIfNeeded(dir: File) {
        // Always sweep stale .tmp files from interrupted writes.
        dir.listFiles { f -> f.isFile && f.name.endsWith(".tmp") }?.forEach {
            runCatching { it.delete() }
        }
        val jsons = dir.listFiles { f -> f.isFile && f.name.endsWith(".json") } ?: return
        var totalBytes = dir.listFiles { f -> f.isFile }?.sumOf { it.length() } ?: 0L
        if (jsons.size <= MAX_VAULT_ITEMS && totalBytes <= MAX_VAULT_BYTES) return
        val sorted = selectEvictionOrder(jsons.toList()).toMutableList()
        while (sorted.size > MAX_VAULT_ITEMS || (totalBytes > MAX_VAULT_BYTES && sorted.isNotEmpty())) {
            val jf = sorted.removeAt(0)
            val stem = jf.name.removeSuffix(".json")
            val jpg = File(dir, "$stem.jpg")
            totalBytes -= jf.length() + (if (jpg.isFile) jpg.length() else 0L)
            runCatching { jf.delete() }
            runCatching { jpg.delete() }
        }
    }

    private fun quadToNormJson(quad: Quad, w: Float, h: Float): JSONArray {
        val arr = JSONArray()
        for (p in quad.points) {
            val pair = JSONArray()
            pair.put((p.x / w).coerceIn(0f, 1f).toDouble())
            pair.put((p.y / h).coerceIn(0f, 1f).toDouble())
            arr.put(pair)
        }
        return arr
    }

    companion object {
        private const val TAG = "TrainingVault"
        const val VAULT_DIR_NAME = "training_vault"
        private const val MAX_LONG_EDGE = 2048
        private const val JPEG_QUALITY = 92
        private const val MAX_VAULT_ITEMS = 1000
        private const val MAX_VAULT_BYTES = 300L * 1024L * 1024L
        private val MANUALLY_CORRECTED_REGEX = Regex(""""manually_corrected"\s*:\s*true""")

        internal fun isManuallyCorrectedJson(text: String): Boolean =
            MANUALLY_CORRECTED_REGEX.containsMatchIn(text)

        /** Orders eviction so uncorrected items are evicted oldest-first before manually corrected items. */
        internal fun selectEvictionOrder(jsonFiles: List<File>): List<File> =
            jsonFiles.sortedWith(
                compareBy<File>(
                    { f -> runCatching { isManuallyCorrectedJson(f.readText()) }.getOrDefault(false) },
                    { f -> f.lastModified() }
                )
            )
    }
}
