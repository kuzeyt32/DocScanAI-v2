package com.docscanai.v2.pdf

import android.content.ContentResolver
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.MediaScannerConnection
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import androidx.annotation.RequiresApi
import androidx.core.content.FileProvider
import androidx.exifinterface.media.ExifInterface
import com.docscanai.v2.core.util.BitmapUtils
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.PageSize
import com.docscanai.v2.data.ScannedPage
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.OutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlin.coroutines.coroutineContext
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Production [PdfExporter] built on the pure-Kotlin streaming JPEG-in-PDF ([PdfJpegWriter])
 * (TECHNICAL_SPEC.md §8–§9).
 *
 * ### Rendering
 *  - One PDF page per [ScannedPage]; the processed image (`imageFile`) is used, honouring
 *    [ScannedPage.rotationDegrees].
 *  - Page sizes: [PageSize.A4] (595×842 pt), [PageSize.LETTER] (612×792 pt) and [PageSize.AUTO]
 *    (`"Fit"` — preserves image aspect ratio with long edge normalized to A4 height, 842 pt).
 *  - A4/Letter place the JPEG uniformly scaled inside a centred content rect inset by the
 *    configurable [PdfExportOptions.marginPt] (aspect preserved, never distorted).
 *  - Each bitmap is decoded with `inSampleSize`, scaled to [PdfCompressionProfile.maxLongEdgePx],
 *    compressed directly with [PdfCompressionProfile.jpegQuality] into `/Filter /DCTDecode`, and
 *    recycled immediately so memory stays flat regardless of page count.
 *
 * ### Publishing (TECHNICAL_SPEC.md §8.1)
 *  - **API 29+:** insert a pending MediaStore row (`DISPLAY_NAME`, `MIME_TYPE=application/pdf`,
 *    `RELATIVE_PATH`, `IS_PENDING=1`), stream the PDF into it, then clear `IS_PENDING`. The primary
 *    target is the public **`Documents/DocScanAI/`** folder — the same location mainstream scanner
 *    apps use. On any failure the pending row is deleted and the next target is tried:
 *    `Documents` → `Downloads` → `DCIM` → app-specific external dir.
 *  - **API 26–28:** `RELATIVE_PATH`/`IS_PENDING` do not exist, so the PDF is written with a plain
 *    `File` under `getExternalStoragePublicDirectory(DIRECTORY_DOCUMENTS)/DocScanAI/` and indexed
 *    via [MediaScannerConnection].
 *  - **Last resort (any API):** `getExternalFilesDir(null)/DocScanAI/`, exposed through the existing
 *    [FileProvider] so Open/Share still work (the file is not part of the public Documents UI).
 */
class AndroidPdfExporter(
    private val context: Context
) : PdfExporter {

    private val appContext: Context get() = context.applicationContext

    override suspend fun estimateSizeBytes(
        pages: List<ScannedPage>,
        options: PdfExportOptions
    ): Long = withContext(Dispatchers.IO) {
        if (pages.isEmpty()) return@withContext 0L
        try {
            val maxLongEdge = PdfCompressionProfile.maxLongEdgePx(options.quality)
            val jpegQ = PdfCompressionProfile.jpegQuality(options.quality)
            val indices = PdfCompressionProfile.sampleIndices(pages.size, maxSamples = 4)
            if (indices.isEmpty()) return@withContext 0L

            var totalSampleBytes = 0L
            for (idx in indices) {
                ensureActive()
                val encoded = encodePageJpeg(pages[idx], maxLongEdge, jpegQ)
                totalSampleBytes += encoded?.bytes?.size?.toLong() ?: 0L
            }
            val avgPageBytes = totalSampleBytes.toDouble() / indices.size.toDouble()
            (avgPageBytes * pages.size).toLong() + PdfCompressionProfile.estimateOverheadBytes(pages.size)
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            com.docscanai.v2.core.util.Diag.warn(TAG, "estimateSizeBytes failed: ${t.message}")
            0L
        }
    }

    override suspend fun exportAndPublish(
        pages: List<ScannedPage>,
        options: PdfExportOptions
    ): PdfExportResult {
        if (pages.isEmpty()) {
            return PdfExportResult.Failure("There are no pages to export.")
        }
        val fileName = resolveFileName(options)
        return withContext(Dispatchers.IO) {
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    publishViaMediaStore(pages, options, fileName)
                } else {
                    publishLegacy(pages, options, fileName)
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (t: Throwable) {
                Log.e(TAG, "PDF export failed unexpectedly", t)
                PdfExportResult.Failure(
                    "Export failed: ${t.message ?: t.javaClass.simpleName}",
                    t
                )
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Rendering
    // ---------------------------------------------------------------------------------------------

    /**
     * Streams a multi-page JPEG-in-PDF (`DCTDecode`) for [pages] into [output]. Blocking; callers
     * dispatch to IO. Every decoded bitmap is recycled immediately after JPEG compression.
     */
    private fun renderToStream(
        pages: List<ScannedPage>,
        options: PdfExportOptions,
        output: OutputStream,
        onCheckActive: () -> Unit = {}
    ): Long {
        require(pages.isNotEmpty()) { "Cannot write a PDF with no pages" }
        val maxLongEdge = PdfCompressionProfile.maxLongEdgePx(options.quality)
        val jpegQ = PdfCompressionProfile.jpegQuality(options.quality)

        return PdfJpegWriter.writePdf(output, pages.size) { index ->
            onCheckActive()
            val page = pages[index]
            val enc = encodePageJpeg(page, maxLongEdge, jpegQ)
            if (enc == null) {
                // Unreadable/missing image: emit a blank A4 page so the page count is preserved
                // instead of aborting the whole export.
                Log.w(TAG, "Skipping unreadable page ${page.id} (${page.imageFile})")
                JpegPage(
                    pageWidthPt = A4_WIDTH_PT,
                    pageHeightPt = A4_HEIGHT_PT,
                    drawLeftPt = 0f,
                    drawBottomPt = 0f,
                    drawWidthPt = 0f,
                    drawHeightPt = 0f,
                    imgWidthPx = 0,
                    imgHeightPx = 0,
                    jpegBytes = null
                )
            } else {
                val (pageW, pageH) = resolvePageSize(options.pageSize, enc.widthPx, enc.heightPx)
                val margin = if (options.pageSize == PageSize.AUTO) 0f else options.marginPt.coerceAtLeast(0f)
                val contentW = (pageW - 2f * margin).coerceAtLeast(1f)
                val contentH = (pageH - 2f * margin).coerceAtLeast(1f)
                // Uniform scale => aspect ratio preserved (no distortion). Centre within the content rect.
                val scale = min(contentW / enc.widthPx, contentH / enc.heightPx)
                val drawW = enc.widthPx * scale
                val drawH = enc.heightPx * scale
                val drawLeft = margin + (contentW - drawW) / 2f
                val drawBottom = margin + (contentH - drawH) / 2f
                JpegPage(
                    pageWidthPt = pageW,
                    pageHeightPt = pageH,
                    drawLeftPt = drawLeft,
                    drawBottomPt = drawBottom,
                    drawWidthPt = drawW,
                    drawHeightPt = drawH,
                    imgWidthPx = enc.widthPx,
                    imgHeightPx = enc.heightPx,
                    jpegBytes = enc.bytes
                )
            }
        }
    }

    private data class EncodedJpeg(
        val widthPx: Int,
        val heightPx: Int,
        val bytes: ByteArray
    )

    private fun encodePageJpeg(
        page: ScannedPage,
        maxLongEdge: Int,
        jpegQuality: Int
    ): EncodedJpeg? {
        val bitmap = decodePageBitmap(page.imageFile, maxLongEdge, page.rotationDegrees) ?: return null
        return try {
            val out = ByteArrayOutputStream(256 * 1024)
            val ok = bitmap.compress(Bitmap.CompressFormat.JPEG, jpegQuality, out)
            if (!ok || out.size() == 0) {
                Diag.warn("PdfExport", "JPEG compress failed for ${page.imageFile}")
                return null
            }
            EncodedJpeg(bitmap.width, bitmap.height, out.toByteArray())
        } finally {
            if (!bitmap.isRecycled) bitmap.recycle()
        }
    }

    /**
     * Resolves the PDF page size in points (1 pt = 1/72"), auto-orienting A4/Letter to landscape
     * when `imgWidthPx > imgHeightPx` so open book spreads fill the page cleanly.
     */
    internal fun resolvePageSize(size: PageSize, imgWidthPx: Int, imgHeightPx: Int): Pair<Int, Int> {
        val landscape = imgWidthPx > imgHeightPx
        return when (size) {
            PageSize.A4 -> if (landscape) A4_HEIGHT_PT to A4_WIDTH_PT else A4_WIDTH_PT to A4_HEIGHT_PT
            PageSize.LETTER -> if (landscape) LETTER_HEIGHT_PT to LETTER_WIDTH_PT else LETTER_WIDTH_PT to LETTER_HEIGHT_PT
            PageSize.AUTO -> {
                val longEdge = max(imgWidthPx, imgHeightPx).coerceAtLeast(1)
                val scale = A4_HEIGHT_PT.toFloat() / longEdge.toFloat()
                (imgWidthPx * scale).roundToInt().coerceAtLeast(1) to
                    (imgHeightPx * scale).roundToInt().coerceAtLeast(1)
            }
        }
    }

    /**
     * Decodes [path] scaled so its long edge is ≤ [maxLongEdge] and rotated by [rotationDegrees].
     * Returns null when the file is missing or cannot be decoded.
     */
    private fun decodePageBitmap(path: String, maxLongEdge: Int, rotationDegrees: Int): Bitmap? {
        val file = File(path)
        if (!file.exists() || file.length() == 0L) return null

        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null

        val decodeOptions = BitmapFactory.Options().apply {
            inSampleSize = calculateInSampleSize(bounds.outWidth, bounds.outHeight, maxLongEdge)
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        var bitmap = BitmapFactory.decodeFile(path, decodeOptions) ?: return null
        return try {
            // inSampleSize only halves; refine to the exact cap so file size stays predictable.
            val longEdge = max(bitmap.width, bitmap.height)
            if (longEdge > maxLongEdge && longEdge > 0) {
                val ratio = maxLongEdge.toFloat() / longEdge.toFloat()
                val w = (bitmap.width * ratio).toInt().coerceAtLeast(1)
                val h = (bitmap.height * ratio).toInt().coerceAtLeast(1)
                val scaled = Bitmap.createScaledBitmap(bitmap, w, h, true)
                if (scaled !== bitmap) bitmap.recycle()
                bitmap = scaled
            }
            val exifOrient = runCatching {
                ExifInterface(path).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL
                )
            }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)
            bitmap = BitmapUtils.applyExifOrientation(bitmap, exifOrient)
            applyRotation(bitmap, rotationDegrees)
        } catch (t: Throwable) {
            if (!bitmap.isRecycled) bitmap.recycle()
            throw t
        }
    }

    /** Applies a clockwise rotation, recycling the source when a new bitmap is produced. */
    private fun applyRotation(source: Bitmap, degrees: Int): Bitmap {
        val normalized = ((degrees % 360) + 360) % 360
        if (normalized == 0) return source
        val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
        val rotated = Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
        if (rotated !== source) source.recycle()
        return rotated
    }

    internal fun calculateInSampleSize(width: Int, height: Int, maxLongEdge: Int): Int {
        var sample = 1
        var longEdge = max(width, height)
        while (maxLongEdge > 0 && longEdge / 2 >= maxLongEdge) {
            sample *= 2
            longEdge /= 2
        }
        return sample
    }

    // ---------------------------------------------------------------------------------------------
    // Publishing — API 29+ (MediaStore)
    // ---------------------------------------------------------------------------------------------

    @RequiresApi(Build.VERSION_CODES.Q)
    private suspend fun publishViaMediaStore(
        pages: List<ScannedPage>,
        options: PdfExportOptions,
        fileName: String
    ): PdfExportResult {
        val resolver = appContext.contentResolver
        val ctx = coroutineContext
        for (directory in MEDIASTORE_DIRECTORIES) {
            ctx.ensureActive()
            val relativePath = "$directory/$SUBFOLDER"
            val uri = insertPendingRow(resolver, directory, relativePath, fileName) ?: continue
            try {
                val writtenBytes = resolver.openOutputStream(uri)?.use { out ->
                    renderToStream(pages, options, out) { ctx.ensureActive() }
                } ?: throw IOException("Could not open output stream for $uri")

                clearPending(resolver, uri)
                val size = if (writtenBytes > 0L) writtenBytes else queryFileSize(resolver, uri)
                val actualName = runCatching {
                    resolver.query(uri, arrayOf(MediaStore.MediaColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                        if (c.moveToFirst()) c.getString(0) else null
                    }
                }.getOrNull()?.takeIf { it.isNotBlank() } ?: fileName
                if (com.docscanai.v2.BuildConfig.DEBUG) {
                    Log.i(TAG, "Published PDF to $relativePath/$actualName ($size bytes)")
                }
                return PdfExportResult.Success(
                    uri = uri,
                    displayPath = "$relativePath/$actualName",
                    byteSize = size,
                    pageCount = pages.size,
                    isAppPrivate = false
                )
            } catch (ce: CancellationException) {
                runCatching { resolver.delete(uri, null, null) }
                throw ce
            } catch (t: Throwable) {
                // Clean up the half-written pending row and try the next target (fallback chain).
                Log.w(TAG, "MediaStore publish to $relativePath failed; trying next target", t)
                runCatching { resolver.delete(uri, null, null) }
            }
        }
        // Everything under MediaStore failed — fall back to the always-writable app directory.
        return publishToAppDir(pages, options, fileName)
    }

    @RequiresApi(Build.VERSION_CODES.Q)
    private fun insertPendingRow(
        resolver: ContentResolver,
        directory: String,
        relativePath: String,
        fileName: String
    ): Uri? {
        // Downloads must use the dedicated collection; Documents/DCIM go through the general Files
        // collection (TECHNICAL_SPEC.md §8.1).
        val collection = if (directory == Environment.DIRECTORY_DOWNLOADS) {
            MediaStore.Downloads.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        } else {
            MediaStore.Files.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        }
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
            put(MediaStore.MediaColumns.MIME_TYPE, MIME_TYPE_PDF)
            put(MediaStore.MediaColumns.RELATIVE_PATH, relativePath)
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        return runCatching { resolver.insert(collection, values) }
            .onFailure { Log.w(TAG, "Failed to insert pending row for $relativePath", it) }
            .getOrNull()
    }

    @RequiresApi(Build.VERSION_CODES.Q)
    private fun clearPending(resolver: ContentResolver, uri: Uri) {
        val values = ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }
        val updated = resolver.update(uri, values, null, null)
        if (updated <= 0) {
            throw IOException("Failed to clear IS_PENDING for $uri (updated=$updated)")
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Publishing — API 26–28 (legacy File + MediaScanner)
    // ---------------------------------------------------------------------------------------------

    private suspend fun publishLegacy(
        pages: List<ScannedPage>,
        options: PdfExportOptions,
        fileName: String
    ): PdfExportResult {
        val ctx = coroutineContext
        val publicDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOCUMENTS)
        val targetDir = File(publicDir, SUBFOLDER)
        val created = runCatching { targetDir.exists() || targetDir.mkdirs() }.getOrDefault(false)
        if (created) {
            val file = File(targetDir, fileName)
            val written = try {
                FileOutputStream(file).use { out ->
                    renderToStream(pages, options, out) { ctx.ensureActive() }
                }
                true
            } catch (ce: CancellationException) {
                runCatching { if (file.exists()) file.delete() }
                throw ce
            } catch (t: Throwable) {
                Log.w(TAG, "Legacy Documents write failed", t)
                runCatching { if (file.exists()) file.delete() }
                false
            }
            if (written) {
                runCatching {
                    MediaScannerConnection.scanFile(
                        appContext,
                        arrayOf(file.absolutePath),
                        arrayOf(MIME_TYPE_PDF),
                        null
                    )
                }
                return PdfExportResult.Success(
                    uri = fileProviderUri(file) ?: Uri.fromFile(file),
                    displayPath = "Documents/$SUBFOLDER/$fileName",
                    byteSize = file.length(),
                    pageCount = pages.size,
                    isAppPrivate = false
                )
            }
        }
        // No permission / unwritable legacy storage → app-specific dir.
        return publishToAppDir(pages, options, fileName)
    }

    // ---------------------------------------------------------------------------------------------
    // Publishing — last-resort app-specific external directory (any API)
    // ---------------------------------------------------------------------------------------------

    private suspend fun publishToAppDir(
        pages: List<ScannedPage>,
        options: PdfExportOptions,
        fileName: String
    ): PdfExportResult {
        val ctx = coroutineContext
        var targetFile: File? = null
        return try {
            val base = appContext.getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS)
                ?: appContext.filesDir
            val dir = File(base, SUBFOLDER)
            if (!dir.exists() && !dir.mkdirs()) {
                throw IOException("Could not create ${dir.absolutePath}")
            }
            val file = File(dir, fileName)
            targetFile = file
            FileOutputStream(file).use { out ->
                renderToStream(pages, options, out) { ctx.ensureActive() }
            }
            val uri = fileProviderUri(file)
                ?: throw IOException("Could not obtain a content Uri for ${file.absolutePath}")
            if (com.docscanai.v2.BuildConfig.DEBUG) {
                Log.i(TAG, "Published PDF to app-specific dir ${file.absolutePath}")
            }
            PdfExportResult.Success(
                uri = uri,
                displayPath = file.absolutePath,
                byteSize = file.length(),
                pageCount = pages.size,
                isAppPrivate = true
            )
        } catch (ce: CancellationException) {
            targetFile?.let { f -> runCatching { if (f.exists()) f.delete() } }
            throw ce
        } catch (t: Throwable) {
            targetFile?.let { f -> runCatching { if (f.exists()) f.delete() } }
            Log.e(TAG, "App-specific publish failed", t)
            PdfExportResult.Failure("Could not save the PDF: ${t.message ?: t.javaClass.simpleName}", t)
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------------------------------------

    private fun fileProviderUri(file: File): Uri? = runCatching {
        FileProvider.getUriForFile(appContext, fileProviderAuthority(), file)
    }.getOrNull()

    private fun fileProviderAuthority(): String = "${appContext.packageName}.fileprovider"

    private fun queryFileSize(resolver: ContentResolver, uri: Uri): Long = runCatching {
        resolver.query(uri, arrayOf(MediaStore.MediaColumns.SIZE), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) cursor.getLong(0) else 0L
        } ?: 0L
    }.getOrDefault(0L)

    /** Builds a safe `*.pdf` file name, defaulting to `Scan_yyyyMMdd_HHmmss.pdf`. */
    internal fun resolveFileName(options: PdfExportOptions): String {
        val stamp = SimpleDateFormat(FILE_NAME_PATTERN, Locale.US).format(Date())
        val raw = options.fileName?.trim().orEmpty()
        val stripped = raw
            .replace(Regex("""(?i)\.pdf$"""), "")
            .replace(Regex("""[\\/:*?"<>|\u0000-\u001F]"""), "_")
            .trim('.', ' ')
        val stem = stripped.take(180).trim('.', ' ').ifBlank { "Scan_$stamp" }
        return "$stem.pdf"
    }

    companion object {
        private const val TAG = "AndroidPdfExporter"

        /** Sub-folder created under the target public collection. */
        const val SUBFOLDER = "DocScanAI"
        const val MIME_TYPE_PDF = "application/pdf"

        private const val FILE_NAME_PATTERN = "yyyyMMdd_HHmmss"

        // PDF point dimensions (1 pt = 1/72").
        private const val A4_WIDTH_PT = 595
        private const val A4_HEIGHT_PT = 842
        private const val LETTER_WIDTH_PT = 612
        private const val LETTER_HEIGHT_PT = 792

        /** Fallback chain for the API 29+ MediaStore path (DCIM rejects application/pdf on Android 10+). */
        private val MEDIASTORE_DIRECTORIES = listOf(
            Environment.DIRECTORY_DOCUMENTS,
            Environment.DIRECTORY_DOWNLOADS
        )
    }
}
