package com.docscanai.v2.core.util

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.net.Uri
import androidx.camera.core.ImageProxy
import androidx.exifinterface.media.ExifInterface
import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import kotlin.math.max

/**
 * Small, allocation-conscious bitmap helpers shared by the camera layer and the scan pipeline
 * (ARCHITECTURE.md §2 `core.util`, §6 threading).
 *
 * Ownership convention: helpers that produce a NEW bitmap never leak the input; callers own and
 * recycle what they receive. [downscaleToLongEdge]/[rotate] recycle their input when they allocate
 * a replacement.
 */
object BitmapUtils {

    /**
     * Converts a CameraX [ImageProxy] to an upright [Bitmap], handling both the
     * `RGBA_8888` frames from `ImageAnalysis` and the `JPEG` frames from `ImageCapture`
     * and applying [ImageProxy.getImageInfo] rotation. Does NOT close the proxy.
     *
     * NOTE: For `RGBA_8888` analysis frames the R/B channels may be interpreted swapped by
     * `ARGB_8888` bitmaps; this is irrelevant here because analysis frames only feed boundary
     * detection (geometry), never the final page image.
     */
    fun imageProxyToBitmap(proxy: ImageProxy): Bitmap? {
        val decoded = when (proxy.format) {
            ImageFormat.JPEG -> decodeJpeg(proxy)
            else -> decodeRgba(proxy)
        } ?: return null
        return try {
            rotate(decoded, proxy.imageInfo.rotationDegrees)
        } catch (t: Throwable) {
            if (!decoded.isRecycled) runCatching { decoded.recycle() }
            throw t
        }
    }

    /** Rotates [source] by [degrees]; recycles the input when a new bitmap is allocated. */
    fun rotate(source: Bitmap, degrees: Int): Bitmap {
        val normalized = ((degrees % 360) + 360) % 360
        if (normalized == 0) return source
        val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
        val rotated = Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, normalized % 90 != 0)
        if (rotated !== source) source.recycle()
        return rotated
    }

    /**
     * Scales [source] so its long edge equals [longEdge] (never upscales). Recycles the
     * input when a smaller copy is created.
     */
    fun downscaleToLongEdge(source: Bitmap, longEdge: Int): Bitmap {
        val maxDim = max(source.width, source.height)
        if (maxDim <= longEdge || maxDim == 0) return source
        val scale = longEdge.toFloat() / maxDim.toFloat()
        val w = (source.width * scale).toInt().coerceAtLeast(1)
        val h = (source.height * scale).toInt().coerceAtLeast(1)
        val scaled = Bitmap.createScaledBitmap(source, w, h, true)
        if (scaled !== source) source.recycle()
        return scaled
    }

    /**
     * Creates a small thumbnail (long edge <= [maxLongEdge]) that is ALWAYS a distinct
     * bitmap, so the caller can safely recycle it independently of [source].
     */
    fun createThumbnail(source: Bitmap, maxLongEdge: Int = 320): Bitmap {
        val maxDim = max(source.width, source.height)
        val safeConfig = source.config?.takeIf { it != Bitmap.Config.HARDWARE } ?: Bitmap.Config.ARGB_8888
        if (maxDim <= maxLongEdge || maxDim == 0) {
            return source.copy(safeConfig, false)
                ?: Bitmap.createScaledBitmap(source, source.width.coerceAtLeast(1), source.height.coerceAtLeast(1), true)
        }
        val scale = maxLongEdge.toFloat() / maxDim.toFloat()
        val w = (source.width * scale).toInt().coerceAtLeast(1)
        val h = (source.height * scale).toInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(source, w, h, true)
    }

    /** Atomically writes [bitmap] as JPEG to [target] via `.part` temp file + rename. */
    fun saveJpeg(bitmap: Bitmap, target: File, quality: Int = 90): Boolean {
        if (bitmap.isRecycled) return false
        val parent = target.parentFile
        if (parent != null && !parent.exists() && !parent.mkdirs()) return false
        val part = File(parent, "${target.name}.part")
        return try {
            if (part.exists()) part.delete()
            val ok = FileOutputStream(part).use { out ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, quality, out).also { out.flush() }
            }
            if (!ok || part.length() <= 0L) {
                runCatching { part.delete() }
                return false
            }
            if (target.exists()) target.delete()
            if (!part.renameTo(target)) {
                part.copyTo(target, overwrite = true)
                part.delete()
            }
            true
        } catch (_: Throwable) {
            runCatching { part.delete() }
            false
        }
    }

    /** Decodes a local image file bounded to ~[maxLongEdge] with EXIF orientation applied. */
    fun decodeBoundedFile(path: String, maxLongEdge: Int = 4096): Bitmap? {
        var bmp: Bitmap? = null
        return try {
            val file = File(path)
            if (!file.isFile || file.length() == 0L) return null
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(path, bounds)
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
            val options = BitmapFactory.Options().apply {
                inPreferredConfig = Bitmap.Config.ARGB_8888
                var sample = 1
                while (max(bounds.outWidth, bounds.outHeight) / (sample * 2) >= maxLongEdge) sample *= 2
                inSampleSize = sample
            }
            bmp = BitmapFactory.decodeFile(path, options) ?: return null
            bmp = downscaleToLongEdge(bmp, maxLongEdge)
            val orientation = runCatching {
                ExifInterface(path).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL
                )
            }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)
            applyExifOrientation(bmp, orientation)
        } catch (t: Throwable) {
            bmp?.let { runCatching { if (!it.isRecycled) it.recycle() } }
            Diag.logThrowable("BitmapUtils", t)
            null
        }
    }

    /** Decodes a gallery-picked [uri] bounded to ~[maxLongEdge] with EXIF orientation applied. */
    fun decodeImportedBitmap(context: Context, uri: Uri, maxLongEdge: Int = 3000): Bitmap? {
        var bmp: Bitmap? = null
        return try {
            val resolver = context.contentResolver
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
            val options = BitmapFactory.Options().apply {
                inPreferredConfig = Bitmap.Config.ARGB_8888
                var sample = 1
                while (max(bounds.outWidth, bounds.outHeight) / (sample * 2) >= maxLongEdge) sample *= 2
                inSampleSize = sample
            }
            bmp = resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, options) } ?: return null
            bmp = downscaleToLongEdge(bmp, maxLongEdge)
            val orientation = runCatching {
                resolver.openInputStream(uri)?.use {
                    ExifInterface(it).getAttributeInt(
                        ExifInterface.TAG_ORIENTATION,
                        ExifInterface.ORIENTATION_NORMAL
                    )
                }
            }.getOrNull() ?: ExifInterface.ORIENTATION_NORMAL
            applyExifOrientation(bmp, orientation)
        } catch (t: Throwable) {
            bmp?.let { runCatching { if (!it.isRecycled) it.recycle() } }
            Diag.logThrowable("Import", t)
            null
        }
    }

    /** Returns `true` when [orientation] swaps image width and height. */
    fun isExifSwapped(orientation: Int): Boolean =
        orientation == ExifInterface.ORIENTATION_ROTATE_90 ||
            orientation == ExifInterface.ORIENTATION_ROTATE_270 ||
            orientation == ExifInterface.ORIENTATION_TRANSPOSE ||
            orientation == ExifInterface.ORIENTATION_TRANSVERSE

    /** Computes upright `(width, height)` after accounting for [exifOrientation]. */
    fun uprightDimensions(rawWidth: Int, rawHeight: Int, exifOrientation: Int): Pair<Int, Int> =
        if (isExifSwapped(exifOrientation)) rawHeight to rawWidth else rawWidth to rawHeight

    /**
     * Reads upright `(width, height)` for a local image file using `inJustDecodeBounds` + EXIF
     * orientation without decoding pixels. Returns `null` if bounds are invalid.
     */
    fun uprightImageDimensions(path: String): Pair<Int, Int>? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
        val orientation = runCatching {
            ExifInterface(path).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)
        return uprightDimensions(bounds.outWidth, bounds.outHeight, orientation)
    }

    /**
     * Applies all EXIF orientation transforms (rotations, flips, transposes) to [source].
     * Recycles [source] when a new bitmap is allocated.
     */
    fun applyExifOrientation(source: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.postRotate(90f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.postRotate(270f)
                matrix.postScale(-1f, 1f)
            }
            else -> return source
        }
        val transformed = Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, false)
        if (transformed !== source) source.recycle()
        return transformed
    }

    /** A quad covering the whole image — the safe fallback when detection yields nothing. */
    fun fullFrameQuad(width: Int, height: Int): Quad = Quad(
        topLeft = Point(0f, 0f),
        topRight = Point(width.toFloat(), 0f),
        bottomRight = Point(width.toFloat(), height.toFloat()),
        bottomLeft = Point(0f, height.toFloat())
    )

    private fun decodeJpeg(proxy: ImageProxy, maxLongEdge: Int = 4096): Bitmap? {
        val buffer = proxy.planes.firstOrNull()?.buffer ?: return null
        buffer.rewind()
        val bytes = ByteArray(buffer.remaining())
        buffer.get(bytes)
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        val opts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            var sample = 1
            val longEdge = max(bounds.outWidth, bounds.outHeight)
            while (longEdge > 0 && longEdge / (sample * 2) >= maxLongEdge) sample *= 2
            inSampleSize = sample
        }
        return BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts)
    }

    private fun decodeRgba(proxy: ImageProxy): Bitmap? {
        val plane = proxy.planes.firstOrNull() ?: return null
        val buffer = plane.buffer
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride
        val width = proxy.width
        val height = proxy.height
        val rowBytes = width * 4
        if (pixelStride != 4 || width <= 0 || height <= 0 || rowStride < rowBytes) return null
        buffer.rewind()
        val minRequired = (height - 1).toLong() * rowStride.toLong() + rowBytes.toLong()
        if (buffer.remaining().toLong() < minRequired) return null

        val rowPadding = rowStride - rowBytes
        val paddedWidth = width + rowPadding / 4
        val fullPaddedBytes = paddedWidth.toLong() * height.toLong() * 4L
        if (rowPadding == 0 || (rowPadding % 4 == 0 && buffer.remaining().toLong() >= fullPaddedBytes)) {
            val bitmap = Bitmap.createBitmap(paddedWidth, height, Bitmap.Config.ARGB_8888)
            return try {
                bitmap.copyPixelsFromBuffer(buffer)
                if (paddedWidth == width) {
                    bitmap
                } else {
                    val cropped = Bitmap.createBitmap(bitmap, 0, 0, width, height)
                    bitmap.recycle()
                    cropped
                }
            } catch (t: Throwable) {
                runCatching { if (!bitmap.isRecycled) bitmap.recycle() }
                throw t
            }
        }

        // Row-by-row copy handles Gralloc buffers with omitted trailing row padding or odd rowPadding.
        val tight = ByteArray(rowBytes * height)
        for (y in 0 until height) {
            buffer.position(y * rowStride)
            buffer.get(tight, y * rowBytes, rowBytes)
        }
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        return try {
            bitmap.copyPixelsFromBuffer(ByteBuffer.wrap(tight))
            bitmap
        } catch (t: Throwable) {
            runCatching { if (!bitmap.isRecycled) bitmap.recycle() }
            throw t
        }
    }
}
