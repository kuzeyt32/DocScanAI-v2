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
        return rotate(decoded, proxy.imageInfo.rotationDegrees)
    }

    /** Rotates [source] by [degrees]; recycles the input when a new bitmap is allocated. */
    fun rotate(source: Bitmap, degrees: Int): Bitmap {
        val normalized = ((degrees % 360) + 360) % 360
        if (normalized == 0) return source
        val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
        val rotated = Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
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
        if (maxDim <= maxLongEdge || maxDim == 0) {
            return source.copy(source.config ?: Bitmap.Config.ARGB_8888, false)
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
            val decoded = BitmapFactory.decodeFile(path, options) ?: return null
            val deg = exifDegrees(runCatching { ExifInterface(path) }.getOrNull())
            if (deg == 0) decoded else rotate(decoded, deg)
        } catch (t: Throwable) {
            Diag.logThrowable("BitmapUtils", t)
            null
        }
    }

    /** Decodes a gallery-picked [uri] bounded to ~[maxLongEdge] with EXIF orientation applied. */
    fun decodeImportedBitmap(context: Context, uri: Uri, maxLongEdge: Int = 3000): Bitmap? {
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
            val decoded = resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, options) } ?: return null
            val exif = runCatching {
                resolver.openInputStream(uri)?.use { ExifInterface(it) }
            }.getOrNull()
            val deg = exifDegrees(exif)
            if (deg == 0) decoded else rotate(decoded, deg)
        } catch (t: Throwable) {
            Diag.logThrowable("Import", t)
            null
        }
    }

    private fun exifDegrees(exif: ExifInterface?): Int = when (
        exif?.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
    ) {
        ExifInterface.ORIENTATION_ROTATE_90 -> 90
        ExifInterface.ORIENTATION_ROTATE_180 -> 180
        ExifInterface.ORIENTATION_ROTATE_270 -> 270
        else -> 0
    }

    /** A quad covering the whole image — the safe fallback when detection yields nothing. */
    fun fullFrameQuad(width: Int, height: Int): Quad = Quad(
        topLeft = Point(0f, 0f),
        topRight = Point(width.toFloat(), 0f),
        bottomRight = Point(width.toFloat(), height.toFloat()),
        bottomLeft = Point(0f, height.toFloat())
    )

    private fun decodeJpeg(proxy: ImageProxy): Bitmap? {
        val buffer = proxy.planes.firstOrNull()?.buffer ?: return null
        buffer.rewind()
        val bytes = ByteArray(buffer.remaining())
        buffer.get(bytes)
        return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
    }

    private fun decodeRgba(proxy: ImageProxy): Bitmap? {
        val plane = proxy.planes.firstOrNull() ?: return null
        val buffer = plane.buffer
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride
        if (pixelStride <= 0) return null
        val rowPadding = rowStride - pixelStride * proxy.width
        val paddedWidth = proxy.width + rowPadding / pixelStride
        if (paddedWidth <= 0 || proxy.height <= 0) return null
        buffer.rewind()
        val requiredBytes = paddedWidth.toLong() * proxy.height.toLong() * 4L
        if (buffer.remaining().toLong() < requiredBytes) return null
        val bitmap = Bitmap.createBitmap(paddedWidth, proxy.height, Bitmap.Config.ARGB_8888)
        bitmap.copyPixelsFromBuffer(buffer)
        if (paddedWidth == proxy.width) return bitmap
        val cropped = Bitmap.createBitmap(bitmap, 0, 0, proxy.width, proxy.height)
        bitmap.recycle()
        return cropped
    }
}
