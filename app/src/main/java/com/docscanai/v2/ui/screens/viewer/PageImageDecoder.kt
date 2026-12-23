package com.docscanai.v2.ui.screens.viewer

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import com.docscanai.v2.core.util.Diag
import java.io.File
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Memory-bounded decoder for the full-screen page viewer:
 *  - [decode]: preview tier capped at 2048 px so the first frame is always fast.
 *  - [decodeForDetail]: zoom-detail tier up to [MAX_DETAIL_LONG_EDGE] under a heap-derived budget.
 */
internal object PageImageDecoder {

    private const val MAX_DISPLAY_LONG_EDGE = 2048
    private const val MIN_TARGET_LONG_EDGE = 64
    const val MAX_DETAIL_LONG_EDGE = 4096
    private const val DETAIL_HEAP_FRACTION = 0.20
    private const val MAX_DETAIL_PIXELS = 12_000_000
    private const val BYTES_PER_PIXEL = 4
    internal const val BYTES_PER_MB = 1024.0 * 1024.0

    data class DetailBudget(val maxPixels: Int, val budgetMb: Int)

    fun detailBudget(): DetailBudget {
        val maxMemory = Runtime.getRuntime().maxMemory()
        val budgetBytes = (maxMemory * DETAIL_HEAP_FRACTION).toLong()
        val byHeap = min(budgetBytes / BYTES_PER_PIXEL, Int.MAX_VALUE.toLong()).toInt()
        val maxPixels = min(byHeap, MAX_DETAIL_PIXELS)
            .coerceAtLeast(MIN_TARGET_LONG_EDGE * MIN_TARGET_LONG_EDGE)
        val budgetMb = (maxPixels.toLong() * BYTES_PER_PIXEL / (1024L * 1024L)).toInt()
        return DetailBudget(maxPixels = maxPixels, budgetMb = budgetMb)
    }

    fun decode(file: File?, rotationDegrees: Int, viewLongEdgePx: Int): Bitmap? = decodeBounded(
        file = file,
        rotationDegrees = rotationDegrees,
        targetLongEdgePx = viewLongEdgePx.coerceIn(MIN_TARGET_LONG_EDGE, MAX_DISPLAY_LONG_EDGE),
        maxPixels = null,
        tag = "Viewer.decode"
    )

    fun decodeForDetail(
        file: File?,
        rotationDegrees: Int,
        targetLongEdgePx: Int,
        maxPixels: Int
    ): Bitmap? = decodeBounded(
        file = file,
        rotationDegrees = rotationDegrees,
        targetLongEdgePx = targetLongEdgePx.coerceAtMost(MAX_DETAIL_LONG_EDGE),
        maxPixels = maxPixels,
        tag = "Viewer.detail"
    )

    private fun decodeBounded(
        file: File?,
        rotationDegrees: Int,
        targetLongEdgePx: Int,
        maxPixels: Int?,
        tag: String
    ): Bitmap? {
        if (file == null || !file.exists() || !file.canRead()) {
            Diag.log(tag, "missing/unreadable file=${file?.absolutePath}")
            return null
        }

        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            Diag.log(tag, "undecodable (corrupt?) file=${file.name}")
            return null
        }

        val srcLong = max(bounds.outWidth, bounds.outHeight)
        val srcShort = min(bounds.outWidth, bounds.outHeight)
        val target = if (maxPixels != null) {
            val aspect = srcLong.toDouble() / srcShort.toDouble().coerceAtLeast(1.0)
            val pixelBudget = maxPixels.coerceAtLeast(MIN_TARGET_LONG_EDGE * MIN_TARGET_LONG_EDGE)
            val maxByPixels = sqrt(pixelBudget.toDouble() * aspect).toInt()
            min(min(srcLong, targetLongEdgePx), maxByPixels).coerceAtLeast(MIN_TARGET_LONG_EDGE)
        } else {
            targetLongEdgePx.coerceAtLeast(MIN_TARGET_LONG_EDGE)
        }

        val sample = computeInSampleSize(bounds.outWidth, bounds.outHeight, target)
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = try {
            BitmapFactory.decodeFile(file.absolutePath, opts)
        } catch (t: Throwable) {
            Diag.warn(tag, "decode failed (${t.javaClass.simpleName})")
            null
        } ?: return null

        val result = rotateIfNeeded(downscaleToFit(decoded, target), rotationDegrees)
        Diag.log(
            tag,
            "file=${file.name} src=${bounds.outWidth}x${bounds.outHeight} target=$target " +
                "sample=$sample out=${result.width}x${result.height} bytes~=${result.byteCount} rot=$rotationDegrees"
        )
        return result
    }

    private fun computeInSampleSize(width: Int, height: Int, target: Int): Int {
        val longEdge = max(width, height)
        var sample = 1
        while (longEdge / (sample * 2) >= target) sample *= 2
        return sample
    }

    private fun downscaleToFit(source: Bitmap, target: Int): Bitmap {
        val longEdge = max(source.width, source.height)
        if (longEdge <= target) return source
        val ratio = target.toFloat() / longEdge.toFloat()
        val w = (source.width * ratio).toInt().coerceAtLeast(1)
        val h = (source.height * ratio).toInt().coerceAtLeast(1)
        val scaled = try {
            Bitmap.createScaledBitmap(source, w, h, true)
        } catch (t: Throwable) {
            Diag.logThrowable("Viewer.decode.scale", t)
            return source
        }
        if (scaled !== source) source.recycle()
        return scaled
    }

    private fun rotateIfNeeded(source: Bitmap, degrees: Int): Bitmap {
        val normalized = ((degrees % 360) + 360) % 360
        if (normalized == 0) return source
        return try {
            val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
            val rotated = Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
            if (rotated !== source) source.recycle()
            rotated
        } catch (t: Throwable) {
            Diag.logThrowable("Viewer.decode.rotate", t)
            source
        }
    }
}
