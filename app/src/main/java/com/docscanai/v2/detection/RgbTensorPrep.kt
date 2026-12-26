package com.docscanai.v2.detection

import android.graphics.Bitmap
import com.docscanai.v2.core.util.Diag
import java.nio.FloatBuffer
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Shared 256×256 NCHW RGB tensor preparation for FairScan v1.2.0 and MobileCLIP2-S0.
 *
 * Pipeline: ARGB_8888 copy (if needed) -> `Utils.bitmapToMat` -> direct 256×256 INTER_LINEAR
 * resize (never letterboxed) -> mandatory `COLOR_RGBA2RGB` -> per-channel `(v - mean) / std`
 * normalisation into a rewound [FloatBuffer].
 *
 * Thread-local scratch buffers avoid per-frame allocations; the returned [FloatBuffer] is only
 * valid until the next call on the same thread.
 */
internal object RgbTensorPrep {
    const val INPUT_SIZE = 256
    private const val TAG = "RgbTensorPrep"

    private class Scratch(val bytes: ByteArray, val floats: FloatBuffer)

    private val scratchTl = ThreadLocal.withInitial { HashMap<Int, Scratch>() }

    /**
     * Prepares [bitmap] as a `[1, 3, 256, 256]` NCHW RGB float tensor normalised by the supplied
     * per-channel `mean*` / `std*`.
     */
    fun prepare256(
        bitmap: Bitmap,
        meanR: Float,
        meanG: Float,
        meanB: Float,
        stdR: Float,
        stdG: Float,
        stdB: Float
    ): FloatBuffer? = prepare(bitmap, INPUT_SIZE, meanR, meanG, meanB, stdR, stdG, stdB)

    /**
     * Prepares [bitmap] as a `[1, 3, inputSize, inputSize]` NCHW RGB float tensor normalised by the
     * supplied per-channel `mean*` / `std*`.
     *
     * @return a rewound buffer ready for `OnnxModel.runFloat(...)`, or `null` on invalid input or
     *   a uniform blank frame (`minByte == maxByte`).
     */
    fun prepare(
        bitmap: Bitmap,
        inputSize: Int,
        meanR: Float,
        meanG: Float,
        meanB: Float,
        stdR: Float,
        stdG: Float,
        stdB: Float
    ): FloatBuffer? {
        if (inputSize <= 0) return null
        var ownedArgb: Bitmap? = null
        val rgba = Mat()
        val resizedRgba = Mat()
        val resizedRgb = Mat()
        return try {
            val argb = if (bitmap.config == Bitmap.Config.ARGB_8888) {
                bitmap
            } else {
                bitmap.copy(Bitmap.Config.ARGB_8888, false)?.also { ownedArgb = it } ?: return null
            }

            Utils.bitmapToMat(argb, rgba)
            if (rgba.empty() || rgba.channels() != 4) {
                Diag.warn(TAG, "unexpected input Mat channels=${rgba.channels()} empty=${rgba.empty()}")
                return null
            }
            // Use anti-aliased INTER_AREA when downscaling high-res stills (no letterboxing).
            val interp = if (rgba.cols() > inputSize || rgba.rows() > inputSize) {
                Imgproc.INTER_AREA
            } else {
                Imgproc.INTER_LINEAR
            }
            Imgproc.resize(
                rgba,
                resizedRgba,
                Size(inputSize.toDouble(), inputSize.toDouble()),
                0.0,
                0.0,
                interp
            )
            rgba.release()
            // Mandatory RGBA -> RGB conversion (silent OpenCV bug guard from v1).
            Imgproc.cvtColor(resizedRgba, resizedRgb, Imgproc.COLOR_RGBA2RGB)
            resizedRgba.release()
            if (!resizedRgb.isContinuous || resizedRgb.channels() != 3) {
                Diag.warn(TAG, "resized RGB Mat invalid: ch=${resizedRgb.channels()} cont=${resizedRgb.isContinuous}")
                return null
            }

            val plane = inputSize * inputSize
            val scratch = scratchTl.get()!!.getOrPut(inputSize) {
                Scratch(ByteArray(plane * 3), FloatBuffer.allocate(plane * 3))
            }
            val bytes = scratch.bytes
            resizedRgb.get(0, 0, bytes)

            var minByte = 255
            var maxByte = 0
            val buffer = scratch.floats.apply { clear() }
            for (i in 0 until plane) {
                val base = i * 3
                val r = bytes[base].toInt() and 0xFF
                val g = bytes[base + 1].toInt() and 0xFF
                val b = bytes[base + 2].toInt() and 0xFF
                if (r < minByte) minByte = r
                if (g < minByte) minByte = g
                if (b < minByte) minByte = b
                if (r > maxByte) maxByte = r
                if (g > maxByte) maxByte = g
                if (b > maxByte) maxByte = b
                buffer.put(i, (r - meanR) / stdR)
                buffer.put(plane + i, (g - meanG) / stdG)
                buffer.put(2 * plane + i, (b - meanB) / stdB)
            }
            buffer.rewind()

            // Guard against blank/all-constant tensors.
            if (minByte == maxByte) {
                Diag.warn(TAG, "uniform blank input frame (val=$minByte); skipping inference")
                return null
            }
            buffer
        } catch (t: Throwable) {
            Diag.logThrowable(TAG, t)
            null
        } finally {
            resizedRgb.release()
            resizedRgba.release()
            rgba.release()
            ownedArgb?.let { if (!it.isRecycled) it.recycle() }
        }
    }
}
