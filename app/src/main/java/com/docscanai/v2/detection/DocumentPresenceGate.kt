package com.docscanai.v2.detection

import android.content.Context
import android.graphics.Bitmap
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.ml.OnnxModel
import com.docscanai.v2.models.ModelRegistry
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Locale
import kotlin.math.sqrt
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Lightweight zero-shot document-vs-scene verifier backed by **MobileCLIP2-S0 vision (W16 ONNX)**
 * (`[1, 3, 256, 256]` RGB `[0, 1]` NCHW -> `[1, 512]` embedding) and precomputed L2-normalized
 * prompt embeddings (`assets/models/doc_gate_prompts_v1.bin`).
 *
 * Rejects non-document scenes (wardrobes, socks, TVs, walls, empty desks) where segmentation-only
 * FairScan is overconfident, while preserving 100% recall across real printed/handwritten pages.
 */
class DocumentPresenceGate(
    private val context: Context,
    private val modelProvider: () -> OnnxModel?
) {

    data class Score(
        val top2Margin: Float,
        val maxMargin: Float,
        val bestPosSim: Float,
        val bestNegSim: Float
    ) {
        val isDocumentLive: Boolean get() = top2Margin >= LIVE_PASS_MARGIN
        val isDocumentAuto: Boolean get() = top2Margin >= AUTO_CAPTURE_MARGIN
    }

    private class PromptBank(
        val pos: Array<FloatArray>,
        val neg: Array<FloatArray>,
        val dim: Int
    )

    private val bankLock = Any()
    @Volatile private var cachedBank: PromptBank? = null

    private fun resolvePromptBank(): PromptBank? {
        cachedBank?.let { return it }
        synchronized(bankLock) {
            cachedBank?.let { return it }
            val loaded = loadPromptBank()
            if (loaded != null) cachedBank = loaded
            return loaded
        }
    }

    private fun loadPromptBank(): PromptBank? {
        return try {
            val bytes = context.assets.open(ModelRegistry.BUNDLED_DOC_GATE_PROMPTS_ASSET_PATH).use {
                it.readBytes()
            }
            if (bytes.size < 12) {
                Diag.warn(TAG, "prompt bank too small: ${bytes.size} bytes")
                return null
            }
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val numPos = bb.int
            val numNeg = bb.int
            val dim = bb.int
            if (numPos <= 0 || numNeg <= 0 || dim <= 0) {
                Diag.warn(TAG, "invalid prompt bank header pos=$numPos neg=$numNeg dim=$dim")
                return null
            }
            val expected = 12L + (numPos.toLong() + numNeg.toLong()) * dim.toLong() * 4L
            if (bytes.size.toLong() != expected) {
                Diag.warn(TAG, "prompt bank size mismatch: got=${bytes.size} expected=$expected")
                return null
            }
            val pos = Array(numPos) { FloatArray(dim) { bb.float } }
            val neg = Array(numNeg) { FloatArray(dim) { bb.float } }
            Diag.log(TAG, "loaded prompt bank pos=$numPos neg=$numNeg dim=$dim bytes=${bytes.size}")
            PromptBank(pos, neg, dim)
        } catch (t: Throwable) {
            Diag.logThrowable(TAG, t)
            null
        }
    }

    /**
     * Evaluates whether [bitmap] depicts a real document/book/paper scene.
     * Returns `null` when disabled, unavailable, or on uniform/invalid input so callers can degrade
     * gracefully without blocking capture.
     */
    fun evaluate(bitmap: Bitmap): Score? {
        if (bitmap.isRecycled || bitmap.width < 16 || bitmap.height < 16) return null
        val model = try {
            modelProvider()
        } catch (t: Throwable) {
            Diag.logThrowable(TAG, t)
            null
        } ?: return null
        val bank = resolvePromptBank() ?: return null

        var ownedArgb: Bitmap? = null
        val rgba = Mat()
        val resizedRgba = Mat()
        val resizedRgb = Mat()
        val startMs = System.currentTimeMillis()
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
            // Resize first while 4-ch, release full-res Mat immediately, then drop alpha on 256x256.
            Imgproc.resize(
                rgba,
                resizedRgba,
                Size(INPUT_SIZE.toDouble(), INPUT_SIZE.toDouble()),
                0.0,
                0.0,
                Imgproc.INTER_LINEAR
            )
            rgba.release()
            Imgproc.cvtColor(resizedRgba, resizedRgb, Imgproc.COLOR_RGBA2RGB)
            resizedRgba.release()
            if (!resizedRgb.isContinuous || resizedRgb.channels() != 3) {
                Diag.warn(TAG, "resized RGB Mat invalid: ch=${resizedRgb.channels()} cont=${resizedRgb.isContinuous}")
                return null
            }

            val plane = INPUT_SIZE * INPUT_SIZE
            val bytes = rgbBytesTl.get()!!
            resizedRgb.get(0, 0, bytes)

            var minByte = 255
            var maxByte = 0
            val buffer = floatBufTl.get()!!.apply { clear() }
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
                buffer.put(i, r / 255f)
                buffer.put(plane + i, g / 255f)
                buffer.put(2 * plane + i, b / 255f)
            }
            buffer.rewind()

            if (minByte == maxByte) return null

            val outputName = if (model.outputNames.contains(OUTPUT_NAME)) {
                OUTPUT_NAME
            } else {
                model.outputNames.firstOrNull()
            }
            val emb = model.runFloat(
                buffer,
                longArrayOf(1L, 3L, INPUT_SIZE.toLong(), INPUT_SIZE.toLong()),
                outputName = outputName
            ) ?: return null

            if (emb.size != bank.dim) {
                Diag.warn(TAG, "unexpected embedding dim=${emb.size}, expected=${bank.dim}")
                return null
            }
            for (v in emb) {
                if (!v.isFinite()) {
                    Diag.warn(TAG, "doc gate embedding contains non-finite value")
                    return null
                }
            }

            val score = scoreEmbedding(emb, bank.pos, bank.neg)
            Diag.log(
                TAG,
                String.format(
                    Locale.US,
                    "ms=%d top2=%.4f max=%.4f pos=%.3f neg=%.3f live=%b auto=%b",
                    System.currentTimeMillis() - startMs,
                    score.top2Margin,
                    score.maxMargin,
                    score.bestPosSim,
                    score.bestNegSim,
                    score.isDocumentLive,
                    score.isDocumentAuto
                )
            )
            score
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

    companion object {
        private const val TAG = "DocGate"
        const val INPUT_SIZE = 256
        private const val OUTPUT_NAME = "image_embeds"

        const val LIVE_PASS_MARGIN = -0.015f
        const val AUTO_CAPTURE_MARGIN = 0.005f

        private val rgbBytesTl = ThreadLocal.withInitial { ByteArray(INPUT_SIZE * INPUT_SIZE * 3) }
        private val floatBufTl = ThreadLocal.withInitial { FloatBuffer.allocate(INPUT_SIZE * INPUT_SIZE * 3) }

        /** Pure-Kotlin cosine similarity scorer against L2-normalized prompt banks (JVM-testable). */
        internal fun scoreEmbedding(
            rawEmbedding: FloatArray,
            posPrompts: Array<FloatArray>,
            negPrompts: Array<FloatArray>
        ): Score {
            if (rawEmbedding.isEmpty() || posPrompts.isEmpty() || negPrompts.isEmpty()) {
                return Score(-1f, -1f, 0f, 1f)
            }
            var normSq = 0.0
            for (v in rawEmbedding) {
                if (!v.isFinite()) return Score(-1f, -1f, 0f, 1f)
                normSq += v.toDouble() * v.toDouble()
            }
            val norm = sqrt(normSq)
            if (norm <= 1e-9 || !norm.isFinite()) return Score(-1f, -1f, 0f, 1f)

            val invNorm = 1.0 / norm
            val (bestPos, top2Pos) = top1AndTop2Mean(rawEmbedding, invNorm, posPrompts)
            val (bestNeg, top2Neg) = top1AndTop2Mean(rawEmbedding, invNorm, negPrompts)
            return Score(
                top2Margin = (top2Pos - top2Neg).toFloat(),
                maxMargin = (bestPos - bestNeg).toFloat(),
                bestPosSim = bestPos.toFloat(),
                bestNegSim = bestNeg.toFloat()
            )
        }

        private fun top1AndTop2Mean(
            raw: FloatArray,
            invNorm: Double,
            prompts: Array<FloatArray>
        ): Pair<Double, Double> {
            var top1 = Double.NEGATIVE_INFINITY
            var top2 = Double.NEGATIVE_INFINITY
            for (p in prompts) {
                var dot = 0.0
                val n = minOf(raw.size, p.size)
                for (i in 0 until n) dot += raw[i].toDouble() * p[i].toDouble()
                val sim = dot * invNorm
                if (sim > top1) {
                    top2 = top1
                    top1 = sim
                } else if (sim > top2) {
                    top2 = sim
                }
            }
            val meanTop2 = if (prompts.size >= 2 && top2.isFinite()) 0.5 * (top1 + top2) else top1
            return top1 to meanTop2
        }
    }
}
