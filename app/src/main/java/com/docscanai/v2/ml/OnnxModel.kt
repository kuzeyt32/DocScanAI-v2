package com.docscanai.v2.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import com.docscanai.v2.core.util.Diag
import java.io.Closeable
import java.io.File
import java.nio.FloatBuffer

/**
 * Thin, lifecycle-safe wrapper around a single ONNX Runtime [OrtSession] (ARCHITECTURE.md §2
 * `ml.*`). It loads a model from disk, validates it, caches the session and exposes a small
 * float-tensor `run(...)` API plus a clean [close].
 *
 * ### Graceful degradation
 * Loading is best-effort: [load] returns `null` (never throws) when the file is missing/empty,
 * the ORT session cannot be created, or the graph exposes no tensor I/O. Callers therefore treat
 * a `null` model as "use the classical fallback".
 *
 * ### Threading
 * ORT sessions are **not** guaranteed to be thread-safe, so every [run] is serialised on an
 * internal lock (MODELS.md §5 "one session per model; serialize calls per session").
 *
 * @property file the on-disk `*.onnx` artifact this model was loaded from.
 * @property inputNames model input tensor names (non-empty when loaded).
 * @property outputNames model output tensor names (non-empty when loaded).
 */
class OnnxModel private constructor(
    private val environment: OrtEnvironment,
    private val session: OrtSession,
    val file: File
) : Closeable {

    /** Model input tensor names, in the order reported by the runtime. */
    val inputNames: List<String> = session.inputNames.toList()

    /** Model output tensor names, in the order reported by the runtime. */
    val outputNames: List<String> = session.outputNames.toList()

    /** Shape of the first input tensor (may contain `-1` for dynamic dims), or `null`. */
    val inputShape: LongArray? = firstTensorShape(input = true)

    /** Shape of the first output tensor (may contain `-1` for dynamic dims), or `null`. */
    val outputShape: LongArray? = firstTensorShape(input = false)

    private val lock = Any()
    @Volatile private var closed = false

    /**
     * Runs inference with an already-built input tensor map.
     *
     * The caller owns the returned [OrtSession.Result] and **must** [OrtSession.Result.close] it.
     * Returns `null` when the session has been closed or inference fails.
     */
    fun run(inputs: Map<String, OnnxTensor>): OrtSession.Result? {
        return synchronized(lock) {
            if (closed) return null
            try {
                session.run(inputs)
            } catch (t: Throwable) {
                Diag.warn(TAG, "Inference failed for ${file.name}: ${t.message}", t)
                null
            }
        }
    }

    /**
     * Convenience single-input / single-output float inference: feeds [input] (NCHW, already
     * normalised) with the given [shape], then copies one output tensor to a flat `FloatArray`.
     *
     * The output is selected by [outputName] when provided (name-based lookup is preferred
     * because ORT's `getOutputNames()` is an unordered set and therefore not a reliable index
     * order), otherwise by [outputIndex]. Everything (input tensor + result) is allocated and
     * released internally. Returns `null` on any error or when the output is not float.
     */
    fun runFloat(
        input: FloatBuffer,
        shape: LongArray,
        outputName: String? = null,
        outputIndex: Int = 0
    ): FloatArray? {
        val inputName = inputNames.firstOrNull() ?: return null
        synchronized(lock) {
            if (closed) return null
            var tensor: OnnxTensor? = null
            var result: OrtSession.Result? = null
            return try {
                tensor = OnnxTensor.createTensor(environment, input, shape)
                result = session.run(mapOf(inputName to tensor))
                val output = if (outputName != null) {
                    result.get(outputName).orElse(null) as? OnnxTensor
                } else {
                    result.get(outputIndex) as? OnnxTensor
                } ?: return null
                val buffer = output.floatBuffer ?: return null
                buffer.rewind()
                FloatArray(buffer.remaining()).also { buffer.get(it) }
            } catch (t: Throwable) {
                Diag.warn(TAG, "runFloat failed for ${file.name}: ${t.message}", t)
                null
            } finally {
                runCatching { result?.close() }
                runCatching { tensor?.close() }
            }
        }
    }

    /**
     * Single-input / multi-output float inference (e.g. Dual-Head Live Student returning both
     * `"probs"` and `"doc_prob"` in one `session.run` call).
     *
     * Returns `null` if the session is closed, inference fails, or any requested output is
     * missing or non-float.
     */
    fun runFloats(
        input: FloatBuffer,
        shape: LongArray,
        requestedOutputs: List<String>
    ): Map<String, FloatArray>? {
        val inputName = inputNames.firstOrNull() ?: return null
        if (requestedOutputs.isEmpty()) return null
        synchronized(lock) {
            if (closed) return null
            var tensor: OnnxTensor? = null
            var result: OrtSession.Result? = null
            return try {
                tensor = OnnxTensor.createTensor(environment, input, shape)
                result = session.run(mapOf(inputName to tensor))
                val out = LinkedHashMap<String, FloatArray>(requestedOutputs.size)
                for (name in requestedOutputs) {
                    val ot = result.get(name).orElse(null) as? OnnxTensor ?: return null
                    val buf = ot.floatBuffer ?: return null
                    buf.rewind()
                    out[name] = FloatArray(buf.remaining()).also { buf.get(it) }
                }
                out
            } catch (t: Throwable) {
                Diag.warn(TAG, "runFloats failed for ${file.name}: ${t.message}", t)
                null
            } finally {
                runCatching { result?.close() }
                runCatching { tensor?.close() }
            }
        }
    }

    override fun close() {
        synchronized(lock) {
            if (closed) return
            closed = true
            runCatching { session.close() }
                .onFailure { Diag.warn(TAG, "Error closing session for ${file.name}", it) }
        }
    }

    private fun firstTensorShape(input: Boolean): LongArray? = try {
        val infos = if (input) session.inputInfo else session.outputInfo
        infos.values.firstOrNull()?.let { node ->
            (node.info as? TensorInfo)?.shape
        }
    } catch (t: Throwable) {
        null
    }

    companion object {
        private const val TAG = "OnnxModel"

        /**
         * Loads [file] through [factory], returning a validated [OnnxModel] or `null`.
         * Never throws; safe to call off the main thread (does disk + native work).
         */
        fun load(factory: OrtSessionFactory, file: File): OnnxModel? {
            val env = factory.environment ?: return null
            if (!file.isFile || file.length() == 0L) return null
            val session = factory.createSession(file) ?: return null
            return try {
                val model = OnnxModel(env, session, file)
                if (model.inputNames.isEmpty() || model.outputNames.isEmpty()) {
                    Diag.warn(TAG, "Model ${file.name} exposes no tensor I/O; discarding")
                    model.close()
                    null
                } else {
                    model
                }
            } catch (t: Throwable) {
                Diag.warn(TAG, "Failed to wrap session for ${file.name}", t)
                runCatching { session.close() }
                null
            }
        }
    }
}
