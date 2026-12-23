package com.docscanai.v2.ml

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.docscanai.v2.core.util.Diag
import java.io.File

/**
 * Creates ONNX Runtime sessions with a **deterministic plain CPU EP** provider policy.
 *
 * NNAPI and XNNPACK are permanently banned for this project:
 *  - XNNPACK has caused uncatchable native aborts (`SIGABRT`) on dynamic graphs.
 *  - NNAPI is deprecated on Android 15 and crashed on dynamic UVDoc.
 *
 * Every session uses the implicit ORT CPU execution provider. If the ORT native library is missing
 * or cannot load, [environment] is `null` and every call returns `null`, so callers degrade to the
 * classical pipeline. The instance is intended to be shared (see `ServiceLocator`); it is cheap to
 * create additional sessions and thread-safe.
 *
 * @param intraOpThreads intra-op thread count; 2–4 is the locked sweet spot for phones.
 * @param deterministicCompute request ORT's deterministic-compute mode (numerics guarantee).
 * @param interOpThreads inter-op thread count. `0` keeps the ORT default.
 */
class OrtSessionFactory(
    private val intraOpThreads: Int = DEFAULT_THREADS,
    private val deterministicCompute: Boolean = false,
    private val interOpThreads: Int = 0
) {

    /**
     * The single process-wide [OrtEnvironment], or `null` when the ORT native library failed to
     * load (unsupported ABI, missing `.so`, …). Cached — the initialisation runs at most once.
     */
    val environment: OrtEnvironment? by lazy { createEnvironment() }

    /**
     * Creates (or fails to create) an [OrtSession] for [modelFile] on plain CPU EP.
     *
     * @return a ready-to-use session, or `null` when the file is missing/empty or the session could
     *   not be created. Never throws.
     */
    fun createSession(modelFile: File): OrtSession? {
        val env = environment ?: return null
        if (!modelFile.isFile || modelFile.length() == 0L) {
            Diag.warn(TAG, "model file missing/empty: ${modelFile.absolutePath}")
            return null
        }

        val session = sessionFor(env, modelFile)
        if (session != null) {
            Diag.log(TAG, "session EP=CPU file=${modelFile.name}")
        } else {
            Diag.warn(TAG, "session creation failed for ${modelFile.name} (CPU EP)")
        }
        return session
    }

    // --- internals -------------------------------------------------------------------------

    private fun createEnvironment(): OrtEnvironment? = try {
        OrtEnvironment.getEnvironment()
    } catch (t: Throwable) {
        // Missing native lib / unsupported ABI must never crash the app.
        Diag.error(TAG, "OrtEnvironment unavailable; ONNX models disabled", t)
        null
    }

    private fun sessionFor(env: OrtEnvironment, file: File): OrtSession? {
        var options: OrtSession.SessionOptions? = null
        return try {
            options = buildOptions()
            env.createSession(file.absolutePath, options)
        } catch (t: Throwable) {
            Diag.warn(TAG, "createSession failed (file=${file.name}): ${t.message}")
            null
        } finally {
            // SessionOptions are only consumed while the session is being built; releasing them
            // afterwards avoids leaking the native OrtSessionOptions handle.
            runCatching { options?.close() }
        }
    }

    private fun buildOptions(): OrtSession.SessionOptions {
        val options = OrtSession.SessionOptions()
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        options.setMemoryPatternOptimization(true)
        if (intraOpThreads > 0) options.setIntraOpNumThreads(intraOpThreads)
        if (interOpThreads > 0) options.setInterOpNumThreads(interOpThreads)
        if (deterministicCompute) {
            try {
                options.setDeterministicCompute(true)
            } catch (t: Throwable) {
                Diag.warn(TAG, "setDeterministicCompute unavailable: ${t.message}")
            }
        }
        return options
    }

    companion object {
        /** Log stage label; [`Diag`] prefixes every line with the stable `DocScan` tag. */
        private const val TAG = "OrtSessionFactory"

        /** 2–4 intra-op threads; clamped to the device's core count. */
        private val DEFAULT_THREADS: Int =
            Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
    }
}
