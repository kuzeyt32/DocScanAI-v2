package com.docscanai.v2.ml

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.docscanai.v2.core.util.Diag
import java.io.File

/**
 * Creates ONNX Runtime sessions with CPU EP (and optional **XNNPACK** strictly for static-shape
 * graphs like FairScan / Stage-2 / MobileCLIP2).
 *
 * NNAPI stays permanently disabled (deprecated on Android 15). Dynamic graphs (UVDoc) MUST keep
 * `allowXnnpack = false` because XNNPACK caused native `SIGABRT` on dynamic UVDoc in v1.
 *
 * @param intraOpThreads intra-op thread count; 2–4 is the locked sweet spot for phones.
 * @param deterministicCompute request ORT's deterministic-compute mode (numerics guarantee).
 * @param interOpThreads inter-op thread count. `0` keeps the ORT default.
 * @param allowXnnpack enable XNNPACK EP for static-shape models only (falls back cleanly to CPU EP).
 */
class OrtSessionFactory(
    private val intraOpThreads: Int = DEFAULT_THREADS,
    private val deterministicCompute: Boolean = false,
    private val interOpThreads: Int = 0,
    private val allowXnnpack: Boolean = false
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
            val ep = if (allowXnnpack) "XNNPACK+CPU" else "CPU"
            Diag.log(TAG, "session EP=$ep file=${modelFile.name}")
        } else {
            Diag.warn(TAG, "session creation failed for ${modelFile.name}")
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
            options = buildOptions(useXnnpack = allowXnnpack)
            env.createSession(file.absolutePath, options)
        } catch (t: Throwable) {
            Diag.warn(TAG, "createSession failed (file=${file.name}, xnnpack=$allowXnnpack): ${t.message}")
            if (!allowXnnpack) return null
            // Retry once with plain CPU EP if XNNPACK failed at session-creation time.
            runCatching { options?.close() }
            options = null
            try {
                options = buildOptions(useXnnpack = false)
                Diag.warn(TAG, "retrying ${file.name} with plain CPU EP (allowXnnpack=false)")
                env.createSession(file.absolutePath, options)
            } catch (t2: Throwable) {
                Diag.warn(TAG, "plain CPU EP fallback failed (file=${file.name}): ${t2.message}")
                null
            }
        } finally {
            // SessionOptions are only consumed while the session is being built; releasing them
            // afterwards avoids leaking the native OrtSessionOptions handle.
            runCatching { options?.close() }
        }
    }

    private fun buildOptions(useXnnpack: Boolean): OrtSession.SessionOptions {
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
        if (useXnnpack) {
            try {
                runCatching { options.addConfigEntry("session.intra_op.allow_spinning", "0") }
                options.addXnnpack(mapOf("intra_op_num_threads" to intraOpThreads.coerceAtLeast(1).toString()))
                Diag.log(TAG, "XNNPACK enabled threads=${intraOpThreads.coerceAtLeast(1)} allow_spinning=0")
            } catch (t: Throwable) {
                Diag.warn(TAG, "addXnnpack unavailable, using plain CPU EP: ${t.message}")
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
