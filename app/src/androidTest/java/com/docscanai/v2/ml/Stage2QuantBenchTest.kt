package com.docscanai.v2.ml

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.os.Debug
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.docscanai.v2.models.ModelRegistry
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import java.util.Locale
import kotlin.math.abs
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * On-device Galaxy S25 FE (Exynos 2400) benchmark comparing the bundled Stage-2 model
 * ([ModelRegistry.BUNDLED_STAGE2_ASSET_PATH]) against any pushed candidate ONNX model under
 * `bench_models/` (`stage2_candidate.onnx`, `stage2_static_qdq_u8s8_minmax.onnx`, or
 * `stage2_convnext_small_640_w16.onnx`) on Plain CPU EP and XNNPACK+CPU EP.
 *
 * Skips cleanly when no candidate file is pushed.
 */
@RunWith(AndroidJUnit4::class)
class Stage2QuantBenchTest {

    private val mean = floatArrayOf(123.675f, 116.28f, 103.53f)
    private val std = floatArrayOf(58.395f, 57.12f, 57.375f)

    private data class BenchResult(
        val label: String,
        val imgSize: Int,
        val fileMb: Double,
        val createMs: Long,
        val runsMs: List<Long>,
        val meanMs: Double,
        val minMs: Long,
        val peakNativeMb: Double,
        val afterCloseNativeMb: Double,
        val vsBaseMaskIou: Double,
        val vsBaseProbMae: Double,
        val probs: FloatArray?
    )

    @Test
    fun benchmarkBundledVsCandidate() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val benchDir = ctx.getExternalFilesDir("bench_models") ?: File(ctx.filesDir, "bench_models")
        val candidateFile = listOf(
            "stage2_candidate.onnx",
            "stage2_static_qdq_u8s8_minmax.onnx",
            "stage2_convnext_small_640_w16.onnx"
        ).map { File(benchDir, it) }.firstOrNull { it.isFile && it.length() > 0L }
        assumeTrue("No candidate ONNX found in ${benchDir.absolutePath}", candidateFile != null)
        val cand = candidateFile!!

        // Copy bundled Stage-2 asset into cache for direct OrtSessionFactory loading.
        val bundledAsset = ModelRegistry.BUNDLED_STAGE2_ASSET_PATH
        val bundledFile = File(ctx.cacheDir, "bench_bundled_stage2.onnx")
        ctx.assets.open(bundledAsset).use { inp ->
            FileOutputStream(bundledFile).use { out -> inp.copyTo(out) }
        }

        val sampleFile = File(benchDir, "sample.jpg")
        val tensorCache = HashMap<Int, FloatArray>()

        val sb = StringBuilder()
        sb.appendLine("=== S25 FE Stage-2 Benchmark ===")
        sb.appendLine("device=${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL} soc=${if (android.os.Build.VERSION.SDK_INT >= 31) android.os.Build.SOC_MODEL else "n/a"} bundled=$bundledAsset candidate=${cand.name}")
        sb.appendLine(String.format(Locale.US, "%-24s %4s %7s %8s %14s %8s %8s %9s %9s %9s %9s",
            "config", "sz", "sizeMB", "createMs", "infRuns", "meanMs", "minMs", "peakNatMB", "aftClsMB", "vsBaseIoU", "vsBaseMAE"))

        val baseRes = runConfig("BUNDLED_CPU_4T", bundledFile, false, sampleFile, tensorCache, null, 0)
        sb.appendLine(formatRow(baseRes))

        val candCpuRes = runConfig("CAND_CPU_4T", cand, false, sampleFile, tensorCache, baseRes.probs, baseRes.imgSize)
        sb.appendLine(formatRow(candCpuRes))

        val candXnnRes = runConfig("CAND_XNNPACK_4T", cand, true, sampleFile, tensorCache, baseRes.probs, baseRes.imgSize)
        sb.appendLine(formatRow(candXnnRes))

        val report = sb.toString()
        report.lineSequence().forEach { Log.i(TAG, it) }
        benchDir.mkdirs()
        File(benchDir, "bench_report.txt").writeText(report)
        runCatching { bundledFile.delete() }
    }

    private fun runConfig(
        label: String,
        modelFile: File,
        allowXnnpack: Boolean,
        sampleFile: File,
        tensorCache: MutableMap<Int, FloatArray>,
        baseProbs: FloatArray?,
        baseSize: Int
    ): BenchResult {
        System.gc()
        Thread.sleep(600)
        val factory = OrtSessionFactory(intraOpThreads = 4, deterministicCompute = false, allowXnnpack = allowXnnpack)
        val tCreate0 = System.currentTimeMillis()
        val session = factory.createSession(modelFile)
        val createMs = System.currentTimeMillis() - tCreate0
        checkNotNull(session) { "Failed to create ORT session for $label (${modelFile.name})" }

        val inName = session.inputNames.first()
        val outName = if (session.outputNames.contains("probs")) "probs" else session.outputNames.first()
        val info = session.inputInfo[inName]?.info as? ai.onnxruntime.TensorInfo
        val imgSize = info?.shape?.getOrNull(2)?.toInt()?.takeIf { it in 64..2048 } ?: 640
        val inputArray = tensorCache.getOrPut(imgSize) { buildInputTensor(sampleFile, imgSize) }
        val inputShape = longArrayOf(1L, 3L, imgSize.toLong(), imgSize.toLong())

        var peakNativeMb = nativeMb()
        val runsMs = ArrayList<Long>(3)
        var lastProbs: FloatArray? = null

        try {
            // 1 warmup + 3 timed runs
            for (iter in 0..3) {
                val buf = FloatBuffer.wrap(inputArray)
                val t0 = System.nanoTime()
                val probs = runOnce(factory, session, inName, outName, buf, inputShape)
                val dtMs = (System.nanoTime() - t0) / 1_000_000L
                val curNative = nativeMb()
                if (curNative > peakNativeMb) peakNativeMb = curNative
                if (iter > 0) runsMs.add(dtMs)
                lastProbs = probs
            }
        } finally {
            runCatching { session.close() }
        }
        System.gc()
        Thread.sleep(600)
        val afterCloseNativeMb = nativeMb()

        val (vsIou, vsMae) = if (baseProbs != null && lastProbs != null && baseSize == imgSize && baseProbs.size == lastProbs.size) {
            var inter = 0L
            var union = 0L
            var absSum = 0.0
            for (i in baseProbs.indices) {
                val a = baseProbs[i] >= 0.5f
                val b = lastProbs[i] >= 0.5f
                if (a && b) inter++
                if (a || b) union++
                absSum += abs(baseProbs[i] - lastProbs[i])
            }
            (if (union > 0L) inter.toDouble() / union.toDouble() else 1.0) to (absSum / baseProbs.size.toDouble())
        } else if (baseProbs == null) {
            1.0 to 0.0
        } else {
            Double.NaN to Double.NaN
        }

        return BenchResult(
            label = label,
            imgSize = imgSize,
            fileMb = modelFile.length() / (1024.0 * 1024.0),
            createMs = createMs,
            runsMs = runsMs,
            meanMs = if (runsMs.isNotEmpty()) runsMs.average() else 0.0,
            minMs = runsMs.minOrNull() ?: 0L,
            peakNativeMb = peakNativeMb,
            afterCloseNativeMb = afterCloseNativeMb,
            vsBaseMaskIou = vsIou,
            vsBaseProbMae = vsMae,
            probs = lastProbs
        )
    }

    private fun runOnce(
        factory: OrtSessionFactory,
        session: ai.onnxruntime.OrtSession,
        inName: String,
        outName: String,
        buf: FloatBuffer,
        shape: LongArray
    ): FloatArray {
        val env = factory.environment ?: error("OrtEnvironment null")
        val tensor = ai.onnxruntime.OnnxTensor.createTensor(env, buf, shape)
        return tensor.use { t ->
            session.run(mapOf(inName to t), setOf(outName)).use { res ->
                val outTensor = res.get(outName).orElse(null) as? ai.onnxruntime.OnnxTensor
                    ?: error("Missing output tensor $outName")
                val fb = outTensor.floatBuffer
                val arr = FloatArray(fb.remaining())
                fb.get(arr)
                arr
            }
        }
    }

    private fun buildInputTensor(sampleFile: File, imgSize: Int): FloatArray {
        val plane = imgSize * imgSize
        val arr = FloatArray(3 * plane)
        if (sampleFile.isFile) {
            val bmp = BitmapFactory.decodeFile(sampleFile.absolutePath)
            if (bmp != null) {
                val scaled = if (bmp.width == imgSize && bmp.height == imgSize) bmp
                else Bitmap.createScaledBitmap(bmp, imgSize, imgSize, true)
                val pixels = IntArray(plane)
                scaled.getPixels(pixels, 0, imgSize, 0, 0, imgSize, imgSize)
                for (i in 0 until plane) {
                    val c = pixels[i]
                    arr[i] = (Color.red(c) - mean[0]) / std[0]
                    arr[plane + i] = (Color.green(c) - mean[1]) / std[1]
                    arr[2 * plane + i] = (Color.blue(c) - mean[2]) / std[2]
                }
                if (scaled !== bmp) scaled.recycle()
                bmp.recycle()
                return arr
            }
        }
        for (i in 0 until plane) {
            val v = ((i % imgSize) / imgSize.toFloat()) * 255f
            arr[i] = (v - mean[0]) / std[0]
            arr[plane + i] = (v - mean[1]) / std[1]
            arr[2 * plane + i] = (v - mean[2]) / std[2]
        }
        return arr
    }

    private fun formatRow(r: BenchResult): String =
        String.format(
            Locale.US,
            "%-24s %4d %7.2f %8d %14s %8.1f %8d %9.1f %9.1f %9.4f %9.5f",
            r.label,
            r.imgSize,
            r.fileMb,
            r.createMs,
            r.runsMs.joinToString("/"),
            r.meanMs,
            r.minMs,
            r.peakNativeMb,
            r.afterCloseNativeMb,
            r.vsBaseMaskIou,
            r.vsBaseProbMae
        )

    private fun nativeMb(): Double = Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0)

    companion object {
        private const val TAG = "Stage2Bench"
    }
}
