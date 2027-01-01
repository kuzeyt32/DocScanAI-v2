package com.docscanai.v2.ml

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.os.Debug
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import java.util.Locale
import kotlin.math.abs
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * On-device Galaxy S25 FE (Exynos 2400) benchmark comparing bundled Stage-2 ConvNeXt-Small 640
 * W16 (98.56 MB) against Static INT8 QDQ (51.05 MB) on Plain CPU EP and XNNPACK+CPU EP.
 *
 * Skips cleanly when `bench_models/stage2_static_qdq_u8s8_minmax.onnx` is not pushed to the
 * device's external files directory.
 */
@RunWith(AndroidJUnit4::class)
class Stage2QuantBenchTest {

    private val mean = floatArrayOf(123.675f, 116.28f, 103.53f)
    private val std = floatArrayOf(58.395f, 57.12f, 57.375f)
    private val imgSize = 640

    private data class BenchResult(
        val label: String,
        val fileMb: Double,
        val beforeNativeMb: Double,
        val createMs: Long,
        val runsMs: List<Long>,
        val meanMs: Double,
        val minMs: Long,
        val peakNativeMb: Double,
        val afterCloseNativeMb: Double,
        val vsW16MaskIou: Double,
        val vsW16ProbMae: Double,
        val probs: FloatArray?
    )

    @Test
    fun benchmarkW16VsStaticInt8() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val benchDir = ctx.getExternalFilesDir("bench_models") ?: File(ctx.filesDir, "bench_models")
        val int8File = File(benchDir, "stage2_static_qdq_u8s8_minmax.onnx")
        assumeTrue("bench int8 file missing: ${int8File.absolutePath}", int8File.isFile && int8File.length() > 0L)

        // Copy bundled W16 asset into cache for direct OrtSessionFactory loading.
        val w16File = File(ctx.cacheDir, "bench_stage2_w16.onnx")
        if (!w16File.isFile || w16File.length() == 0L) {
            ctx.assets.open("models/stage2_convnext_small_640_w16.onnx").use { inp ->
                FileOutputStream(w16File).use { out -> inp.copyTo(out) }
            }
        }

        val sampleFile = File(benchDir, "sample.jpg")
        val inputArray = buildInputTensor(sampleFile)

        val sb = StringBuilder()
        sb.appendLine("=== S25 FE Stage-2 Quantization Benchmark ===")
        sb.appendLine("device=${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL} soc=${if (android.os.Build.VERSION.SDK_INT >= 31) android.os.Build.SOC_MODEL else "n/a"} sample=${if (sampleFile.isFile) sampleFile.name else "synthetic"}")
        sb.appendLine(String.format(Locale.US, "%-22s %7s %8s %9s %8s %8s %9s %9s %9s %9s",
            "config", "sizeMB", "createMs", "infRuns", "meanMs", "minMs", "peakNatMB", "aftClsMB", "vsW16IoU", "vsW16MAE"))

        val w16Res = runConfig("W16_CPU_4T", w16File, allowXnnpack = false, inputArray = inputArray, baseProbs = null)
        sb.appendLine(formatRow(w16Res))

        val int8CpuRes = runConfig("INT8_QDQ_CPU_4T", int8File, allowXnnpack = false, inputArray = inputArray, baseProbs = w16Res.probs)
        sb.appendLine(formatRow(int8CpuRes))

        val int8XnnRes = runConfig("INT8_QDQ_XNNPACK_4T", int8File, allowXnnpack = true, inputArray = inputArray, baseProbs = w16Res.probs)
        sb.appendLine(formatRow(int8XnnRes))

        val report = sb.toString()
        report.lineSequence().forEach { Log.i(TAG, it) }
        benchDir.mkdirs()
        File(benchDir, "bench_report.txt").writeText(report)
        runCatching { w16File.delete() }
    }

    private fun runConfig(
        label: String,
        modelFile: File,
        allowXnnpack: Boolean,
        inputArray: FloatArray,
        baseProbs: FloatArray?
    ): BenchResult {
        System.gc()
        Thread.sleep(600)
        val beforeNativeMb = nativeMb()
        val factory = OrtSessionFactory(intraOpThreads = 4, deterministicCompute = false, allowXnnpack = allowXnnpack)
        val tCreate0 = System.currentTimeMillis()
        val session = factory.createSession(modelFile)
        val createMs = System.currentTimeMillis() - tCreate0
        checkNotNull(session) { "Failed to create ORT session for $label (${modelFile.name})" }

        val inputShape = longArrayOf(1L, 3L, imgSize.toLong(), imgSize.toLong())
        val inName = session.inputNames.first()
        val outName = session.outputNames.first()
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

        val vsIou: Double
        val vsMae: Double
        if (baseProbs != null && lastProbs != null && baseProbs.size == lastProbs.size) {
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
            vsIou = if (union > 0L) inter.toDouble() / union.toDouble() else 1.0
            vsMae = absSum / baseProbs.size.toDouble()
        } else {
            vsIou = 1.0
            vsMae = 0.0
        }

        return BenchResult(
            label = label,
            fileMb = modelFile.length() / (1024.0 * 1024.0),
            beforeNativeMb = beforeNativeMb,
            createMs = createMs,
            runsMs = runsMs,
            meanMs = if (runsMs.isNotEmpty()) runsMs.average() else 0.0,
            minMs = runsMs.minOrNull() ?: 0L,
            peakNativeMb = peakNativeMb,
            afterCloseNativeMb = afterCloseNativeMb,
            vsW16MaskIou = vsIou,
            vsW16ProbMae = vsMae,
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

    private fun buildInputTensor(sampleFile: File): FloatArray {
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
        // Deterministic fallback input if no sample photo was pushed.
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
            "%-22s %7.2f %8d %9s %8.1f %8d %9.1f %9.1f %9.4f %9.5f",
            r.label,
            r.fileMb,
            r.createMs,
            r.runsMs.joinToString("/"),
            r.meanMs,
            r.minMs,
            r.peakNativeMb,
            r.afterCloseNativeMb,
            r.vsW16MaskIou,
            r.vsW16ProbMae
        )

    private fun nativeMb(): Double = Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0)

    companion object {
        private const val TAG = "Stage2Bench"
    }
}
