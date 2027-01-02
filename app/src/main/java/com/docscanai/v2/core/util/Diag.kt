package com.docscanai.v2.core.util

import ai.onnxruntime.OrtEnvironment
import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import android.os.Debug
import android.util.Log
import com.docscanai.v2.BuildConfig
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Central diagnostics helper for the SUbtask 9a crash investigation.
 *
 * Everything logged through here uses the single, stable log tag **[TAG]** = `"DocScan"` so the
 * whole capture → detect → warp → dewarp → enhance → store path can be filtered with a single
 * `adb logcat -s DocScan` (or `adb logcat | findstr DocScan`). This is deliberately separate from
 * the per-class tags used elsewhere so the "processing" window right before the reported crash is
 * trivially greppable.
 *
 * The helper is intentionally allocation-light and never throws — logging must not introduce a new
 * failure mode into the pipeline.
 */
object Diag {

    /** Stable log tag for the entire diagnostic stream (crash reports reuse it too). */
    const val TAG = "DocScan"
    const val DIAG_LOG_DIR_NAME = "diag_logs"
    const val BOOT_PREFS_NAME = "docscan_diag_boot"
    const val BOOT_KEY_DIAG_ENABLED = "alpha_diag_enabled"
    private const val LOG_FILE_NAME = "diag_trace.log"
    private const val LOG_BACKUP_NAME = "diag_trace.log.1"
    private const val MAX_LOG_FILE_BYTES = 5L * 1024L * 1024L
    private const val MAX_STACKTRACE_CHARS = 2048
    private const val BYTES_PER_MB = 1024.0 * 1024.0

    @Volatile
    var diagnosticsEnabled: Boolean = false

    @Volatile
    private var logDir: File? = null

    @Volatile
    private var maxLogFileBytes: Long = MAX_LOG_FILE_BYTES

    private var writer: BufferedWriter? = null
    private var linesSinceFlush: Int = 0
    private var envHeaderLogged: Boolean = false

    private val tsFormat = ThreadLocal.withInitial {
        SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS", Locale.US)
    }

    private val logExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "docscan-diag").apply { isDaemon = true }
    }

    private val _lastPipelineSummary = MutableStateFlow<String?>(null)
    val lastPipelineSummary: StateFlow<String?> = _lastPipelineSummary.asStateFlow()

    fun init(context: Context) {
        val app = context.applicationContext
        logDir = app.getExternalFilesDir(DIAG_LOG_DIR_NAME)
            ?: File(app.filesDir, DIAG_LOG_DIR_NAME)
        if (BuildConfig.ALLOW_TRAINING_VAULT) {
            diagnosticsEnabled = runCatching {
                app.getSharedPreferences(BOOT_PREFS_NAME, Context.MODE_PRIVATE)
                    .getBoolean(BOOT_KEY_DIAG_ENABLED, false)
            }.getOrDefault(false)
        }
    }

    fun setDiagnosticsEnabled(context: Context, enabled: Boolean) {
        val effective = BuildConfig.ALLOW_TRAINING_VAULT && enabled
        diagnosticsEnabled = effective
        runCatching {
            context.applicationContext
                .getSharedPreferences(BOOT_PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(BOOT_KEY_DIAG_ENABLED, effective)
                .apply()
        }
        if (effective) {
            logEnvironmentHeader(context)
        }
    }

    fun logEnvironmentHeader(context: Context, force: Boolean = false) {
        if (!diagnosticsEnabled) return
        if (envHeaderLogged && !force) return
        envHeaderLogged = true
        runCatching {
            val app = context.applicationContext
            val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else "n/a"
            val am = app.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            val mi = ActivityManager.MemoryInfo()
            am?.getMemoryInfo(mi)
            val providers = runCatching { OrtEnvironment.getAvailableProviders().joinToString(",") }.getOrDefault("err")
            val cores = Runtime.getRuntime().availableProcessors()
            log(
                "Env",
                "app=v${BuildConfig.VERSION_NAME}(${BuildConfig.VERSION_CODE}) debug=${BuildConfig.DEBUG} " +
                    "vault=${BuildConfig.ALLOW_TRAINING_VAULT} device=${Build.MANUFACTURER} ${Build.MODEL} " +
                    "hw=${Build.HARDWARE} soc=$soc api=${Build.VERSION.SDK_INT} abis=${Build.SUPPORTED_ABIS.joinToString()} " +
                    "cores=$cores ram=${mb(mi.availMem)}/${mb(mi.totalMem)} ortProviders=$providers"
            )
        }
    }

    fun reportPipelineSummary(summary: String) {
        _lastPipelineSummary.value = summary
    }

    internal fun initForTesting(dir: File, enabled: Boolean, maxBytes: Long = MAX_LOG_FILE_BYTES) {
        logExecutor.submit {
            runCatching { writer?.close() }
            writer = null
            linesSinceFlush = 0
            envHeaderLogged = false
            logDir = dir
            maxLogFileBytes = maxBytes
            diagnosticsEnabled = enabled
        }.get(5, TimeUnit.SECONDS)
    }

    internal fun flushAndAwaitForTesting() {
        logExecutor.submit {
            runCatching { writer?.flush() }
            linesSinceFlush = 0
        }.get(5, TimeUnit.SECONDS)
    }

    /** Bounded flush called by [CrashReporter] before chaining to the default uncaught handler. */
    fun flushForCrash(timeoutMs: Long = 500L) {
        runCatching {
            logExecutor.submit {
                runCatching { writer?.flush() }
                linesSinceFlush = 0
            }.get(timeoutMs, TimeUnit.MILLISECONDS)
        }
    }

    fun clearLogs(onDone: (() -> Unit)? = null) {
        val dir = logDir
        logExecutor.execute {
            runCatching { writer?.close() }
            writer = null
            linesSinceFlush = 0
            if (dir != null) {
                runCatching { File(dir, LOG_FILE_NAME).delete() }
                runCatching { File(dir, LOG_BACKUP_NAME).delete() }
            }
            onDone?.invoke()
        }
    }

    fun logSizeBytes(): Long = runCatching {
        val dir = logDir ?: return 0L
        val a = File(dir, LOG_FILE_NAME).takeIf { it.isFile }?.length() ?: 0L
        val b = File(dir, LOG_BACKUP_NAME).takeIf { it.isFile }?.length() ?: 0L
        a + b
    }.getOrDefault(0L)

    private fun appendToFile(level: String, stage: String, msg: String, immediateFlush: Boolean = false) {
        if (!diagnosticsEnabled) return
        val dir = logDir ?: return
        val nowMs = System.currentTimeMillis()
        logExecutor.execute {
            runCatching {
                val ts = tsFormat.get()?.format(Date(nowMs)).orEmpty()
                val line = "$ts $level [$stage] $msg\n"
                if (!dir.exists() && !dir.mkdirs()) return@execute
                val noMedia = File(dir, ".nomedia")
                if (!noMedia.exists()) runCatching { noMedia.createNewFile() }
                val file = File(dir, LOG_FILE_NAME)
                if (file.isFile && file.length() > maxLogFileBytes) {
                    runCatching { writer?.close() }
                    writer = null
                    val backup = File(dir, LOG_BACKUP_NAME)
                    if (backup.exists()) backup.delete()
                    file.renameTo(backup)
                }
                val w = writer ?: BufferedWriter(FileWriter(file, true), 16 * 1024).also { writer = it }
                w.write(line)
                linesSinceFlush++
                if (immediateFlush || linesSinceFlush >= 16 || level != "D" || stage == "Timing" || stage == "OrtSessionFactory" || stage == "Env") {
                    w.flush()
                    linesSinceFlush = 0
                }
            }
        }
    }

    private fun formatThrowable(t: Throwable): String {
        val raw = runCatching { Log.getStackTraceString(t) }.getOrDefault("")
        val s = if (raw.isNotBlank()) raw else t.stackTraceToString()
        return if (s.length > MAX_STACKTRACE_CHARS) s.take(MAX_STACKTRACE_CHARS) + "…(truncated)" else s
    }

    /** Verbose trace line for a pipeline stage (info-level detail, `Log.d`). */
    fun log(stage: String, msg: String) {
        if (!BuildConfig.DEBUG && !diagnosticsEnabled) return
        runCatching { Log.d(TAG, "[$stage] $msg") }
        appendToFile("D", stage, msg)
    }

    /** Warning line for a recoverable/degraded path (`Log.w`). */
    fun warn(stage: String, msg: String, t: Throwable? = null) {
        runCatching { Log.w(TAG, "[$stage] $msg", t) }
        appendToFile("W", stage, if (t != null) "$msg\n${formatThrowable(t)}" else msg, immediateFlush = true)
    }

    /** Error line for a failed stage (`Log.e`). */
    fun error(stage: String, msg: String, t: Throwable? = null) {
        runCatching { Log.e(TAG, "[$stage] $msg", t) }
        appendToFile("E", stage, if (t != null) "$msg\n${formatThrowable(t)}" else msg, immediateFlush = true)
    }

    /**
     * Logs a [Throwable] with its full stack trace under [TAG]. Used by every catch block in the
     * hardened pipeline so a swallowed failure is still fully visible in logcat.
     */
    fun logThrowable(stage: String, t: Throwable) {
        runCatching { Log.e(TAG, "[$stage] throwable: ${t.javaClass.name}: ${t.message}", t) }
        appendToFile("E", stage, "throwable:\n${formatThrowable(t)}", immediateFlush = true)
    }

    /** Convenience entry marker so stage timings bracket cleanly. */
    fun stageEnter(stage: String, detail: String = "") {
        if (!BuildConfig.DEBUG && !diagnosticsEnabled) return
        val suffix = if (detail.isBlank()) "" else " $detail"
        log(stage, "enter$suffix | ${memString()}")
    }

    /** Convenience exit marker carrying the elapsed milliseconds for a stage. */
    fun stageExit(stage: String, elapsedMs: Long, detail: String = "") {
        if (!BuildConfig.DEBUG && !diagnosticsEnabled) return
        val suffix = if (detail.isBlank()) "" else " $detail"
        log(stage, "exit${suffix} | ${elapsedMs}ms | ${memString()}")
    }

    /** Human-readable description of a [Bitmap] (dimensions + config + recycled state). */
    fun describe(bitmap: Bitmap?): String {
        if (bitmap == null) return "bitmap=null"
        return try {
            "bitmap=${bitmap.width}x${bitmap.height}/${bitmap.config} recycled=${bitmap.isRecycled} " +
                "bytes~${mb(bitmap.byteCount.toLong())}"
        } catch (t: Throwable) {
            "bitmap=<unreadable: ${t.message}>"
        }
    }

    /**
     * Current JVM + native memory snapshot. The native heap value is what reveals OpenCV/ORT
     * blowups (they allocate off the Java heap), so it is logged before and after every stage.
     */
    fun memString(): String = try {
        val rt = Runtime.getRuntime()
        val total = rt.totalMemory()
        val free = rt.freeMemory()
        val used = total - free
        val native = runCatching { Debug.getNativeHeapAllocatedSize() }.getOrDefault(0L)
        String.format(
            Locale.US,
            "mem: javaUsed=%s/%s native=%s",
            mb(used), mb(total), mb(native)
        )
    } catch (t: Throwable) {
        "mem: <unavailable: ${t.message}>"
    }

    private fun mb(bytes: Long): String =
        String.format(Locale.US, "%.1fMB", bytes / BYTES_PER_MB)
}
