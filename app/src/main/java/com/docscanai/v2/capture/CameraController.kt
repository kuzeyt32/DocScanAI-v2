package com.docscanai.v2.capture

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import android.util.Size
import androidx.camera.core.AspectRatio
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import com.docscanai.v2.core.util.BitmapUtils
import com.docscanai.v2.core.util.Diag
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * CameraX wrapper with **3-stream 4:3 parity**:
 *  - `Preview`: pinned to `4:3`, rendered `FIT_CENTER` (shows full sensor FOV, never cropped).
 *  - `ImageAnalysis`: pinned to `4:3` (`960x720`, `RGBA_8888`, `KEEP_ONLY_LATEST`).
 *  - `ImageCapture`: pinned to `4:3`, `CAPTURE_MODE_MAXIMIZE_QUALITY`, JPEG quality 95.
 */
class CameraController(
    private val context: Context,
    private val previewView: PreviewView
) {

    var analyzer: ImageAnalysis.Analyzer? = null

    private var provider: ProcessCameraProvider? = null
    private var camera: Camera? = null
    private var imageCapture: ImageCapture? = null
    private var imageAnalysis: ImageAnalysis? = null

    @Volatile private var bindGeneration = 0
    @Volatile private var released = false

    private val _previewAspect = MutableStateFlow(PreviewFrameMapping.PREVIEW_ASPECT)
    /** Actual upright `width / height` ratio reported by CameraX after binding. */
    val previewAspect: StateFlow<Float> = _previewAspect.asStateFlow()

    fun bind(
        lifecycleOwner: LifecycleOwner,
        onError: (Throwable) -> Unit = {},
        onReady: () -> Unit = {}
    ) {
        val myGen = ++bindGeneration
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            var pendingAnalysis: ImageAnalysis? = null
            try {
                if (released || myGen != bindGeneration ||
                    !lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
                ) {
                    return@addListener
                }
                val cameraProvider = future.get()
                provider = cameraProvider

                val aspect43 = AspectRatioStrategy(
                    AspectRatio.RATIO_4_3,
                    AspectRatioStrategy.FALLBACK_RULE_AUTO
                )

                val preview = Preview.Builder()
                    .setResolutionSelector(
                        ResolutionSelector.Builder()
                            .setAspectRatioStrategy(aspect43)
                            .build()
                    )
                    .build()
                    .also { it.setSurfaceProvider(previewView.surfaceProvider) }

                val analysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .setResolutionSelector(
                        ResolutionSelector.Builder()
                            .setAspectRatioStrategy(aspect43)
                            .setResolutionStrategy(
                                ResolutionStrategy(
                                    Size(960, 720),
                                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                                )
                            )
                            .build()
                    )
                    .build()
                pendingAnalysis = analysis
                analyzer?.let { analysis.setAnalyzer(analysisExecutor, it) }

                val capture = ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
                    .setJpegQuality(95)
                    .setResolutionSelector(
                        ResolutionSelector.Builder()
                            .setAspectRatioStrategy(aspect43)
                            .setResolutionStrategy(
                                ResolutionStrategy(
                                    Size(4032, 3024),
                                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                                )
                            )
                            .build()
                    )
                    .build()

                cameraProvider.unbindAll()
                camera = cameraProvider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    analysis,
                    capture
                )
                preview.resolutionInfo?.let { info ->
                    val r = info.resolution
                    val uprightW = if (info.rotationDegrees % 180 == 90) r.height else r.width
                    val uprightH = if (info.rotationDegrees % 180 == 90) r.width else r.height
                    if (uprightW > 0 && uprightH > 0) {
                        _previewAspect.value = uprightW.toFloat() / uprightH.toFloat()
                    }
                }
                imageAnalysis = analysis
                imageCapture = capture
                onReady()
            } catch (t: Throwable) {
                runCatching { pendingAnalysis?.clearAnalyzer() }
                Log.e(TAG, "Failed to bind camera use cases", t)
                onError(t)
            }
        }, ContextCompat.getMainExecutor(context))
    }

    fun unbind() {
        bindGeneration++
        imageCapture = null
        runCatching { imageAnalysis?.clearAnalyzer() }
        imageAnalysis = null
        runCatching { provider?.unbindAll() }
        camera = null
    }

    fun setTorchEnabled(enabled: Boolean) {
        runCatching { camera?.cameraControl?.enableTorch(enabled) }
            .onFailure { Log.w(TAG, "Torch toggle failed", it) }
    }

    /** Triggers AF + AE metering at `(x, y)` in [previewView] pixel coordinates. */
    fun focusAt(x: Float, y: Float) {
        runCatching {
            val ctrl = camera?.cameraControl ?: return@runCatching
            val point = previewView.meteringPointFactory.createPoint(x, y)
            val action = FocusMeteringAction.Builder(
                point,
                FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE
            )
                .setAutoCancelDuration(3, TimeUnit.SECONDS)
                .build()
            ctrl.startFocusAndMetering(action)
        }.onFailure { Log.w(TAG, "focusAt failed", it) }
    }

    fun capture(onResult: (Bitmap?) -> Unit) {
        val capture = imageCapture
        if (released || capture == null) {
            Diag.warn("Camera", "capture() called before use cases bound or after release")
            safeResult(onResult, null)
            return
        }
        val start = System.currentTimeMillis()
        Diag.stageEnter("Camera.capture")
        try {
            capture.takePicture(captureExecutor, object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    val bitmap = try {
                        BitmapUtils.imageProxyToBitmap(image)
                    } catch (t: Throwable) {
                        Diag.logThrowable("Camera.capture", t)
                        null
                    } finally {
                        runCatching { image.close() }
                    }
                    Diag.stageExit("Camera.capture", System.currentTimeMillis() - start, Diag.describe(bitmap))
                    safeResult(onResult, bitmap)
                }

                override fun onError(exception: ImageCaptureException) {
                    Diag.error("Camera.capture", "ImageCapture error: ${exception.message}", exception)
                    safeResult(onResult, null)
                }
            })
        } catch (t: Throwable) {
            Diag.logThrowable("Camera.capture", t)
            safeResult(onResult, null)
        }
    }

    /** Saves a captured JPEG straight to [outputFile] without decoding it into RAM. */
    fun captureToFile(outputFile: File, onResult: (File?) -> Unit) {
        val capture = imageCapture
        if (released || capture == null) {
            Diag.warn("Camera", "captureToFile() called before use cases bound or after release")
            safeFileResult(onResult, null)
            return
        }
        val start = System.currentTimeMillis()
        Diag.stageEnter("Camera.captureToFile")
        try {
            outputFile.parentFile?.mkdirs()
            val options = ImageCapture.OutputFileOptions.Builder(outputFile).build()
            capture.takePicture(options, captureExecutor, object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                    val ok = outputFile.isFile && outputFile.length() > 0L
                    if (ok) {
                        Diag.stageExit("Camera.captureToFile", System.currentTimeMillis() - start, "bytes=${outputFile.length()}")
                        safeFileResult(onResult, outputFile)
                    } else {
                        runCatching { outputFile.delete() }
                        Diag.warn("Camera.captureToFile", "saved file missing or empty")
                        safeFileResult(onResult, null)
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    runCatching { outputFile.delete() }
                    Diag.error("Camera.captureToFile", "ImageCapture error: ${exception.message}", exception)
                    safeFileResult(onResult, null)
                }
            })
        } catch (t: Throwable) {
            runCatching { outputFile.delete() }
            Diag.logThrowable("Camera.captureToFile", t)
            safeFileResult(onResult, null)
        }
    }

    private fun safeFileResult(onResult: (File?) -> Unit, file: File?) {
        try {
            onResult(file)
        } catch (t: Throwable) {
            Diag.logThrowable("Camera.captureToFile", t)
        }
    }

    private fun safeResult(onResult: (Bitmap?) -> Unit, bitmap: Bitmap?) {
        try {
            onResult(bitmap)
        } catch (t: Throwable) {
            Diag.logThrowable("Camera.capture", t)
        }
    }

    fun release() {
        released = true
        unbind()
    }

    companion object {
        private const val TAG = "CameraController"
        private val analysisExecutor: ExecutorService =
            Executors.newSingleThreadExecutor { r -> Thread(r, "docscan-analysis") }
        private val captureExecutor: ExecutorService =
            Executors.newSingleThreadExecutor { r -> Thread(r, "docscan-capture") }
    }
}
