package com.docscanai.v2.ui.screens.camera

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AutoFixHigh
import androidx.compose.material.icons.filled.Bolt
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.Collections
import androidx.compose.material.icons.filled.FlashOff
import androidx.compose.material.icons.filled.FlashOn
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import coil.compose.AsyncImage
import com.docscanai.v2.capture.CameraController
import com.docscanai.v2.capture.CaptureIndicator
import com.docscanai.v2.capture.CaptureState
import com.docscanai.v2.capture.CaptureStateMachine
import com.docscanai.v2.capture.FrameAnalyzer
import com.docscanai.v2.capture.PreviewFrameMapping
import com.docscanai.v2.core.di.ServiceLocator
import com.docscanai.v2.core.util.BitmapUtils
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.EnhancementMode
import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import com.docscanai.v2.data.ScannedPage
import com.docscanai.v2.detection.ImuMotionMonitor
import com.docscanai.v2.ui.session.ScanSessionViewModel
import java.io.File
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * DocScan AI v2 capture screen:
 *  - 3-stream 4:3 CameraX parity (`FIT_CENTER` preview).
 *  - Bundled FairScan v1.2.0 FP32 ONNX live + full-still detection (no stale live-seed crop).
 *  - Kalman-smoothed corner overlay + IMU/MAD dual motion gate.
 */
@Composable
fun CameraScreen(
    viewModel: ScanSessionViewModel,
    onOpenReview: () -> Unit,
    onOpenLibrary: () -> Unit,
    onOpenSettings: () -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    var permissionGranted by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> permissionGranted = granted }

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                permissionGranted =
                    ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                        PackageManager.PERMISSION_GRANTED
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    LaunchedEffect(Unit) {
        if (!permissionGranted) permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    if (permissionGranted) {
        CameraContent(
            viewModel = viewModel,
            onOpenReview = onOpenReview,
            onOpenLibrary = onOpenLibrary,
            onOpenSettings = onOpenSettings
        )
    } else {
        CameraPermissionDenied(
            onRequest = { permissionLauncher.launch(Manifest.permission.CAMERA) },
            onOpenSettings = { openAppSettings(context) }
        )
    }
}

@Composable
private fun CameraContent(
    viewModel: ScanSessionViewModel,
    onOpenReview: () -> Unit,
    onOpenLibrary: () -> Unit,
    onOpenSettings: () -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()

    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }
    val imuMonitor = remember { ImuMotionMonitor(context) }
    val controller = remember { CameraController(context, previewView) }
    val analyzer = remember {
        FrameAnalyzer(
            pageDetector = ServiceLocator.pageDetector,
            imuMotionMonitor = imuMonitor,
            scope = scope,
            dispatcher = ServiceLocator.frameDispatcher,
            documentPresenceGate = ServiceLocator.documentPresenceGate
        )
    }
    val stateMachine = remember { CaptureStateMachine(scope) }

    val document by viewModel.document.collectAsStateWithLifecycle()
    val frame by analyzer.snapshot.collectAsStateWithLifecycle()
    val captureState by stateMachine.state.collectAsStateWithLifecycle()
    val indicator by stateMachine.indicator.collectAsStateWithLifecycle()
    val pendingCount by viewModel.pendingCount.collectAsStateWithLifecycle()
    val processingError by viewModel.processingError.collectAsStateWithLifecycle()
    val previewAspect by controller.previewAspect.collectAsStateWithLifecycle()
    var cameraBindError by remember { mutableStateOf<String?>(null) }
    val autoCapture by ServiceLocator.settingsRepository.autoCaptureEnabled
        .collectAsStateWithLifecycle(initialValue = true)
    val aiEnabled by ServiceLocator.settingsRepository.neuralProcessingEnabled
        .collectAsStateWithLifecycle(initialValue = null)
    val vaultEnabled by ServiceLocator.settingsRepository.trainingVaultEnabled
        .collectAsStateWithLifecycle(initialValue = ServiceLocator.trainingVaultEnabled)
    val alphaDiagEnabled by ServiceLocator.settingsRepository.alphaDiagnosticsEnabled
        .collectAsStateWithLifecycle(initialValue = false)
    val lastTiming by Diag.lastPipelineSummary.collectAsStateWithLifecycle()

    LaunchedEffect(aiEnabled) {
        if (aiEnabled == true) ServiceLocator.warmFairScanModel()
    }

    var lastThumbPath by remember { mutableStateOf<String?>(null) }
    var showThumbToast by remember { mutableStateOf(false) }
    var torchOn by remember { mutableStateOf(false) }
    var importBusy by remember { mutableStateOf(false) }
    var focusPoint by remember { mutableStateOf<Offset?>(null) }

    LaunchedEffect(lastThumbPath) {
        if (lastThumbPath != null) {
            showThumbToast = true
            delay(THUMB_TOAST_MS)
            showThumbToast = false
        }
    }
    LaunchedEffect(focusPoint) {
        if (focusPoint != null) {
            delay(900L)
            focusPoint = null
        }
    }
    LaunchedEffect(captureState, importBusy) {
        val shouldPause = captureState == CaptureState.CAPTURING || importBusy
        analyzer.paused = shouldPause
        if (shouldPause) analyzer.resetTracking()
    }

    val importLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.PickMultipleVisualMedia(MAX_IMPORT_ITEMS)
    ) { uris ->
        if (uris.isEmpty()) return@rememberLauncherForActivityResult
        scope.launch {
            importBusy = true
            try {
                uris.forEach { uri ->
                    val bitmap = withContext(Dispatchers.IO) { BitmapUtils.decodeImportedBitmap(context, uri) } ?: return@forEach
                    try {
                        val page = viewModel.processCapture(bitmap, manualQuadOverride = null)
                        lastThumbPath = page?.thumbnailFile
                    } finally {
                        runCatching { if (!bitmap.isRecycled) bitmap.recycle() }
                    }
                }
            } catch (t: Throwable) {
                Diag.logThrowable("Import", t)
            } finally {
                importBusy = false
            }
        }
    }

    val queueFull = pendingCount >= MAX_PENDING_CAPTURES
    LaunchedEffect(frame.frameTimestampMs, queueFull) {
        if (queueFull) {
            stateMachine.onQuadUpdate(null, 0.0, frame.frameSignature, frame.frameTimestampMs.takeIf { it > 0L })
        } else if (frame.frameTimestampMs > 0L) {
            stateMachine.onQuadUpdate(
                if (frame.gatePass && frame.autoCaptureEligible) frame.quad else null,
                frame.gateScore,
                frame.frameSignature,
                frame.frameTimestampMs
            )
        }
    }
    LaunchedEffect(autoCapture, pendingCount, importBusy) {
        stateMachine.autoCaptureEnabled = autoCapture && pendingCount < MAX_PENDING_CAPTURES && !importBusy
    }

    DisposableEffect(lifecycleOwner) {
        controller.analyzer = analyzer
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_START -> {
                    imuMonitor.start()
                    controller.bind(
                        lifecycleOwner,
                        onError = { t -> cameraBindError = t.message ?: "Camera unavailable" }
                    ) {
                        cameraBindError = null
                        stateMachine.onCameraBound()
                    }
                }
                Lifecycle.Event.ON_STOP -> {
                    torchOn = false
                    imuMonitor.stop()
                    controller.unbind()
                    stateMachine.onCameraReleased()
                }
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            imuMonitor.stop()
            controller.release()
            analyzer.release()
        }
    }

    LaunchedEffect(Unit) {
        stateMachine.captureRequests.collect {
            val spoolFile = ScanSessionViewModel.createCaptureSpoolFile(context)
            controller.captureToFile(spoolFile) { saved ->
                scope.launch(start = CoroutineStart.ATOMIC) {
                    if (!isActive || saved == null) {
                        runCatching { spoolFile.delete() }
                        if (saved == null) stateMachine.onCaptureFailed()
                        return@launch
                    }
                    // Immediately return the camera to DETECTING while disk-spooled processing runs in background.
                    stateMachine.onCaptureDispatched()
                    viewModel.enqueueCaptureFile(saved, manualQuadOverride = null) { page ->
                        page?.thumbnailFile?.let { lastThumbPath = it }
                    }
                }
            }
        }
    }

    Box(modifier = Modifier.fillMaxSize().background(Color.Black)) {
        AndroidView(
            factory = { previewView },
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(previewAspect) {
                    detectTapGestures { offset ->
                        val fit = PreviewFrameMapping.fitCenter(size.width.toFloat(), size.height.toFloat(), previewAspect)
                        if (offset.x in fit.left..(fit.left + fit.width) &&
                            offset.y in fit.top..(fit.top + fit.height)
                        ) {
                            focusPoint = offset
                            controller.focusAt(offset.x, offset.y)
                        }
                    }
                }
        )

        val showOverlay = (captureState == CaptureState.DETECTING || captureState == CaptureState.LOCKED) && !importBusy
        CaptureOverlay(
            quad = if (showOverlay) frame.quad else null,
            frameAspectRatio = frame.frameAspectRatio,
            previewAspect = previewAspect,
            active = captureState == CaptureState.LOCKED,
            modifier = Modifier.fillMaxSize()
        )

        focusPoint?.let { pt ->
            Canvas(modifier = Modifier.fillMaxSize()) {
                drawCircle(
                    color = Color.White.copy(alpha = 0.85f),
                    radius = 36.dp.toPx(),
                    center = pt,
                    style = Stroke(width = 2.dp.toPx())
                )
            }
        }

        TopControls(
            pageCount = document.pageCount,
            onOpenLibrary = onOpenLibrary,
            onOpenSettings = onOpenSettings,
            aiEnabled = aiEnabled ?: true,
            onToggleAi = {
                val next = !(aiEnabled ?: true)
                ServiceLocator.neuralProcessingEnabled = next
                scope.launch {
                    runCatching { ServiceLocator.settingsRepository.setNeuralProcessingEnabled(next) }
                }
            },
            vaultEnabled = vaultEnabled,
            onToggleVault = {
                val next = !vaultEnabled
                ServiceLocator.trainingVaultEnabled = next
                scope.launch {
                    runCatching { ServiceLocator.settingsRepository.setTrainingVaultEnabled(next) }
                }
            },
            modifier = Modifier.align(Alignment.TopCenter).statusBarsPadding()
        )

        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .navigationBarsPadding(),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Column(
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                (cameraBindError ?: processingError)?.let { msg ->
                    Surface(
                        color = Color(0xFF7A1F1F).copy(alpha = 0.92f),
                        shape = RoundedCornerShape(8.dp),
                        modifier = Modifier.clickable {
                            cameraBindError = null
                            viewModel.clearProcessingError()
                        }
                    ) {
                        Text(
                            text = msg,
                            color = Color.White,
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                            style = MaterialTheme.typography.bodySmall
                        )
                    }
                }
                CaptureHint(
                    indicator = when {
                        pendingCount >= MAX_PENDING_CAPTURES -> CaptureIndicator.QUEUE_FULL
                        showOverlay && frame.clippedAtBorder -> CaptureIndicator.MOVE_BACK
                        else -> indicator
                    }
                )
            }

            CameraControls(
                autoCaptureEnabled = autoCapture,
                onToggleAutoCapture = { enabled ->
                    scope.launch { ServiceLocator.settingsRepository.setAutoCaptureEnabled(enabled) }
                },
                enhancementMode = document.enhancementMode,
                onCycleEnhancement = { viewModel.setEnhancementMode(nextMode(document.enhancementMode)) },
                torchOn = torchOn,
                onToggleTorch = {
                    torchOn = !torchOn
                    controller.setTorchEnabled(torchOn)
                },
                shutterEnabled = (captureState == CaptureState.DETECTING ||
                    captureState == CaptureState.LOCKED ||
                    captureState == CaptureState.THUMBNAIL_1S) &&
                    pendingCount < MAX_PENDING_CAPTURES && !importBusy,
                onShutter = { stateMachine.requestManualCapture() },
                pages = document.pages,
                onOpenReview = onOpenReview,
                importEnabled = !importBusy && pendingCount == 0,
                onImport = {
                    runCatching {
                        importLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                    }
                }
            )
        }

        AnimatedVisibility(
            visible = showThumbToast && lastThumbPath != null,
            enter = fadeIn() + scaleIn(initialScale = 0.8f),
            exit = fadeOut() + scaleOut(targetScale = 0.8f),
            modifier = Modifier.align(Alignment.TopEnd).statusBarsPadding().padding(16.dp)
        ) {
            lastThumbPath?.let { path ->
                Surface(
                    shape = RoundedCornerShape(12.dp),
                    tonalElevation = 6.dp,
                    border = BorderStroke(2.dp, MaterialTheme.colorScheme.primary)
                ) {
                    AsyncImage(
                        model = File(path),
                        contentDescription = "Captured page",
                        modifier = Modifier.size(96.dp).padding(4.dp)
                    )
                }
            }
        }

        AnimatedVisibility(
            visible = pendingCount > 0 && !importBusy,
            enter = fadeIn() + scaleIn(initialScale = 0.9f),
            exit = fadeOut() + scaleOut(targetScale = 0.9f),
            modifier = Modifier.align(Alignment.TopStart).statusBarsPadding().padding(start = 16.dp, top = 60.dp)
        ) {
            Surface(
                color = Color.Black.copy(alpha = 0.62f),
                shape = RoundedCornerShape(16.dp)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(14.dp),
                        strokeWidth = 2.dp,
                        color = Color.White
                    )
                    Text(
                        text = if (pendingCount > 1) "Processing ($pendingCount)…" else "Processing…",
                        color = Color.White,
                        style = MaterialTheme.typography.labelMedium
                    )
                }
            }
        }

        if (alphaDiagEnabled) {
            Surface(
                color = Color.Black.copy(alpha = 0.65f),
                shape = RoundedCornerShape(8.dp),
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .statusBarsPadding()
                    .padding(start = 16.dp, top = if (pendingCount > 0 && !importBusy) 96.dp else 60.dp)
            ) {
                Column(modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)) {
                    val pStr = frame.docProb?.let { String.format(java.util.Locale.US, "%.2f", it) } ?: "--"
                    Text(
                        text = "Live ${frame.liveInferMs}ms · p=$pStr · q=$pendingCount",
                        color = Color(0xFF9EE6B8),
                        fontFamily = androidx.compose.ui.text.font.FontFamily.Monospace,
                        style = MaterialTheme.typography.labelSmall
                    )
                    lastTiming?.let { t ->
                        Text(
                            text = "Last: $t",
                            color = Color.White.copy(alpha = 0.9f),
                            fontFamily = androidx.compose.ui.text.font.FontFamily.Monospace,
                            style = MaterialTheme.typography.labelSmall
                        )
                    }
                }
            }
        }

        val statusText = when {
            importBusy -> "Importing…"
            captureState == CaptureState.CAPTURING -> "Capturing…"
            else -> null
        }
        if (statusText != null) {
            Surface(
                color = Color.Black.copy(alpha = 0.55f),
                shape = RoundedCornerShape(8.dp),
                modifier = Modifier.align(Alignment.Center)
            ) {
                Text(
                    text = statusText,
                    color = Color.White,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp),
                    style = MaterialTheme.typography.labelLarge
                )
            }
        }
    }
}

@Composable
private fun CaptureHint(indicator: CaptureIndicator, modifier: Modifier = Modifier) {
    val text = when (indicator) {
        CaptureIndicator.HOLD_STEADY -> "Hold steady — capturing"
        CaptureIndicator.DOCUMENT_DETECTED -> "Document detected"
        CaptureIndicator.MOVE_BACK -> "Move back — keep all 4 corners inside"
        CaptureIndicator.QUEUE_FULL -> "Queue full — finishing scans…"
        CaptureIndicator.NONE -> ""
    }
    val accent = when (indicator) {
        CaptureIndicator.HOLD_STEADY -> Color(0xFF66E08A)
        CaptureIndicator.DOCUMENT_DETECTED -> Color(0xFF8AB4F8)
        CaptureIndicator.MOVE_BACK -> Color(0xFFFFC107)
        CaptureIndicator.QUEUE_FULL -> Color(0xFFFFC107)
        CaptureIndicator.NONE -> Color.Transparent
    }
    AnimatedVisibility(
        visible = indicator != CaptureIndicator.NONE,
        enter = fadeIn() + scaleIn(initialScale = 0.9f),
        exit = fadeOut() + scaleOut(targetScale = 0.9f),
        modifier = modifier
    ) {
        Surface(
            color = Color.Black.copy(alpha = 0.55f),
            shape = RoundedCornerShape(20.dp),
            border = BorderStroke(1.dp, accent)
        ) {
            Text(
                text = text,
                color = accent,
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
                style = MaterialTheme.typography.labelLarge
            )
        }
    }
}

@Composable
private fun CaptureOverlay(
    quad: Quad?,
    frameAspectRatio: Float,
    previewAspect: Float,
    active: Boolean,
    modifier: Modifier = Modifier
) {
    val accent = if (active) Color(0xFF66E08A) else Color(0xFF00E5FF)
    Canvas(modifier = modifier) {
        val q = quad ?: return@Canvas
        val mapped = q.points.map {
            val (x, y) = PreviewFrameMapping.toCanvas(
                it, size.width, size.height,
                if (frameAspectRatio > 0f) frameAspectRatio else previewAspect,
                previewAspect = previewAspect
            )
            Offset(x, y)
        }
        val path = Path().apply {
            moveTo(mapped[0].x, mapped[0].y)
            lineTo(mapped[1].x, mapped[1].y)
            lineTo(mapped[2].x, mapped[2].y)
            lineTo(mapped[3].x, mapped[3].y)
            close()
        }
        drawPath(path, color = accent.copy(alpha = 0.9f), style = Stroke(width = 6f))
        mapped.forEach { p ->
            drawCircle(color = accent, radius = 14f, center = p)
            drawCircle(color = Color.White, radius = 6f, center = p)
        }
    }
}

@Composable
private fun TopControls(
    pageCount: Int,
    onOpenLibrary: () -> Unit,
    onOpenSettings: () -> Unit,
    aiEnabled: Boolean,
    onToggleAi: () -> Unit,
    vaultEnabled: Boolean,
    onToggleVault: () -> Unit,
    modifier: Modifier = Modifier
) {
    Row(
        modifier = modifier.fillMaxWidth().padding(16.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Surface(shape = RoundedCornerShape(20.dp), color = Color.Black.copy(alpha = 0.45f)) {
            Text(
                text = if (pageCount == 1) "1 page" else "$pageCount pages",
                color = Color.White,
                style = MaterialTheme.typography.labelLarge,
                modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp)
            )
        }
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            if (com.docscanai.v2.BuildConfig.ALLOW_TRAINING_VAULT) {
                Surface(
                    shape = RoundedCornerShape(20.dp),
                    color = if (vaultEnabled) Color(0xFF1F6E43).copy(alpha = 0.85f) else Color.Black.copy(alpha = 0.45f),
                    modifier = Modifier.clickable { onToggleVault() }
                ) {
                    Text(
                        text = if (vaultEnabled) "Vault: On" else "Vault: Off",
                        color = Color.White,
                        style = MaterialTheme.typography.labelMedium,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                    )
                }
            }
            Surface(
                shape = RoundedCornerShape(20.dp),
                color = if (aiEnabled) MaterialTheme.colorScheme.primary.copy(alpha = 0.85f) else Color.Black.copy(alpha = 0.45f),
                modifier = Modifier.clickable { onToggleAi() }
            ) {
                Text(
                    text = if (aiEnabled) "AI: On" else "AI: Off",
                    color = Color.White,
                    style = MaterialTheme.typography.labelLarge,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                )
            }
            IconButton(onClick = onOpenLibrary) {
                Icon(Icons.Filled.Collections, contentDescription = "Library", tint = Color.White)
            }
            IconButton(onClick = onOpenSettings) {
                Icon(Icons.Filled.Settings, contentDescription = "Settings", tint = Color.White)
            }
        }
    }
}

@Composable
private fun CameraControls(
    modifier: Modifier = Modifier,
    autoCaptureEnabled: Boolean,
    onToggleAutoCapture: (Boolean) -> Unit,
    enhancementMode: EnhancementMode,
    onCycleEnhancement: () -> Unit,
    torchOn: Boolean,
    onToggleTorch: () -> Unit,
    shutterEnabled: Boolean,
    onShutter: () -> Unit,
    pages: List<ScannedPage>,
    onOpenReview: () -> Unit,
    importEnabled: Boolean,
    onImport: () -> Unit
) {
    Column(modifier = modifier.fillMaxWidth()) {
        if (pages.isNotEmpty()) {
            LazyRow(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 6.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                items(pages, key = { it.id }) { page ->
                    AsyncImage(
                        model = File(page.thumbnailFile ?: page.imageFile),
                        contentDescription = "Page ${page.order + 1}",
                        modifier = Modifier
                            .size(56.dp)
                            .clip(RoundedCornerShape(6.dp))
                            .border(1.dp, Color.White.copy(alpha = 0.6f), RoundedCornerShape(6.dp))
                            .clickable { onOpenReview() }
                    )
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 24.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            ControlToggle(autoCaptureEnabled, Icons.Filled.Bolt, "Auto") { onToggleAutoCapture(!autoCaptureEnabled) }
            ShutterButton(enabled = shutterEnabled, onClick = onShutter)
            ControlToggle(torchOn, if (torchOn) Icons.Filled.FlashOn else Icons.Filled.FlashOff, "Flash", onToggleTorch)
        }

        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            ControlToggle(
                enhancementMode == EnhancementMode.ENHANCED || enhancementMode == EnhancementMode.BW,
                Icons.Filled.AutoFixHigh,
                enhancementMode.label,
                onCycleEnhancement
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                OutlinedButton(onClick = onImport, enabled = importEnabled) { Text("Import") }
                OutlinedButton(onClick = onOpenReview) { Text("Review") }
            }
        }
    }
}

@Composable
private fun ControlToggle(selected: Boolean, icon: ImageVector, label: String, onClick: () -> Unit) {
    Column(horizontalAlignment = Alignment.CenterHorizontally, modifier = Modifier.width(76.dp).clickable { onClick() }) {
        Icon(icon, contentDescription = label, tint = if (selected) MaterialTheme.colorScheme.primary else Color.White, modifier = Modifier.size(28.dp))
        Text(label, color = Color.White, style = MaterialTheme.typography.labelSmall)
    }
}

@Composable
private fun ShutterButton(enabled: Boolean, onClick: () -> Unit) {
    Box(
        modifier = Modifier
            .size(76.dp)
            .clip(CircleShape)
            .border(3.dp, Color.White.copy(alpha = if (enabled) 1f else 0.4f), CircleShape)
            .background(Color.White.copy(alpha = if (enabled) 0.25f else 0.1f), CircleShape)
            .clickable(enabled = enabled) { onClick() },
        contentAlignment = Alignment.Center
    ) {
        Box(
            modifier = Modifier
                .size(56.dp)
                .clip(CircleShape)
                .background(if (enabled) Color.White else Color.White.copy(alpha = 0.5f), CircleShape)
        )
    }
}

@Composable
private fun CameraPermissionDenied(onRequest: () -> Unit, onOpenSettings: () -> Unit) {
    Surface(modifier = Modifier.fillMaxSize()) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .navigationBarsPadding()
                .padding(24.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(12.dp, Alignment.CenterVertically)
        ) {
            Icon(Icons.Filled.CameraAlt, contentDescription = null, modifier = Modifier.size(48.dp))
            Text("Camera permission required", style = MaterialTheme.typography.titleLarge)
            Text(
                "DocScan AI v2 needs the camera to scan documents.",
                style = MaterialTheme.typography.bodyMedium,
                textAlign = TextAlign.Center
            )
            Spacer(Modifier.height(4.dp))
            Button(onClick = onRequest) { Text("Grant camera access") }
            OutlinedButton(onClick = onOpenSettings) { Text("Open app settings") }
        }
    }
}

private fun openAppSettings(context: Context) {
    runCatching {
        context.startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", context.packageName, null)))
    }
}

private fun nextMode(mode: EnhancementMode): EnhancementMode = when (mode) {
    EnhancementMode.ORIGINAL -> EnhancementMode.ENHANCED
    EnhancementMode.ENHANCED -> EnhancementMode.BW
    EnhancementMode.BW -> EnhancementMode.UNCUT
    EnhancementMode.UNCUT -> EnhancementMode.ORIGINAL
}

private const val MAX_IMPORT_ITEMS = 20
private const val MAX_PENDING_CAPTURES = 12
private const val THUMB_TOAST_MS = 1200L
