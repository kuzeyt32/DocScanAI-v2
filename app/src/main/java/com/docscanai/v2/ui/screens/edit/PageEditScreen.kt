package com.docscanai.v2.ui.screens.edit

import android.graphics.BitmapFactory
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.RotateLeft
import androidx.compose.material.icons.automirrored.filled.RotateRight
import androidx.compose.material.icons.filled.Crop
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathOperation
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.layout
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import coil.compose.AsyncImage
import com.docscanai.v2.capture.PreviewFrameMapping
import com.docscanai.v2.core.util.BitmapUtils
import com.docscanai.v2.data.EnhancementMode
import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import com.docscanai.v2.detection.QuadGeometry
import com.docscanai.v2.ui.session.ScanSessionViewModel
import java.io.File
import kotlin.math.hypot
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Single-page edit screen with Before/After toggle, non-destructive rotation, enhancement mode
 * switching, and **interactive 4-corner manual drag re-crop**.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PageEditScreen(
    pageId: String,
    viewModel: ScanSessionViewModel,
    onDone: () -> Unit
) {
    val document by viewModel.document.collectAsStateWithLifecycle()
    val page = document.pages.firstOrNull { it.id == pageId }
    val scope = rememberCoroutineScope()

    var showProcessed by rememberSaveable { mutableStateOf(true) }
    var adjustCorners by rememberSaveable { mutableStateOf(false) }
    var busy by remember { mutableStateOf(false) }
    var confirmDelete by remember { mutableStateOf(false) }
    var cropError by remember { mutableStateOf<String?>(null) }

    val rawPath = page?.rawFile ?: page?.imageFile
    var rawSize by remember(rawPath) { mutableStateOf<Pair<Int, Int>?>(null) }
    LaunchedEffect(rawPath) {
        rawSize = if (rawPath != null) {
            withContext(Dispatchers.IO) { BitmapUtils.uprightImageDimensions(rawPath) }
        } else {
            null
        }
    }

    var draftCorners by remember(pageId, page?.corners, page?.rawFile, rawSize) {
        val size = rawSize
        val initial = if (size != null) {
            val (rw, rh) = size
            val savedCorners = if (page?.rawFile != null) page.corners else null
            val maxX = rw.toFloat()
            val maxY = rh.toFloat()
            val clampedSaved = savedCorners?.let { q ->
                Quad(
                    topLeft = Point(q.topLeft.x.coerceIn(0f, maxX), q.topLeft.y.coerceIn(0f, maxY)),
                    topRight = Point(q.topRight.x.coerceIn(0f, maxX), q.topRight.y.coerceIn(0f, maxY)),
                    bottomRight = Point(q.bottomRight.x.coerceIn(0f, maxX), q.bottomRight.y.coerceIn(0f, maxY)),
                    bottomLeft = Point(q.bottomLeft.x.coerceIn(0f, maxX), q.bottomLeft.y.coerceIn(0f, maxY))
                )
            }
            clampedSaved ?: Quad(
                topLeft = Point(rw * 0.05f, rh * 0.05f),
                topRight = Point(rw * 0.95f, rh * 0.05f),
                bottomRight = Point(rw * 0.95f, rh * 0.95f),
                bottomLeft = Point(rw * 0.05f, rh * 0.95f)
            )
        } else {
            null
        }
        mutableStateOf(
            initial?.let { listOf(it.topLeft, it.topRight, it.bottomRight, it.bottomLeft) } ?: emptyList()
        )
    }

    androidx.activity.compose.BackHandler(enabled = busy) {}

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(if (adjustCorners) "Adjust corners" else "Edit page") },
                navigationIcon = {
                    IconButton(onClick = onDone, enabled = !busy) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Done")
                    }
                }
            )
        }
    ) { padding ->
        if (page == null) {
            Column(
                modifier = Modifier.fillMaxSize().padding(padding).padding(24.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp, Alignment.CenterVertically)
            ) {
                Text("Page not found", style = MaterialTheme.typography.titleLarge)
                Button(onClick = onDone) { Text("Back to review") }
            }
            return@Scaffold
        }

        Column(
            modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Card(modifier = Modifier.fillMaxWidth().weight(1f)) {
                val loadedSize = rawSize
                if (adjustCorners && rawPath != null) {
                    if (loadedSize == null || draftCorners.size != 4) {
                        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                            CircularProgressIndicator()
                        }
                    } else {
                        CornerCropEditor(
                            rawPath = rawPath,
                            rawWidth = loadedSize.first,
                            rawHeight = loadedSize.second,
                            corners = draftCorners,
                            onCornerMoved = { idx, newPt ->
                                cropError = null
                                draftCorners = draftCorners.toMutableList().also { it[idx] = newPt }
                            },
                            modifier = Modifier.fillMaxSize().padding(8.dp)
                        )
                    }
                } else {
                    Box(modifier = Modifier.fillMaxSize().padding(8.dp), contentAlignment = Alignment.Center) {
                        val previewPath = if (showProcessed) page.imageFile else (page.rawFile ?: page.imageFile)
                        val rot = ((page.rotationDegrees % 360) + 360) % 360
                        AsyncImage(
                            model = File(previewPath),
                            contentDescription = "Page preview",
                            contentScale = ContentScale.Fit,
                            modifier = Modifier
                                .fillMaxSize()
                                .layout { measurable, constraints ->
                                    val swap = rot == 90 || rot == 270
                                    val childConstraints = if (swap) {
                                        Constraints(
                                            minWidth = 0,
                                            maxWidth = constraints.maxHeight,
                                            minHeight = 0,
                                            maxHeight = constraints.maxWidth
                                        )
                                    } else {
                                        constraints
                                    }
                                    val placeable = measurable.measure(childConstraints)
                                    val layoutW = if (swap) placeable.height else placeable.width
                                    val layoutH = if (swap) placeable.width else placeable.height
                                    layout(layoutW, layoutH) {
                                        placeable.placeWithLayer(
                                            x = (layoutW - placeable.width) / 2,
                                            y = (layoutH - placeable.height) / 2
                                        ) {
                                            rotationZ = rot.toFloat()
                                        }
                                    }
                                }
                        )
                    }
                }
            }

            if (cropError != null) {
                Text(
                    text = cropError!!,
                    color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.bodySmall,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.fillMaxWidth()
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                FilterChip(
                    selected = !adjustCorners && showProcessed,
                    enabled = !busy,
                    onClick = { adjustCorners = false; showProcessed = true; cropError = null },
                    label = { Text("After") }
                )
                FilterChip(
                    selected = !adjustCorners && !showProcessed,
                    enabled = !busy,
                    onClick = { adjustCorners = false; showProcessed = false; cropError = null },
                    label = { Text("Before") }
                )
                FilterChip(
                    selected = adjustCorners,
                    enabled = !busy,
                    onClick = { adjustCorners = !adjustCorners; cropError = null },
                    leadingIcon = { Icon(Icons.Filled.Crop, contentDescription = null) },
                    label = { Text("Crop") }
                )
            }

            if (adjustCorners) {
                val loadedSize = rawSize
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                    OutlinedButton(
                        enabled = !busy && loadedSize != null,
                        onClick = {
                            val size = loadedSize ?: return@OutlinedButton
                            val rw = size.first.toFloat()
                            val rh = size.second.toFloat()
                            cropError = null
                            draftCorners = listOf(
                                Point(0f, 0f),
                                Point(rw, 0f),
                                Point(rw, rh),
                                Point(0f, rh)
                            )
                        },
                        modifier = Modifier.weight(1f)
                    ) { Text("Full") }

                    OutlinedButton(
                        enabled = !busy,
                        onClick = {
                            busy = true
                            cropError = null
                            scope.launch {
                                try {
                                    val updated = viewModel.reEnhance(pageId, redetect = true)
                                    if (updated != null) {
                                        adjustCorners = false
                                        showProcessed = true
                                    } else {
                                        cropError = "Auto-detect failed."
                                    }
                                } finally {
                                    busy = false
                                }
                            }
                        },
                        modifier = Modifier.weight(1f)
                    ) { Text("Auto") }

                    Button(
                        enabled = !busy && draftCorners.size == 4,
                        onClick = {
                            val ordered = QuadGeometry.orderQuadCw(
                                Array(4) { i ->
                                    QuadGeometry.Vec2(
                                        draftCorners[i].x.toDouble(),
                                        draftCorners[i].y.toDouble()
                                    )
                                }
                            )
                            if (!QuadGeometry.isConvexQuad(ordered)) {
                                cropError = "Corners must form a convex quadrilateral."
                                return@Button
                            }
                            val sz = rawSize
                            if (sz != null && QuadGeometry.polygonArea(ordered) < 0.02 * sz.first.toDouble() * sz.second.toDouble()) {
                                cropError = "Selected area is too small."
                                return@Button
                            }
                            val q = Quad(
                                topLeft = Point(ordered[0].x.toFloat(), ordered[0].y.toFloat()),
                                topRight = Point(ordered[1].x.toFloat(), ordered[1].y.toFloat()),
                                bottomRight = Point(ordered[2].x.toFloat(), ordered[2].y.toFloat()),
                                bottomLeft = Point(ordered[3].x.toFloat(), ordered[3].y.toFloat())
                            )
                            busy = true
                            cropError = null
                            scope.launch {
                                try {
                                    val updated = viewModel.reCropWithCorners(pageId, q)
                                    if (updated != null) {
                                        adjustCorners = false
                                        showProcessed = true
                                    } else {
                                        cropError = "Re-crop failed."
                                    }
                                } finally {
                                    busy = false
                                }
                            }
                        },
                        modifier = Modifier.weight(1f)
                    ) { Text("Apply") }
                }
                if (busy) LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            } else {
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.fillMaxWidth()) {
                    OutlinedButton(
                        enabled = !busy,
                        onClick = { viewModel.rotatePage(pageId, -90) },
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.AutoMirrored.Filled.RotateLeft, contentDescription = null)
                        Spacer(Modifier.width(8.dp))
                        Text("Rotate left")
                    }
                    OutlinedButton(
                        enabled = !busy,
                        onClick = { viewModel.rotatePage(pageId, 90) },
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.AutoMirrored.Filled.RotateRight, contentDescription = null)
                        Spacer(Modifier.width(8.dp))
                        Text("Rotate right")
                    }
                }

                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Mode", style = MaterialTheme.typography.titleSmall)
                    Row(
                        modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        EnhancementMode.entries.forEach { mode ->
                            FilterChip(
                                selected = page.enhancement.mode == mode,
                                enabled = !busy,
                                onClick = {
                                    if (page.enhancement.mode == mode) return@FilterChip
                                    busy = true
                                    cropError = null
                                    scope.launch {
                                        try {
                                            val updated = viewModel.setPageEnhancementMode(pageId, mode)
                                            if (updated != null) {
                                                showProcessed = true
                                            } else {
                                                cropError = "Mode change failed."
                                            }
                                        } finally {
                                            busy = false
                                        }
                                    }
                                },
                                label = { Text(mode.label) }
                            )
                        }
                    }
                    if (busy) LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                }

                OutlinedButton(
                    enabled = !busy,
                    onClick = { confirmDelete = true },
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Icon(Icons.Filled.Delete, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text("Delete page")
                }
            }
        }
    }

    if (confirmDelete && page != null) {
        AlertDialog(
            onDismissRequest = { confirmDelete = false },
            title = { Text("Delete page?") },
            text = { Text("This page will be removed from the document.") },
            confirmButton = {
                TextButton(onClick = {
                    confirmDelete = false
                    viewModel.removePage(pageId)
                    onDone()
                }) { Text("Delete") }
            },
            dismissButton = {
                TextButton(onClick = { confirmDelete = false }) { Text("Cancel") }
            }
        )
    }
}

@Composable
private fun CornerCropEditor(
    rawPath: String,
    rawWidth: Int,
    rawHeight: Int,
    corners: List<Point>,
    onCornerMoved: (Int, Point) -> Unit,
    modifier: Modifier = Modifier
) {
    val density = LocalDensity.current
    val touchRadiusPx = with(density) { 52.dp.toPx() }
    val handleRadiusPx = with(density) { 14.dp.toPx() }
    val innerDotPx = with(density) { 6.dp.toPx() }

    BoxWithConstraints(modifier = modifier, contentAlignment = Alignment.Center) {
        val boxW = with(density) { maxWidth.toPx() }.coerceAtLeast(1f)
        val boxH = with(density) { maxHeight.toPx() }.coerceAtLeast(1f)
        val rawAspect = rawWidth.toFloat() / rawHeight.toFloat().coerceAtLeast(1f)
        val fit = PreviewFrameMapping.fitCenter(boxW, boxH, rawAspect)

        var activeIndex by remember { mutableIntStateOf(-1) }
        val latestCorners by rememberUpdatedState(corners)

        fun toCanvas(p: Point): Offset = Offset(
            fit.left + (p.x / rawWidth.toFloat().coerceAtLeast(1f)) * fit.width,
            fit.top + (p.y / rawHeight.toFloat().coerceAtLeast(1f)) * fit.height
        )

        fun toImage(o: Offset): Point = Point(
            (((o.x - fit.left) / fit.width.coerceAtLeast(1f)) * rawWidth).coerceIn(0f, rawWidth.toFloat()),
            (((o.y - fit.top) / fit.height.coerceAtLeast(1f)) * rawHeight).coerceIn(0f, rawHeight.toFloat())
        )

        AsyncImage(
            model = File(rawPath),
            contentDescription = "Raw photo for corner crop",
            contentScale = ContentScale.Fit,
            modifier = Modifier.fillMaxSize()
        )

        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(rawWidth, rawHeight, fit) {
                    detectDragGestures(
                        onDragStart = { start ->
                            var bestIdx = -1
                            var bestDist = touchRadiusPx
                            latestCorners.forEachIndexed { idx, p ->
                                val c = toCanvas(p)
                                val d = hypot((start.x - c.x).toDouble(), (start.y - c.y).toDouble()).toFloat()
                                if (d < bestDist) {
                                    bestDist = d
                                    bestIdx = idx
                                }
                            }
                            activeIndex = bestIdx
                        },
                        onDragEnd = { activeIndex = -1 },
                        onDragCancel = { activeIndex = -1 },
                        onDrag = { change, dragAmount ->
                            if (activeIndex in 0..3) {
                                change.consume()
                                val cur = toCanvas(latestCorners[activeIndex])
                                val next = Offset(
                                    (cur.x + dragAmount.x).coerceIn(fit.left, fit.left + fit.width),
                                    (cur.y + dragAmount.y).coerceIn(fit.top, fit.top + fit.height)
                                )
                                onCornerMoved(activeIndex, toImage(next))
                            }
                        }
                    )
                }
        ) {
            val pts = corners.map(::toCanvas)
            if (pts.size == 4) {
                val quadPath = Path().apply {
                    moveTo(pts[0].x, pts[0].y)
                    lineTo(pts[1].x, pts[1].y)
                    lineTo(pts[2].x, pts[2].y)
                    lineTo(pts[3].x, pts[3].y)
                    close()
                }
                val imageRectPath = Path().apply {
                    addRect(Rect(fit.left, fit.top, fit.left + fit.width, fit.top + fit.height))
                }
                val scrimPath = Path().apply {
                    op(imageRectPath, quadPath, PathOperation.Difference)
                }
                drawPath(scrimPath, color = Color.Black.copy(alpha = 0.45f))
                drawPath(quadPath, color = Color(0xFF00E5FF), style = Stroke(width = 6f))
                pts.forEachIndexed { idx, center ->
                    val fill = if (idx == activeIndex) Color(0xFF66E08A) else Color(0xFF00E5FF)
                    drawCircle(color = fill, radius = handleRadiusPx, center = center)
                    drawCircle(color = Color.White, radius = innerDotPx, center = center)
                }
            }
        }
    }
}
