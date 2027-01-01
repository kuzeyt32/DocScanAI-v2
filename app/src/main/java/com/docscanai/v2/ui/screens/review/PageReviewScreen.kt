package com.docscanai.v2.ui.screens.review

import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.RotateRight
import androidx.compose.material.icons.filled.ArrowDownward
import androidx.compose.material.icons.filled.ArrowUpward
import androidx.compose.material.icons.filled.AutoFixHigh
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.DeleteSweep
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import coil.compose.AsyncImage
import com.docscanai.v2.data.EnhancementMode
import com.docscanai.v2.data.ScannedPage
import com.docscanai.v2.ui.session.ScanSessionViewModel
import java.io.File

/**
 * Grid/list of captured pages backed by the shared [ScanSessionViewModel] (TECHNICAL_SPEC.md §6.1).
 *
 * Features: page count, a session-wide enhancement-mode selector, per-page thumbnails (honouring
 * [ScannedPage.rotationDegrees]), reorder via move up/down (using
 * [ScanSessionViewModel.reorderPages]), rotate, delete, open Edit, plus "Add pages" (back to Camera)
 * and "Export PDF" actions.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PageReviewScreen(
    viewModel: ScanSessionViewModel,
    // Tapping a page (or its thumbnail) opens the full-screen zoomable viewer (SUBTASK F).
    onOpenPage: (String) -> Unit,
    onEditPage: (String) -> Unit,
    onExport: () -> Unit,
    onAddMore: () -> Unit
) {
    val document by viewModel.document.collectAsStateWithLifecycle()
    val pendingCount by viewModel.pendingCount.collectAsStateWithLifecycle()
    var pendingDeleteId by remember { mutableStateOf<String?>(null) }
    var confirmDeleteAll by remember { mutableStateOf(false) }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Review") },
                navigationIcon = {
                    IconButton(onClick = onAddMore) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back to camera")
                    }
                },
                actions = {
                    if (document.pages.isNotEmpty()) {
                        TextButton(
                            enabled = pendingCount == 0,
                            onClick = { confirmDeleteAll = true },
                            colors = ButtonDefaults.textButtonColors(
                                contentColor = MaterialTheme.colorScheme.error
                            )
                        ) {
                            Icon(
                                Icons.Filled.DeleteSweep,
                                contentDescription = null,
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(Modifier.width(4.dp))
                            Text("Delete all")
                        }
                    }
                }
            )
        }
    ) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(horizontal = 16.dp)) {
            Text(
                text = if (pendingCount > 0) {
                    "${document.pageCount} saved  •  Processing $pendingCount…"
                } else if (document.pageCount == 1) {
                    "1 page captured"
                } else {
                    "${document.pageCount} pages captured"
                },
                style = MaterialTheme.typography.labelLarge,
                color = MaterialTheme.colorScheme.primary,
                modifier = Modifier.padding(vertical = 8.dp)
            )

            // Session-wide enhancement mode — applies to newly captured pages and to pages that are
            // re-enhanced from the Edit screen (TECHNICAL_SPEC.md §6.1).
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.fillMaxWidth().padding(bottom = 8.dp)
            ) {
                Icon(
                    imageVector = Icons.Filled.AutoFixHigh,
                    contentDescription = null,
                    modifier = Modifier.size(20.dp),
                    tint = MaterialTheme.colorScheme.primary
                )
                Text("Enhance:", style = MaterialTheme.typography.bodyMedium)
                Row(
                    modifier = Modifier.weight(1f).horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    EnhancementMode.entries.forEach { mode ->
                        FilterChip(
                            selected = document.enhancementMode == mode,
                            onClick = { viewModel.setEnhancementMode(mode) },
                            label = { Text(mode.label) }
                        )
                    }
                }
            }

            if (document.pages.isEmpty()) {
                Box(modifier = Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                    if (pendingCount > 0) {
                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            androidx.compose.material3.CircularProgressIndicator()
                            Text(
                                text = "Processing captured page…",
                                style = MaterialTheme.typography.bodyMedium,
                                textAlign = TextAlign.Center
                            )
                        }
                    } else {
                        Text(
                            text = "No pages captured yet.\nReturn to the camera to scan a document.",
                            style = MaterialTheme.typography.bodyMedium,
                            textAlign = TextAlign.Center
                        )
                    }
                }
            } else {
                LazyColumn(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    itemsIndexed(document.pages, key = { _, page -> page.id }) { index, page ->
                        ReviewPageRow(
                            page = page,
                            index = index,
                            count = document.pages.size,
                            onOpen = { onOpenPage(page.id) },
                            onMoveUp = { movePage(viewModel, document.pages, index, -1) },
                            onMoveDown = { movePage(viewModel, document.pages, index, +1) },
                            onRotate = { viewModel.rotatePage(page.id, 90) },
                            onEdit = { onEditPage(page.id) },
                            onDelete = { pendingDeleteId = page.id }
                        )
                    }
                }
            }

            Spacer(Modifier.padding(top = 8.dp))
            Row(
                modifier = Modifier.fillMaxWidth().padding(vertical = 12.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                OutlinedButton(onClick = onAddMore, modifier = Modifier.weight(1f)) {
                    Text("Add pages")
                }
                Button(
                    onClick = onExport,
                    enabled = document.pages.isNotEmpty() && pendingCount == 0,
                    modifier = Modifier.weight(1f)
                ) {
                    Text(if (pendingCount > 0) "Processing…" else "Export PDF")
                }
            }
        }
    }

    pendingDeleteId?.let { id ->
        AlertDialog(
            onDismissRequest = { pendingDeleteId = null },
            title = { Text("Delete page?") },
            text = { Text("This page will be removed from the current scan.") },
            confirmButton = {
                TextButton(onClick = {
                    viewModel.removePage(id)
                    pendingDeleteId = null
                }) { Text("Delete") }
            },
            dismissButton = {
                TextButton(onClick = { pendingDeleteId = null }) { Text("Cancel") }
            }
        )
    }

    if (confirmDeleteAll && document.pages.isNotEmpty()) {
        AlertDialog(
            onDismissRequest = { confirmDeleteAll = false },
            title = { Text("Delete all pages?") },
            text = {
                Text(
                    if (document.pageCount == 1) "Remove the captured page from the current scan?"
                    else "Remove all ${document.pageCount} pages from the current scan?"
                )
            },
            confirmButton = {
                TextButton(
                    colors = ButtonDefaults.textButtonColors(
                        contentColor = MaterialTheme.colorScheme.error
                    ),
                    onClick = {
                        confirmDeleteAll = false
                        pendingDeleteId = null
                        viewModel.clear()
                    }
                ) { Text("Delete all") }
            },
            dismissButton = {
                TextButton(onClick = { confirmDeleteAll = false }) { Text("Cancel") }
            }
        )
    }
}

@Composable
private fun ReviewPageRow(
    page: ScannedPage,
    index: Int,
    count: Int,
    onOpen: () -> Unit,
    onMoveUp: () -> Unit,
    onMoveDown: () -> Unit,
    onRotate: () -> Unit,
    onEdit: () -> Unit,
    onDelete: () -> Unit
) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            AsyncImage(
                model = File(page.thumbnailFile ?: page.imageFile),
                contentDescription = "Page ${index + 1}",
                contentScale = ContentScale.Fit,
                modifier = Modifier
                    .size(64.dp)
                    .clip(RoundedCornerShape(6.dp))
                    .rotate(page.rotationDegrees.toFloat())
                    .clickable { onOpen() } // tap to view full-screen before exporting
            )
            Spacer(Modifier.width(12.dp))
            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text("Page ${index + 1}", style = MaterialTheme.typography.bodyLarge)
                val subtitle = buildString {
                    append(page.enhancement.mode.label)
                    if (page.rotationDegrees != 0) append(" • ${page.rotationDegrees}°")
                }
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(2.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    IconButton(onClick = onMoveUp, enabled = index > 0, modifier = Modifier.size(36.dp)) {
                        Icon(Icons.Filled.ArrowUpward, contentDescription = "Move up", modifier = Modifier.size(20.dp))
                    }
                    IconButton(onClick = onMoveDown, enabled = index < count - 1, modifier = Modifier.size(36.dp)) {
                        Icon(Icons.Filled.ArrowDownward, contentDescription = "Move down", modifier = Modifier.size(20.dp))
                    }
                    IconButton(onClick = onRotate, modifier = Modifier.size(36.dp)) {
                        Icon(Icons.AutoMirrored.Filled.RotateRight, contentDescription = "Rotate", modifier = Modifier.size(20.dp))
                    }
                    IconButton(onClick = onEdit, modifier = Modifier.size(36.dp)) {
                        Icon(Icons.Filled.Edit, contentDescription = "Edit page", modifier = Modifier.size(20.dp))
                    }
                    IconButton(onClick = onDelete, modifier = Modifier.size(36.dp)) {
                        Icon(Icons.Filled.Delete, contentDescription = "Delete page", modifier = Modifier.size(20.dp))
                    }
                }
            }
        }
    }
}

/** Swaps the page at [index] with its neighbour [delta] positions away and persists the new order. */
private fun movePage(
    viewModel: ScanSessionViewModel,
    pages: List<ScannedPage>,
    index: Int,
    delta: Int
) {
    val target = index + delta
    if (target !in pages.indices) return
    val ids = pages.map { it.id }.toMutableList()
    val tmp = ids[index]
    ids[index] = ids[target]
    ids[target] = tmp
    viewModel.reorderPages(ids)
}
