package com.docscanai.v2.ui.screens.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.docscanai.v2.BuildConfig
import com.docscanai.v2.core.di.ServiceLocator
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.PageSize
import com.docscanai.v2.data.TrainingVault
import com.docscanai.v2.models.ModelRegistry
import com.docscanai.v2.models.ModelState
import java.io.File
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val repo = ServiceLocator.settingsRepository

    val autoCapture by repo.autoCaptureEnabled.collectAsStateWithLifecycle(initialValue = true)
    val aiEnabled by repo.neuralProcessingEnabled.collectAsStateWithLifecycle(initialValue = true)
    val exportPageSize by repo.exportPageSize.collectAsStateWithLifecycle(initialValue = PageSize.A4)
    val alphaDiag by repo.alphaDiagnosticsEnabled.collectAsStateWithLifecycle(initialValue = false)
    val stage2Xnnpack by repo.stage2UseXnnpack.collectAsStateWithLifecycle(initialValue = ServiceLocator.stage2UseXnnpack)
    val vaultEnabled by repo.trainingVaultEnabled.collectAsStateWithLifecycle(initialValue = ServiceLocator.trainingVaultEnabled)
    val modelStatuses by ServiceLocator.modelDownloadManager.statuses.collectAsStateWithLifecycle()
    val uvDocStatus = modelStatuses[ModelRegistry.ID_M2_DEWARP_GRID]
    var uvDocAvailable by remember { mutableStateOf(true) }
    LaunchedEffect(uvDocStatus?.state) {
        uvDocAvailable = withContext(Dispatchers.IO) {
            ServiceLocator.modelDownloadManager.isModelAvailable(ModelRegistry.ID_M2_DEWARP_GRID)
        }
    }

    var vaultCount by remember { mutableIntStateOf(0) }
    var vaultBytes by remember { mutableLongStateOf(0L) }
    var logBytes by remember { mutableLongStateOf(0L) }

    suspend fun refreshStorage() {
        val (count, vBytes, lBytes) = withContext(Dispatchers.IO) {
            val vDir = context.getExternalFilesDir(TrainingVault.VAULT_DIR_NAME)
                ?: File(context.filesDir, TrainingVault.VAULT_DIR_NAME)
            val files = vDir.listFiles()?.filter { it.isFile } ?: emptyList()
            Triple(
                files.count { it.name.endsWith(".jpg") },
                files.sumOf { it.length() },
                Diag.logSizeBytes()
            )
        }
        vaultCount = count
        vaultBytes = vBytes
        logBytes = lBytes
    }

    LaunchedEffect(Unit) { refreshStorage() }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Settings") },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back")
                    }
                }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .verticalScroll(rememberScrollState())
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Text("Scanning & Export", style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)

            ToggleRow(
                title = "Auto-capture",
                subtitle = "Automatically capture when all 4 corners hold steady.",
                checked = autoCapture,
                onCheckedChange = { next ->
                    scope.launch { runCatching { repo.setAutoCaptureEnabled(next) } }
                }
            )

            ToggleRow(
                title = "AI page detection & dewarp",
                subtitle = "Use on-device neural models for edge detection and page flattening.",
                checked = aiEnabled,
                onCheckedChange = { next ->
                    ServiceLocator.neuralProcessingEnabled = next
                    scope.launch { runCatching { repo.setNeuralProcessingEnabled(next) } }
                }
            )

            if (!uvDocAvailable) {
                val downloading = uvDocStatus?.state == ModelState.DOWNLOADING || uvDocStatus?.state == ModelState.VERIFYING
                OutlinedButton(
                    onClick = {
                        ServiceLocator.modelDownloadManager.enqueueDownload(
                            listOf(ModelRegistry.ID_M2_DEWARP_GRID),
                            replace = true
                        )
                    },
                    enabled = !downloading,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text(if (downloading) "Downloading book dewarp model…" else "Download book dewarp model (~31 MB)")
                }
            }

            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Default PDF page size", style = MaterialTheme.typography.titleSmall)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf(
                        PageSize.A4 to "A4",
                        PageSize.LETTER to "Letter",
                        PageSize.AUTO to "Fit"
                    ).forEach { (size, label) ->
                        FilterChip(
                            selected = exportPageSize == size,
                            onClick = { scope.launch { runCatching { repo.setExportPageSize(size) } } },
                            label = { Text(label) }
                        )
                    }
                }
            }

            if (BuildConfig.ALLOW_TRAINING_VAULT) {
                HorizontalDivider()
                Text("Alpha & Diagnostics", style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)

                ToggleRow(
                    title = "Alpha Diagnostics Mode",
                    subtitle = "Logs per-stage timings (Detect/Warp/Enhance/Store), memory, live HUD, and auto-enables Training Vault.",
                    checked = alphaDiag,
                    onCheckedChange = { next ->
                        Diag.setDiagnosticsEnabled(context, next)
                        if (next) ServiceLocator.trainingVaultEnabled = true
                        scope.launch {
                            runCatching { repo.setAlphaDiagnosticsEnabled(next) }
                        }
                    }
                )

                ToggleRow(
                    title = "Stage-2 XNNPACK (A/B test)",
                    subtitle = "Off = plain CPU EP (recommended for ConvNeXt). Toggle to benchmark against XNNPACK on next capture.",
                    checked = stage2Xnnpack,
                    onCheckedChange = { next ->
                        scope.launch {
                            withContext(NonCancellable) {
                                runCatching { repo.setStage2UseXnnpack(next) }
                            }
                        }
                    }
                )

                ToggleRow(
                    title = "Training Vault (independent)",
                    subtitle = "Saves raw photos & crop telemetry to external app storage (works even with Diagnostics Off).",
                    checked = vaultEnabled,
                    onCheckedChange = { next ->
                        ServiceLocator.trainingVaultEnabled = next
                        scope.launch { runCatching { repo.setTrainingVaultEnabled(next) } }
                    }
                )

                Card(
                    modifier = Modifier.fillMaxWidth(),
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Text(
                            text = "Training Vault: $vaultCount photos (${formatBytes(vaultBytes)})",
                            style = MaterialTheme.typography.bodyMedium
                        )
                        Text(
                            text = "Diagnostic logs: ${formatBytes(logBytes)}",
                            style = MaterialTheme.typography.bodyMedium
                        )
                        Spacer(Modifier.height(4.dp))
                        OutlinedButton(
                            onClick = {
                                Diag.clearLogs {
                                    scope.launch { refreshStorage() }
                                }
                            }
                        ) {
                            Text("Clear diagnostic logs")
                        }
                    }
                }
            }

            HorizontalDivider()
            Text(
                text = "DocScan AI v2 • v${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
    }
}

@Composable
private fun ToggleRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 12.dp)) {
            Text(title, style = MaterialTheme.typography.titleSmall)
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}

private fun formatBytes(bytes: Long): String {
    if (bytes < 1024L) return "$bytes B"
    val kb = bytes / 1024.0
    if (kb < 1024.0) return String.format(Locale.US, "%.1f KB", kb)
    return String.format(Locale.US, "%.2f MB", kb / 1024.0)
}
