package com.docscanai.v2.ui.screens.onboarding

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.CloudDownload
import androidx.compose.material.icons.filled.CloudOff
import androidx.compose.material.icons.filled.ErrorOutline
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.docscanai.v2.core.di.ServiceLocator
import com.docscanai.v2.models.ModelSpec
import com.docscanai.v2.models.ModelState
import com.docscanai.v2.models.ModelStatus
import kotlinx.coroutines.launch

/**
 * First-launch setup screen for DocScan AI v2.
 *
 * Dual-Head Live Student 256 + Stage-2 640 ONNX page detection is **bundled inside the APK** and ready offline out
 * of the box. Only **UVDoc 45x31 grid** (~31 MB) is offered as an optional one-time download for
 * curved book-page flattening.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModelDownloadScreen(
    onContinue: () -> Unit
) {
    val settings = ServiceLocator.settingsRepository
    val manager = ServiceLocator.modelDownloadManager
    val registry = ServiceLocator.modelRegistry
    val scope = rememberCoroutineScope()

    val relevantSpecs = remember(registry) { registry.downloadableSpecs }
    val statuses by manager.statuses.collectAsStateWithLifecycle()
    val online = rememberIsOnline()

    val stateKey = remember(statuses) { statuses.mapValues { it.value.state } }
    val available: Map<String, Boolean> by androidx.compose.runtime.produceState(
        initialValue = emptyMap(),
        key1 = stateKey
    ) {
        value = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
            relevantSpecs.associate { it.id to manager.isModelAvailable(it.id) }
        }
    }

    val overallProgress = remember(statuses, available) {
        if (relevantSpecs.isEmpty()) 1f
        else relevantSpecs.map { spec ->
            statuses[spec.id]?.progress ?: if (available[spec.id] == true) 1f else 0f
        }.average().toFloat().coerceIn(0f, 1f)
    }

    val anyFailed = relevantSpecs.any { statuses[it.id]?.state == ModelState.FAILED }
    val anyActive = relevantSpecs.any {
        val s = statuses[it.id]?.state
        s == ModelState.DOWNLOADING || s == ModelState.VERIFYING
    }
    val allReady = relevantSpecs.isNotEmpty() && relevantSpecs.all { available[it.id] == true }

    var navigated by remember { mutableStateOf(false) }

    LaunchedEffect(allReady) {
        if (allReady && !navigated) {
            navigated = true
            settings.setFirstLaunchCompleted(true)
            onContinue()
        }
    }

    fun startDownload() {
        manager.enqueueDownload(relevantSpecs.map { it.id }, replace = anyFailed)
    }

    fun skip() {
        if (navigated) return
        navigated = true
        manager.cancelDownload()
        scope.launch {
            runCatching { settings.setFirstLaunchCompleted(true) }
            onContinue()
        }
    }

    val totalBytes = remember(relevantSpecs) { relevantSpecs.sumOf { it.approxSizeBytes } }

    Scaffold(
        topBar = { TopAppBar(title = { Text("DocScan AI v2 Setup") }) }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .verticalScroll(rememberScrollState())
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Text(
                text = "Page detection is built in",
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold
            )
            Text(
                text = "Dual-Head Live Student 256 + Stage-2 640 (ONNX, Apache-2.0) are bundled directly " +
                    "inside the app and work 100% offline with no download needed. Optionally download " +
                    "the UVDoc 45x31 grid (~${formatSize(totalBytes)}) to enable curved book-page flattening.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            InfoCard(
                icon = { Icon(Icons.Filled.CheckCircle, contentDescription = null, tint = MaterialTheme.colorScheme.primary) },
                title = "Bundled: Dual-Head Live 256 + Stage-2 640",
                body = "Fast Apache-2.0 live detector + high-res capture refinement ready offline right now."
            )

            if (!online) {
                InfoCard(
                    icon = { Icon(Icons.Filled.CloudOff, contentDescription = null) },
                    title = "You're offline",
                    body = "You can start scanning immediately — only optional curved-page flattening needs a one-time download."
                )
            }

            if (anyActive || overallProgress > 0f && !allReady) {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text("Download progress", style = MaterialTheme.typography.labelLarge)
                        Text("${(overallProgress * 100).toInt()}%", style = MaterialTheme.typography.labelLarge)
                    }
                    LinearProgressIndicator(progress = { overallProgress }, modifier = Modifier.fillMaxWidth())
                }
            }

            relevantSpecs.forEach { spec ->
                ModelRow(
                    spec = spec,
                    status = statuses[spec.id],
                    available = available[spec.id] == true,
                    onRetry = { manager.enqueueDownload(listOf(spec.id), replace = true) }
                )
            }

            Button(
                onClick = { startDownload() },
                enabled = online && !anyActive && !allReady,
                modifier = Modifier.fillMaxWidth().height(52.dp)
            ) {
                Icon(Icons.Filled.CloudDownload, contentDescription = null)
                Spacer(Modifier.size(8.dp))
                Text(
                    if (anyFailed) "Retry UVDoc download (~${formatSize(totalBytes)})"
                    else "Download UVDoc flattening (~${formatSize(totalBytes)})"
                )
            }

            OutlinedButton(
                onClick = { skip() },
                modifier = Modifier.fillMaxWidth().height(52.dp)
            ) {
                Text("Start scanning now (Skip UVDoc)")
            }
        }
    }
}

@Composable
private fun ModelRow(
    spec: ModelSpec,
    status: ModelStatus?,
    available: Boolean,
    onRetry: () -> Unit
) {
    val isError = status?.state == ModelState.FAILED
    val isReady = available || status?.state == ModelState.READY
    val active = status?.state == ModelState.DOWNLOADING || status?.state == ModelState.VERIFYING

    Card(modifier = Modifier.fillMaxWidth(), colors = CardDefaults.cardColors()) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Icon(
                    imageVector = when {
                        isReady -> Icons.Filled.CheckCircle
                        isError -> Icons.Filled.ErrorOutline
                        else -> Icons.Filled.CloudDownload
                    },
                    contentDescription = null,
                    tint = when {
                        isReady -> MaterialTheme.colorScheme.primary
                        isError -> MaterialTheme.colorScheme.error
                        else -> MaterialTheme.colorScheme.onSurfaceVariant
                    }
                )
                Column(modifier = Modifier.weight(1f)) {
                    Text("Curved-page flattening", style = MaterialTheme.typography.titleMedium)
                    Text(
                        "UVDoc 45x31 grid (single-remap dewarp)",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
                Text(formatSize(spec.approxSizeBytes), style = MaterialTheme.typography.labelMedium)
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = when {
                        isReady -> "Ready"
                        status?.state == ModelState.DOWNLOADING && status.error != null -> "Retrying… (${status.error})"
                        status?.state == ModelState.DOWNLOADING -> "Downloading…"
                        status?.state == ModelState.VERIFYING -> "Verifying…"
                        isError -> "Download failed"
                        else -> "Optional — not downloaded"
                    },
                    style = MaterialTheme.typography.labelLarge
                )
                if (isError || (status?.state == ModelState.DOWNLOADING && status.error != null)) {
                    TextButton(onClick = onRetry) { Text("Retry") }
                }
            }
            if (active) {
                LinearProgressIndicator(progress = { status?.progress ?: 0f }, modifier = Modifier.fillMaxWidth())
            }
            if (isError && !status?.error.isNullOrBlank()) {
                Text(status!!.error!!, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
            }
        }
    }
}

@Composable
private fun InfoCard(icon: @Composable () -> Unit, title: String, body: String) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
    ) {
        Row(modifier = Modifier.padding(16.dp), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Box(modifier = Modifier.size(24.dp), contentAlignment = Alignment.Center) { icon() }
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(title, style = MaterialTheme.typography.titleSmall)
                Text(body, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}

private fun formatSize(bytes: Long): String =
    String.format(java.util.Locale.US, "%.0f MB", bytes / (1024.0 * 1024.0))

@Composable
private fun rememberIsOnline(): Boolean {
    val context = LocalContext.current
    var online by remember { mutableStateOf(isOnlineNow(context)) }
    DisposableEffect(context) {
        val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
        if (cm == null) {
            onDispose { }
        } else {
            val callback = object : ConnectivityManager.NetworkCallback() {
                override fun onAvailable(network: Network) { online = true }
                override fun onLost(network: Network) { online = isOnlineNow(context) }
            }
            runCatching {
                cm.registerNetworkCallback(
                    NetworkRequest.Builder().addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET).build(),
                    callback
                )
            }
            onDispose { runCatching { cm.unregisterNetworkCallback(callback) } }
        }
    }
    return online
}

private fun isOnlineNow(context: Context): Boolean {
    val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager ?: return true
    val network = cm.activeNetwork ?: return false
    val caps = cm.getNetworkCapabilities(network) ?: return false
    return caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
}
