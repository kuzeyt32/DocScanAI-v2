package com.docscanai.v2

import android.app.Application
import com.docscanai.v2.core.di.ServiceLocator
import com.docscanai.v2.core.util.CrashReporter
import com.docscanai.v2.core.util.Diag
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch

/** Application entry point for DocScan AI v2. */
class DocScanApplication : Application() {

    private val appScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    override fun onCreate() {
        super.onCreate()
        CrashReporter.install(this)
        Diag.init(this)
        if (Diag.diagnosticsEnabled) Diag.logEnvironmentHeader(this)
        Diag.log("App", "DocScan AI v2 onCreate | ${Diag.memString()}")

        ServiceLocator.init(this)
        ServiceLocator.ensureOpenCv()

        appScope.launch {
            runCatching {
                ServiceLocator.settingsRepository.neuralProcessingEnabled.collect { enabled ->
                    ServiceLocator.neuralProcessingEnabled = enabled
                    Diag.log("Settings", "neuralProcessingEnabled=$enabled")
                }
            }.onFailure { Diag.warn("Settings", "neuralProcessingEnabled mirror failed", it) }
        }
        appScope.launch {
            runCatching {
                ServiceLocator.settingsRepository.trainingVaultEnabled.collect { enabled ->
                    ServiceLocator.trainingVaultEnabled = BuildConfig.ALLOW_TRAINING_VAULT && enabled
                    Diag.log("Settings", "trainingVaultEnabled=${ServiceLocator.trainingVaultEnabled}")
                }
            }.onFailure { Diag.warn("Settings", "trainingVaultEnabled mirror failed", it) }
        }
        appScope.launch {
            runCatching {
                ServiceLocator.settingsRepository.alphaDiagnosticsEnabled.collect { enabled ->
                    Diag.setDiagnosticsEnabled(this@DocScanApplication, enabled)
                }
            }.onFailure { Diag.warn("Settings", "alphaDiagnosticsEnabled mirror failed", it) }
        }
        appScope.launch {
            runCatching {
                ServiceLocator.settingsRepository.stage2UseXnnpack.collect { enabled ->
                    if (ServiceLocator.stage2UseXnnpack != enabled) {
                        ServiceLocator.stage2UseXnnpack = enabled
                        ServiceLocator.reloadStage2Model()
                    }
                }
            }.onFailure { Diag.warn("Settings", "stage2UseXnnpack mirror failed", it) }
        }
    }

    @Suppress("DEPRECATION")
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= TRIM_MEMORY_UI_HIDDEN || level == TRIM_MEMORY_RUNNING_CRITICAL) {
            appScope.launch(Dispatchers.IO) {
                ServiceLocator.releaseHeavyModels()
            }
        }
    }
}
