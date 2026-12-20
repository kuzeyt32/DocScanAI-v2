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
    }
}
