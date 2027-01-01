package com.docscanai.v2.data

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.core.handlers.ReplaceFileCorruptionHandler
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.docscanai.v2.core.util.Diag
import java.io.IOException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.map

private val Context.docScanV2DataStore: DataStore<Preferences> by preferencesDataStore(
    name = "docscan_v2_settings",
    corruptionHandler = ReplaceFileCorruptionHandler { emptyPreferences() }
)

/** DataStore-backed settings for DocScan AI v2. */
class SettingsRepository(private val context: Context) {

    private object Keys {
        val FIRST_LAUNCH_COMPLETED = booleanPreferencesKey("first_launch_completed")
        val ENHANCEMENT_MODE = stringPreferencesKey("enhancement_mode")
        val AUTO_CAPTURE_ENABLED = booleanPreferencesKey("auto_capture_enabled")
        val NEURAL_PROCESSING_ENABLED = booleanPreferencesKey("neural_processing_enabled")
        val TRAINING_VAULT_ENABLED = booleanPreferencesKey("training_vault_enabled")
        val ALPHA_DIAGNOSTICS_ENABLED = booleanPreferencesKey("alpha_diagnostics_enabled")
        val STAGE2_USE_XNNPACK = booleanPreferencesKey("stage2_use_xnnpack")
        val EXPORT_PAGE_SIZE = stringPreferencesKey("export_page_size")
    }

    private val prefsFlow: Flow<Preferences> = context.docScanV2DataStore.data.catch { e ->
        if (e is IOException) emit(emptyPreferences()) else throw e
    }

    val firstLaunchCompleted: Flow<Boolean> =
        prefsFlow.map { it[Keys.FIRST_LAUNCH_COMPLETED] ?: false }

    val enhancementMode: Flow<EnhancementMode> =
        prefsFlow.map { EnhancementMode.fromId(it[Keys.ENHANCEMENT_MODE]) }

    val autoCaptureEnabled: Flow<Boolean> =
        prefsFlow.map { it[Keys.AUTO_CAPTURE_ENABLED] ?: true }

    val neuralProcessingEnabled: Flow<Boolean> =
        prefsFlow.map { it[Keys.NEURAL_PROCESSING_ENABLED] ?: true }

    val trainingVaultEnabled: Flow<Boolean> =
        prefsFlow.map {
            if (com.docscanai.v2.BuildConfig.ALLOW_TRAINING_VAULT) {
                it[Keys.TRAINING_VAULT_ENABLED] ?: true
            } else {
                false
            }
        }

    val alphaDiagnosticsEnabled: Flow<Boolean> =
        prefsFlow.map {
            if (com.docscanai.v2.BuildConfig.ALLOW_TRAINING_VAULT) {
                it[Keys.ALPHA_DIAGNOSTICS_ENABLED] ?: false
            } else {
                false
            }
        }

    val stage2UseXnnpack: Flow<Boolean> =
        prefsFlow.map { it[Keys.STAGE2_USE_XNNPACK] ?: false }

    val exportPageSize: Flow<PageSize> =
        prefsFlow.map { prefs ->
            val raw = prefs[Keys.EXPORT_PAGE_SIZE]
            PageSize.entries.firstOrNull { it.name == raw } ?: PageSize.A4
        }

    suspend fun setFirstLaunchCompleted(completed: Boolean) {
        context.docScanV2DataStore.edit { it[Keys.FIRST_LAUNCH_COMPLETED] = completed }
    }

    suspend fun setEnhancementMode(mode: EnhancementMode) {
        context.docScanV2DataStore.edit { it[Keys.ENHANCEMENT_MODE] = mode.id }
    }

    suspend fun setAutoCaptureEnabled(enabled: Boolean) {
        context.docScanV2DataStore.edit { it[Keys.AUTO_CAPTURE_ENABLED] = enabled }
    }

    suspend fun setNeuralProcessingEnabled(enabled: Boolean) {
        context.docScanV2DataStore.edit { it[Keys.NEURAL_PROCESSING_ENABLED] = enabled }
    }

    suspend fun setTrainingVaultEnabled(enabled: Boolean) {
        context.docScanV2DataStore.edit { it[Keys.TRAINING_VAULT_ENABLED] = enabled }
    }

    suspend fun setAlphaDiagnosticsEnabled(enabled: Boolean) {
        Diag.setDiagnosticsEnabled(context, enabled)
        context.docScanV2DataStore.edit { prefs ->
            prefs[Keys.ALPHA_DIAGNOSTICS_ENABLED] = enabled
            // Turning ON Alpha Diagnostics automatically enables Training Vault,
            // while turning it OFF leaves Vault independent so users can still use Vault alone.
            if (enabled) {
                prefs[Keys.TRAINING_VAULT_ENABLED] = true
            }
        }
    }

    suspend fun setStage2UseXnnpack(enabled: Boolean) {
        context.docScanV2DataStore.edit { it[Keys.STAGE2_USE_XNNPACK] = enabled }
    }

    suspend fun setExportPageSize(pageSize: PageSize) {
        context.docScanV2DataStore.edit { it[Keys.EXPORT_PAGE_SIZE] = pageSize.name }
    }
}
