package com.docscanai.v2.data

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

private val Context.docScanV2DataStore: DataStore<Preferences> by preferencesDataStore(name = "docscan_v2_settings")

/** DataStore-backed settings for DocScan AI v2. */
class SettingsRepository(private val context: Context) {

    private object Keys {
        val FIRST_LAUNCH_COMPLETED = booleanPreferencesKey("first_launch_completed")
        val ENHANCEMENT_MODE = stringPreferencesKey("enhancement_mode")
        val AUTO_CAPTURE_ENABLED = booleanPreferencesKey("auto_capture_enabled")
        val MODELS_SKIPPED = booleanPreferencesKey("models_skipped")
        val NEURAL_PROCESSING_ENABLED = booleanPreferencesKey("neural_processing_enabled")
    }

    val firstLaunchCompleted: Flow<Boolean> =
        context.docScanV2DataStore.data.map { it[Keys.FIRST_LAUNCH_COMPLETED] ?: false }

    val enhancementMode: Flow<EnhancementMode> =
        context.docScanV2DataStore.data.map { EnhancementMode.fromId(it[Keys.ENHANCEMENT_MODE]) }

    val autoCaptureEnabled: Flow<Boolean> =
        context.docScanV2DataStore.data.map { it[Keys.AUTO_CAPTURE_ENABLED] ?: true }

    val modelsSkipped: Flow<Boolean> =
        context.docScanV2DataStore.data.map { it[Keys.MODELS_SKIPPED] ?: false }

    val neuralProcessingEnabled: Flow<Boolean> =
        context.docScanV2DataStore.data.map { it[Keys.NEURAL_PROCESSING_ENABLED] ?: true }

    suspend fun setFirstLaunchCompleted(completed: Boolean) {
        context.docScanV2DataStore.edit { it[Keys.FIRST_LAUNCH_COMPLETED] = completed }
    }

    suspend fun setEnhancementMode(mode: EnhancementMode) {
        context.docScanV2DataStore.edit { it[Keys.ENHANCEMENT_MODE] = mode.id }
    }

    suspend fun setAutoCaptureEnabled(enabled: Boolean) {
        context.docScanV2DataStore.edit { it[Keys.AUTO_CAPTURE_ENABLED] = enabled }
    }

    suspend fun setModelsSkipped(skipped: Boolean) {
        context.docScanV2DataStore.edit { it[Keys.MODELS_SKIPPED] = skipped }
    }

    suspend fun setNeuralProcessingEnabled(enabled: Boolean) {
        context.docScanV2DataStore.edit { it[Keys.NEURAL_PROCESSING_ENABLED] = enabled }
    }
}
