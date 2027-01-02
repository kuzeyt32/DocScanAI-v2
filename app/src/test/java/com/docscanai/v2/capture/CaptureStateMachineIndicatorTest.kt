package com.docscanai.v2.capture

import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import org.junit.Assert.assertEquals
import org.junit.Test

class CaptureStateMachineIndicatorTest {

    private val stableQuad = Quad(
        topLeft = Point(0.1f, 0.1f),
        topRight = Point(0.9f, 0.1f),
        bottomRight = Point(0.9f, 0.9f),
        bottomLeft = Point(0.1f, 0.9f)
    )

    @Test
    fun autoCaptureDisabled_neverShowsHoldSteadyOrAutoCaptures() {
        val sm = CaptureStateMachine(
            scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined),
            stableFramesRequired = 4,
            autoCaptureCooldownMs = 0L,
            minHoldMs = 0L
        )
        sm.onCameraBound()
        sm.autoCaptureEnabled = false

        repeat(4) {
            sm.onQuadUpdate(stableQuad, gateScore = 0.95)
            assertEquals(CaptureIndicator.DOCUMENT_DETECTED, sm.indicator.value)
            assertEquals(CaptureState.LOCKED, sm.state.value)
        }
    }

    @Test
    fun autoCaptureEnabled_showsHoldSteadyAtThreshold() {
        val sm = CaptureStateMachine(
            scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined),
            stableFramesRequired = 4,
            autoCaptureCooldownMs = 0L,
            minHoldMs = 10_000L
        )
        sm.onCameraBound()
        sm.autoCaptureEnabled = true

        sm.onQuadUpdate(stableQuad, gateScore = 0.95, frameTimestampMs = 100L)
        assertEquals(CaptureIndicator.DOCUMENT_DETECTED, sm.indicator.value)
        sm.onQuadUpdate(stableQuad, gateScore = 0.95, frameTimestampMs = 200L)
        assertEquals(CaptureIndicator.DOCUMENT_DETECTED, sm.indicator.value)
        sm.onQuadUpdate(stableQuad, gateScore = 0.95, frameTimestampMs = 300L)
        assertEquals(CaptureIndicator.HOLD_STEADY, sm.indicator.value)
        assertEquals(CaptureState.LOCKED, sm.state.value)
    }
}
