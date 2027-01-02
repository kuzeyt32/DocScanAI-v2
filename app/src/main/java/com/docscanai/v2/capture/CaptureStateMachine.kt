package com.docscanai.v2.capture

import android.os.SystemClock
import com.docscanai.v2.core.util.Diag
import com.docscanai.v2.data.Quad
import java.util.Locale
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

enum class CaptureState { IDLE, DETECTING, LOCKED, CAPTURING, PROCESSING, THUMBNAIL_1S }

enum class CaptureIndicator { NONE, DOCUMENT_DETECTED, HOLD_STEADY, MOVE_BACK, QUEUE_FULL }

/**
 * Multi-page continuous capture state machine (clean port from v1).
 * Manual shutter always bypasses stability, motion, and cooldown gates.
 *
 * All public state mutators are synchronized on this instance; capture callbacks are guarded so
 * they never resurrect [CaptureState.IDLE] after the camera has been released.
 */
class CaptureStateMachine(
    private val scope: CoroutineScope,
    private val stableFramesRequired: Int = DEFAULT_STABLE_FRAMES,
    private val autoCaptureCooldownMs: Long = DEFAULT_POST_CAPTURE_COOLDOWN_MS,
    private val thumbnailDurationMs: Long = DEFAULT_THUMBNAIL_MS,
    minQuadIou: Double = DEFAULT_MIN_QUAD_IOU,
    private val minHoldMs: Long = DEFAULT_MIN_HOLD_MS
) {

    private val stability = AutoCaptureStability(stableFramesRequired, minQuadIou)

    private val _state = MutableStateFlow(CaptureState.IDLE)
    val state: StateFlow<CaptureState> = _state.asStateFlow()

    private val _indicator = MutableStateFlow(CaptureIndicator.NONE)
    val indicator: StateFlow<CaptureIndicator> = _indicator.asStateFlow()

    private val _captureRequests = MutableSharedFlow<Unit>(extraBufferCapacity = 1)
    val captureRequests: SharedFlow<Unit> = _captureRequests.asSharedFlow()

    @Volatile
    var autoCaptureEnabled: Boolean = true

    private var lastCaptureAtMs = 0L
    private var thumbnailJob: Job? = null
    private var currentSignature: ByteArray? = null
    private var pendingCaptureQuad: Quad? = null
    private var pendingCaptureSignature: ByteArray? = null
    private var lastCaptureQuad: Quad? = null
    private var lastCaptureSignature: ByteArray? = null
    private var lastSignature: ByteArray? = null
    private var holdStartMs = 0L
    private var lastFrameTsMs = 0L

    @Synchronized
    fun onCameraBound() {
        if (_state.value == CaptureState.IDLE) _state.value = CaptureState.DETECTING
    }

    @Synchronized
    fun onCameraReleased() {
        thumbnailJob?.cancel()
        thumbnailJob = null
        stability.reset()
        pendingCaptureQuad = null
        pendingCaptureSignature = null
        _indicator.value = CaptureIndicator.NONE
        _state.value = CaptureState.IDLE
    }

    @Synchronized
    fun reset() {
        thumbnailJob?.cancel()
        thumbnailJob = null
        stability.reset()
        holdStartMs = 0L
        lastFrameTsMs = 0L
        lastSignature = null
        currentSignature = null
        pendingCaptureQuad = null
        pendingCaptureSignature = null
        lastCaptureQuad = null
        lastCaptureSignature = null
        lastCaptureAtMs = 0L
        _indicator.value = CaptureIndicator.NONE
        _state.value = CaptureState.DETECTING
    }

    @Synchronized
    fun onQuadUpdate(
        quad: Quad?,
        gateScore: Double = 0.0,
        frameSignature: ByteArray? = null,
        frameTimestampMs: Long? = null
    ) {
        if (_state.value != CaptureState.DETECTING && _state.value != CaptureState.LOCKED) {
            currentSignature = frameSignature
            lastSignature = frameSignature
            return
        }
        currentSignature = frameSignature
        if (frameTimestampMs != null) lastFrameTsMs = frameTimestampMs
        val motion = signatureMotionMad(lastSignature, frameSignature)
        lastSignature = frameSignature
        if (motion != null && motion > MOTION_MAD) {
            Diag.log("AutoCapture", String.format(Locale.US, "motion mad=%.3f > %.3f -> hold reset", motion, MOTION_MAD))
            stability.reset()
        }
        val decision = stability.update(quad)
        holdStartMs = when {
            decision.stableCount <= 0 -> 0L
            decision.stableCount == 1 || holdStartMs == 0L -> frameTimestampMs ?: 0L
            else -> holdStartMs
        }
        updateIndicator(decision)

        when (_state.value) {
            CaptureState.DETECTING -> {
                if (quad != null && decision.stableCount > 0) {
                    _state.value = CaptureState.LOCKED
                    maybeAutoCapture(decision, gateScore)
                }
            }
            CaptureState.LOCKED -> {
                if (quad == null || decision.stableCount == 0) {
                    _state.value = CaptureState.DETECTING
                } else {
                    maybeAutoCapture(decision, gateScore)
                }
            }
            else -> Unit
        }
    }

    @Synchronized
    fun requestManualCapture() {
        val current = _state.value
        if (current == CaptureState.DETECTING ||
            current == CaptureState.LOCKED ||
            current == CaptureState.THUMBNAIL_1S
        ) {
            thumbnailJob?.cancel()
            thumbnailJob = null
            Diag.log("AutoCapture", "manual shutter -> capture")
            triggerCapture("manual")
        }
    }

    @Synchronized
    fun onStillCaptured() {
        if (_state.value != CaptureState.CAPTURING) return
        lastCaptureAtMs = SystemClock.elapsedRealtime()
        lastCaptureQuad = pendingCaptureQuad
        lastCaptureSignature = pendingCaptureSignature
        pendingCaptureQuad = null
        pendingCaptureSignature = null
        stability.reset()
        _indicator.value = CaptureIndicator.NONE
        _state.value = CaptureState.PROCESSING
    }

    /**
     * Releases the camera back to [CaptureState.DETECTING] immediately after a still bitmap is
     * handed off to background processing, while preserving cooldown and duplicate-page guards.
     */
    @Synchronized
    fun onCaptureDispatched() {
        if (_state.value != CaptureState.CAPTURING) return
        lastCaptureAtMs = SystemClock.elapsedRealtime()
        lastCaptureQuad = pendingCaptureQuad
        lastCaptureSignature = pendingCaptureSignature
        pendingCaptureQuad = null
        pendingCaptureSignature = null
        stability.reset()
        _indicator.value = CaptureIndicator.NONE
        _state.value = CaptureState.DETECTING
    }

    @Synchronized
    fun onCaptureFailed() {
        if (_state.value != CaptureState.CAPTURING && _state.value != CaptureState.PROCESSING) return
        pendingCaptureQuad = null
        pendingCaptureSignature = null
        stability.reset()
        _indicator.value = CaptureIndicator.NONE
        _state.value = CaptureState.DETECTING
    }

    @Synchronized
    fun onProcessingComplete() {
        if (_state.value != CaptureState.PROCESSING) return
        _state.value = CaptureState.THUMBNAIL_1S
        thumbnailJob?.cancel()
        thumbnailJob = scope.launch {
            delay(thumbnailDurationMs)
            synchronized(this@CaptureStateMachine) {
                if (_state.value == CaptureState.THUMBNAIL_1S) {
                    _state.value = CaptureState.DETECTING
                }
            }
        }
    }

    private fun updateIndicator(decision: AutoCaptureStability.Decision) {
        _indicator.value = when {
            decision.stableCount <= 0 -> CaptureIndicator.NONE
            autoCaptureEnabled && decision.stableCount >= (stableFramesRequired - 1).coerceAtLeast(1) -> CaptureIndicator.HOLD_STEADY
            else -> CaptureIndicator.DOCUMENT_DETECTED
        }
    }

    private fun maybeAutoCapture(decision: AutoCaptureStability.Decision, gateScore: Double) {
        if (!autoCaptureEnabled || _state.value != CaptureState.LOCKED || !decision.fire) return
        val now = SystemClock.elapsedRealtime()
        val heldMs = if (holdStartMs != 0L && lastFrameTsMs != 0L) lastFrameTsMs - holdStartMs else -1L
        if (lastCaptureAtMs != 0L && now - lastCaptureAtMs < autoCaptureCooldownMs) return
        if (minHoldMs > 0L && heldMs >= 0L && heldMs < minHoldMs) return
        if (isDuplicateOfLastCapture(stability.lastQuad, currentSignature)) return

        Diag.log(
            "AutoCapture",
            String.format(
                Locale.US,
                "stable n=%d/%d iou=%.2f score=%.2f held=%dms -> capture",
                decision.stableCount, decision.requiredFrames, decision.iou, gateScore, heldMs
            )
        )
        triggerCapture("auto")
    }

    private fun triggerCapture(reason: String) {
        pendingCaptureQuad = stability.lastQuad
        pendingCaptureSignature = currentSignature
        stability.reset()
        holdStartMs = 0L
        lastFrameTsMs = 0L
        _indicator.value = CaptureIndicator.NONE
        _state.value = CaptureState.CAPTURING
        _captureRequests.tryEmit(Unit)
        Diag.log("AutoCapture", "capture triggered ($reason)")
    }

    private fun isDuplicateOfLastCapture(quad: Quad?, signature: ByteArray?): Boolean {
        val lastQuad = lastCaptureQuad ?: return false
        val lastSig = lastCaptureSignature ?: return false
        if (quad == null || signature == null || lastSig.isEmpty()) return false
        if (AutoCaptureStability.iouOf(lastQuad, quad) < DUP_IOU) return false
        val mad = signatureMotionMad(signature, lastSig) ?: return false
        return mad <= DUP_MAD
    }

    private companion object {
        const val DUP_IOU = 0.95
        const val DUP_MAD = 0.012
        const val MOTION_MAD = 0.032
        const val DEFAULT_STABLE_FRAMES = 4
        const val DEFAULT_MIN_QUAD_IOU = 0.88
        const val DEFAULT_MIN_HOLD_MS = 600L
        const val DEFAULT_THUMBNAIL_MS = 1200L
        const val DEFAULT_POST_CAPTURE_COOLDOWN_MS = 2500L
    }
}
