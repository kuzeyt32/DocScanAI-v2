package com.docscanai.v2.detection

import com.docscanai.v2.capture.AutoCaptureStability
import com.docscanai.v2.data.Point
import com.docscanai.v2.data.Quad
import kotlin.math.hypot

/**
 * Pure-Kotlin 8-state corner tracker (4 independent constant-velocity 2D Kalman filters:
 * `[x, y, vx, vy]` per corner in normalized `[0, 1]` coordinates).
 *
 * - Dampens velocity by [velocityDecay] per step so corners do not overshoot when stopping.
 * - Hard-resets state when `IoU(predicted, measured) < resetIouThreshold` (page changed/rotated).
 * - Clears state after [lostFrameTolerance] consecutive `null` updates.
 */
class QuadKalmanFilter(
    private val velocityDecay: Float = DEFAULT_VELOCITY_DECAY,
    private val processNoisePos: Float = DEFAULT_Q_POS,
    private val processNoiseVel: Float = DEFAULT_Q_VEL,
    private val measurementNoise: Float = DEFAULT_R,
    private val resetIouThreshold: Double = DEFAULT_RESET_IOU,
    private val lostFrameTolerance: Int = DEFAULT_LOST_TOLERANCE
) {

    private class CornerFilter(x: Float, y: Float) {
        var x: Float = x
        var y: Float = y
        var vx: Float = 0f
        var vy: Float = 0f

        // Independent diagonal covariance approximations per axis (pos, cross, vel)
        var p00: Float = 1e-2f
        var p01: Float = 0f
        var p11: Float = 1e-2f

        fun predict(dt: Float, decay: Float, qPos: Float, qVel: Float) {
            x += vx * dt
            y += vy * dt
            vx *= decay
            vy *= decay

            val np00 = p00 + 2f * dt * p01 + dt * dt * p11 + qPos
            val np01 = (p01 + dt * p11) * decay
            val np11 = p11 * decay * decay + qVel
            p00 = np00
            p01 = np01
            p11 = np11
        }

        fun update(mx: Float, my: Float, r: Float, dt: Float) {
            val s = p00 + r
            if (!s.isFinite() || s <= 1e-9f) return
            val k0 = p00 / s
            val k1 = p01 / s

            val ix = mx - x
            val iy = my - y
            x += k0 * ix
            y += k0 * iy
            vx += k1 * ix
            vy += k1 * iy

            // Clamp runaway velocity spikes and deadband stationary micro-jitter.
            if (hypot(ix, iy) < STATIONARY_DEADBAND) {
                vx = 0f
                vy = 0f
            } else if (dt > 0f) {
                val maxV = 0.6f
                vx = vx.coerceIn(-maxV, maxV)
                vy = vy.coerceIn(-maxV, maxV)
            }

            val np00 = (1f - k0) * p00
            val np01 = (1f - k0) * p01
            val np11 = (p11 - k1 * p01).coerceAtLeast(1e-7f)
            p00 = np00.coerceAtLeast(1e-7f)
            p01 = np01
            p11 = np11
        }
    }

    private var corners: Array<CornerFilter>? = null
    private var lastTimestampMs: Long = 0L
    private var lostFrames: Int = 0

    /** Latest filtered normalized quad, or `null` when untracked / lost. */
    val currentQuad: Quad?
        @Synchronized get() = corners?.let { quadOf(it) }

    @Synchronized
    fun reset() {
        corners = null
        lastTimestampMs = 0L
        lostFrames = 0
    }

    /**
     * Feeds a new normalized `[0, 1]` quad measurement (or `null` for a missed frame).
     *
     * @param measured detected normalized quad, or `null` on miss/gate reject.
     * @param timestampMs frame timestamp in milliseconds (`elapsedRealtime`).
     * @param confidence optional `[0, 1]` mask confidence; lower confidence scales `R` upward.
     */
    @Synchronized
    fun update(measured: Quad?, timestampMs: Long, confidence: Float = 1f): Quad? {
        val validMeasured = measured?.takeUnless { q ->
            q.points.any { !it.x.isFinite() || !it.y.isFinite() }
        }
        if (validMeasured == null) {
            lostFrames++
            if (lostFrames >= lostFrameTolerance) {
                reset()
                return null
            }
            val active = corners ?: return null
            // Hold last position without coasting velocity outward on dropped frames.
            active.forEach {
                it.vx = 0f
                it.vy = 0f
            }
            lastTimestampMs = timestampMs
            return quadOf(active)
        }

        lostFrames = 0
        val pts = validMeasured.points
        val active = corners
        if (active == null) {
            return snapTo(pts, timestampMs)
        }

        val dt = computeDtSeconds(timestampMs)
        active.forEach { it.predict(dt, velocityDecay, processNoisePos, processNoiseVel) }
        val predicted = quadOf(active)
        val iou = AutoCaptureStability.iouOf(predicted, validMeasured)
        if (iou < resetIouThreshold) {
            // Page changed or rotated sharply: snap immediately instead of smearing.
            return snapTo(pts, timestampMs)
        }

        // Match cyclic corner permutation to prevent quad twist/collapse near ~45-deg tilt.
        val predPts = predicted.points
        var bestShift = 0
        var bestDist2 = Float.POSITIVE_INFINITY
        for (shift in 0 until 4) {
            var d2 = 0f
            for (i in 0 until 4) {
                val m = pts[(i + shift) % 4]
                val p = predPts[i]
                val dx = m.x - p.x
                val dy = m.y - p.y
                d2 += dx * dx + dy * dy
            }
            if (d2 < bestDist2) {
                bestDist2 = d2
                bestShift = shift
            }
        }
        var maxCornerJump2 = 0f
        for (i in 0 until 4) {
            val m = pts[(i + bestShift) % 4]
            val p = predPts[i]
            val dx = m.x - p.x
            val dy = m.y - p.y
            val j2 = dx * dx + dy * dy
            if (j2 > maxCornerJump2) maxCornerJump2 = j2
        }
        if (maxCornerJump2 > 0.25f * 0.25f) {
            return snapTo(pts, timestampMs)
        }

        val safeConf = if (confidence.isFinite()) confidence.coerceIn(0.3f, 1.0f) else 0.5f
        val confScale = 1f / safeConf
        val adaptiveR = measurementNoise * confScale * confScale
        for (i in 0 until 4) {
            val m = pts[(i + bestShift) % 4]
            active[i].update(m.x, m.y, adaptiveR, dt)
        }
        lastTimestampMs = timestampMs
        return quadOf(active)
    }

    private fun snapTo(pts: List<Point>, timestampMs: Long): Quad {
        val next = Array(4) { i -> CornerFilter(pts[i].x.coerceIn(0f, 1f), pts[i].y.coerceIn(0f, 1f)) }
        corners = next
        lastTimestampMs = timestampMs
        return quadOf(next)
    }

    private fun computeDtSeconds(timestampMs: Long): Float {
        if (lastTimestampMs <= 0L || timestampMs <= lastTimestampMs) return DEFAULT_DT_S
        return ((timestampMs - lastTimestampMs) / 1000f).coerceIn(0.005f, 0.25f)
    }

    private fun quadOf(filters: Array<CornerFilter>): Quad = Quad(
        topLeft = Point(filters[0].x.coerceIn(0f, 1f), filters[0].y.coerceIn(0f, 1f)),
        topRight = Point(filters[1].x.coerceIn(0f, 1f), filters[1].y.coerceIn(0f, 1f)),
        bottomRight = Point(filters[2].x.coerceIn(0f, 1f), filters[2].y.coerceIn(0f, 1f)),
        bottomLeft = Point(filters[3].x.coerceIn(0f, 1f), filters[3].y.coerceIn(0f, 1f))
    )

    companion object {
        const val DEFAULT_VELOCITY_DECAY = 0.45f
        const val DEFAULT_Q_POS = 0.0008f
        const val DEFAULT_Q_VEL = 0.001f
        const val DEFAULT_R = 0.0025f
        const val DEFAULT_RESET_IOU = 0.50
        const val DEFAULT_LOST_TOLERANCE = 5
        private const val STATIONARY_DEADBAND = 0.008f
        private const val DEFAULT_DT_S = 0.05f
    }
}
