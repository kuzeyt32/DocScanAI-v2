package com.docscanai.v2.capture

import com.docscanai.v2.data.Point
import kotlin.math.abs

/**
 * Maps normalized `[0, 1]` analysis-frame points onto the `FIT_CENTER` 4:3 preview canvas.
 *
 * In DocScan AI v2 all 3 CameraX streams (`Preview`, `ImageAnalysis`, `ImageCapture`) are pinned
 * to 4:3 (upright `3:4`), so `analysisToStillNormalized` is the identity when aspects match within
 * [ASPECT_TOLERANCE], while keeping centred-crop fallback math if a device falls back to another
 * analysis aspect ratio.
 */
object PreviewFrameMapping {

    const val PREVIEW_ASPECT = 3f / 4f
    const val ASPECT_TOLERANCE = 0.01

    data class Fit(val left: Float, val top: Float, val width: Float, val height: Float)

    fun fitCenter(canvasWidth: Float, canvasHeight: Float, frameAspect: Float): Fit {
        val a = if (frameAspect.isFinite() && frameAspect > 0f) frameAspect else PREVIEW_ASPECT
        return if (a * canvasHeight >= canvasWidth) {
            val w = canvasWidth
            val h = canvasWidth / a
            Fit(0f, (canvasHeight - h) / 2f, w, h)
        } else {
            val h = canvasHeight
            val w = canvasHeight * a
            Fit((canvasWidth - w) / 2f, 0f, w, h)
        }
    }

    fun analysisToStillNormalized(
        point: Point,
        analysisAspect: Float,
        stillAspect: Float = PREVIEW_ASPECT
    ): Pair<Float, Float> {
        val u = if (point.x.isFinite()) point.x.coerceIn(0f, 1f) else 0.5f
        val v = if (point.y.isFinite()) point.y.coerceIn(0f, 1f) else 0.5f
        val s = if (stillAspect.isFinite() && stillAspect > 0f) stillAspect else PREVIEW_ASPECT
        val a = if (analysisAspect.isFinite() && analysisAspect > 0f) analysisAspect else s
        if (abs(a - s) / s <= ASPECT_TOLERANCE) return u to v
        return if (a > s) {
            val visible = s / a
            val top = (1f - visible) / 2f
            u to (top + v * visible)
        } else {
            val visible = a / s
            val left = (1f - visible) / 2f
            (left + u * visible) to v
        }
    }

    fun toCanvas(
        point: Point,
        canvasWidth: Float,
        canvasHeight: Float,
        analysisAspect: Float,
        previewAspect: Float = PREVIEW_ASPECT
    ): Pair<Float, Float> {
        if (canvasWidth <= 0f || canvasHeight <= 0f) return 0f to 0f
        val (u, v) = analysisToStillNormalized(point, analysisAspect, previewAspect)
        val fit = fitCenter(canvasWidth, canvasHeight, previewAspect)
        return (fit.left + u * fit.width) to (fit.top + v * fit.height)
    }

    fun canvasToStillNormalized(
        x: Float,
        y: Float,
        canvasWidth: Float,
        canvasHeight: Float,
        previewAspect: Float = PREVIEW_ASPECT
    ): Pair<Float, Float> {
        val fit = fitCenter(canvasWidth, canvasHeight, previewAspect)
        if (fit.width <= 0f || fit.height <= 0f) return 0f to 0f
        return ((x - fit.left) / fit.width) to ((y - fit.top) / fit.height)
    }
}
