package com.docscanai.v2.detection

import android.graphics.Bitmap
import com.docscanai.v2.data.PageSagitta
import com.docscanai.v2.data.Quad

/** Provenance of a returned page boundary quad. */
enum class QuadProvenance {
    /** Bundled segmentation model + clean-room Apache-2.0 MaskQuadExtractor. */
    SEGMENTATION_MODEL,

    /** Lightweight classical OpenCV edge/contour fallback (used when AI toggle is OFF). */
    CLASSICAL_FALLBACK,

    /** Whole-frame substitute (not a detection). */
    FULL_FRAME,

    /** Explicit user-adjusted corners in PageEditScreen. */
    MANUAL,

    /** Unknown / test double. */
    UNKNOWN
}

/** Rich detection output including probability-mask confidence signals for gating. */
data class DetectionResult(
    val quad: Quad,
    val maskScore: Double = 0.0,
    val outsideMean: Double = 0.0,
    val provenance: QuadProvenance = QuadProvenance.UNKNOWN,
    val sagitta: PageSagitta = PageSagitta.ZERO,
    val docProb: Float? = null,
    val modelLabel: String = "UNKNOWN",
    val loadMs: Long = 0L,
    val prepMs: Long = 0L,
    val inferMs: Long = 0L,
    val postMs: Long = 0L
)

/** Detects a single smart document boundary ([Quad]) in an upright bitmap. */
interface PageDetector {
    /** Returns the detected document quad in [bitmap] pixel coords, or `null` if none found. */
    suspend fun detect(bitmap: Bitmap): Quad? = detectWithResult(bitmap)?.quad

    /** Returns full detection metadata for [bitmap], or `null` if none found. */
    suspend fun detectWithResult(bitmap: Bitmap, fastLive: Boolean = false): DetectionResult?

    /** Clears transient detector state (called on user reset). */
    fun reset() {}

    /** Releases native/ORT resources held by the detector. */
    fun release()
}
