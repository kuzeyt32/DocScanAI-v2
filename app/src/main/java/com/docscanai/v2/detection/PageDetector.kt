package com.docscanai.v2.detection

import android.graphics.Bitmap
import com.docscanai.v2.data.Quad

/** Provenance of a returned page boundary quad. */
enum class QuadProvenance {
    /** Bundled FairScan v1.2.0 segmentation model + ContourOrientation extractor. */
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
    val provenance: QuadProvenance = QuadProvenance.UNKNOWN
)

/** Detects a single smart document boundary ([Quad]) in an upright bitmap. */
interface PageDetector {
    /** Latest full detection metadata for the last non-null [detect] call (single-flight). */
    val lastDetection: DetectionResult? get() = null

    /** Convenience provenance accessor for the last [detect] call. */
    val lastProvenance: QuadProvenance get() = lastDetection?.provenance ?: QuadProvenance.UNKNOWN

    /** Returns the detected document quad in [bitmap] pixel coords, or `null` if none found. */
    suspend fun detect(bitmap: Bitmap): Quad?

    /** Clears transient detector state (called on user reset). */
    fun reset() {}

    /** Releases native/ORT resources held by the detector. */
    fun release()
}
