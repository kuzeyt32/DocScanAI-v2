package com.docscanai.v2.data

import java.util.UUID

/** Enhancement / clean-up mode. */
enum class EnhancementMode(val id: String, val label: String) {
    UNCUT("uncut", "Uncut"),
    ORIGINAL("original", "Original"),
    ENHANCED("enhanced", "Enhanced"),
    BW("bw", "B&W");

    companion object {
        fun fromId(id: String?): EnhancementMode = entries.firstOrNull { it.id == id } ?: ENHANCED
    }
}

/** Export page sizing. */
enum class PageSize { AUTO, A4, LETTER }

/** A point in source-image (or normalized `[0, 1]`) coordinates. */
data class Point(val x: Float, val y: Float)

/** The four document corners ordered clockwise `[TL, TR, BR, BL]`. */
data class Quad(
    val topLeft: Point,
    val topRight: Point,
    val bottomRight: Point,
    val bottomLeft: Point
) {
    val points: List<Point> get() = listOf(topLeft, topRight, bottomRight, bottomLeft)
}

/** Per-page enhancement parameters. */
data class PageEnhanceSettings(
    val mode: EnhancementMode = EnhancementMode.ENHANCED,
    val gamma: Float = 1.0f,
    val contrast: Float = 1.0f,
    val shadowRemove: Boolean = true
)

/** A single captured page within the active scan session. */
data class ScannedPage(
    val id: String,
    val imageFile: String,
    val rawFile: String? = null,
    val thumbnailFile: String? = null,
    val corners: Quad? = null,
    val order: Int = 0,
    val rotationDegrees: Int = 0,
    val enhancement: PageEnhanceSettings = PageEnhanceSettings(),
    val sagitta: PageSagitta = PageSagitta.ZERO
)

/** The active scan document: ordered pages + session-level enhancement mode. */
data class ScanDocument(
    val sessionId: String = UUID.randomUUID().toString(),
    val pages: List<ScannedPage> = emptyList(),
    val enhancementMode: EnhancementMode = EnhancementMode.ENHANCED
) {
    val pageCount: Int get() = pages.size
}
