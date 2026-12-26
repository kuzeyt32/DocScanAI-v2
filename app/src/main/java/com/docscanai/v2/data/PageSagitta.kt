package com.docscanai.v2.data

/**
 * Outward bow (sagitta) of a segmented page contour beyond its straight 4-corner quad,
 * expressed as fractions of the rectified page width/height (`[0.0, 0.18]`).
 */
data class PageSagitta(
    val left: Double = 0.0,
    val right: Double = 0.0,
    val top: Double = 0.0,
    val bottom: Double = 0.0
) {
    val max: Double get() = maxOf(left, right, top, bottom)

    companion object {
        val ZERO = PageSagitta()
    }
}
