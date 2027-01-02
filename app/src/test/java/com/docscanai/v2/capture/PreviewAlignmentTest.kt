package com.docscanai.v2.capture

import com.docscanai.v2.data.Point
import kotlin.math.hypot
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PreviewAlignmentTest {

    private val canvasW = 1080f
    private val canvasH = 2400f
    private val stillW = 3024
    private val stillH = 4032

    private fun samplePoints(): List<Point> {
        val pts = ArrayList<Point>()
        for (u in floatArrayOf(0f, 0.13f, 0.37f, 0.5f, 0.72f, 0.91f, 1f)) {
            for (v in floatArrayOf(0f, 0.19f, 0.44f, 0.62f, 0.87f, 1f)) {
                pts.add(Point(u, v))
            }
        }
        return pts
    }

    @Test
    fun equalAspect43_isExactIdentity() {
        val stillAspect = stillW.toFloat() / stillH.toFloat()
        for (p in samplePoints()) {
            val (x, y) = PreviewFrameMapping.analysisToStillNormalized(
                p, stillAspect, PreviewFrameMapping.PREVIEW_ASPECT
            )
            assertEquals(p.x, x, 1e-5f)
            assertEquals(p.y, y, 1e-5f)
        }
    }

    @Test
    fun fallback169Analysis_mapsIntoCenteredHorizontalSliceOf34Still() {
        val analysisAspect = 720f / 1280f
        val visibleW = analysisAspect / PreviewFrameMapping.PREVIEW_ASPECT
        val leftMargin = (1f - visibleW) / 2f
        val (x0, y0) = PreviewFrameMapping.analysisToStillNormalized(Point(0f, 0f), analysisAspect)
        val (x1, y1) = PreviewFrameMapping.analysisToStillNormalized(Point(1f, 1f), analysisAspect)
        assertEquals(leftMargin, x0, 1e-5f)
        assertEquals(0f, y0, 1e-5f)
        assertEquals(1f - leftMargin, x1, 1e-5f)
        assertEquals(1f, y1, 1e-5f)
    }

    @Test
    fun canvasRoundTrip_matchesStillNormalized() {
        var maxResidual = 0f
        for (p in samplePoints()) {
            val (cx, cy) = PreviewFrameMapping.toCanvas(
                p, canvasW, canvasH, PreviewFrameMapping.PREVIEW_ASPECT
            )
            val (ux, uy) = PreviewFrameMapping.canvasToStillNormalized(cx, cy, canvasW, canvasH)
            maxResidual = maxOf(maxResidual, hypot(ux - p.x, uy - p.y))
        }
        assertTrue("round-trip residual $maxResidual exceeds 1e-4", maxResidual <= 1e-4f)
    }

    @Test
    fun portraitLetterboxGeometry_isCentered34() {
        val fit = PreviewFrameMapping.fitCenter(canvasW, canvasH, PreviewFrameMapping.PREVIEW_ASPECT)
        assertEquals(0f, fit.left, 1e-3f)
        assertEquals(480f, fit.top, 1e-3f)
        assertEquals(1080f, fit.width, 1e-3f)
        assertEquals(1440f, fit.height, 1e-3f)
    }

    @Test
    fun invalidAspectsAndNonFinitePoints_doNotProduceNaNOrZeroHeight() {
        val fitInf = PreviewFrameMapping.fitCenter(canvasW, canvasH, Float.POSITIVE_INFINITY)
        assertTrue(fitInf.height > 0f && fitInf.height.isFinite())
        assertTrue(fitInf.width > 0f && fitInf.width.isFinite())

        val (nx, ny) = PreviewFrameMapping.analysisToStillNormalized(
            Point(Float.NaN, Float.POSITIVE_INFINITY),
            analysisAspect = Float.NaN,
            stillAspect = 0f
        )
        assertTrue(nx.isFinite() && nx in 0f..1f)
        assertTrue(ny.isFinite() && ny in 0f..1f)
    }
}
