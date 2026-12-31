package com.docscanai.v2.pdf

import android.content.ContextWrapper
import com.docscanai.v2.data.PageSize
import java.io.ByteArrayOutputStream
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PdfExportLogicTest {

    private val dummyExporter = AndroidPdfExporter(ContextWrapper(null))

    @Test
    fun resolvePageSize_autoOrientsA4AndLetterForLandscapeSpreads() {
        // Portrait A4 / Letter
        assertEquals(595 to 842, dummyExporter.resolvePageSize(PageSize.A4, 1500, 2120))
        assertEquals(612 to 792, dummyExporter.resolvePageSize(PageSize.LETTER, 1500, 2000))
        // Landscape open-book spreads
        assertEquals(842 to 595, dummyExporter.resolvePageSize(PageSize.A4, 2400, 1600))
        assertEquals(792 to 612, dummyExporter.resolvePageSize(PageSize.LETTER, 2400, 1600))
        // AUTO preserves aspect ratio with long edge normalized to 842 pt
        val (autoW, autoH) = dummyExporter.resolvePageSize(PageSize.AUTO, 2000, 1000)
        assertEquals(842, autoW)
        assertEquals(421, autoH)
    }

    @Test
    fun resolveFileName_sanitizesAndCapsLength() {
        val cleaned = dummyExporter.resolveFileName(PdfExportOptions(fileName = " ../bad:name*?.pdf "))
        assertTrue("Expected sanitized .pdf name, got $cleaned", cleaned.endsWith(".pdf"))
        assertTrue(!cleaned.contains("/") && !cleaned.contains(":") && !cleaned.contains("*") && !cleaned.contains("?"))

        val huge = "a".repeat(260)
        val capped = dummyExporter.resolveFileName(PdfExportOptions(fileName = huge))
        assertTrue("Expected filename <= 184 chars, got ${capped.length}", capped.length <= 184)
        assertTrue(capped.endsWith(".pdf"))
    }

    @Test
    fun calculateInSampleSize_powersOfTwo() {
        assertEquals(1, dummyExporter.calculateInSampleSize(1200, 1600, 2000))
        assertEquals(2, dummyExporter.calculateInSampleSize(4000, 3000, 2000))
        assertEquals(4, dummyExporter.calculateInSampleSize(8160, 6120, 2000))
    }

    @Test
    fun writePdf_returnsExactByteCount() {
        val fakeJpeg = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xD9.toByte())
        val out = ByteArrayOutputStream()
        val reported = PdfJpegWriter.writePdf(out, 1) {
            JpegPage(
                pageWidthPt = 595,
                pageHeightPt = 842,
                drawLeftPt = 0f,
                drawBottomPt = 0f,
                drawWidthPt = 595f,
                drawHeightPt = 842f,
                imgWidthPx = 100,
                imgHeightPx = 140,
                jpegBytes = fakeJpeg
            )
        }
        assertEquals(out.size().toLong(), reported)
        assertTrue(out.toByteArray().isNotEmpty())
    }

    @Test(expected = IllegalArgumentException::class)
    fun writePdf_rejectsNonFiniteDrawRect() {
        val fakeJpeg = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xD9.toByte())
        PdfJpegWriter.writePdf(ByteArrayOutputStream(), 1) {
            JpegPage(
                pageWidthPt = 595,
                pageHeightPt = 842,
                drawLeftPt = Float.NaN,
                drawBottomPt = 0f,
                drawWidthPt = 595f,
                drawHeightPt = 842f,
                imgWidthPx = 100,
                imgHeightPx = 140,
                jpegBytes = fakeJpeg
            )
        }
    }
}
