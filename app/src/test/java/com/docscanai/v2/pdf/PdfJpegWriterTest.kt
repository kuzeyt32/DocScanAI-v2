package com.docscanai.v2.pdf

import java.io.ByteArrayOutputStream
import java.util.Locale
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PdfJpegWriterTest {

    @Test
    fun writePdf_multiPage_hasValidStructureAndTurkishLocaleSafeFloats() {
        val prevLocale = Locale.getDefault()
        Locale.setDefault(Locale("tr", "TR"))
        val bytes = try {
            val out = ByteArrayOutputStream()
            val fakeJpeg1 = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte(), 0x01, 0x02, 0xFF.toByte(), 0xD9.toByte())
            val fakeJpeg2 = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0x03, 0x04, 0x05, 0xFF.toByte(), 0xD9.toByte())
            PdfJpegWriter.writePdf(out, 2) { idx ->
                if (idx == 0) {
                    JpegPage(
                        pageWidthPt = 595,
                        pageHeightPt = 842,
                        drawLeftPt = 18.25f,
                        drawBottomPt = 24.5f,
                        drawWidthPt = 558.5f,
                        drawHeightPt = 793.0f,
                        imgWidthPx = 1200,
                        imgHeightPx = 1700,
                        jpegBytes = fakeJpeg1
                    )
                } else {
                    JpegPage(
                        pageWidthPt = 612,
                        pageHeightPt = 792,
                        drawLeftPt = 10.125f,
                        drawBottomPt = 12.75f,
                        drawWidthPt = 591.75f,
                        drawHeightPt = 766.5f,
                        imgWidthPx = 1000,
                        imgHeightPx = 1300,
                        jpegBytes = fakeJpeg2
                    )
                }
            }
            out.toByteArray()
        } finally {
            Locale.setDefault(prevLocale)
        }

        val ascii = String(bytes, Charsets.ISO_8859_1)
        assertTrue(ascii.startsWith("%PDF-1.4\n"))
        assertTrue(ascii.endsWith("%%EOF\n"))
        assertTrue(ascii.contains("/Count 2"))
        assertTrue(ascii.contains("/Filter /DCTDecode"))
        assertTrue(ascii.contains("/ColorSpace /DeviceRGB"))
        assertTrue(ascii.contains("558.500 0 0 793.000 18.250 24.500 cm /Im0 Do Q"))
        assertTrue(!ascii.contains("558,500"))

        assertXrefValid(bytes, expectedObjects = 2 + 2 * 3)
    }

    @Test
    fun writePdf_blankNullJpegPage_keepsContiguousObjectsAndValidXref() {
        val out = ByteArrayOutputStream()
        val fakeJpeg = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0x11, 0x22, 0xFF.toByte(), 0xD9.toByte())
        PdfJpegWriter.writePdf(out, 2) { idx ->
            if (idx == 0) {
                JpegPage(595, 842, 0f, 0f, 0f, 0f, 0, 0, null)
            } else {
                JpegPage(595, 842, 18f, 18f, 559f, 806f, 800, 1150, fakeJpeg)
            }
        }
        val bytes = out.toByteArray()
        val ascii = String(bytes, Charsets.ISO_8859_1)
        assertTrue(ascii.startsWith("%PDF-1.4\n"))
        assertTrue(ascii.endsWith("%%EOF\n"))
        assertTrue(ascii.contains("4 0 obj\nnull\nendobj\n"))
        assertTrue(ascii.contains("1 1 1 rg 0 0 595 842 re f\n"))
        assertXrefValid(bytes, expectedObjects = 2 + 2 * 3)
    }

    @Test
    fun compressionProfile_isMonotonicClampedAndSamplesEvenly() {
        assertEquals(960, PdfCompressionProfile.maxLongEdgePx(0))
        assertEquals(960, PdfCompressionProfile.maxLongEdgePx(20))
        assertEquals(2395, PdfCompressionProfile.maxLongEdgePx(90))
        assertEquals(2600, PdfCompressionProfile.maxLongEdgePx(100))
        assertEquals(2600, PdfCompressionProfile.maxLongEdgePx(150))

        assertEquals(30, PdfCompressionProfile.jpegQuality(0))
        assertEquals(35, PdfCompressionProfile.jpegQuality(30))
        assertEquals(53, PdfCompressionProfile.jpegQuality(50))
        assertEquals(71, PdfCompressionProfile.jpegQuality(70))
        assertEquals(89, PdfCompressionProfile.jpegQuality(90))
        assertEquals(95, PdfCompressionProfile.jpegQuality(120))

        var prevEdge = 0
        var prevJpegQ = 0
        for (q in 20..100) {
            val edge = PdfCompressionProfile.maxLongEdgePx(q)
            val jq = PdfCompressionProfile.jpegQuality(q)
            assertTrue("edge monotonic at q=$q", edge >= prevEdge)
            assertTrue("jpegQ monotonic at q=$q", jq >= prevJpegQ)
            prevEdge = edge
            prevJpegQ = jq
        }

        assertEquals(emptyList<Int>(), PdfCompressionProfile.sampleIndices(0))
        assertEquals(listOf(0), PdfCompressionProfile.sampleIndices(1))
        assertEquals(listOf(0, 1, 2), PdfCompressionProfile.sampleIndices(3))
        assertEquals(listOf(0, 1, 2, 3), PdfCompressionProfile.sampleIndices(4))
        assertEquals(listOf(0, 3, 6, 9), PdfCompressionProfile.sampleIndices(10))
        assertEquals(listOf(0, 8, 16, 24), PdfCompressionProfile.sampleIndices(25))
        assertTrue(PdfCompressionProfile.estimateOverheadBytes(3) > PdfCompressionProfile.estimateOverheadBytes(1))
    }

    private fun assertXrefValid(bytes: ByteArray, expectedObjects: Int) {
        val text = String(bytes, Charsets.ISO_8859_1)
        val startXrefToken = "\nstartxref\n"
        val startIdx = text.lastIndexOf(startXrefToken)
        assertTrue("startxref missing", startIdx >= 0)
        val eofIdx = text.indexOf("\n%%EOF", startIdx + startXrefToken.length)
        val xrefOffset = text.substring(startIdx + startXrefToken.length, eofIdx).trim().toInt()

        val xrefHeader = "xref\n0 ${expectedObjects + 1}\n"
        assertEquals(xrefHeader, String(bytes, xrefOffset, xrefHeader.length, Charsets.US_ASCII))

        var pos = xrefOffset + xrefHeader.length
        val freeEntry = String(bytes, pos, 20, Charsets.US_ASCII)
        assertEquals("0000000000 65535 f \n", freeEntry)
        pos += 20

        for (id in 1..expectedObjects) {
            val entry = String(bytes, pos, 20, Charsets.US_ASCII)
            assertEquals("xref entry length must be 20", 20, entry.length)
            assertTrue("xref entry format invalid: [$entry]", entry.endsWith(" 00000 n \n"))
            val objOffset = entry.substring(0, 10).toInt()
            val marker = "$id 0 obj\n"
            assertEquals(
                "offset mismatch for object $id",
                marker,
                String(bytes, objOffset, marker.length, Charsets.US_ASCII)
            )
            pos += 20
        }
    }
}
