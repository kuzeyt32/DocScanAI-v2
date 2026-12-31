package com.docscanai.v2.pdf

import java.io.BufferedOutputStream
import java.io.OutputStream
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Shared resolution/JPEG compression mapping used by both the streaming PDF writer and the
 * pre-export size estimator so estimates match actual output.
 */
object PdfCompressionProfile {

    private const val MIN_QUALITY = 20
    private const val MAX_QUALITY = 100
    private const val MIN_LONG_EDGE_PX = 960f
    private const val MAX_LONG_EDGE_PX = 2600f
    private const val MIN_JPEG_QUALITY = 30
    private const val MAX_JPEG_QUALITY = 95

    /** Maps a 20–100 UI quality setting linearly onto a target long edge (960 px .. 2600 px). */
    fun maxLongEdgePx(quality: Int): Int {
        val clamped = quality.coerceIn(MIN_QUALITY, MAX_QUALITY)
        val fraction = (clamped - MIN_QUALITY).toFloat() / (MAX_QUALITY - MIN_QUALITY).toFloat()
        return (MIN_LONG_EDGE_PX + (MAX_LONG_EDGE_PX - MIN_LONG_EDGE_PX) * fraction).roundToInt()
    }

    /** Maps a 20–100 UI quality setting onto a JPEG encoder quality (30..95). */
    fun jpegQuality(quality: Int): Int {
        val clamped = quality.coerceIn(MIN_QUALITY, MAX_QUALITY)
        return (clamped * 0.90f + 8f).roundToInt().coerceIn(MIN_JPEG_QUALITY, MAX_JPEG_QUALITY)
    }

    /** Approximate fixed + per-page PDF container overhead (headers, dictionaries, xref). */
    fun estimateOverheadBytes(pageCount: Int): Long =
        600L + pageCount.coerceAtLeast(0).toLong() * 550L

    /** Picks up to [maxSamples] evenly spaced page indices for fast size estimation. */
    fun sampleIndices(pageCount: Int, maxSamples: Int = 4): List<Int> {
        if (pageCount <= 0 || maxSamples <= 0) return emptyList()
        if (pageCount <= maxSamples) return (0 until pageCount).toList()
        if (maxSamples == 1) return listOf(0)
        return (0 until maxSamples)
            .map { i -> (i * (pageCount - 1)) / (maxSamples - 1) }
            .distinct()
    }
}

/**
 * Page payload passed into [PdfJpegWriter.writePdf]. All coordinates use PDF bottom-left origin in
 * points (1 pt = 1/72"). When [jpegBytes] is null or empty (or dimensions are non-positive), a
 * blank white page is emitted while keeping object IDs contiguous.
 */
data class JpegPage(
    val pageWidthPt: Int,
    val pageHeightPt: Int,
    val drawLeftPt: Float,
    val drawBottomPt: Float,
    val drawWidthPt: Float,
    val drawHeightPt: Float,
    val imgWidthPx: Int,
    val imgHeightPx: Int,
    val jpegBytes: ByteArray?
)

/**
 * Pure-Kotlin single-pass streaming PDF 1.4 writer embedding JPEG streams directly with
 * `/Filter /DCTDecode` (zero third-party dependencies, JVM-testable).
 */
object PdfJpegWriter {

    private val BINARY_COMMENT = byteArrayOf(
        0x25,
        0xE2.toByte(),
        0xE3.toByte(),
        0xCF.toByte(),
        0xD3.toByte(),
        0x0A
    )

    private class CountingOutputStream(private val delegate: OutputStream) : OutputStream() {
        var bytesWritten: Long = 0L
            private set

        override fun write(b: Int) {
            delegate.write(b)
            bytesWritten += 1L
        }

        override fun write(b: ByteArray, off: Int, len: Int) {
            delegate.write(b, off, len)
            bytesWritten += len.toLong()
        }

        override fun flush() {
            delegate.flush()
        }
    }

    /**
     * Streams a valid multi-page PDF 1.4 document to [output] without closing [output].
     * Requests each page lazily via [nextPage] so callers can recycle bitmaps immediately.
     * Returns the exact number of bytes written.
     */
    fun writePdf(output: OutputStream, pageCount: Int, nextPage: (Int) -> JpegPage): Long {
        require(pageCount > 0) { "Cannot write a PDF with no pages" }

        val counting = CountingOutputStream(BufferedOutputStream(output, 32 * 1024))
        val totalObjects = 2 + pageCount * 3
        val offsets = LongArray(totalObjects + 1)

        fun writeAscii(text: String) {
            counting.write(text.toByteArray(Charsets.US_ASCII))
        }

        fun writeObj(id: Int, body: String) {
            offsets[id] = counting.bytesWritten
            writeAscii("$id 0 obj\n$body\nendobj\n")
        }

        fun writeStreamObj(id: Int, dictionary: String, data: ByteArray) {
            offsets[id] = counting.bytesWritten
            writeAscii("$id 0 obj\n$dictionary\nstream\n")
            counting.write(data)
            writeAscii("\nendstream\nendobj\n")
        }

        writeAscii("%PDF-1.4\n")
        counting.write(BINARY_COMMENT)

        // Obj 1: Catalog
        writeObj(1, "<< /Type /Catalog /Pages 2 0 R >>")

        // Obj 2: Pages root
        val kids = (0 until pageCount).joinToString(" ") { "${3 + it * 3} 0 R" }
        writeObj(2, "<< /Type /Pages /Count $pageCount /Kids [$kids] >>")

        for (i in 0 until pageCount) {
            val page = nextPage(i)
            val pageObjId = 3 + i * 3
            val imgObjId = 4 + i * 3
            val contentObjId = 5 + i * 3

            val wPt = page.pageWidthPt.coerceAtLeast(1)
            val hPt = page.pageHeightPt.coerceAtLeast(1)
            val jpeg = page.jpegBytes
            val hasImage = jpeg != null && jpeg.isNotEmpty() &&
                page.imgWidthPx > 0 && page.imgHeightPx > 0

            if (hasImage) {
                require(
                    page.drawWidthPt.isFinite() && page.drawHeightPt.isFinite() &&
                        page.drawLeftPt.isFinite() && page.drawBottomPt.isFinite() &&
                        page.drawWidthPt > 0f && page.drawHeightPt > 0f
                ) {
                    "Invalid PDF draw rect for page $i: " +
                        "(${page.drawLeftPt}, ${page.drawBottomPt}, ${page.drawWidthPt}, ${page.drawHeightPt})"
                }
                writeObj(
                    pageObjId,
                    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 $wPt $hPt] " +
                        "/Resources << /XObject << /Im0 $imgObjId 0 R >> >> " +
                        "/Contents $contentObjId 0 R >>"
                )
                writeStreamObj(
                    imgObjId,
                    "<< /Type /XObject /Subtype /Image /Width ${page.imgWidthPx} " +
                        "/Height ${page.imgHeightPx} /ColorSpace /DeviceRGB " +
                        "/BitsPerComponent 8 /Filter /DCTDecode /Length ${jpeg.size} >>",
                    jpeg
                )
                val content = "1 1 1 rg 0 0 $wPt $hPt re f " +
                    "q ${fmt(page.drawWidthPt)} 0 0 ${fmt(page.drawHeightPt)} " +
                    "${fmt(page.drawLeftPt)} ${fmt(page.drawBottomPt)} cm /Im0 Do Q\n"
                val contentBytes = content.toByteArray(Charsets.US_ASCII)
                writeStreamObj(
                    contentObjId,
                    "<< /Length ${contentBytes.size} >>",
                    contentBytes
                )
            } else {
                writeObj(
                    pageObjId,
                    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 $wPt $hPt] " +
                        "/Resources << >> /Contents $contentObjId 0 R >>"
                )
                writeObj(imgObjId, "null")
                val contentBytes = "1 1 1 rg 0 0 $wPt $hPt re f\n".toByteArray(Charsets.US_ASCII)
                writeStreamObj(
                    contentObjId,
                    "<< /Length ${contentBytes.size} >>",
                    contentBytes
                )
            }
        }

        val xrefOffset = counting.bytesWritten
        writeAscii("xref\n0 ${totalObjects + 1}\n")
        writeAscii("0000000000 65535 f \n")
        for (id in 1..totalObjects) {
            writeAscii(String.format(Locale.US, "%010d 00000 n \n", offsets[id]))
        }
        writeAscii(
            "trailer\n<< /Size ${totalObjects + 1} /Root 1 0 R >>\n" +
                "startxref\n$xrefOffset\n%%EOF\n"
        )
        counting.flush()
        return counting.bytesWritten
    }

    private fun fmt(value: Float): String = String.format(Locale.US, "%.3f", value)
}
