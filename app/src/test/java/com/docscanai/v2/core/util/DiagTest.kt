package com.docscanai.v2.core.util

import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class DiagTest {

    @get:Rule
    val tmp = TemporaryFolder()

    @After
    fun tearDown() {
        Diag.initForTesting(tmp.root, enabled = false)
    }

    @Test
    fun disabledDiagnostics_writesNothingToDisk() {
        val dir = tmp.newFolder("diag_disabled")
        Diag.initForTesting(dir, enabled = false)

        Diag.log("Stage", "should not be written")
        Diag.warn("Stage", "warn not written")
        Diag.error("Stage", "error not written")
        Diag.flushAndAwaitForTesting()

        assertEquals(0L, Diag.logSizeBytes())
        assertFalse(File(dir, "diag_trace.log").exists())
        assertFalse(File(dir, ".nomedia").exists())
    }

    @Test
    fun enabledDiagnostics_createsNoMediaAndWritesTimestampedLines() {
        val dir = tmp.newFolder("diag_enabled")
        Diag.initForTesting(dir, enabled = true)

        Diag.log("Timing", "page=abc tot=1234ms")
        Diag.flushAndAwaitForTesting()

        val noMedia = File(dir, ".nomedia")
        val logFile = File(dir, "diag_trace.log")
        assertTrue(noMedia.exists())
        assertTrue(logFile.exists())
        val content = logFile.readText()
        assertTrue("Expected ISO timestamp line, got: $content",
            Regex("""\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3} D \[Timing] page=abc tot=1234ms""").containsMatchIn(content))
        assertTrue(Diag.logSizeBytes() > 0L)
    }

    @Test
    fun logRotation_rollsOverToBackupWhenExceedingMaxBytes() {
        val dir = tmp.newFolder("diag_rotate")
        Diag.initForTesting(dir, enabled = true, maxBytes = 256L)

        repeat(10) { i ->
            Diag.log("Timing", "entry=$i payload=" + "x".repeat(48))
        }
        Diag.flushAndAwaitForTesting()

        val primary = File(dir, "diag_trace.log")
        val backup = File(dir, "diag_trace.log.1")
        assertTrue("Primary log should exist", primary.exists())
        assertTrue("Backup log should exist after rotation", backup.exists())
        assertTrue(primary.length() > 0L)
        assertTrue(backup.length() > 256L)
    }

    @Test
    fun clearLogs_deletesPrimaryAndBackupAndResetsSizeToZero() {
        val dir = tmp.newFolder("diag_clear")
        Diag.initForTesting(dir, enabled = true, maxBytes = 128L)

        repeat(8) { i ->
            Diag.log("Timing", "clear-test=$i payload=" + "y".repeat(40))
        }
        Diag.flushAndAwaitForTesting()
        assertTrue(Diag.logSizeBytes() > 0L)

        val latch = CountDownLatch(1)
        Diag.clearLogs { latch.countDown() }
        assertTrue(latch.await(5, TimeUnit.SECONDS))

        assertEquals(0L, Diag.logSizeBytes())
        assertFalse(File(dir, "diag_trace.log").exists())
        assertFalse(File(dir, "diag_trace.log.1").exists())
    }

    @Test
    fun errorWithLongThrowable_truncatesStackTraceAndFlushes() {
        val dir = tmp.newFolder("diag_throwable")
        Diag.initForTesting(dir, enabled = true)

        val longMsg = "boom-" + "Z".repeat(3000)
        Diag.error("Stage", "failed", RuntimeException(longMsg))
        Diag.flushAndAwaitForTesting()

        val content = File(dir, "diag_trace.log").readText()
        assertTrue("Expected error marker", content.contains("E [Stage] failed"))
        assertTrue("Expected truncation marker", content.contains("…(truncated)"))
    }

    @Test
    fun flushForCrash_flushesBufferedDebugLineWithinTimeout() {
        val dir = tmp.newFolder("diag_crash_flush")
        Diag.initForTesting(dir, enabled = true)

        Diag.log("Stage", "buffered-before-crash")
        Diag.flushForCrash()

        val logFile = File(dir, "diag_trace.log")
        assertTrue("Expected log file to exist after flushForCrash", logFile.exists())
        val content = logFile.readText()
        assertTrue("Expected buffered debug line on disk, got: $content", content.contains("buffered-before-crash"))
    }
}
