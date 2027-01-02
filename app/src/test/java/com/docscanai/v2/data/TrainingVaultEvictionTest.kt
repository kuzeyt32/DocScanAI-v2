package com.docscanai.v2.data

import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class TrainingVaultEvictionTest {

    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun selectEvictionOrder_evictsUncorrectedOldestFirstBeforeManuallyCorrected() {
        val correctedOld = tmp.newFile("corrected_old.json").apply {
            writeText("""{"id":"a","manually_corrected": true}""")
            setLastModified(1000L)
        }
        val uncorrectedMid = tmp.newFile("uncorrected_mid.json").apply {
            writeText("""{"id":"b","manually_corrected": false}""")
            setLastModified(2000L)
        }
        val uncorrectedNew = tmp.newFile("uncorrected_new.json").apply {
            writeText("""{"id":"c"}""")
            setLastModified(3000L)
        }

        val ordered = TrainingVault.selectEvictionOrder(
            listOf(uncorrectedNew, correctedOld, uncorrectedMid)
        )

        assertEquals(
            listOf(uncorrectedMid.name, uncorrectedNew.name, correctedOld.name),
            ordered.map { it.name }
        )
    }
}
