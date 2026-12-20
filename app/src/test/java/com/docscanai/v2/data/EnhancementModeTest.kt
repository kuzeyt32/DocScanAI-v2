package com.docscanai.v2.data

import org.junit.Assert.assertEquals
import org.junit.Test

class EnhancementModeTest {

    @Test
    fun fromId_parsesUncutAndAllKnownModes() {
        assertEquals(EnhancementMode.UNCUT, EnhancementMode.fromId("uncut"))
        assertEquals(EnhancementMode.ORIGINAL, EnhancementMode.fromId("original"))
        assertEquals(EnhancementMode.ENHANCED, EnhancementMode.fromId("enhanced"))
        assertEquals(EnhancementMode.BW, EnhancementMode.fromId("bw"))
    }

    @Test
    fun fromId_unknownOrNullDefaultsToEnhanced() {
        assertEquals(EnhancementMode.ENHANCED, EnhancementMode.fromId(null))
        assertEquals(EnhancementMode.ENHANCED, EnhancementMode.fromId("invalid_mode"))
    }

    @Test
    fun allIds_areUnique() {
        val ids = EnhancementMode.entries.map { it.id }
        assertEquals(4, ids.size)
        assertEquals(ids.size, ids.toSet().size)
    }
}
