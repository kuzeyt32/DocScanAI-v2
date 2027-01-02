package com.docscanai.v2.core.util

import androidx.exifinterface.media.ExifInterface
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class BitmapUtilsExifTest {

    @Test
    fun isExifSwapped_matchesOnlyQuarterTurnAndTransposeOrientations() {
        assertFalse(BitmapUtils.isExifSwapped(ExifInterface.ORIENTATION_NORMAL))
        assertFalse(BitmapUtils.isExifSwapped(ExifInterface.ORIENTATION_ROTATE_180))
        assertFalse(BitmapUtils.isExifSwapped(ExifInterface.ORIENTATION_FLIP_HORIZONTAL))
        assertFalse(BitmapUtils.isExifSwapped(ExifInterface.ORIENTATION_FLIP_VERTICAL))

        assertTrue(BitmapUtils.isExifSwapped(ExifInterface.ORIENTATION_ROTATE_90))
        assertTrue(BitmapUtils.isExifSwapped(ExifInterface.ORIENTATION_ROTATE_270))
        assertTrue(BitmapUtils.isExifSwapped(ExifInterface.ORIENTATION_TRANSPOSE))
        assertTrue(BitmapUtils.isExifSwapped(ExifInterface.ORIENTATION_TRANSVERSE))
    }

    @Test
    fun uprightDimensions_swapsOnlyWhenOrientationSwapsAxes() {
        assertEquals(4000 to 3000, BitmapUtils.uprightDimensions(4000, 3000, ExifInterface.ORIENTATION_NORMAL))
        assertEquals(4000 to 3000, BitmapUtils.uprightDimensions(4000, 3000, ExifInterface.ORIENTATION_ROTATE_180))
        assertEquals(4000 to 3000, BitmapUtils.uprightDimensions(4000, 3000, ExifInterface.ORIENTATION_FLIP_HORIZONTAL))
        assertEquals(4000 to 3000, BitmapUtils.uprightDimensions(4000, 3000, ExifInterface.ORIENTATION_FLIP_VERTICAL))

        assertEquals(3000 to 4000, BitmapUtils.uprightDimensions(4000, 3000, ExifInterface.ORIENTATION_ROTATE_90))
        assertEquals(3000 to 4000, BitmapUtils.uprightDimensions(4000, 3000, ExifInterface.ORIENTATION_ROTATE_270))
        assertEquals(3000 to 4000, BitmapUtils.uprightDimensions(4000, 3000, ExifInterface.ORIENTATION_TRANSPOSE))
        assertEquals(3000 to 4000, BitmapUtils.uprightDimensions(4000, 3000, ExifInterface.ORIENTATION_TRANSVERSE))
    }
}
