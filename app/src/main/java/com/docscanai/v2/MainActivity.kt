package com.docscanai.v2

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.docscanai.v2.ui.navigation.AppNavHost
import com.docscanai.v2.ui.theme.DocScanTheme

/** Single Activity hosting the whole Compose UI (ARCHITECTURE.md §1). */
class MainActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            DocScanTheme {
                AppNavHost()
            }
        }
    }
}
