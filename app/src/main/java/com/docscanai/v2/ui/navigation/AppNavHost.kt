package com.docscanai.v2.ui.navigation

import androidx.compose.runtime.Composable
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import com.docscanai.v2.ui.screens.camera.CameraScreen
import com.docscanai.v2.ui.screens.edit.PageEditScreen
import com.docscanai.v2.ui.screens.export.ExportPdfScreen
import com.docscanai.v2.ui.screens.library.LibraryScreen
import com.docscanai.v2.ui.screens.onboarding.ModelDownloadScreen
import com.docscanai.v2.ui.screens.review.PageReviewScreen
import com.docscanai.v2.ui.screens.settings.SettingsScreen
import com.docscanai.v2.ui.screens.splash.SplashScreen
import com.docscanai.v2.ui.screens.viewer.PageViewerScreen
import com.docscanai.v2.ui.session.ScanSessionViewModel

@Composable
fun AppNavHost(startDestination: String = Routes.SPLASH) {
    val navController = rememberNavController()
    val sessionViewModel: ScanSessionViewModel = viewModel(factory = ScanSessionViewModel.Factory)

    fun safePopBackStack() {
        if (navController.currentBackStackEntry?.lifecycle?.currentState == Lifecycle.State.RESUMED) {
            navController.popBackStack()
        }
    }

    fun safeNavigate(route: String) {
        if (navController.currentBackStackEntry?.lifecycle?.currentState == Lifecycle.State.RESUMED) {
            navController.navigate(route) { launchSingleTop = true }
        }
    }

    NavHost(navController = navController, startDestination = startDestination) {
        composable(Routes.SPLASH) {
            SplashScreen(
                onModelsReady = {
                    navController.navigate(Routes.CAMERA) {
                        popUpTo(Routes.SPLASH) { inclusive = true }
                        launchSingleTop = true
                    }
                },
                onModelsMissing = {
                    navController.navigate(Routes.MODEL_DOWNLOAD) {
                        popUpTo(Routes.SPLASH) { inclusive = true }
                        launchSingleTop = true
                    }
                }
            )
        }

        composable(Routes.MODEL_DOWNLOAD) {
            ModelDownloadScreen(
                onContinue = {
                    navController.navigate(Routes.CAMERA) {
                        popUpTo(Routes.MODEL_DOWNLOAD) { inclusive = true }
                        launchSingleTop = true
                    }
                }
            )
        }

        composable(Routes.CAMERA) {
            CameraScreen(
                viewModel = sessionViewModel,
                onOpenReview = { safeNavigate(Routes.REVIEW) },
                onOpenLibrary = { safeNavigate(Routes.LIBRARY) },
                onOpenSettings = { safeNavigate(Routes.SETTINGS) }
            )
        }

        composable(Routes.REVIEW) {
            PageReviewScreen(
                viewModel = sessionViewModel,
                onOpenPage = { pageId -> safeNavigate(Routes.viewerPage(pageId)) },
                onEditPage = { pageId -> safeNavigate(Routes.editPage(pageId)) },
                onExport = { safeNavigate(Routes.EXPORT) },
                onAddMore = {
                    if (!navController.popBackStack(Routes.CAMERA, inclusive = false)) {
                        navController.navigate(Routes.CAMERA) { launchSingleTop = true }
                    }
                }
            )
        }

        composable(
            route = Routes.VIEWER,
            arguments = listOf(navArgument(Routes.ARG_PAGE_ID) { type = NavType.StringType })
        ) { backStackEntry ->
            PageViewerScreen(
                viewModel = sessionViewModel,
                startPageId = backStackEntry.arguments?.getString(Routes.ARG_PAGE_ID).orEmpty(),
                onClose = { safePopBackStack() },
                onEditPage = { pageId -> safeNavigate(Routes.editPage(pageId)) }
            )
        }

        composable(
            route = Routes.EDIT,
            arguments = listOf(navArgument(Routes.ARG_PAGE_ID) { type = NavType.StringType })
        ) { backStackEntry ->
            PageEditScreen(
                pageId = backStackEntry.arguments?.getString(Routes.ARG_PAGE_ID).orEmpty(),
                viewModel = sessionViewModel,
                onDone = { safePopBackStack() }
            )
        }

        composable(Routes.EXPORT) {
            ExportPdfScreen(
                viewModel = sessionViewModel,
                onBack = { safePopBackStack() },
                onNewScan = {
                    sessionViewModel.clear()
                    navController.navigate(Routes.CAMERA) {
                        popUpTo(Routes.CAMERA) { inclusive = false }
                        launchSingleTop = true
                    }
                },
                onOpenLibrary = { safeNavigate(Routes.LIBRARY) }
            )
        }

        composable(Routes.LIBRARY) {
            LibraryScreen(onBack = { safePopBackStack() })
        }

        composable(Routes.SETTINGS) {
            SettingsScreen(onBack = { safePopBackStack() })
        }
    }
}
