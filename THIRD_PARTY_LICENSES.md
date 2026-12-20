# Third-Party Licenses — DocScan AI v2

DocScan AI v2 includes or optionally downloads the following third-party models and libraries:

## 1. FairScan Segmentation Model v1.2.0 & Quad Extractor (`GPL-3.0`)
- **Upstream:** `https://github.com/pynicolas/fairscan-segmentation-model` (release `v1.2.0`) and `pynicolas/fairscan` (`ContourOrientation` contour-to-quad algorithm)
- **Author:** Pierre-Yves Nicolas
- **License:** GNU General Public License v3.0 (GPL-3.0)
- **Full license text:** Bundled at `app/src/main/assets/licenses/FAIRSCAN_GPL3_LICENSE.txt`
- **Local asset:** `app/src/main/assets/models/fairscan_v1.2.0_fp32.onnx` (exported reproducibly from `fairscan-segmentation-model.pt` via `tools/export_fairscan_onnx.py`)
- **SHA-256 (exported FP32 ONNX):** `423e1bb875c1c22ea3e0207bf1b6143a77212ff41253ba002e59dc4f1fed45d2`
- **Note:** Because FairScan components are GPL-3.0, any redistribution of DocScan AI v2 must comply with GPL-3.0 terms. DocScan AI v2 is developed primarily for personal use.

## 2. UVDoc 45×31 Grid Dewarp (`Apache-2.0`)
- **Upstream:** `https://huggingface.co/fredcallagan/uvdoc-grid-onnx` (derived from `PaddlePaddle/UVDoc_onnx` / UVDoc)
- **License:** Apache License 2.0 (optional one-time in-app download; not bundled inside APK)

## 3. Core Android & CV Dependencies
- **OpenCV for Android (`org.opencv:opencv:4.12.0`):** Apache License 2.0
- **ONNX Runtime Android (`com.microsoft.onnxruntime:onnxruntime-android:1.22.0`):** MIT License
- **AndroidX / CameraX / Jetpack Compose / Material3 / WorkManager / DataStore:** Apache License 2.0
- **OkHttp (`com.squareup.okhttp3:okhttp:4.12.0`):** Apache License 2.0
- **Coil (`io.coil-kt:coil-compose:2.7.0`):** Apache License 2.0
- **Accompanist Permissions (`com.google.accompanist:accompanist-permissions:0.36.0`):** Apache License 2.0
