# Third-Party Licenses — DocScan AI v2

DocScan AI v2 (`v2.1.0`, `com.docscanai.v2`) includes or optionally downloads the following third-party models and libraries:

## 1. Clean-Room Mask-to-Quad Extractor (`Apache-2.0`)
- **Files:** `MaskQuadExtractor.kt` and `QuadGeometry.kt` (greedy minimum-area circumscribing quad + IRLS Huber outer refit + asymmetric soft-IoU).
- **License:** Apache License 2.0 (original clean-room implementation).
- **Note:** Legacy FairScan `GPL-3.0` extractor (`FairScanMaskQuadExtractor.kt`), `FAIRSCAN_GPL3_LICENSE.txt`, and `MobileCLIP2-S0` (`apple-amlr`) assets have been removed from the repository and APK.

## 2. Bundled On-Device Detection Models (Personal-Use Pre-Launch State)
- **`live_student_256_w16.onnx` (`2.97 MB`, `256×256` dual-head):** `MobileNetV4-Conv-Small` (`Apache-2.0` backbone via `timm`) + pure-XNNPACK `LiteBNFPN` (`probs` + `doc_prob`).
- **`stage2_convnext_small_640_w16.onnx` (`103.35 MB`, `640×640`):** `ConvNeXt-Small` (`MIT` / `Apache-2.0` backbone via `timm` / `smp`) + `FPN`.
- **Pre-launch provenance note:** Current personal-use weights bundled locally were trained/distilled using FairScan/DocCorner data. Prior to any public Play Store / ad-supported release, both `.onnx` weights will be replaced by `commercial_clean` weights trained strictly on owned real-photo data ([`docs/08_OWNED_DATA_COLLECTION_PROTOCOL.md`](docs/08_OWNED_DATA_COLLECTION_PROTOCOL.md)) and permissive commercial-safe packs.

## 3. UVDoc 45×31 Grid Dewarp (`Apache-2.0`)
- **Upstream:** `https://huggingface.co/fredcallagan/uvdoc-grid-onnx` (derived from `PaddlePaddle/UVDoc_onnx` / UVDoc)
- **License:** Apache License 2.0 (optional one-time in-app download; not bundled inside APK).

## 4. Core Android & CV Dependencies
- **OpenCV for Android (`org.opencv:opencv:4.12.0`):** Apache License 2.0
- **ONNX Runtime Android (`com.microsoft.onnxruntime:onnxruntime-android:1.22.0`):** MIT License
- **AndroidX / CameraX / Jetpack Compose / Material3 / WorkManager / DataStore:** Apache License 2.0
- **OkHttp (`com.squareup.okhttp3:okhttp:4.12.0`):** Apache License 2.0
- **Coil (`io.coil-kt:coil-compose:2.7.0`):** Apache License 2.0
