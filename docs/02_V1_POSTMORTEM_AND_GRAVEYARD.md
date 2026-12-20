# 02 — DocScan AI v1 Forensic Post-Mortem & Graveyard

> **Source archive:** `C:\Users\Kuzey\Desktop\DocScanAI` (latest release: `v0.3.18`, `versionCode 21`, experiments `H1`–`H68`).
> **Purpose:** Preserve every hard-won measurement, identify the proven modules worth porting cleanly into v2, and prevent future agents from wasting weeks repeating dead ends.

---

## 1. Measured v1 Baseline Numbers

### 1.1 `holdout42` (42 fresh real photos, `v0.3.18`, SAM mask referee)
- **Raw detector score (IoU ≥ 0.85):** **23 / 42 (55%)**, mean IoU **0.756** (11 UNDER, 3 OVER, 5 PART).
- **Referee error discovered (`h62`):** On **5 of 16** short photos (`192445`, `192352`, `192356`, `192455`, `192351`), SAM's mask over-covered the fanned stack of pages angled *behind* the front page (64–100% of the missed area sat above the front page). Real detector misses ≈ **11 / 42**, not 16.
- **4-Corner Geometric Ceiling (`h66`):**
  - Median best-possible 4-corner quad IoU: **0.98**
  - Reachable at IoU ≥ 0.85: **40 / 42 (95%)**
  - Photos where NO quad can exceed 0.90: only **2 / 42** (`192444` sticker ambiguity, `192445` fanned stack referee case).
  - **Core proof:** The bottleneck is **quad CHOICE**, NOT quad shape! Polygonal cropping is NOT needed to fix coverage.
- **One-Leaf Locks on Two-Page Spreads (`h67` / `h67b`):**
  - `holdout42`: **6 / 42 (14%)** locked cleanly onto only one leaf of an open spread (precision ≥ 0.95). Extending to the full spread raises IoU from `0.43–0.65` → **`0.90–0.96`**.
  - `owner110`: **9 / 94 (10%)** showed the exact same signature — proving this is a systemic formulation weakness of single-page corner models.

### 1.2 `owner110` (116 real photos, `v0.3.16`, oracle annotation referee)
- After excluding **9 broken oracle annotations** (collapsed zero-area/corner-pinned boxes), 95 detections were scoreable:
  - **v0.3.15 → v0.3.16:** Detected `97 → 104`, AI (`CORNER_MODEL`) `33 → 79`, `CLASSICAL_FALLBACK` `64 → 25`, no-detection `19 → 12`.
  - Strict match (`IoU ≥ 0.5`): `40/88 (45%)` → **`44/95 (46%)`**, mean IoU `0.459 → 0.480`.
- **Two real input-pipeline wins discovered in v0.3.16:**
  1. **Letterbox + cubic resampling vs aspect-squash + bilinear:** `Bitmap.createScaledBitmap(256, 256)` stretched 4:3 stills vertically by 33%. Switching to aspect-preserving letterbox with flat gray padding + cubic interpolation nearly **doubled** raw AI locks (**30 → 61**; matching quads **23 → 42**).
  2. **6-crop rescue (still-only):** When full-frame peaks fail, retrying 4 overlapping quadrants + center crop gained **+10** photos (`42 → 52`).
- **Myth busted — paper colour:** White/neutral pages missed at **21%** (7/33), green/coloured pages at **22%** (2/9), tinted pages at **5%** (3/65). Paper colour was **not** a primary failure driver.
- **Latency (`h63`):** After removing unused M-LSD calls in `0.3.18`, median detection dropped to **39 ms** (`holdout42`) / **51 ms** (`owner110`).

---

## 2. Proven v1 Modules — Port Cleanly to v2

Do **not** reinvent these wheels; port them cleanly into v2 packages during Phase 3:

| v1 Source File (under `Desktop\DocScanAI\app\src\main\java\com\docscanai\`) | Why It Works / Measured Win |
|---|---|
| `imaging/NeuralGridDewarp.kt` + `WarpPolicy.kt` | **UVDoc 45×31 grid** composed with 4-corner homography into **ONE `Imgproc.remap()`** directly on the original full-res still. Sharpness ratio **`1.0067×`** (vs `0.754×` image→image), native heap **`290.5 MB`** (vs `638 MB`), adaptive residual clamp keeps flat pages homography-only, deterministic CPU ORT session. |
| `imaging/ClassicalEnhancer.kt` | Deterministic OpenCV pipeline: Gaussian background-divide shadow removal, clamped gray-world WB (`[0.85, 1.18]`), 0.5/99.5% auto-levels, LAB CLAHE (clip 2.0, 8×8), Sauvola B&W + `0.4 px` anti-alias. |
| `camera/CameraController.kt` + `capture/PreviewFrameMapping.kt` | **4:3 single-stream WYSIWYG parity** (`Preview` + `ImageCapture` both 4:3, `PreviewView` `FIT_CENTER`) so what appears on screen matches the captured still exactly. |
| `capture/AutoCaptureStability.kt` + `CaptureStateMachine.kt` | Proven UX invariants: IoU ≥ 0.85 across frames, ≥ 350 ms hold, content-MAD motion guard, duplicate capture suppression (IoU ≥ 0.95 & MAD ≤ 0.02), 2.5 s cooldown, **manual shutter always bypasses gates**. |
| `models/ModelDownloadWorker.kt` + `ModelRegistry.kt` | Resumable HTTPS `Range` `.part` downloader with **multi-file per-artifact byte count + SHA-256 verification** (deletes directory on any mismatch). |
| `pdf/AndroidPdfExporter.kt` | Zero-dependency platform `android.graphics.pdf.PdfDocument` + MediaStore publishing with safe fallback chain (`Documents → Downloads → DCIM → app external`). |
| `gradle.properties` & release signing | Pins `org.gradle.java.home=C:/Program Files/Java/jdk-21` (avoids JDK 25 break). Keep v1 keystore SHA-256 (`7a697707...`) if shipping v2 as an in-place upgrade to `com.docscanai`. |

**Critical silent bug caught in v1 (never repeat!):**
> `Utils.bitmapToMat(bitmap, mat)` returns **RGBA** (4 channels). Copying directly into a **3-channel BGR/RGB** canvas fails **silently without throwing** in OpenCV, feeding pure gray padding to the model. Always explicitly convert `COLOR_RGBA2RGB` / `COLOR_RGBA2BGR` and assert non-empty input tensors!

---

## 3. The Graveyard of Rejected Approaches (10 Hard-Won Lessons)

Do **not** re-implement any of these unless you have new, falsifying evidence:

| # | Approach | v1 Subtask | Measured Result | Root Cause |
|---|---|---|---|---|
| 1 | **Bigger 4-corner heatmap (`FastViT-SA24`, 83 MB)** | H29 | **11/12** slivers merged vs 7/12 LCNet100; 86.5 ms vs 33 ms | Formulation limit: any single-page 4-corner regressor puts corners on paper edges, mixing leaf and spread boundaries. |
| 2 | **`M-LSD` line-segment spread splitting** | H30–H31, 0.3.17–0.3.18 | Damaged **36 of 38** real photos it touched; added +73 ms/frame | Real printed text, tables, and workbook borders create false "gutter" lines. Disabled in 0.3.17, skipped in 0.3.18. |
| 3 | **`DexiNed` edge map for page detection** | H4 | Open contours caused corners to shoot off to frame borders (`bench_docunet_48`/`45`) | Edge maps lack object-level semantics; per-contour `approxPolyDP` cannot close broken borders. |
| 4 | **Luma-walk outward edge extension** | H68 | Fired 29, helped 9, **hurt 19** | White page on white table has zero luma step — the walk runs off the page. |
| 5 | **Ink / margin / enclosure ring guards** | H40, H65 | `border_ink` AUC **0.462**, `ink_ratio` AUC **0.529**, `paper` AUC **0.306** | Stacked paper behind a page has paper/ink outside the quad too; text score saturates on any textured region. |
| 6 | **Outward ink-threshold extension (`INK_MIN = 0.08`)** | H68b | Only **+2 / 42** gain on `holdout42` | Fragile tuned threshold; risks overfitting holdout and merging a page with a magazine underneath. |
| 7 | **Classical faint-pencil enhancement (amplitude + Frangi/Hessian)** | H23, H25 | +134% blank paper noise, 3.5× disconnected components, only +5.27% contrast | Faint graphite depth (20.2 levels) ≈ paper grain (13.5 levels). Threshold/CLAHE cannot separate them without destroying the page. |
| 8 | **`UVDoc` image→image at 2048 px** | H6, H7 | **638 MB** native heap, **0.754×** sharpness vs classical | Running an encoder-decoder at 8.6× its 712×488 training resolution wastes RAM and softens fine strokes. |
| 9 | **`XNNPACK` on dynamic UVDoc & `NNAPI`** | H27 | `SIGABRT` crash on dynamic UVDoc; NNAPI deprecated on Android 15 | Use static-shape ONNX exports and benchmark CPU EP first. |
| 10 | **`SAM 2.1` as unverified automated GT** | H36, h62 | Synthetic bookspread 3.51% err / 0.855 IoU; **real annotated 16.98% err / 0.517 IoU**; 5/16 fanned-stack over-coverage | SAM sees the whole sheet/stack rather than distinguishing target front leaf vs background page. **Use ONLY as pre-annotation proposal tool with human review.** |

---

## 4. Existing Local Data Inventory (Ready for Phase 1)

| Dataset / Asset | Location | Verified Count | Usage in v2 |
|---|---|---|---|
| **Private Owner Corpus** (`owner110` + `holdout42` + extras) | `C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner\` | **158 `.jpg` files** | Primary real-world dataset (group by book/session before splitting! **PRIVATE — never commit**) |
| **Real Open-Book Spreads** | `E:\DocScanAI-cache\bookspread_real\` | **41 files** | Crucial stress test & spread training/eval data |
| **Faint Pencil Pages** | `E:\DocScanAI-cache\pencil\` | **102 files** | Enhancement regression test set |
| **Gallery / Misc Test Images** | `E:\DocScanAI-cache\gallery\` | **802 files** | Audit for negative room / clutter / diverse lighting examples |
| **SAM 2.1 Hiera Large ONNX** | `E:\DocScanAI-cache\sam\` | **6 files (911 MB)** | Local/offline pre-annotation proposal generator (human-in-the-loop only) |
| **Pinned v1 Primary Models** | `ModelRegistry.kt` in v1 repo | `m1c_detect` (4.8 MB), `m2_dewarp_grid` (31.8 MB) | Keep `m2_dewarp_grid` (`UVDoc 45×31`) for v2! |

> **Gap noted from v1:** Earlier v1 tuning evaluated mainly on `owner110` and `holdout42`, while `bookspread_real` and `pencil`/`live_room` were under-used. Phase 1 must bring **all** real sets into the unified evaluation harness.
