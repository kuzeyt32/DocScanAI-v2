# AGENTS.md — DocScan AI v2 Master Agent Guide

> **Read this file first before touching any code, model, or script in this repository.**
> DocScan AI v2 is a clean-slate rebuild informed by 68 measured experiments in v1 (`0.3.18`) and primary engineering research on industry-leading mobile scanners.

## 1. Mission & Product Goals

**Goal:** Build a native Android document and book scanner that rivals **CamScanner**, **Adobe Scan**, and **vFlat** in scan quality while beating them in **speed, privacy, and zero bloat**:
- **100% on-device at runtime** (no cloud APIs, no login, no telemetry).
- **Zero ads, zero paywalls, zero watermarks.**
- **Fast continuous multi-page loop** (~1 s confirmation toast, immediate return to viewfinder).
- **License policy (Updated 2026-12-20):** Personal-use priority — **GPL-3.0 is acceptable** for the bundled **FairScan v1.2.0** segmentation model and its `ContourOrientation` quad extractor (with full GPL-3.0 attribution in `THIRD_PARTY_LICENSES.md` and `app/src/main/assets/licenses/FAIRSCAN_GPL3_LICENSE.txt`). All other components remain Apache-2.0 / MIT. Never ship unverified re-hosted weights without clear provenance.

## 2. Documentation Map

| File | Purpose | Read when... |
|---|---|---|
| [`README.md`](README.md) | Human-facing overview & current phase status | Orienting on the project |
| [`docs/README.md`](docs/README.md) | Full reading guide & lookup index | Looking for the right spec |
| [`docs/01_INDUSTRY_RESEARCH.md`](docs/01_INDUSTRY_RESEARCH.md) | How Scanner Pro, Genius Scan, Adobe Scan, vFlat, CamScanner, ML Kit & SOTA open-source models (2023–2026) work + license audit | Choosing models, algorithms, or pipeline patterns |
| [`docs/02_V1_POSTMORTEM_AND_GRAVEYARD.md`](docs/02_V1_POSTMORTEM_AND_GRAVEYARD.md) | Measured v1 (`0.3.18`) baseline, proven modules to port, and **10 rejected dead ends** | Before proposing any detector, heuristic, or enhancement idea |
| [`docs/03_SYSTEM_ARCHITECTURE_V2.md`](docs/03_SYSTEM_ARCHITECTURE_V2.md) | Full working logic (preview, capture, decision layer, single-remap dewarp, enhancement, PDF), Android package blueprint & latency budgets | Designing or implementing Android / CV / ML code |
| [`docs/04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md`](docs/04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md) | Custom 3-class (`page`, `gutter`, `hand`) instance segmenter, dataset split, synthetic factory & Google Colab workflow | Preparing datasets, training, exporting, or quantizing models |
| [`docs/05_EVALUATION_AND_AGENT_PROTOCOL.md`](docs/05_EVALUATION_AND_AGENT_PROTOCOL.md) | Hard ship gates, rotation invariance checks, reproducible harness spec & Phase 0–4 roadmap | Running evaluations, claiming gains, or shipping releases |
| [`docs/HANDOFF_CACHYOS.md`](docs/HANDOFF_CACHYOS.md) | Zero-assumption fresh-start handoff guide for CachyOS (Linux + RX 9070 XT ROCm) | Resuming on a fresh CachyOS Linux install |

## 3. Local Machine & Donor Assets Map (Verified Paths)

| Asset | Path | Notes |
|---|---|---|
| **v2 Clean Workspace** | `C:\Users\Kuzey\.gemini\antigravity\scratch\DocScanAI-v2` | Active project root (this repo) |
| **v1 Archive / Donor Repo** | `C:\Users\Kuzey\Desktop\DocScanAI` | **READ-ONLY archive** (`0.3.18`, `versionCode 21`). Port proven imaging/PDF modules cleanly; do NOT patch v1 directly. Keystore cert SHA-256: `7a6977076f2c16e1c521b9301339ec9196aaac6f6a7641d7ec3fc965854253dc` |
| **Shared SDK & Dataset Cache** | `E:\DocScanAI-cache\` | Contains `android-sdk`, `user-gradle`, `avd`, `bookspread_real` (**41 files**), `gallery` (**802 files**), `pencil` (**102 files**), `sam` (**6 files**, 911 MB SAM 2.1 Hiera Large ONNX) |
| **Private Owner Corpus** | `C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner\` | **158 real `.jpg` photos** — **PRIVATE**: never commit to git or upload to public repos/HF |
| **Host JDK 21 (Pinned)** | `C:/Program Files/Java/jdk-21` | **Important:** machine default JDK is 25, which breaks Gradle 8.10.2. Always pin `org.gradle.java.home` to JDK 21 |
| **Android SDK (Primary)** | `C:/Users/Kuzey/AppData/Local/Android/Sdk` | Cached copy also exists at `E:\DocScanAI-cache\android-sdk` |
| **Target Physical Device** | Samsung Galaxy S25 FE (`arm64-v8a`) | Exynos 2400, 8 GB RAM, Android 15 (One UI 8 class). Always verify CPU-EP latency on ARM64 |

## 4. Non-Negotiable Agent Rules

1. **Sealed Evaluation Split:** Group user photos by physical book / capture session BEFORE splitting. Seal the test split (~35%) and open it **exactly once** at final Phase 4 evaluation. Never tune thresholds, augmentations, or heuristics on the test split.
2. **Script-Backed Numbers Only:** Every accuracy, IoU, latency, or memory claim must be produced by a versioned script in this repo with saved JSON/log output. No unmeasured claims.
3. **Photo-by-Photo Regression Reporting:** Never hide regressions behind averages. Report both gains and losses per photo.
4. **License Policy (Updated 2026-12-20):** Personal-use priority allows **GPL-3.0** specifically for FairScan v1.2.0 (`DeepLabV3+ MobileNetV2` segmentation weights + `ContourOrientation` quad extractor, attributed under GPL-3.0). Keep all other components **Apache-2.0** or **MIT**. Never ship `Ultralytics YOLOv8/11` (AGPL-3.0), `DocTr`/`DocTr++`/`DocScanner` (non-commercial), or unverified re-hosted weights without clear provenance.
5. **Private Data Hygiene:** User photos (`corpus_owner`, `holdout42`, private scans) must NEVER be committed to git, embedded in public releases, or uploaded to public services. Only private local disk or the user's private Google Drive (for Colab) may hold them.
6. **Respect the Graveyard:** Never retry an approach listed in Section 5 below (or [`docs/02_V1_POSTMORTEM_AND_GRAVEYARD.md`](docs/02_V1_POSTMORTEM_AND_GRAVEYARD.md)) unless you bring new, falsifying evidence explaining why the prior measurement no longer applies.
7. **Field-Regression Preservation Gate:** Whenever the user shares a photo or screenshot of a real-world failure, save the raw image locally under git-ignored `data_private/field_regressions/` (`positives/` or `negatives/`), append an entry to `data_private/field_regressions/manifest.json`, and run `E:\DocScanAI-cache\export-venv\Scripts\python.exe eval\run_field_regressions.py` as a mandatory regression gate before shipping.
8. **Zero-CU Visual Mosaic & Realism Gate (Mandatory Before Training):** Never spend Colab training CU on an archive until (a) multi-GB archives are probed via **HTTP Range** (`40+` random samples, zero full download), (b) a 3-layer local audit runs (structural/border/multi-CC + strongest available neural detector + **MobileCLIP2-S0** realism/`owner_sim`/`docFit`/`indoor_margin` scoring), and (c) dense **`10×10` (`100`-tile) visual contact mosaics** are inspected for **content realism and diversity** — not just mask alignment. Cap single-style buckets (e.g., `school_notebooks_RU` white lined notebooks) so they never dominate printed/colored covers or real scenes.
9. **Segmentation Loss & Anti-Shortcut Invariant:** Compute `Dice` / `JML1` loss **strictly on positive samples (`y_d > 0.5`)** — never on all-zero negative masks (causes empty-mask collapse under room/carpet scenes). Apply negative top-15% hard-pixel OHEM BCE instead. Always composite positives onto **training-split real room/carpet negatives** (`indoor_rooms`/`abo_rooms`/`coco_neg`) as well as flat CC0 textures, with varied scale (`0.38..0.98`), 1px edge erosion, Lab color-temperature harmonization, and shared post-composite blur/ISO/JPEG noise to prevent background or cutout-seam shortcuts.
10. **Colab GPU Efficiency, Safety & Watcher Protocol:** Day-1 training scripts must enable `cudnn.benchmark`, `TF32`, `channels_last`, `fused AdamW`, GPU-side vectorized batch augmentation (no CPU Albumentations bottleneck), per-epoch Drive `--resume` checkpoints, `dynamo=False` ONNX export fallback, and `KeyboardInterrupt` protection so manual stops do not trigger `runtime.unassign()`. Always verify GPU + Drive mount in Cell 0 before launching training, keep `COLAB_AUTO_UNASSIGN=1` for normal completion, and monitor active runs with a `*/5 * * * *` cron watcher. Keep `fairscan-dataset` (CC BY-NC-SA) strictly **evaluation-only** (`eval/bench_fairscan_val.py`).

## 5. Quick-Reference "Do Not Repeat" Graveyard (from v1)

| Rejected Approach | Why It Failed (Measured in v1) |
|---|---|
| Bigger 4-corner heatmap (`FastViT-SA24`, 83 MB) | Formulation limit: **11/12** slivers merged vs 7/12 LCNet100, 86.5 ms vs 33 ms |
| `M-LSD` line-segment spread splitting | Damaged **36 of 38** real photos it touched; disabled in 0.3.17, removed in 0.3.18 |
| `DexiNed` edge map for page detection | Open contours caused runaway corners to frame borders |
| Luma-walk outward edge extension (`h68`) | Fired 29, helped 9, **hurt 19** (white page on white desk has no luma step) |
| Ink/margin/enclosure ring guards (`h40`, `h65`) | AUC **0.46–0.53** (indistinguishable from stacked paper) |
| Outward ink extension (`h68b`) | Only +2/42 gain; high risk of overfitting holdout and merging magazines |
| Classical faint-pencil enhancement (`H23` / `H25`) | +134% paper noise, 3.5× fragmented components, only +5.27% contrast |
| `UVDoc` image→image at 2048 px | **638 MB** native heap, **0.754×** sharpness (decoder synthesizes blur) |
| `XNNPACK` on dynamic UVDoc / `NNAPI` | Observed `SIGABRT` on dynamic UVDoc; NNAPI deprecated on Android 15 |
| `SAM 2.1` as blind automated GT | Over-covers fanned background pages (**5/16** errors); failed real GT gate (0.517 IoU). Use only for human-corrected pre-annotation |
| OpenCV `warpAffine(INTER_CUBIC)` on UV dewarp grids | Cubic key `A=-0.75` fails linear reproduction (`dx` oscillates `0.750..1.487`), causing wavy letters across all filters. Fixed with pure-Kotlin separable Catmull-Rom `A=-0.5` + linear boundary extrapolation (`max abs err 4.5e-13`) |
| `XNNPACK` on ConvNeXt Stage-2 (W16 & INT8) | `540 MB – 1.19 GB` native heap leak + slower latency on Exynos 2400 (`1,415 ms` vs `1,254 ms`). Keep ConvNeXt on Plain CPU EP with static INT8 QDQ (`Conv+MatMul+Gemm`, `51.05 MB`, `-128 MB` peak RAM) |
| `distractor_pack_640` cartoon tech boxes | `837/1,000` (`83.7%`) false-positive `docProb>=0.50` in `synth_tech_neg`; looks like fake lined rectangles, not real devices |
| `synth_curved_spread`, `synth_dark_cover`, `synth_white_desk_pos` | Contradictory 1-page vs 2-page labels (`105/300` IoU `<0.70`) and flat solid-color vector mockups (`real_m=-0.0049`, `docFit=+0.0039`) |
| Uncapped `school_notebooks_RU` (`1,696 × 3`) | 100% white lined handwritten notebooks; blinded `v2.2.1` on colored magazine covers/photos (`15/180` FairScan zeros). Cap to `~450 × 1` |
| Unchecked MATLAB 7.3 HDF5 `.mat` masks (`UVDoc`) | Raw shape `(W, H)` is transposed relative to `(H, W)` PNG (`raw=0.696` vs `arr.T=0.991`). Always verify orientation against a detector before harvesting |

## 6. Architecture Decision Update (2026-12-20) & Current Phase Status

> **Decision Summary (2026-12-20):**
> - **Product scope:** Single smart boundary mode (no dual-leaf spread splitting). When framing a single page with a partial sliver/spiral of the adjacent page, wrap only the target page; when two open pages are centered together, wrap the full spread.
> - **Primary detector:** **FairScan v1.2.0 (`DeepLabV3+ MobileNetV2`)** exported from `.pt` to **static FP32 ONNX opset 17** (`[1, 3, 256, 256]` NCHW RGB ImageNet-normalized → `[1, 1, 256, 256]` sigmoid probabilities, ~17.8 MB, zero quantization loss), bundled inside APK assets (`app/src/main/assets/models/fairscan_v1.2.0_fp32.onnx`, git-ignored, generated via `tools/export_fairscan_onnx.py`) and executed on ONNX Runtime CPU EP (`allowXnnpack = false`, deterministic compute).
> - **Live tracking & capture:** CameraX with all 3 streams (`Preview`, `ImageAnalysis`, `ImageCapture`) pinned to **4:3** (`PreviewView.ScaleType.FIT_CENTER`), 8-state **Kalman filter** (`QuadKalmanFilter`), **IMU + content-MAD** dual motion gate (`ImuMotionMonitor` + `FrameAnalyzer`), segmentation-aware `PagePlausibility`, and **interactive 4-corner manual drag re-crop** in `PageEditScreen`.
> - **Dewarp, enhancement & PDF:** Clean ports of v1's proven `UVDoc 45×31` single-remap (`NeuralGridDewarp` + `WarpPolicy`), `ClassicalEnhancer`, and `AndroidPdfExporter`. Only `UVDoc 45×31` (~31.8 MB) remains an optional one-time download; FairScan detection works offline out of the box.
> - **License & packaging:** Personal-use priority — **GPL-3.0 is acceptable** (FairScan model + `ContourOrientation` extractor, attributed). App targets **Samsung Galaxy S25 FE** (`arm64-v8a`, Exynos 2400, 8 GB RAM, Android 15, 16 KB ELF alignment via `onnxruntime 1.22.0` & `opencv 4.12.0`) with `applicationId = "com.docscanai.v2"` for side-by-side install alongside v1.
> - **Custom Colab training:** Repositioned as optional **v2.1 fine-tuning** starting from FairScan v1.2.0 `.pt` weights if field usage exposes stubborn edge cases (e.g., glossy colored covers or tight spiral crops).

- **Phase 0 (Done):** Industry research, v1 forensic post-mortem, v2 architecture docs, and pretrained model benchmark (`eval/benchmark_pretrained.py`).
- **Phase 1 / v2.0-alpha1 (In Progress):** FairScan v1.2.0 FP32 ONNX export & parity benchmark vs 4.92 MB TFLite; clean Android v2 scaffold (`com.docscanai.v2`) with bundled FairScan FP32 ONNX, 4:3 CameraX parity, Kalman/IMU tracking, manual 4-corner drag re-crop, and ported `UVDoc 45×31` / `ClassicalEnhancer` / `AndroidPdfExporter`.
- **Phase 2 (Optional v2.1):** Google Colab fine-tuning from FairScan `.pt` weights if real-world S25 FE usage shows gaps (e.g., colored covers, tight spirals).
- **Phase 3 (Device Verification):** Physical Galaxy S25 FE latency/memory/sharpness/negative-room testing and tuning.
