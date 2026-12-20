# AGENTS.md — DocScan AI v2 Master Agent Guide

> **Read this file first before touching any code, model, or script in this repository.**
> DocScan AI v2 is a clean-slate rebuild informed by 68 measured experiments in v1 (`0.3.18`) and primary engineering research on industry-leading mobile scanners.

## 1. Mission & Product Goals

**Goal:** Build a native Android document and book scanner that rivals **CamScanner**, **Adobe Scan**, and **vFlat** in scan quality while beating them in **speed, privacy, and zero bloat**:
- **100% on-device at runtime** (no cloud APIs, no login, no telemetry).
- **Zero ads, zero paywalls, zero watermarks.**
- **Fast continuous multi-page loop** (~1 s confirmation toast, immediate return to viewfinder).
- **Commercial-safe stack only:** Apache-2.0 / MIT code and weights exclusively (never AGPL-3.0 or non-commercial academic licenses).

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
4. **Commercial-Safe Licenses Only:** Use **Apache-2.0** or **MIT** code and weights only. Never ship `Ultralytics YOLOv8/11` (AGPL-3.0), `DocTr`/`DocTr++`/`DocScanner` (non-commercial), or unverified re-hosted weights without clear provenance.
5. **Private Data Hygiene:** User photos (`corpus_owner`, `holdout42`, private scans) must NEVER be committed to git, embedded in public releases, or uploaded to public services. Only private local disk or the user's private Google Drive (for Colab) may hold them.
6. **Respect the Graveyard:** Never retry an approach listed in Section 5 below (or [`docs/02_V1_POSTMORTEM_AND_GRAVEYARD.md`](docs/02_V1_POSTMORTEM_AND_GRAVEYARD.md)) unless you bring new, falsifying evidence explaining why the prior measurement no longer applies.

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

## 6. Current Phase Status

- **Phase 0 (Done):** Industry research, v1 forensic post-mortem, v2 system architecture, Google Colab training playbook, and evaluation protocol authored.
- **Phase 1 (Next):** Offline Python evaluation harness + 0/90/180/270° rotation test + session-grouped dataset split + human-verified instance annotations (`page`, `gutter`, `hand`).
- **Phase 2:** Connect Google Colab → real-only baseline → synthetic data augmentation → train & export static ONNX `v2_page_seg`.
- **Phase 3:** Scaffold clean Android DocScan AI v2 app (porting proven v1 `UVDoc` single-remap grid, `ClassicalEnhancer`, `CameraX` 4:3 parity, and `AndroidPdfExporter`).
- **Phase 4:** On-device S25 FE benchmarking + one-shot sealed-test evaluation + optional v2.1 neural illumination map / finger removal.
