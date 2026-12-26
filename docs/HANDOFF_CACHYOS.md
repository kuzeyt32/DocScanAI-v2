# CachyOS (Linux) Fresh-Start Handoff Guide — DocScan AI v2

> **For the incoming Antigravity agent on CachyOS:** Read [`AGENTS.md`](../AGENTS.md) and this file first before modifying any code. This document carries **all verified project context, architecture decisions, and constraints with ZERO Windows-only path assumptions**.

---

## 1. "Start From Zero" Boot Checklist (Do NOT Assume Anything Is Installed!)

This Linux (CachyOS / Arch-based) environment starts **completely fresh**. Check what exists first, and **explicitly ask the user** whenever authentication, downloads, or mount paths are needed:

| Dependency / Auth | Status on Fresh CachyOS | What to Check / Ask the User |
|---|---|---|
| **Google Drive plugin (`gdrive`)** | **Not connected** | Ask the user to connect `gdrive` in Plugins Manager (or manually download `.onnx` files from `MyDrive/DocScanAI-v2-private/models/`) |
| **Hugging Face token (`HF_TOKEN`)** | **Not configured** | Ask the user only if accessing gated datasets/models (e.g., `SAM 3`, `doc3D`) |
| **Windows NTFS shared cache (`DocScanAI-cache`, `corpus_owner`)** | **Unmounted until checked** | Ask the user where the Windows NTFS partition is mounted (e.g., `/mnt/e/DocScanAI-cache`). **Remind user:** Windows Fast Startup must be off for clean `ntfs3` mounting. Do **NOT** copy large caches to Linux — keep the ~200 GB Linux partition lean! |
| **Bundled ONNX assets (`app/src/main/assets/models/`)** | **Git-ignored (absent on fresh clone)** | Needed for Gradle build / eval: `fairscan_v1.2.0_fp32.onnx`, `stage2_convnext_nano_512_w16.onnx` (or newer `640`), `mobileclip2_s0_vision_w16.onnx`, `doc_gate_prompts_v1.bin`. Pull from Drive or mounted Windows cache |
| **Python + RX 9070 XT ROCm venv** | **Not created yet** | Target GPU is **AMD Radeon RX 9070 XT (`RDNA 4 / gfx1201`)**. Use official Linux ROCm PyTorch venv (~10–12 GB) — ask before installing large packages |
| **Android SDK / JDK 21 / ADB** | **Not configured yet** | Only needed when compiling APKs or pulling from S25 FE (`adb` + `android-udev` rules) |

---

## 2. Verified Architecture & Current State (as of commit `21ec01f`)

- **Repository:** `https://github.com/kuzeyt32/DocScanAI-v2.git` (`main`, `applicationId = "com.docscanai.v2"`).
- **Dual-Resolution Detection Pipeline:**
  - **Live viewfinder (`fastLive = true`):** Fast `256×256` FairScan v1.2.0 FP32 ONNX (`~7.6 ms` desktop CPU) + 4:3 CameraX parity + 8-state `QuadKalmanFilter` + IMU/content-MAD dual motion gate + `MobileCLIP2-S0 W16` document presence gate.
  - **Still capture (`fastLive = false`):** Lazy **auto-resolution Stage-2 ONNX segmenter** (`FairScanPageDetector` reads `stage2Model.inputShape[2]` dynamically, so `512×512` and `640×640` both work with zero Kotlin edits!). Falls back automatically to FairScan `256×256` if Stage-2 returns `null`.
- **Execution Provider Policy (Verified Crash-Free on Galaxy S25 FE):**
  - Static-shape models (`FairScan`, `Stage-2`, `MobileCLIP2`) use **`OrtSessionFactory(allowXnnpack = true)`** (`XNNPACK+CPU`, verified zero `SIGABRT` on S25 FE `Exynos 2400`).
  - Dynamic-shape **`UVDoc 45×31`** stays strictly locked on plain deterministic CPU EP (`allowXnnpack = false`).
- **Non-Blocking Background Capture Queue:**
  - `CaptureStateMachine.onCaptureDispatched()` immediately returns camera to `DETECTING`.
  - `ScanSessionViewModel.enqueueCapture()` processes up to `MAX_PENDING_CAPTURES = 4` shots serially on `viewModelScope` (survives switching to Review; `source` bitmap recycled in `finally`).
  - Unobtrusive top-left `"Processing…" / "Processing (N)…"` pill in `CameraScreen`.
- **Dewarp, Enhancement & PDF:**
  - Single-remap `UVDoc 45×31` + normalized `[0,1]` 2nd-difference `WarpPolicy` + Zhang–He aspect recovery (`PerspectiveDewarpProcessor`) + LAB illumination-divide `ClassicalEnhancer` + JPEG-in-PDF `AndroidPdfExporter`.
- **Private Active-Learning Flywheel:**
  - **Android `TrainingVault.kt`:** Stores raw captures (`<= 2048 px` JPEG) + JSON telemetry under `Android/data/com.docscanai.v2/files/training_vault/` with `.nomedia` (never clutters Gallery, survives Review "Delete all", pullable via `adb pull` even on release APK, cap `1,000` items). `Vault: On/Off` pill in top camera bar. Manual corner fixes in `PageEditScreen` automatically tag `manually_corrected = true` (Priority-1 hard example).
  - **PC Review Tool `tools/vault_review.py`:**
    - `--pull`: `adb pull` → `MobileCLIP2-S0` doc gate + Stage-2 `0°/180°` consistency + **Box + 5 interior positive + 4 exterior negative Guided SAM 2.1 Hiera Large** (embedding cached under `data_private/vault_cache/`). Automatically flags `HIGH_RISK` (verified live on 2 real negative phone captures!).
    - `--serve`: Dark-mode local HTML5 Canvas UI (`http://127.0.0.1:8765`) with 4 draggable corners, left-click `+` / right-click `-` SAM points, `R` (~100 ms live re-mask), `Enter` (SAM mask), `Q` (4-corner quad), `X` (negative/empty), `S` (skip), and one-click export to `data_private/extra_train/{images,masks}` (matching Colab's `EXTRA_TRAIN_DIR`).

### Colab Models & Measured Results

| Model | Notebook | Key Verified Metrics |
|---|---|---|
| **Tur 1 — `ConvNeXt-Nano + FPN @ 512×512`** (`33.96 MB` W16, Apache-2.0) | `colab/train_stage2_segmenter_512.ipynb` | `fs_iou=0.9721`, `fs_dice=0.9838`, `hf_neg_fp=0.0000`. White-desk shadow (`0e39a29f`): `maskIoU 0.9345 → 0.9629`, `softIoU 0.9142 → 0.9517`. Curved spine (`page57`): `maskIoU 0.9752 → 0.9904`. Negative FP (`wardrobe`/`sock`): dropped `0.05–0.33 → 0.0000–0.0026`. `corpus_owner` (30 photos) `rot180MedIoU`: `0.9535 → 0.9762`. Desktop CPU latency: `111.6 ms` med. |
| **Tur 2 — `ConvNeXt-Small + FPN @ 640×640`** (`~100 MB` W16, ImageNet-22K, Apache-2.0) | `colab/train_stage2_v2_a100.ipynb` | Fixes Tur 1's dark/blue cover flaw caused by `mapo80/DocCornerDataset` having **~46% small ID cards (`midv500/id/card`)**. Caps cards at `2,000`, uses `18,000` docs + `4,500` negatives + clip-strided `dronefreak/SmartDoc2015-Page-Detection` (CC-BY-4.0, up to `3,000`) + `FairScan v2.1 (10×)` + mask-interior dark/colored cover & glare synthesis + `ModelEMA(0.998)` + `label_smoothing=0.015` + 4-epoch real-book cooldown + auto-disconnect. |

---

## 3. Cross-Platform Environment Overrides

Both Python tools default cleanly to Windows paths but accept Linux environment variables with zero code edits:

```bash
export DOCSCAN_ADB=$(which adb)
export DOCSCAN_SAM_DIR=/mnt/e/DocScanAI-cache/sam
export DOCSCAN_OWNER_DIR=/mnt/c/Users/Kuzey/Desktop/DocScanAI/corpus_owner
export DOCSCAN_BOOKSPREAD_MANIFEST=/mnt/c/Users/Kuzey/Desktop/DocScanAI/tooling/out/h32/gt_final.json
```

---

## 4. Locked Hardware & Engineering Rules (Do NOT Re-Debate)

1. **Language:** Always reply in **Turkish**.
2. **Golden Rule & Model-Before-Pipeline:** Prefer simple, measured, root-cause fixes; never retry v1 graveyard items (`AGENTS.md` §5).
3. **S25 FE Acceleration Policy:** Target device is **Samsung Galaxy S25 FE (`Exynos 2400`, `arm64-v8a`, Android 15)**. `Exynos 2400` is **NOT** in Google LiteRT's official Samsung NPU list (`2500`/`2600` only); `NNAPI` is deprecated; naive INT8 PTQ damages `ConvNeXt` (`LayerNorm`/`GELU`). Keep **W16 ONNX + static `XNNPACK`**. Capture-time background latency budget is **1–3 seconds** per page.
4. **RX 9070 XT Quiet Rule:** Never run noisy local GPU training at night. Daytime / quiet (~40% fan) only with explicit user approval.
5. **Private Data Hygiene:** NEVER commit or publicly upload `corpus_owner`, `holdout42`, `data_private/`, `eval_out/`, or `*.onnx`.
6. **Field-Regression Gate:** Run `python eval/run_field_regressions.py` before shipping any model/detector change.

---

## 5. Planned Next Milestones on CachyOS

1. **Benchmark Tur-2 `stage2_convnext_small_640_w16.onnx`** head-to-head against Tur-1 `512` and FairScan `256` using `eval/eval_stage2_onnx.py --model <path> --owner-limit 30`, visually inspect side-by-side heatmaps (especially dark blue cover `20261024_190145`, `0e39a29f`, and `bookspread16`).
2. **Upgrade Offline Labeling on RX 9070 XT (ROCm) or Colab G4/A100:** Evaluate replacing/augmenting `SAM 2.1` in `tools/vault_review.py` with **`SAM 3` / `HQ-SAM 2`**, plus optional **`BiRefNet`** matting, multi-model consensus (`Stage-2` + `SAM` + `BiRefNet`), and a **`Qwen2.5-VL` visual-QC overlay auditor** checking masks for desk bleed or missed dark covers.
3. **Zero-Waste Colab Dataset Caching:** Add a CPU-only prep cell saving the prepared `640×640` dataset as a single `work_data_640.tar` on Google Drive so future GPU runs extract in ~20 seconds without wasting GPU CU on streaming downloads.
4. **Golden Dataset & Distillation (as Colab Pro 200 CU/month rolls over across 3 months):** Combine verified `extra_train` hard examples + targeted synthetic spreads (`fanned stack = background`) → optionally move to 3-class (`page`, `gutter`, `hand`) and Teacher→Student distill both live `256×256` and capture `640×640`.

---

## 6. First-Turn Prompt to Paste in CachyOS Antigravity

> `Read AGENTS.md and docs/HANDOFF_CACHYOS.md. We are now on a fresh CachyOS (Linux) install with an AMD RX 9070 XT (~200 GB free disk). Nothing is pre-configured yet (no Drive auth, no HF_TOKEN, no ROCm venv, no Android SDK). First inspect what is present on disk and ask me clearly for whatever mounts/logins/tools you need before starting work.`
