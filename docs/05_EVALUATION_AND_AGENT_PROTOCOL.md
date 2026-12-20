# 05 — Evaluation Protocol, Ship Gates & Agent Operating Guide

> [!IMPORTANT]
> **Architecture Decision Update (2026-12-20)**
> DocScan AI v2.0 ships with a **single smart boundary mode** (no dual-leaf spread splitting), **GPL-3.0 accepted** for personal use (FairScan v1.2.0 `DeepLabV3+ MobileNetV2` static FP32 ONNX opset 17 + `ContourOrientation` extractor, attributed), **all 3 CameraX streams pinned to 4:3**, **Kalman + IMU/content-MAD motion gate**, **interactive 4-corner manual drag re-crop**, and **optional `UVDoc 45×31` download** on **`com.docscanai.v2`** (Galaxy S25 FE, `arm64-v8a`, Android 15, 16 KB ELF alignment). Note that benchmark IoU against v1's SAM `holdout42` boxes is interpreted carefully because SAM over-covered adjacent slivers/fanned stacks while v2.0 intentionally wraps only the framed target page. Custom Colab training is optional v2.1 fine-tuning from FairScan v1.2.0 `.pt` weights.

> **Purpose:** Lock objective, release-blocking **hard ship gates**, define the reproducible offline Python evaluation & rotation-invariance harness (including JSON contracts and photo-by-photo regression reporting), codify non-negotiable agent operating rules, and lay out the **Phase 0–4 roadmap**.
> **Related reading:** [`../AGENTS.md`](../AGENTS.md) · [`02_V1_POSTMORTEM_AND_GRAVEYARD.md`](02_V1_POSTMORTEM_AND_GRAVEYARD.md) · [`03_SYSTEM_ARCHITECTURE_V2.md`](03_SYSTEM_ARCHITECTURE_V2.md) · [`04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md`](04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md).

---

## 1. Hard Ship Gates (Release-Blocking)

Every v2.0 release candidate must pass **all** gates simultaneously on the physical **Samsung Galaxy S25 FE (`arm64-v8a`, Exynos 2400, 8 GB RAM, Android 15)** and the **offline Python evaluation harness**. No gate may be waived based on averages alone.

| # | Gate Metric | Exact Definition | Hard Target | Measured v1 Baseline (`0.3.18`) | Measurement Tool / Split |
|---|---|---|---|---|---|
| 1 | **Instance Median IoU** | Median per-leaf matched mask/quad IoU across all foreground leaves | **`>= 0.90`** | Mean `0.756` (`holdout42` SAM raw) | `eval/run_eval.py` (`val` → once `sealed_test`) |
| 2 | **High-Accuracy Pass Rate** | Fraction of ground-truth leaves matched at **IoU ≥ 0.85** | **`>= 85%`** | `55%` raw (`23/42`); `~74%` adjusted | `eval/run_eval.py` |
| 3 | **1-vs-2 Leaf Classification Accuracy** | Exact leaf count match (`SINGLE` = 1 vs `SPREAD` = 2) on `AUTO` mode | **`>= 95%`** | `10–14%` one-leaf lock failures | `eval/run_eval.py` confusion matrix |
| 4 | **0° / 90° / 180° / 270° Rotation Drop** | Max spread `max(metric) - min(metric)` across the 4 cardinal orientations (applies to BOTH IoU ≥ 0.85 pass rate AND 1-vs-2 leaf accuracy) | **`<= 2.0 pp`** | Not gated / degraded on rotated docs | `eval/rotation_check.py` |
| 5 | **Corner Localization Error** | Median Euclidean distance of matched 4 ordered corners normalized by image diagonal | **`<= 2.0%` diag** | Not reported uniformly | `eval/run_eval.py` |
| 6 | **Post-Dewarp Sharpness Ratio** | Median Laplacian/high-freq energy ratio of dewarped output vs perspective-rectified original crop | **`>= 0.98×`** | **`1.0067×`** (single-remap `UVDoc 45×31`) | On-device + Python fidelity check |
| 7 | **Live Preview Latency** | Median per-frame Stage 1 tracker + Kalman + MAD runtime on S25 FE CPU EP | **`<= 25 ms`** (20–30 FPS) | `39–51 ms` (`holdout42`/`owner110` still) | S25 FE `Diag` trace benchmark |
| 8 | **Still End-to-End Latency** | Async shutter-to-enhanced-leaf latency on S25 FE CPU EP (`Stage 2 + Decision + UVDoc + Enhance`) | **`<= 700 ms`** (target `400–600 ms`) | Variable / M-LSD added `+73 ms` | S25 FE `Diag` trace benchmark |
| 9 | **Peak Process Memory** | Peak combined Native + Java heap during full-res capture & dewarp | **`<= 350 MB`** | **`290.5 MB`** (single-remap) | S25 FE `Debug.getNativeHeapAllocatedSize()` + PSS |
| 10 | **Negative Room False Auto-Capture** | False auto-capture triggers across empty-room / clutter-only video & still test suite | **`0%`** (`0` triggers) | `18` false shots in 100 s pre-H21 | Live + offline negative-room suite |
| 11 | **Determinism, Crash-Free & UX Safety** | Bit-identical `UVDoc` outputs; `0` `SIGSEGV`/`SIGABRT` in 100-shot stress test on 16 KB ELF kernel; manual shutter works in 100% of `DETECTING`/`LOCKED` states | **`0` crashes / 100% deterministic** | `WarpDeterminismTest` passed in `0.3.x` | S25 FE 100-shot instrumented test |

> **Per-leaf spread scoring rule:** A ground-truth 2-page spread passes at IoU ≥ 0.85 **only if** both leaves match 1-to-1 (Hungarian matching) and **both** achieve IoU ≥ 0.85; reporting only the union IoU masks one-leaf locks and is forbidden.

---

## 2. Offline Python Evaluation Harness Specification

### 2.1 Planned Repository Layout (Created in Phase 1)

```text
eval/
├── run_eval.py            # Main entry point: runs ONNX model + Decision Layer mirror on a split
├── metrics.py             # Hungarian leaf matching, IoU, corner err % diag, gutter F1, hand IoU, sharpness
├── rotation_check.py      # Lossless 0/90/180/270° test harness + inverse-rotation canonical scoring
├── compare_runs.py        # Photo-by-photo diff generator (gains, losses, >0.03 IoU regressions)
├── visualize_failures.py  # Side-by-side contact sheets (GT vs Baseline vs Candidate) for failures/regressions
└── decision_ref.py        # Pure-Python exact mirror of Kotlin Decision Layer (parity-checked by shared JSON fixtures)
```

### 2.2 Standard CLI Invocations

```powershell
# Evaluate candidate model on validation split (default, safe)
python eval/run_eval.py `
  --model exports/v2_page_seg_512_int8_qdq.onnx `
  --manifest manifests/split_v1.json `
  --annotations annotations/annotations_verified.json `
  --split val `
  --out eval_out/run_candA_synth_v1

# Run mandatory 0/90/180/270 degree rotation invariance check
python eval/rotation_check.py `
  --model exports/v2_page_seg_512_int8_qdq.onnx `
  --manifest manifests/split_v1.json `
  --annotations annotations/annotations_verified.json `
  --split val `
  --out eval_out/run_candA_synth_v1/rotation

# Photo-by-photo regression comparison against baseline
python eval/compare_runs.py `
  --baseline eval_out/run_v1_docaligner_val/per_photo.jsonl `
  --candidate eval_out/run_candA_synth_v1/per_photo.jsonl `
  --out eval_out/compare_candA_vs_v1

# PHASE 4 ONLY — One-shot sealed test unlock (requires explicit flag + human approval!)
python eval/run_eval.py `
  --model exports/v2_page_seg_512_int8_qdq.onnx `
  --manifest manifests/split_v1.json `
  --annotations annotations/annotations_verified.json `
  --split sealed_test `
  --allow-sealed-test-once `
  --out eval_out/PHASE4_SEALED_TEST_FINAL
```

> **Safety lock:** `run_eval.py` MUST raise a fatal error if `--split sealed_test` is passed without `--allow-sealed-test-once`, and logs an immutable timestamped marker into `eval_out/SEALED_TEST_OPENED.lock` so no subsequent agent can accidentally re-open and tune on the sealed split.

### 2.3 Output JSON Contracts

#### `eval_summary.json`

```json
{
  "schema_version": "1.0",
  "run_id": "run_candA_synth_v1",
  "timestamp_utc": "2026-12-20T12:00:00Z",
  "git_commit": "abc1234",
  "model": {
    "path": "exports/v2_page_seg_512_int8_qdq.onnx",
    "sha256": "<64-hex>",
    "bytes": 5842100,
    "input_shape": [1, 3, 512, 512],
    "ep": "CPUExecutionProvider"
  },
  "data": {
    "manifest_sha256": "<64-hex>",
    "annotations_sha256": "<64-hex>",
    "split": "val",
    "n_images": 24,
    "n_gt_leaves": 31,
    "n_negative_rooms": 10
  },
  "metrics": {
    "instance_median_iou": 0.934,
    "instance_mean_iou": 0.918,
    "pass_rate_iou_85": 0.903,
    "leaf_count_accuracy_1v2": 0.958,
    "leaf_confusion_matrix": {
      "gt1_pred0": 0, "gt1_pred1": 16, "gt1_pred2": 1,
      "gt2_pred0": 0, "gt2_pred1": 0, "gt2_pred2": 7
    },
    "corner_err_median_pct_diag": 1.12,
    "corner_err_p90_pct_diag": 2.85,
    "gutter_f1": 0.884,
    "hand_iou": 0.821,
    "negative_room_fpr": 0.0,
    "sharpness_ratio_median": 1.005,
    "latency_ms_median": 142.0,
    "latency_ms_p95": 168.0
  },
  "rotation_invariance": {
    "0":   { "pass_rate_iou_85": 0.903, "leaf_count_acc": 0.958 },
    "90":  { "pass_rate_iou_85": 0.897, "leaf_count_acc": 0.958 },
    "180": { "pass_rate_iou_85": 0.900, "leaf_count_acc": 0.958 },
    "270": { "pass_rate_iou_85": 0.894, "leaf_count_acc": 0.958 },
    "max_drop_iou_85_pp": 0.9,
    "max_drop_leaf_acc_pp": 0.0
  },
  "gates": {
    "median_iou_ge_090": true,
    "pass_rate_85_ge_85pct": true,
    "leaf_count_acc_ge_95pct": true,
    "rotation_drop_le_2pp": true,
    "corner_err_median_le_2pct": true,
    "negative_room_fpr_eq_0": true
  },
  "all_offline_gates_passed": true
}
```

#### `per_photo.jsonl` (one compact JSON line per `image_id × rotation_deg`)

```json
{
  "image_id": "IMG_20260101_192444",
  "session_id": "book_07",
  "rotation_deg": 0,
  "mode": "AUTO",
  "gt_leaf_count": 1,
  "pred_leaf_count": 1,
  "matched_leaf_ious": [0.941],
  "min_leaf_iou": 0.941,
  "corner_err_pct_diag": [0.95],
  "gutter_detected": false,
  "hand_detected": false,
  "failure_bucket": "OK",
  "latency_ms": 139.4
}
```

**Canonical `failure_bucket` taxonomy:**
- `OK` — exact leaf count match and every leaf `IoU >= 0.85`
- `ONE_LEAF_LOCK` — `gt_leaf_count == 2`, `pred_leaf_count == 1` (covers only one leaf of a spread)
- `MERGED_SPREAD` — `gt_leaf_count == 2`, `pred_leaf_count == 1` (one wide quad covering both leaves)
- `INNER_PANEL` — predicted quad snaps to a smaller sticker/photo/box inside the true leaf
- `FRAME_CUT_LEAK` — leaked onto a secondary partial/fanned background leaf touching borders
- `HAND_DENT` — finger/thumb occlusion pulled one fitted edge/corner inward
- `MISS` — `gt_leaf_count >= 1`, `pred_leaf_count == 0`
- `FALSE_POSITIVE` — `gt_leaf_count == 0` (negative room), `pred_leaf_count >= 1`

---

## 3. Regression, Rotation & On-Device Benchmark Protocols

### 3.1 Photo-by-Photo Regression Reporting (`compare_runs.py`)

Averages hide real disasters (v1 `M-LSD` looked harmless on aggregate scripts while damaging 36 of 38 real photos it touched). Every comparison report must print:
1. Aggregate delta (`median IoU`, `pass_rate_iou_85`, `leaf_count_accuracy_1v2`, latency).
2. Exact photo counts: **improved** (`ΔIoU > +0.03` or `FAIL -> PASS`), **unchanged**, **regressed** (`ΔIoU < -0.03` or `PASS -> FAIL`).
3. **Full table of EVERY regressed photo** listing `image_id`, `session_id`, `baseline_iou`, `candidate_iou`, `delta`, `old_bucket -> new_bucket`.
4. **Failure contact sheet** rendered by `visualize_failures.py` showing GT (green) vs Baseline (amber) vs Candidate (blue) side-by-side for every regressed photo.

### 3.2 0° / 90° / 180° / 270° Rotation Invariance Procedure (`rotation_check.py`)

1. Apply **lossless** exact pixel rotations (`cv2.ROTATE_90_CLOCKWISE`, `ROTATE_180`, `ROTATE_90_COUNTERCLOCKWISE`) to each image — never bilinear warp.
2. Run the **complete** preprocessing (letterbox) → `v2_page_seg` ONNX inference → un-letterbox → Decision Layer → quad fit pipeline independently at `0°`, `90°`, `180°`, `270°`.
3. Inverse-rotate predicted masks and corner coordinates back to canonical `0°` image space.
4. Score leaf count accuracy and per-leaf IoU against canonical `0°` ground truth.
5. Pass iff `max(pass_rate_85) - min(pass_rate_85) <= 2.0 pp` AND `max(leaf_count_acc) - min(leaf_count_acc) <= 2.0 pp`.

### 3.3 Physical Galaxy S25 FE Benchmark Protocol (Phase 4)

Run on the physical **Samsung Galaxy S25 FE (`arm64-v8a`, Android 15)** — never rely on x86_64 emulator timings:
- **Warm-up:** Discard first 5 inferences per model session (lazy JIT / ORT arena warm-up).
- **Latency:** Measure `>= 50` preview frames and `>= 25` full-res still captures; log median, p90, p95, max via `Diag` timestamps (`Stage1`, `Stage2`, `Decision`, `DewarpGrid`, `Enhance`, `Total`).
- **Memory:** Record peak `Debug.getNativeHeapAllocatedSize()`, Java heap, and `dumpsys meminfo com.docscanai` Total PSS across a 20-page continuous spread+single session.
- **Sharpness ratio:** Compute Laplacian variance energy ratio on matched central text crops (`dewarped / homography_only`) for `>= 20` real pages; require median `>= 0.98×`.
- **Negative-room live test:** Point camera at empty room / wooden desk / keyboard / blank wall for 100 s across varied lighting; require **0** auto-capture triggers.
- **100-shot stress test:** Execute 100 alternating single/spread captures (auto + manual) and PDF export; assert **0** crashes (`SIGSEGV`/`SIGABRT`/OOM), bit-identical `UVDoc` outputs on repeated input fixture, and 100% manual shutter responsiveness.

---

## 4. Non-Negotiable Agent Operating Protocol

### 4.1 Pre-Flight Checklist (Before Any Code or Model Proposal)
1. Read [`../AGENTS.md`](../AGENTS.md) and [`02_V1_POSTMORTEM_AND_GRAVEYARD.md`](02_V1_POSTMORTEM_AND_GRAVEYARD.md) §3 — confirm the proposal is not on the 10-item graveyard list.
2. Confirm **Apache-2.0 / MIT** license for every new dependency, backbone, dataset, and weight file.
3. Confirm **`sealed_test`** is never touched for training, thresholds, augmentations, or calibration.
4. Confirm OpenCV `RGBA -> RGB/BGR` explicit conversion and non-empty tensor assertions on every bitmap→tensor boundary.
5. Confirm `org.gradle.java.home=C:/Program Files/Java/jdk-21`, `onnxruntime-android >= 1.22.0`, and `opencv >= 4.12.0` before any Android build.

### 4.2 Evidence & Claim Hygiene
- Every numeric claim (IoU, accuracy, drop, latency, heap, sharpness) MUST reference a reproducible script and saved artifact (`eval_summary.json`, `per_photo.jsonl`, or S25 FE `Diag` log).
- Never claim "fixed" or "improved" without running `compare_runs.py` and reporting regressions alongside gains.
- Never silently change a threshold inside `decision/` or `WarpPolicy.kt` without updating unit tests and saving before/after `val` reports.

### 4.3 Private Data Hygiene (`.gitignore` Baseline for Phase 1)

Initialize git in `DocScanAI-v2` in Phase 1 with these mandatory `.gitignore` rules **before** staging any file:

```gitignore
# Strictly private datasets, annotations & embeddings
corpus_owner/
data_private/
eval_out/
manifests/split_v1.json
annotations/*private*.json
*.jpg
*.jpeg
*.png
!docs/assets/*.png

# Large binaries, caches, keys & secrets
*.onnx
*.onnx.data
*.onnx_data
*.pt
*.pth
*.tar
keystore.properties
*.jks
*.keystore
local.properties
.gradle/
build/
```

### 4.4 Hard Stop & Escalation Triggers
Stop execution immediately and ask the user before proceeding when:
1. Opening `sealed_test` for the Phase 4 one-shot evaluation.
2. Real-only Stage A baseline underperforms v1 (`DocAligner LCNet100`) on `val` (investigate annotation/split/label bugs before scaling synthetic data).
3. Synthetic Stage B data regresses real `val` accuracy compared to Stage A.
4. Any license check comes back ambiguous, AGPL, CC-BY-NC, or non-commercial.
5. Any physical device run triggers `SIGSEGV`, `SIGABRT`, or peak heap `> 350 MB`.

---

## 5. Phase 0–4 Execution Roadmap

```mermaid
flowchart LR
    P0["Phase 0 (Done): Research & Architecture Specs"] --> P1["Phase 1 (Local): Repo Init, Audit, Split, Eval Harness & SAM QC"]
    P1 --> P2["Phase 2 (Colab + Drive): NB 01-04 Train, Synth & Static ONNX"]
    P2 --> P3["Phase 3 (Android): Clean v2 App + Ported v1 Modules + Tests"]
    P3 --> P4["Phase 4 (S25 FE): Bench, One-Shot Sealed Test & Release"]
    P4 --> P21["Optional v2.1: Neural Illumination Map & Margin Finger Inpaint"]
```

| Phase | Environment | Concrete Deliverables | Exit Gate |
|---|---|---|---|
| **Phase 0** *(Done)* | Local repo | `AGENTS.md`, `README.md`, `docs/README.md`, `docs/01`–`05` complete and cross-checked | All 8 markdown docs valid, links resolve, Mermaid syntax verified |
| **Phase 1** *(Next)* | Local workstation (`E:\DocScanAI-cache\`, `corpus_owner\`) | Init git + `.gitignore`; audit raw originals vs thumbs/outputs (`corpus_owner` 158, `bookspread_real/original` 3, `gallery/inputs` 76 + `raw` 76, `pencil/original` 38 + `very_faint` 25); build session-grouped `manifests/split_v1.json`; implement `eval/` Python harness + `0/90/180/270°` rotation checker; run v1 `DocAligner LCNet100` baseline on `val`; run local human-in-the-loop `SAM 2.1` pre-annotation + 100% visual QC contact sheets | Zero session leakage verified; `annotations_verified.json` signed off; reproducible v1 baseline `eval_summary.json` + `per_photo.jsonl` saved |
| **Phase 2** | **Google Colab + Private Google Drive** *(user connects at Phase 2 start)* | Upload `train`+`val` privately; execute Notebooks `01_prepare_and_verify` → `02_synthetic_factory` (20K–30K + realism critic) → `03_train_page_segmenter` (Stage A real-only first, Stage B Cand A vs Cand B) → `04_export_quantize_verify_onnx` (static opset 17, FP32 & INT8 QDQ parity); train Stage 1 `v2_preview_track` | Offline `val` gates passed (Gates 1–5), Stage B beats Stage A, PyTorch/ONNX FP32/INT8 parity & `0/90/180/270°` `<= 2.0 pp` drop verified |
| **Phase 3** | Local Android Studio / Gradle (JDK 21) | Scaffold clean Android v2 (`compileSdk 35`, `minSdk 26`, `onnxruntime >= 1.22.0`, `opencv >= 4.12.0`); cleanly port proven v1 modules (`NeuralGridDewarp`, `WarpPolicy`, `ClassicalEnhancer`, `CameraController`, `AutoCaptureStability`, `CaptureStateMachine`, `ModelDownloadWorker`, `AndroidPdfExporter`); build Stage 1 tracker + Kalman + IMU gate, Stage 2 `v2_page_seg`, pure-Kotlin `decision/*` (`AUTO`/`SINGLE`/`SPREAD`), ~1 s continuous UX loop; parity-test Kotlin vs Python Decision Layer on shared JSON fixtures | Green Gradle `assembleDebug` + JVM unit tests + Android instrumented tests (no OpenCV RGBA bugs, 16 KB ELF aligned libs verified) |
| **Phase 4** | Physical **Galaxy S25 FE** + Local Eval | Full S25 FE latency/memory/sharpness/negative-room/100-shot stress test; **one-shot `sealed_test` unlock** (requires user sign-off); release APK signed with v1 keystore SHA-256 `7a697707...`; optional **v2.1** (`FSENet`/`GCDRNet` illumination map + `hand`-mask margin finger removal) | All **11 Hard Ship Gates** passed on real hardware with saved script-backed artifacts |
