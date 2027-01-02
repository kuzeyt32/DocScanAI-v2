---
name: docscan-colab-v2-workflow
description: >-
  Run DocScan AI v2 dataset realism auditing, HTTP-Range remote harvesting (e.g., ETH UVDoc),
  Colab GPU training launch with 5-minute cron monitoring, and zero-leak external FairScan
  evaluation. Use before adding datasets, training models on Colab, or benchmarking ONNX exports.
---

# DocScan AI v2 — Dataset Audit, Colab Training & Evaluation Workflow

Use this procedure whenever adding a new training dataset, launching a Colab GPU training run, or validating exported ONNX models before bundling into `app/src/main/assets/models/`.

## 1. Remote HTTP-Range Probe (Zero Full Download)
- For multi-GB remote archives (e.g., ETH Zurich `UVDoc_final.zip`, CC-BY-4.0), ALWAYS probe `40+` random samples via HTTP Range (`tools/qc_uvdoc_remote.py` pattern) before downloading anything locally or to Drive.
- Verify **mask coordinate orientation** against a working detector (MATLAB 7.3 HDF5 `seg/*.mat` in `UVDoc` requires `h5py` + `.T` transpose: raw `0.696` vs `.T` `0.991`).
- Prefer committing compact verified manifests (`tools/uvdoc_ccby_clean_manifest.json`) + `tools/fetch_uvdoc_from_manifest.py` so Colab fetches exact clean pairs directly over datacenter HTTP Range (bypassing home upload & Drive API quotas).

## 2. 3-Layer Local Realism & Quality Audit
Run locally before spending any Colab training CU:
1. Structural, border, and connected-component audit: `tools/audit_v22_dataset.py`
2. Strongest neural detector agreement audit: `tools/audit_v22_deep_decision.py`
3. **MobileCLIP2-S0** semantic realism / `owner_sim` / `docFit` / `indoor_margin` audit: `tools/audit_v22_realism_clip.py`
4. Record every excluded bucket and bad file in `tools/v22_denylist.json`. Never keep contradictory or synthetic-cartoon buckets.

## 3. Visual Mosaic Sign-Off
- Render dense **`10×10` (`100`-tile) contact mosaics**, `worst_48`, and augmentation previews (`tools/augment_hard_cases.py`) and inspect them with `MediaResolution: "high"`.
- Judge **content realism and style diversity**, not only mask alignment. Cap homogeneous sources (e.g., `school_notebooks_RU` white lined notebooks capped to `~450 × 1`).

## 4. Colab MCP Launch & 5-Min Watcher
1. **Cell 0 (verify environment):** Check GPU type (`nvidia-smi`) and Drive mount (`/content/drive/MyDrive/DocScanAI-v2-private`).
2. **Cell 1 (train with auto-unassign protection):**
   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   !git clone --depth 1 https://github.com/kuzeyt32/DocScanAI-v2.git /content/repo 2>/dev/null || git -C /content/repo pull --ff-only
   !COLAB_AUTO_UNASSIGN=1 python3 /content/repo/tools/colab_train_v22.py --target both --epochs 15 --resume
   ```
   - Ensure `tools/colab_train_v22.py` keeps `cudnn.benchmark`, `TF32`, `channels_last`, `fused AdamW`, GPU-side `gpu_batch_augment`, positive-only Dice + 5px `max_pool2d` boundary-aware BCE + negative OHEM BCE, `GradScaler` (FP16), atomic `.tmp` + `os.replace` checkpoints, and `KeyboardInterrupt` protection.
3. **Automatic monitoring:** Immediately set a `schedule("*/5 * * * *")` cron watcher to check epoch progress, `valIoU`, `negFP`, `docFPR`/`docFNR`, and catch crashes early.
4. On `DONE`, retrieve exported `*_w16.onnx` and `*_metrics.json` files immediately (**on Windows, prefer local Google Drive Desktop** resolved dynamically via `(New-Object -ComObject WScript.Shell).CreateShortcut("G:\Drive'ım.lnk").TargetPath` → `DocScanAI-v2-private\clean_v22\models\` to avoid `gdrive` CLI `403 RATE_LIMIT_EXCEEDED` quotas; fall back to `gdrive readonly download` only when Drive Desktop isn't synced). Verify XNNPACK op-purity + `onnx.checker` + PyTorch–ORT numerical parity `< 1e-2`.

## 5. External Benchmark Gate (Before Bundling)
Never copy a trained ONNX model into `app/src/main/assets/models/` until BOTH gates pass and regressions are reviewed photo-by-photo:
1. External eval-only FairScan `val/` (180 unseen real photos):
   `E:\DocScanAI-cache\export-venv\Scripts\python.exe eval\bench_fairscan_val.py --split val --extra-model cand=<path>`
   Inspect `worst8_*.jpg` visually.
2. Owner private field-regression gate (6/6 required):
   `E:\DocScanAI-cache\export-venv\Scripts\python.exe eval\run_field_regressions.py`
