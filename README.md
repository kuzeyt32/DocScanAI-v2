# DocScan AI v2

A fast, **100% offline**, zero-ad, zero-login native Android document and book scanner — rebuilt cleanly from the lessons of DocScan AI v1 (`0.3.18`) and industry research into CamScanner, Adobe Scan, vFlat, Scanner Pro, and Genius Scan.

## Why v2 Exists (Clean Rebuild vs. Patching v1)

DocScan AI v1 proved several core components on real hardware:
- Single-remap **UVDoc 45×31 grid** neural dewarping (`1.0067×` sharpness ratio, `290.5 MB` peak heap),
- Deterministic classical enhancement (shadow divide, gray-world WB, CLAHE, Sauvola B&W),
- WYSIWYG 4:3 CameraX capture & MediaStore PDF export.

However, v1 hit a **formulation wall** in detection: its off-the-shelf 4-corner heatmap model (`DocAligner LCNet100`) reached only **23/42 (55%)** on `holdout42`, even though the 4-corner geometric ceiling is **40/42 (95%)**. Adding more classical heuristics and M-LSD patches created heavy technical debt and hurt real photos.

**DocScan AI v2** replaces v1's off-the-shelf 4-corner heatmap (`DocAligner LCNet100`) with a **bundled FairScan v1.2.0 (`DeepLabV3+ MobileNetV2`) static FP32 ONNX segmenter** (~17.8 MB, zero quantization loss, GPL-3.0 attributed) + FairScan's multi-threshold `ContourOrientation` quad extractor, single smart boundary mode (no dual-leaf spread splitting), 3-stream **4:3 CameraX** parity, 8-state Kalman filter + IMU/content-MAD dual motion gate, and interactive 4-corner manual drag re-crop — while porting v1's proven `UVDoc 45×31` single-remap dewarp, `ClassicalEnhancer`, and `AndroidPdfExporter`.

> **Architecture Decision Update (2026-12-20):** Personal-use priority accepts **GPL-3.0** for FairScan v1.2.0; all other components remain Apache-2.0/MIT. `applicationId = "com.docscanai.v2"` installs side-by-side with v1 on the target **Samsung Galaxy S25 FE** (`arm64-v8a`, Android 15, 16 KB ELF page size). Only `UVDoc 45×31` (~31.8 MB) is an optional one-time download; FairScan page detection runs offline out of the box.

## Project Status

- **Current Phase:** `v2.0-alpha1 — FairScan FP32 ONNX Export & Clean Android Scaffold`
- **Next Phase:** `Galaxy S25 FE On-Device Benchmark & Optional v2.1 FairScan Fine-Tuning (Colab)`
- **Side-by-side Package ID:** `com.docscanai.v2` (optional `UVDoc 45×31` download; FairScan bundled in APK assets)

## Documentation Index

| Document | Summary |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Master rules, donor paths, hard constraints & quick graveyard for AI agents |
| [`docs/README.md`](docs/README.md) | Documentation reading order and lookup table |
| [`docs/01_INDUSTRY_RESEARCH.md`](docs/01_INDUSTRY_RESEARCH.md) | Industry leaders deep dive & 2023–2026 SOTA open-source model/license audit |
| [`docs/02_V1_POSTMORTEM_AND_GRAVEYARD.md`](docs/02_V1_POSTMORTEM_AND_GRAVEYARD.md) | Forensic summary of v1 (`0.3.18`), reusable modules, and 10 rejected dead ends |
| [`docs/03_SYSTEM_ARCHITECTURE_V2.md`](docs/03_SYSTEM_ARCHITECTURE_V2.md) | Complete end-to-end working logic, pipeline diagrams, Android blueprint & budgets |
| [`docs/04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md`](docs/04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md) | Optional v2.1 FairScan fine-tuning & Colab playbook (plus historical 3-class training design) |
| [`docs/05_EVALUATION_AND_AGENT_PROTOCOL.md`](docs/05_EVALUATION_AND_AGENT_PROTOCOL.md) | Quantitative ship gates, evaluation harness contract & Phase 0–4 roadmap |

## Related Local Directories

- **v1 Archive (read-only donor):** `C:\Users\Kuzey\Desktop\DocScanAI`
- **Shared SDK, Models & Datasets Cache:** `E:\DocScanAI-cache\`
- **Recommended Active Workspace:** Open `C:\Users\Kuzey\.gemini\antigravity\scratch\DocScanAI-v2` as your active workspace in Antigravity / IDE.
