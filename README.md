# DocScan AI v2

A fast, **100% offline**, zero-ad, zero-login native Android document and book scanner — rebuilt cleanly from the lessons of DocScan AI v1 (`0.3.18`) and industry research into CamScanner, Adobe Scan, vFlat, Scanner Pro, and Genius Scan.

## Why v2 Exists (Clean Rebuild vs. Patching v1)

DocScan AI v1 proved several core components on real hardware:
- Single-remap **UVDoc 45×31 grid** neural dewarping (`1.0067×` sharpness ratio, `290.5 MB` peak heap),
- Deterministic classical enhancement (shadow divide, gray-world WB, CLAHE, Sauvola B&W),
- WYSIWYG 4:3 CameraX capture & MediaStore PDF export.

However, v1 hit a **formulation wall** in detection: its off-the-shelf 4-corner heatmap model (`DocAligner LCNet100`) reached only **23/42 (55%)** on `holdout42`, even though the 4-corner geometric ceiling is **40/42 (95%)**. Adding more classical heuristics and M-LSD patches created heavy technical debt and hurt real photos.

**DocScan AI v2** replaces the single-page corner assumption with a custom, **Google Colab-trained 3-class instance segmenter** (`page`, `gutter`, `hand`) paired with a pure-logic decision layer, Kalman/IMU live tracking, and clean modular Android code.

## Project Status

- **Current Phase:** `Phase 0 — Architecture & Agent Knowledge Base Complete`
- **Next Phase:** `Phase 1 — Sealed Dataset Prep, Pre-Annotation & Rotation Eval Harness`
- **Training Infrastructure:** Google Colab (PyTorch → static ONNX opset 17 → Android CPU EP)

## Documentation Index

| Document | Summary |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Master rules, donor paths, hard constraints & quick graveyard for AI agents |
| [`docs/README.md`](docs/README.md) | Documentation reading order and lookup table |
| [`docs/01_INDUSTRY_RESEARCH.md`](docs/01_INDUSTRY_RESEARCH.md) | Industry leaders deep dive & 2023–2026 SOTA open-source model/license audit |
| [`docs/02_V1_POSTMORTEM_AND_GRAVEYARD.md`](docs/02_V1_POSTMORTEM_AND_GRAVEYARD.md) | Forensic summary of v1 (`0.3.18`), reusable modules, and 10 rejected dead ends |
| [`docs/03_SYSTEM_ARCHITECTURE_V2.md`](docs/03_SYSTEM_ARCHITECTURE_V2.md) | Complete end-to-end working logic, pipeline diagrams, Android blueprint & budgets |
| [`docs/04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md`](docs/04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md) | Custom model specs, dataset & synthetic factory design, Google Colab execution guide |
| [`docs/05_EVALUATION_AND_AGENT_PROTOCOL.md`](docs/05_EVALUATION_AND_AGENT_PROTOCOL.md) | Quantitative ship gates, evaluation harness contract & Phase 0–4 roadmap |

## Related Local Directories

- **v1 Archive (read-only donor):** `C:\Users\Kuzey\Desktop\DocScanAI`
- **Shared SDK, Models & Datasets Cache:** `E:\DocScanAI-cache\`
- **Recommended Active Workspace:** Open `C:\Users\Kuzey\.gemini\antigravity\scratch\DocScanAI-v2` as your active workspace in Antigravity / IDE.
