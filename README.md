# DocScan AI v2

A fast, **100% offline**, zero-ad, zero-login native Android document and book scanner — rebuilt cleanly from the lessons of DocScan AI v1 (`0.3.18`) and industry research into CamScanner, Adobe Scan, vFlat, Scanner Pro, and Genius Scan.

## Why v2 Exists (Clean Rebuild vs. Patching v1)

DocScan AI v1 proved several core components on real hardware:
- Single-remap **UVDoc 45×31 grid** neural dewarping (`1.0067×` sharpness ratio, `290.5 MB` peak heap),
- Deterministic classical enhancement (shadow divide, gray-world WB, CLAHE, Sauvola B&W),
- WYSIWYG 4:3 CameraX capture & MediaStore PDF export.

However, v1 hit a **formulation wall** in detection: its off-the-shelf 4-corner heatmap model (`DocAligner LCNet100`) reached only **23/42 (55%)** on `holdout42`, even though the 4-corner geometric ceiling is **40/42 (95%)**. Adding more classical heuristics and M-LSD patches created heavy technical debt and hurt real photos.

**DocScan AI v2 (`v2.1.0`)** replaces v1's off-the-shelf 4-corner heatmap (`DocAligner LCNet100`) with a **pure-XNNPACK `256×256` Dual-Head Live Student (`MobileNetV4-Conv-Small` + `LiteBNFPN`, `2.97 MB`, `~2 ms` CPU)** + **Stage-2 `ConvNeXt-Small 640`**, a **clean-room Apache-2.0 `MaskQuadExtractor`** (MEQ + IRLS Huber outer refit + asymmetric soft-IoU; zero GPL code bundled), 3-stream **4:3 CameraX** parity, 8-state Kalman filter (with 45° cyclic corner matching) + IMU/content-MAD dual motion gate, border-clipping `MOVE_BACK` gate, interactive 4-corner manual drag re-crop, single-remap `UVDoc 45×31` dewarp (`align_corners=true`), CIE `L*a*b*` Magic Color `ClassicalEnhancer`, and landscape-aware `AndroidPdfExporter`.

> **Pre-Launch License Note:** All Kotlin code & geometry extractors are **Apache-2.0 / MIT** (`FairScanMaskQuadExtractor.kt`, `FAIRSCAN_GPL3_LICENSE.txt`, and `MobileCLIP2-S0` have been removed). Current personal-use `.onnx` weights will be replaced by `commercial_clean` weights trained on our 4-person owned real-photo shoot ([`docs/08_OWNED_DATA_COLLECTION_PROTOCOL.md`](docs/08_OWNED_DATA_COLLECTION_PROTOCOL.md)) prior to any Play Store launch.

## Project Status

- **Current Phase:** `v2.1.0 — Hardened Android App (Waves 1–3 complete) & Ready for 4-Person Owned Real-Photo Shoot`
- **Next Phase:** `Galaxy S25 FE Field Testing + 4-Person Owned Shoot -> Commercial-Clean v2.2 Weights`
- **Side-by-side Package ID:** `com.docscanai.v2` (optional `UVDoc 45×31` download; Live Student & Stage-2 bundled)

## Documentation Index

| Document | Summary |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Master rules, donor paths, hard constraints & quick graveyard for AI agents |
| [`docs/README.md`](docs/README.md) | Documentation reading order and lookup table |
| [`docs/01_INDUSTRY_RESEARCH.md`](docs/01_INDUSTRY_RESEARCH.md) | Industry leaders deep dive & 2023–2026 SOTA open-source model/license audit |
| [`docs/02_V1_POSTMORTEM_AND_GRAVEYARD.md`](docs/02_V1_POSTMORTEM_AND_GRAVEYARD.md) | Forensic summary of v1 (`0.3.18`), reusable modules, and 10 rejected dead ends |
| [`docs/03_SYSTEM_ARCHITECTURE_V2.md`](docs/03_SYSTEM_ARCHITECTURE_V2.md) | Complete end-to-end working logic, pipeline diagrams, Android blueprint & budgets |
| [`docs/04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md`](docs/04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md) | Optional v2.1 fine-tuning & Colab playbook (plus historical 3-class training design) |
| [`docs/05_EVALUATION_AND_AGENT_PROTOCOL.md`](docs/05_EVALUATION_AND_AGENT_PROTOCOL.md) | Quantitative ship gates, evaluation harness contract & Phase 0–4 roadmap |
| [`docs/06_COMMERCIAL_DATA_AND_LIVE_STUDENT.md`](docs/06_COMMERCIAL_DATA_AND_LIVE_STUDENT.md) | `corpus_owner` visual X-ray, synthesis recipes, and `256×256` Dual-Head Live Student spec |
| [`docs/07_REAL_COMMERCIAL_DATA_FACTORY.md`](docs/07_REAL_COMMERCIAL_DATA_FACTORY.md) | Commercial dataset license audit, blocked traps & Play Store pre-launch checklist |
| [`docs/08_OWNED_DATA_COLLECTION_PROTOCOL.md`](docs/08_OWNED_DATA_COLLECTION_PROTOCOL.md) | 4-person owned real-photo shoot guide, 5-round director plan, `LocalSend` transfer & QC gate |

## Related Local Directories

- **v1 Archive (read-only donor):** `C:\Users\Kuzey\Desktop\DocScanAI`
- **Shared SDK, Models & Datasets Cache:** `E:\DocScanAI-cache\`
- **Recommended Active Workspace:** Open `C:\Users\Kuzey\.gemini\antigravity\scratch\DocScanAI-v2` as your active workspace in Antigravity / IDE.
