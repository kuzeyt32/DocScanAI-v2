# DocScan AI v2 — Documentation Index

Welcome to the engineering knowledge base for **DocScan AI v2**. Every document here is structured so both human developers and autonomous AI coding agents can resume work across sessions without losing architectural context or repeating failed experiments.

## Recommended Reading Order

1. **[`../AGENTS.md`](../AGENTS.md)** — Non-negotiable rules, local paths, donor repo map, and quick graveyard.
2. **[`01_INDUSTRY_RESEARCH.md`](01_INDUSTRY_RESEARCH.md)** — How Scanner Pro, Genius Scan, Adobe Scan, vFlat, CamScanner, Samsung, and ML Kit work, plus the commercial-safe SOTA open-source model matrix (2023–2026).
3. **[`02_V1_POSTMORTEM_AND_GRAVEYARD.md`](02_V1_POSTMORTEM_AND_GRAVEYARD.md)** — Measured v1 (`0.3.18`) results, exact local data inventory, what to port cleanly, and what **never** to retry.
4. **[`03_SYSTEM_ARCHITECTURE_V2.md`](03_SYSTEM_ARCHITECTURE_V2.md)** — Active v2.0 architecture (2026-12-20 decision): bundled FairScan v1.2.0 FP32 ONNX, `ContourOrientation` quad extractor, single smart boundary mode, 3-stream 4:3 CameraX parity, Kalman + IMU/MAD gate, manual 4-corner drag re-crop, single-remap `UVDoc 45×31`, `ClassicalEnhancer`, and PDF export.
5. **[`04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md`](04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md)** — Optional v2.1 fine-tuning playbook starting from FairScan v1.2.0 `.pt` weights (plus historical 3-class custom training design).
6. **[`05_EVALUATION_AND_AGENT_PROTOCOL.md`](05_EVALUATION_AND_AGENT_PROTOCOL.md)** — Ship gates, harness requirements, rotation invariance protocol, and updated roadmap.
7. **[`06_COMMERCIAL_DATA_AND_LIVE_STUDENT.md`](06_COMMERCIAL_DATA_AND_LIVE_STUDENT.md)** — 158-photo `corpus_owner` visual X-ray, verified commercial-safe license registry, 5 targeted CPU synthesis recipes, and drop-in `256×256` Dual-Head Live Student ONNX contract.
8. **[`07_REAL_COMMERCIAL_DATA_FACTORY.md`](07_REAL_COMMERCIAL_DATA_FACTORY.md)** — Audited real-photo commercial dataset registry (DIW/Inv3D/Doc3D-RGB traps excluded!), OpenImages V7 5-stage `Book` funnel + 21-MID zero-leak hard negatives, 4-stage Apache-2.0 VLM + SAM 2.1 auto-labeler spec, and Play Store pre-launch checklist.
9. **[`08_OWNED_DATA_COLLECTION_PROTOCOL.md`](08_OWNED_DATA_COLLECTION_PROTOCOL.md)** — 4-person owned real-photo shoot guide (Turkish): 2.5k–4k target split, zero-paper negative rule, partial-frame & sibling-sliver `SAM 2.1` rules, kid/cousin-friendly 5-round director guide, lossless Android/iOS transfer, and mandatory 20-sample-per-bucket visual QC gate.

## Quick Lookup ("I am working on X → read Y")

| Task | Read First |
|---|---|
| Designing or training the page/gutter/hand model | [`04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md`](04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md) + [`01_INDUSTRY_RESEARCH.md`](01_INDUSTRY_RESEARCH.md) |
| Building the Android camera / live tracker / state machine | [`03_SYSTEM_ARCHITECTURE_V2.md`](03_SYSTEM_ARCHITECTURE_V2.md) |
| Implementing quad selection, spread splitting, or frame-cut rules | [`03_SYSTEM_ARCHITECTURE_V2.md`](03_SYSTEM_ARCHITECTURE_V2.md) + [`02_V1_POSTMORTEM_AND_GRAVEYARD.md`](02_V1_POSTMORTEM_AND_GRAVEYARD.md) |
| Porting UVDoc dewarp, enhancement, or PDF export from v1 | [`02_V1_POSTMORTEM_AND_GRAVEYARD.md`](02_V1_POSTMORTEM_AND_GRAVEYARD.md) + [`03_SYSTEM_ARCHITECTURE_V2.md`](03_SYSTEM_ARCHITECTURE_V2.md) |
| Evaluating accuracy, latency, or preparing a release | [`05_EVALUATION_AND_AGENT_PROTOCOL.md`](05_EVALUATION_AND_AGENT_PROTOCOL.md) |
| Checking if an external library/model license is safe | [`01_INDUSTRY_RESEARCH.md`](01_INDUSTRY_RESEARCH.md) §3 |
| Remembering why an idea was already rejected | [`02_V1_POSTMORTEM_AND_GRAVEYARD.md`](02_V1_POSTMORTEM_AND_GRAVEYARD.md) §3 |
| Building a commercial-safe dataset or replacing FairScan/MobileCLIP2 with the `256×256` Dual-Head Student | [`06_COMMERCIAL_DATA_AND_LIVE_STUDENT.md`](06_COMMERCIAL_DATA_AND_LIVE_STUDENT.md) |
| Building the **real-photo** commercial dataset (`OpenImages V7`, `Arabic OCR CC0`, `VLM + SAM 2.1`) or Play Store launch checklist | [`07_REAL_COMMERCIAL_DATA_FACTORY.md`](07_REAL_COMMERCIAL_DATA_FACTORY.md) |
| Planning the **4-person owned real-photo shoot** (quotas, 5-round guide, iOS/Android transfer, QC gate) | [`08_OWNED_DATA_COLLECTION_PROTOCOL.md`](08_OWNED_DATA_COLLECTION_PROTOCOL.md) |
