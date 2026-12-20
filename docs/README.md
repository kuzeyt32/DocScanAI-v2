# DocScan AI v2 — Documentation Index

Welcome to the engineering knowledge base for **DocScan AI v2**. Every document here is structured so both human developers and autonomous AI coding agents can resume work across sessions without losing architectural context or repeating failed experiments.

## Recommended Reading Order

1. **[`../AGENTS.md`](../AGENTS.md)** — Non-negotiable rules, local paths, donor repo map, and quick graveyard.
2. **[`01_INDUSTRY_RESEARCH.md`](01_INDUSTRY_RESEARCH.md)** — How Scanner Pro, Genius Scan, Adobe Scan, vFlat, CamScanner, Samsung, and ML Kit work, plus the commercial-safe SOTA open-source model matrix (2023–2026).
3. **[`02_V1_POSTMORTEM_AND_GRAVEYARD.md`](02_V1_POSTMORTEM_AND_GRAVEYARD.md)** — Measured v1 (`0.3.18`) results, exact local data inventory, what to port cleanly, and what **never** to retry.
4. **[`03_SYSTEM_ARCHITECTURE_V2.md`](03_SYSTEM_ARCHITECTURE_V2.md)** — Full working logic (preview loop, capture pipeline, pure-logic decision layer, single-remap dewarp, illumination map, PDF export), package structure, threading, and performance budgets.
5. **[`04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md`](04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md)** — Model architecture options, dataset & split strategy, synthetic data factory, and step-by-step Google Colab notebook workflow.
6. **[`05_EVALUATION_AND_AGENT_PROTOCOL.md`](05_EVALUATION_AND_AGENT_PROTOCOL.md)** — Ship gates, harness requirements, rotation invariance protocol, and Phase 0–4 roadmap.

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
