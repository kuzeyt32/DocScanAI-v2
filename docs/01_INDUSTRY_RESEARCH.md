# 01 — Industry Research & SOTA Landscape (2023–2026)

> **Purpose:** Preserve what the world's leading document/book scanner apps actually do, what open-source SOTA models exist, and which licenses are safe for a free, zero-ad, potentially commercial Android app.

## Evidence Tags Used in This Document

| Tag | Meaning |
|---|---|
| `[DOCUMENTED]` | Stated directly by the vendor in engineering blogs, docs, papers, or official repos |
| `[INFERENCE]` | Strong engineering inference from documented behavior, APIs, or public artifacts |
| `[NOT PUBLISHED]` | Internal model weights/architecture are proprietary and undisclosed |
| `[MEASURED_V1]` | Directly measured in DocScan AI v1 (`C:\Users\Kuzey\Desktop\DocScanAI`) |

---

## 1. How the Industry Giants Actually Work

### 1.1 Readdle Scanner Pro
- `[DOCUMENTED]` Initially used a heavy semantic segmentation network that ran at only **10–15 fps** (lagging behind the 30 fps camera preview) and required expensive post-processing (Hough transform variant) to extract corners.
- `[DOCUMENTED]` Migrated to a **two-stage detection architecture**:
  1. **Live preview:** Lightweight **MobileNet-based keypoint detector** predicting corners directly at 30 fps with low battery/thermal cost.
  2. **Capture stage:** Heavier **segmentation network** triggered on the captured still to refine boundaries and cleanly remove background clutter.
- **Lesson for DocScan AI v2:** *Always decouple live preview tracking from capture-time accuracy.* Running a heavy model on every preview frame kills battery and responsiveness; running only a tiny corner model at capture loses book spreads and complex backgrounds.

### 1.2 The Grizzly Labs — Genius Scan
- `[DOCUMENTED]` Published engineering accuracy milestones showing the exact payoff of moving from classical CV to deep learning:
  - **51%** correct detection — classical CV only (Canny edge detection + Hough transform).
  - **75%** correct detection — hybrid deep learning (lightweight MobileNetV2 class backbone) + classical post-processing refinement.
  - **85%** correct detection — improved deep learning pipeline with stronger training data and refinement.
- `[DOCUMENTED]` Even at **85%**, Genius Scan highlights difficult bound-book / multi-page cases as an ongoing frontier challenge.
- **Lesson for DocScan AI v2:** Classical heuristics hit a hard ceiling (~50%). A learned detector + classical subpixel edge refinement is the proven formula — and **open book spreads are genuinely the hardest problem in mobile scanning**.

### 1.3 Adobe Scan (Adobe Sensei)
- `[DOCUMENTED]` Features live edge boundary detection in auto-capture mode, separate **document vs. book** scanning modes, auto-crop/perspective correction, shadow/stain cleanup, and AI-powered **Straighten** for curved pages (including cases where one edge sits near/outside the frame).
- `[INFERENCE]` / `[DOCUMENTED]` Uses a very fast low-resolution boundary cascade for live viewfinder feedback and trains with heavy **0° / 90° / 180° / 270° rotation augmentation** because mobile EXIF/orientation metadata is frequently wrong or ambiguous during overhead table scans.
- **Lesson for DocScan AI v2:** Rotation invariance is **not optional**. Never assume a document arrives upright. Explicitly support `Auto` / `Single Page` / `Book Spread` modes.

### 1.4 vFlat (VoyagerX) — The Bound-Book Leader
- `[DOCUMENTED]` Built specifically for thick books, textbooks, and curved spreads. Key capabilities:
  - **Auto-Scan loop:** Fast, continuous page capture (~1 s cadence) with stability gating.
  - **Two-Page Spread Mode:** Captures both facing pages simultaneously and splits/flattens them.
  - **3D Surface / Mesh Dewarping:** Predicts a dense coordinate grid / curved surface mesh and applies **backward pixel remapping** to unroll curved text lines into flat rectangles.
  - **Finger Removal:** Semantic segmentation network detects skin/thumb regions overlapping page edges, followed by content-aware inpainting.
  - **Gutter Shadow Removal:** Estimates the dark luminance trough along the book spine and normalizes the `L*` channel (LAB space) to restore clean white paper.
- `[DOCUMENTED]` Runs heavy lifting locally on-device for offline speed.
- **Lesson for DocScan AI v2:** Including **`gutter`** and **`hand`** as first-class classes in our Stage 2 segmentation model gives us spread understanding *now* and unlocks clean finger removal + targeted gutter shadow normalization *later* with zero extra detection models!

### 1.5 CamScanner (INTSIG)
- `[DOCUMENTED]` Multi-stage cascaded pipeline:
  1. Edge / corner CNN localization against cluttered backgrounds
  2. Perspective homography
  3. Adaptive local binarization (modified Niblack/Sauvola variants) + neural "Magic Color" illumination cleanup
  4. Moiré pattern and blur reduction (for screens/glossy paper)
  5. Downstream OCR, layout analysis, cloud sync, translation, and AI tools
- **Why users dislike it (our opportunity):** Heavy cloud dependency, aggressive paywalls/subscriptions, watermarks on free exports, ads, and slower UI bloat. DocScan AI v2 wins by keeping stages 1–3 **blazing fast, 100% offline, and completely free**.

### 1.6 Google ML Kit Document Scanner — Evaluated & REJECTED
- `[DOCUMENTED]` Runs on-device via Google Play Services (`play-services-mlkit-document-scanner`, ~300 KB app impact). Modes: `BASE`, `WITH_FILTER`, `FULL` (adds ML stain/finger removal). Used by Google Drive and Pixel Camera.
- **Why REJECTED for DocScan AI v2 core** `[MEASURED_V1]` / `[DOCUMENTED]`:
  1. **Owns the entire UI flow** — cannot keep our custom fast viewfinder or continuous loop.
  2. **Exposes zero geometry** — returns only final image URIs and PDF, never corners/quads/masks.
  3. **Requires Google Play Services** — fails on de-Googled ROMs, Huawei devices, and non-GMS emulators.
  4. **Closed & non-auditable** — cannot inspect, measure, fine-tune, or remove cloud/Play dependencies.

### 1.7 Samsung One UI, Apple VisionKit, ABBYY & Kofax
- **Samsung One UI Camera / Notes:** `[DOCUMENTED]` Automatic live detection, shadow/hand removal, straightening. `[INFERENCE]` Recent One UI releases add folded-corner repair, moiré reduction, and finger removal — proving a **semantic region/segmentation + inpainting** stack, not a simple 4-corner regressor. `[NOT PUBLISHED]` No public SDK or model weights.
- **Apple VisionKit (`VNDocumentCameraViewController`):** `[DOCUMENTED]` High-level system pass-through camera; `[NOT PUBLISHED]` internals hidden.
- **ABBYY Mobile Capture & Kofax (Tungsten):** `[DOCUMENTED]` Expose modular post-crop pipelines (crop → deskew → despeckle → binarize → auto-rotate 90°). Confirms the universal rule: **enhance *after* geometry, binarize last**.

---

## 2. Core Architectural Consensus Across All Leaders

Every top scanner converges on **five non-negotiable engineering principles**:

1. **Staged, fail-soft pipeline** — Never a single monolithic end-to-end neural network. Every stage has a clean contract and a safe fallback.
2. **Two-stage detection** — Tiny fast tracker for 25–30 fps live preview; richer semantic/instance model at capture (or throttled preview).
3. **Single-resample pixel preservation** — Never run full-resolution text through an RGB encoder-decoder. Predict **geometry** (homography, grid, mask) or **smooth illumination maps**, then apply mathematically to the original full-res camera pixels.
4. **Enhance *after* geometry** — Warping after CLAHE/sharpening creates ringing halos and amplifies noise. Always do `detect → warp/dewarp → enhance → (optional) B&W`.
5. **Instance/region awareness beats 4-corner point regression** — A 4-corner heatmap collapses each corner to one global peak. It structurally cannot distinguish one leaf of an open book from a full spread, a sticker panel from a workbook cover, or a hand from a page corner.

---

## 3. Open-Source SOTA Models & Commercial License Audit (2023–2026)

### 3.1 Detection & Instance Segmentation

| Model | Params / Size | Task | ONNX / Mobile Ready | License | Verdict for v2 |
|---|---|---|---|---|---|
| **`DocAligner LCNet100`** | 1.2 M / 4.8 MB | 4-corner heatmap (single upright page) | Yes (CPU EP ~33 ms) | **Apache-2.0** | **Keep as donor baseline only.** Fails on spreads, rotations, and partial frames (`[MEASURED_V1]`). |
| **`DocAligner FastViT-SA24`** | 20.8 M / 83.1 MB | 4-corner heatmap | Yes (~86 ms) | Apache-2.0 (repo) | **Rejected.** Bigger backbone did not fix spread formulation (`[MEASURED_V1]`). |
| **`MobileNetV3 + FPN/LRASPP + Proto Instance Head` (Custom)** | ~3–6 M / 12–24 MB FP32 (4–7 MB INT8) | 3-class instance seg (`page`, `gutter`, `hand`) | **Excellent** (static shape, CPU EP fast) | **Apache-2.0 / MIT** | **Primary v2 Colab training target.** Best mobile CPU speed/accuracy balance and full custom control. |
| **`RF-DETR-Seg` (Nano / Small, ICLR 2026)** | DINOv2-backed real-time transformer | Instance segmentation | Yes (ONNX export) | **Apache-2.0** (Nano–2XL)* | **Strong Colab benchmark candidate.** Compare vs MobileNetV3 on real val IoU & ARM64 CPU latency. |
| **`PP-LiteSeg` / `TopFormer`** | Lightweight mobile CNN / ViT | Semantic segmentation | Yes (ONNX) | **Apache-2.0 / MIT** | Good fallback encoder/decoder for preview semantic masks. |
| `YOLOv8n-seg` / `YOLO11n-seg` (Ultralytics) | ~3 MB–12 MB | Instance seg | Yes | **WARNING: AGPL-3.0** | **DO NOT SHIP** without commercial Ultralytics license. |
| `Mask2Former` | Large | Universal seg | Poor on mobile CPU | MIT code / **CC-BY-NC weights** | **DO NOT SHIP** on mobile. |

*\*Note on `RF-DETR`:* Core Nano through 2XL segmentation sizes are Apache-2.0; verify the exact license of any smaller Atto/Femto/Pico variants before touching them.

### 3.2 Geometric Dewarping / Unwarping

| Model | Params / Size | DocUNet MS-SSIM ↑ | Output Type | License | Verdict for v2 |
|---|---|---|---|---|---|
| **`UVDoc` (45×31 grid)** | ~8 M / **31.8 MB** (2 files) | **0.536** | 2D sampling grid (`[-1,1]`) | **MIT code / Apache-2.0 export** | **LOCKED PRIMARY.** Proven in v1 (`1.0067×` sharpness, single remap, `290.5 MB` peak heap). |
| **`DocRes` (CVPR 2024)** | ~15.2 M / ~61 MB est. | **0.626** | Unified restoration / dense | **MIT** | Watchlist for optional "Quality Mode" only (Restormer compute is heavy on mobile CPU). |
| **`DewarpNet` (WC)** | Small / ~8 MB | 0.474 | 2D coord map (128×128) | MIT | Weak on real photos; classical curvature fallback is safer. |
| `DocTr` / `DocTr++` / `DocScanner` (IJCV 2025) | 2.6–8.5 M | 0.51–0.52 | Dense flow | **WARNING: Non-Commercial** | **DO NOT SHIP** without written permission. |
| `DvD` (SIGGRAPH 2025) | Large diffusion | Research | Generative RGB | Unclear | Too slow/heavy for mobile. |

### 3.3 Shadow Removal & Illumination Enhancement

| Method / Model | Type | Key Insight / Notes | License | Verdict for v2 |
|---|---|---|---|---|
| **Classical Flat-Field + LAB CLAHE + Sauvola** | OpenCV (0 MB) | Fast, deterministic, zero blur, zero hallucination. | **Apache-2.0** | **LOCKED DEFAULT** (proven in v1). |
| **`BEDSR-Net` (CVPR 2020)** | CNN | Early background-color estimation; assumes uniform paper color. | Academic | Concept superseded by frequency-aware methods. |
| **`GCDRNet` (RealDAE dataset)** | Cascaded CNN | Separates Global Context illumination (`GC-Net`) from Detail Restoration (`DR-Net`). | Check repo | Strong reference design for **v2.1**. |
| **`FSENet` (SD7K dataset)** | Frequency-aware | Decouples **low-frequency shadows** from **high-frequency text edges**. | Check repo | Best architecture concept for **v2.1 Colab-trained illumination-map estimator**. |
| `Uni-DocDiff` / `MMDIR` | Diffusion | Multi-degradation generative restorers. | Research | Too heavy for real-time mobile scanning. |
