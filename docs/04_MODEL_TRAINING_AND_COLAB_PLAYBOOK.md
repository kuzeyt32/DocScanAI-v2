# 04 — Model Training, Dataset & Google Colab Playbook

> [!IMPORTANT]
> **Architecture Decision Update (2026-12-20) — Repositioned as Optional v2.1 Fine-Tuning**
> DocScan AI v2.0 ships with the pretrained **FairScan v1.2.0 (`DeepLabV3+ MobileNetV2`)** model exported to **static FP32 ONNX opset 17** (~17.8 MB, zero quantization loss, GPL-3.0 attributed, generated via [`tools/export_fairscan_onnx.py`](../tools/export_fairscan_onnx.py)) bundled directly inside APK assets — **no custom training or Google Colab session is required for v2.0.**
>
> Use this playbook only for **optional v2.1 fine-tuning** if real-world Galaxy S25 FE usage exposes stubborn edge cases (such as inner-panel locks on glossy colored covers or tight spiral close-ups). In v2.1, **fine-tune starting from FairScan v1.2.0 `.pt` weights** on a small curated set of owner photos + hard negatives rather than training a 3-class instance segmenter from scratch (personal-use GPL-3.0 is acceptable; product scope uses a single smart boundary mode without dual-leaf spread splitting). The 3-class `page`/`gutter`/`hand` design below is retained as historical/reference material.

> **Purpose:** Specify everything required to prepare human-verified data, run a leak-free session-grouped split, train/fine-tune segmentation models on **Google Colab** with private Drive checkpointing, benchmark candidate architectures fairly, and export crash-proof static ONNX opset 17 artifacts for Android.
> **Related reading:** [`01_INDUSTRY_RESEARCH.md`](01_INDUSTRY_RESEARCH.md) (SOTA & license audit) · [`02_V1_POSTMORTEM_AND_GRAVEYARD.md`](02_V1_POSTMORTEM_AND_GRAVEYARD.md) (v1 failures & SAM 2.1 caveat) · [`03_SYSTEM_ARCHITECTURE_V2.md`](03_SYSTEM_ARCHITECTURE_V2.md) (Android runtime contracts) · [`05_EVALUATION_AND_AGENT_PROTOCOL.md`](05_EVALUATION_AND_AGENT_PROTOCOL.md) (hard ship gates & harness).

## Status & Evidence Tags Used in This Document

| Tag | Meaning |
|---|---|
| `[LOCKED_V2]` | Fixed training/data/export rule for DocScan AI v2 |
| `[MEASURED_V1]` | Verified count or measurement from DocScan AI v1 / local disk audit |
| `[VERIFY_LICENSE]` | Check exact upstream repository license file before downloading weights |
| `[TARGET_V2]` | Model size, latency, or dataset target to confirm during Phase 1–2 |
| `[OPTIONAL_V2_1]` | Deferred upgrade after v2.0 ships |

---

## 1. Task Formulation: 3-Class Instance Segmentation (`v2_page_seg`)

### 1.1 Class Definitions `[LOCKED_V2]`

| Class ID | Name | Exact Annotation Definition | Downstream Role in v2 |
|---|---|---|---|
| `0` | **`page`** | One separate polygon/mask per **individual physical foreground leaf**. An open two-page book has **two** distinct `page` instances (left leaf, right leaf). Inner stickers, photos, charts, or printed boxes belong **inside** the parent leaf — never label them as separate `page` instances. Fanned page-edge stacks behind the front sheet are **background**, NOT `page`. | Contour → convex quad fit, `SINGLE` vs `SPREAD` pairing, dewarp target |
| `1` | **`gutter`** | Narrow strip/region covering the **physical spine crease / fold valley** separating two facing pages of an open book or folded booklet. Do not annotate straight lines inside tables, paragraphs, or workbook borders. | Confirms `SPREAD` pairing, splits merged single masks, optional v2.1 spine shadow lift |
| `2` | **`hand`** | Fingers, thumbs, palms, or wrists overlapping a page edge, book spine, or immediate desk margin. | Subtracted from leaf contour before quad fitting; enables optional v2.1 margin finger removal |

### 1.2 Static ONNX Tensor Contract (Opset 17) `[LOCKED_V2]`

Export **strictly static shapes** (`batch = 1`) with standard ONNX ops only (no custom CUDA/TRT plugins, no dynamic NMS nodes):

- **Input tensor:**
  - Primary model: `"image"` `float32 [1, 3, 512, 512]`, NCHW, **RGB `[0, 1]`** (if backbone uses ImageNet normalization, either bake `(x - mean) / std` as the first fixed `Sub`/`Div` op in the graph OR record exact `mean`/`std` verbatim in `model_meta.json`).
  - Fast fallback / Stage 1 tracker: `"image"` `float32 [1, 3, 384, 384]` (Stage 2 fast) or `[1, 3, 256, 256]` / `[1, 3, 320, 320]` (Stage 1).
  - **Letterbox rule:** Aspect-preserving resize (`INTER_AREA` downscale, `INTER_CUBIC` upscale) centered with flat gray padding (`114 / 255`). Record `(scale, padX, padY, origW, origH)` so predicted masks un-letterbox cleanly back to full resolution.
- **Output tensors (prototype formulation — Candidate A):**
  - `"scores"` `float32 [1, K]` (`K = 16` or `32` fixed top slots, or raw anchor/slot scores decoded in Kotlin with fixed threshold + mask NMS)
  - `"classes"` `int64` or `float32 [1, K, 3]` (class logits/probs for `page`, `gutter`, `hand`)
  - `"boxes"` `float32 [1, K, 4]` (normalized `[x1, y1, x2, y2]` in letterboxed input space)
  - `"mask_coeffs"` `float32 [1, K, P]` (`P = 32`)
  - `"protos"` `float32 [1, P, Hm, Wm]` (`Hm = Wm = 128`)
  - Mask decoding in Kotlin/Python: `sigmoid(mask_coeffs @ protos)` cropped to predicted box → upsample → un-letterbox.
- **Output tensors (direct mask formulation — Candidate B `RF-DETR-Seg`):**
  - `"pred_logits"` `float32 [1, Q, 3+1]` (fixed queries `Q`), `"pred_boxes"` `float32 [1, Q, 4]`, `"pred_masks"` `float32 [1, Q, Hm, Wm]` (or top-`K` sliced inside graph).

---

## 2. Candidate Architectures & Commercial-Safe License Audit

Only **Apache-2.0** or **MIT** code and pretrained weights are permitted `[LOCKED_V2]`.

| Candidate | Role | Backbone / Head | Est. Params / Size (`[TARGET_V2]`) | License | Decision |
|---|---|---|---|---|---|
| **Candidate A (`MobileNetV3-Large` / `RepViT-M0.9` + FPN/LRASPP + Proto Head)** | **Primary Stage 2 (`v2_page_seg`)** | Custom pure-PyTorch YOLACT/CondInst-style prototype instance head on Apache-2.0/MIT backbone (`torchvision` / `timm`) | ~3–6 M params · 12–24 MB FP32 · **4–7 MB INT8 QDQ** | **Apache-2.0 / MIT** | **Primary Colab training target.** Best Android ARM64 CPU EP latency and zero third-party license risk |
| **Candidate B (`RF-DETR-Seg Nano`, ICLR 2026)** | **Benchmark Challenger** | DINOv2-backed real-time DETR instance segmenter | Verify exact export size & FLOPs in Notebook `03` | **Apache-2.0** (Nano–2XL; verify exact checkpoint tier `[VERIFY_LICENSE]`) | **Mandatory Colab A/B benchmark** vs Candidate A on real `val` IoU, spread accuracy, rotation drop & S25 FE CPU latency |
| **Stage 1 (`v2_preview_track`)** | **Live Preview Tracker** | `MobileNetV3-Small` or `RepViT` distilled from winning Stage 2 (`256×256` or `320×320`) | ~1.5–3 M params · 2–5 MB INT8 | **Apache-2.0 / MIT** | Train after Stage 2 locks; target `<= 15 ms` on S25 FE CPU EP |
| `Ultralytics YOLOv8n-seg` / `YOLO11n-seg` | Disqualified | Ultralytics repo | ~3–12 MB | **AGPL-3.0 (BANNED)** | **NEVER SHIP.** Violates commercial-safe stack rule |
| `DocTr` / `DocTr++` / `DocScanner` | Disqualified | Academic | 2.6–8.5 M | **Non-Commercial (BANNED)** | **NEVER SHIP** without written commercial license |
| `Mask2Former` (pretrained weights) | Disqualified | Heavy transformer | Heavy on CPU | MIT code / **CC-BY-NC weights** | **NEVER SHIP** on mobile |
| Unverified Hugging Face / blog re-hosts | Disqualified | Unknown | Unknown | Unknown provenance | **BANNED** unless upstream Apache-2.0/MIT provenance + SHA-256 verified |

> **Candidate A vs B selection rule:** Candidate B wins only if it beats Candidate A meaningfully on real `val` (e.g., `+2 pp` IoU ≥ 0.85 or `+2 pp` 1-vs-2 leaf accuracy) **while still meeting** the S25 FE `<= 180 ms` Stage 2 latency and `<= 350 MB` peak heap gates. Note: avoid smaller `Atto`/`Femto`/`Pico` RF-DETR tiers unless their exact license is verified Apache-2.0.

---

## 3. Local Private Dataset Audit & Session-Grouped Sealed Split

### 3.1 Verified Local Asset Inventory `[MEASURED_V1]`

**CRITICAL hygiene note from local disk inspection:** Cache folders contain **mixed subfolders** (thumbnails, rendered outputs, synthetic tests). Phase 1 scripts must filter strictly to **source raw originals** and never mix thumbnails or rendered outputs into training or evaluation!

| Asset | Local Path | Total Files | Verified Subfolder Breakdown | Privacy & Phase 1 Usage |
|---|---|---|---|---|
| **Private Owner Corpus** | `C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner\` | **158 `.jpg`** | 158 raw `.jpg` photos (contains `owner110` + `holdout42` + extras) | **STRICTLY PRIVATE.** Never commit to git or upload publicly. Primary real-world train/val/sealed-test source |
| **Real Open-Book Spreads** | `E:\DocScanAI-cache\bookspread_real\` | **41 files** | `original/`: **3** files · `thumb/`: **38** files | Audit `original/` vs `thumb/` — **do NOT train on rendered thumbnails**. Locate any missing full-res originals before annotation |
| **Faint Pencil Pages** | `E:\DocScanAI-cache\pencil\` | **102 files** | `original/`: **38** files · `very_faint/`: **25** files · plus `h22_synthetic/` & `h23_superseded/` | **Enhancement regression suite only** (ignore `h22_synthetic/` and `h23_superseded/`). Never tune detector on these |
| **Gallery / Misc Images** | `E:\DocScanAI-cache\gallery\` | **802 files** | `inputs/`: **76** files · `raw/`: **76** files · plus `outputs_ai_off/`, `outputs_ai_on/`, `overlay_compare*`, `side_by_side/`, `thumbs*` | Audit **`inputs/` and `raw/` only** (ignore rendered `outputs_*` / `thumbs*`) for diverse lighting, clutter, and **negative room** candidates |
| **SAM 2.1 Hiera Large ONNX** | `E:\DocScanAI-cache\sam\` | **6 files (~911 MB)** | `vision_encoder.onnx` (1.35 MB) + `_data` (888.6 MB) · `prompt_encoder_mask_decoder.onnx` (0.21 MB) + `_data` (21.0 MB) · `config.json` + `preprocessor_config.json` | Offline local pre-annotation proposal tool **only** (with human review) |

### 3.2 Session-Grouped Sealed Split Protocol `[LOCKED_V2]`

Random image-level splitting leaks near-duplicate photos of the same book and desk across train and test, inflating reported IoU dramatically. DocScan AI v2 enforces **session-grouped splitting**:

1. **Cluster into capture sessions BEFORE splitting:**
   - Extract EXIF `DateTimeOriginal`, camera model, and resolution.
   - Compute perceptual hashes (pHash / dHash) and low-res color/layout embeddings to cluster consecutive shots of the same physical book, notebook, or desk setup into one `session_id`.
   - Manually verify cluster boundaries via a quick contact sheet (e.g., all shots of the same open textbook taken seconds apart must share one `session_id`).
2. **Stratified session assignment:**
   - **Train (`~50%` of real images):** Whole sessions covering single pages, open spreads, rotated shots, cluttered/white-on-white desks, and hands.
   - **Validation (`~15%` of real images):** Whole unseen sessions used for hyperparameter tuning, synthetic-vs-real ablations, Decision Layer verification, and ONNX parity checks.
   - **Sealed Test (`~35%` of real images):** Whole unseen sessions **LOCKED and unopened** until Phase 4 one-shot final release evaluation. Also reserve dedicated **negative / empty-room** frames (no document) for the `0%` false auto-capture gate.
3. **Freeze immutable manifest (`manifests/split_v1.json`):**
   - Record per-file: `image_id`, `relative_path`, `sha256`, `width`, `height`, `exif_orientation`, `session_id`, `split` (`train` | `val` | `sealed_test`), `tags` (`single` | `spread` | `rotated` | `stacked` | `hand` | `inner_panel` | `negative_room`), and `source_set`.
   - Save manifest SHA-256. **Hard code guard:** All training, augmentation, threshold-tuning, and quantization-calibration scripts must assert `row["split"] == "train"` (or `"val"` for eval-only), raising a fatal error if `"sealed_test"` is accessed without an explicit Phase 4 one-shot flag.

---

## 4. Human-in-the-Loop SAM 2.1 Pre-Annotation Pipeline

**Why blind SAM is forbidden:** In v1 (`H36` / `h62`), blind `SAM 2.1` hit only **0.517 IoU** (16.98% error) on real annotated photos and **over-covered fanned background page stacks on 5 of 16 short photos** `[MEASURED_V1]`. It is an excellent **interactive proposal tool**, never an automated ground-truth oracle.

### 4.1 Local Workflow (Uses `E:\DocScanAI-cache\sam\`, Zero Cloud Upload)

1. **One-time embedding cache:** Run `vision_encoder.onnx` locally on each audited raw photo (`corpus_owner`, `bookspread_real/original`, audited `gallery/raw|inputs` subsets) and cache embeddings to local ignored folder `data_private/sam_embeddings/`.
2. **Interactive point/box prompt pass (`prompt_encoder_mask_decoder.onnx`):**
   - For **every physical foreground leaf**, place **positive points** inside the leaf text/paper area and **negative points** directly on:
     - fanned page-edge stacks behind the front leaf,
     - adjacent desks/magazines/other leaves,
     - thumb/finger occlusions touching the leaf.
   - For **open two-page spreads**, annotate **two separate `page` masks** (left leaf, right leaf) — NEVER one merged spread blob.
   - For **inner stickers, photos, or printed boxes**, keep them **inside** the parent `page` mask (do NOT create child `page` instances).
   - Manually draw/adjust the **`gutter`** polygon along the spine crease valley between facing pages (fast 4–8 vertex strip).
   - Prompt/label **`hand`** masks for any overlapping fingers/thumbs/palms.
3. **Export canonical COCO-instance JSON (`annotations_verified.json`):**
   - Standard COCO `images`, `categories` (`0: page`, `1: gutter`, `2: hand`), `annotations` (RLE or polygon segmentation, `bbox`, `area`, `iscrowd: 0`, custom `leaf_role`: `single` | `left` | `right`).
   - Save separately per split (or filter strictly in scripts) so `sealed_test` images are never browsed during tuning.
4. **100% Visual QC Sign-Off:**
   - Render overlay contact sheets (semi-transparent tinted `page` #1 green, `page` #2 blue, `gutter` amber, `hand` red) for **100% of annotated train and val images**. Reject and fix any leaked fanned stack, merged spread, or missing hand before training begins.

---

## 5. Public Datasets Reference Table

Verify exact upstream download license files before inclusion `[VERIFY_LICENSE]`:

| Dataset | Content / Task | License Status | Planned v2 Usage | Known Domain Gap |
|---|---|---|---|---|
| **`SmartDoc-2015`** | Single-page videos/frames with 4-corner GT on varied tabletops | Academic / public challenge `[VERIFY_LICENSE]` | Auxiliary single-page masks & tabletop background variety | Flat single sheets mostly; rare thick open books or fingers |
| **`MIDV-500` / `MIDV-2019`** | Identity cards/docs under strong perspective, lighting, partial occlusion | CC-BY-4.0 / public `[VERIFY_LICENSE]` | Perspective & small-rect diversity; negative-crop augmentation | Small rigid cards, not curved books or two-page spreads |
| **`DocUNet`** | 130 real warped document photos + scanned GT | Research / check terms `[VERIFY_LICENSE]` | Evaluation diversity / dewarp regression check (not core seg GT unless annotated) | Mostly single curved sheets |
| **`UVDoc`** | Real & synthetic curved document photos + 3D/grid GT | MIT code; check dataset terms `[VERIFY_LICENSE]` | Single curved page geometry; confirms dewarp domain | Limited two-page bound spreads with hands |
| **`SD7K`** | Real-world document shadow removal pairs (7,000+ images) | Check repo `[VERIFY_LICENSE]` | **v2.1 neural illumination-map** training (`FSENet`-style) | Shadow task only; no `gutter`/`hand` masks |
| **`RealDAE`** | Real document appearance/illumination enhancement pairs | Check repo `[VERIFY_LICENSE]` | **v2.1 neural illumination-map** training (`GCDRNet`-style) | Enhancement task only |

---

## 6. Synthetic Data Factory (20K–30K Samples) + Real-Only Baseline First

### 6.1 Mandatory Experiment Order `[LOCKED_V2]`

**Never jump straight to synthetic training.** Always follow this falsifiable progression:
1. **Stage A — Real-Only Baseline:** Train on `train` split (human-verified real photos + verified public single-page datasets) with heavy online **0°/90°/180°/270° rotation**, scale, perspective, blur, and color/shadow jitter. Record exact per-photo `val` metrics and rotation drop.
2. **Stage B — Real + Synthetic Factory:** Add 20K–30K synthetic samples generated below (ablate real:synthetic sampling ratios, e.g. `1:3`, `1:5`), followed by **real-only cooldown fine-tuning epochs** at low LR (`0.1×`).
3. **Accept rule:** Keep synthetic data **only if** it beats Stage A on real `val` (higher IoU ≥ 0.85, higher 1-vs-2 leaf accuracy, lower rotation drop) without regressing single-page real photos.

### 6.2 Targeted Synthetic Factory Recipe (`20,000–30,000` Samples)

Every generator knob maps directly to a measured v1 failure mode:

| Generator Axis | Share / Design | Exact Failure Mode Solved |
|---|---|---|
| **Background plates** | Real desk, wood, fabric, dark/light/cluttered tabletop photos (zero synthetic flat gradients!), including **white-on-white** surfaces and magazines/notebooks placed underneath | v1 white-on-white desk & background clutter misses |
| **Paired open book spreads** | ~45% of samples: cylindrical / cubic-Bezier 3D page curl generating **2 separate `page` leaf masks** + explicit **`gutter` crease mask** + darkened spine trough + **fanned side/top page-edge stacks** labeled strictly as **background** (not `page`!) | v1 10–14% one-leaf locks (`h67`), fanned-stack over-coverage (`h62`) |
| **Single pages (flat & curved)** | ~45% of samples: printed text, tables, forms, receipts, handwritten/faint-pencil pages on clean & stacked surfaces | Core single-page coverage + faint-pencil robustness |
| **Negative / clutter-only plates** | ~10% of samples: empty rooms, keyboards, monitors, blank wood desks, floor tiles with zero `page` masks | `0%` false auto-capture gate |
| **Uniform 0°/90°/180°/270° rotations** | Exact 25% uniform sampling across all 4 cardinal orientations + `±15°` in-plane tilt + oblique perspective homographies | Rotation invariance (`<= 2.0 pp` drop) |
| **Inner rectangular sticker panels** | Paste high-contrast stickers, photos, bordered tables, and colored boxes *inside* parent pages (no separate `page` label!) | v1 inner-panel trap (`192444`) |
| **Frame-cut peripheral leaves** | Place partial secondary sheets/magazines touching 1–3 image borders behind or beside the primary centered document | v1 background-stack merging |
| **Hands / thumbs / margin fingers** | Alpha-blended real hand/thumb cutouts gripping left/right/bottom margins with realistic soft contact shadows; exact **`hand`** mask generated simultaneously | Unoccluded quad fitting + v2.1 margin finger removal |
| **Photometric realism** | Directional cast shadows (phone/arm/lamp), warm/cool WB casts, ISO noise, mild motion/defocus blur, JPEG recompression (`q = 65–96`), subtle screen/gloss glare | Real handheld lighting variance |

### 6.3 Realism Critic & Quality Gates

Before running long Colab training jobs on 20K–30K synthetic images:
1. **Visual contact-sheet audit:** Inspect 64 randomly sampled synthetic overlays (RGB + masks side-by-side) checking shadow softness, spine curve continuity, hand edge blending, and label exactness (no leaked fanned stacks).
2. **Automated realism critic (domain-gap check):** Extract frozen backbone embeddings (e.g., `MobileNetV3` or `DINOv2` features) for `real_train` vs `synthetic`, train a linear probe classifier to distinguish real vs synthetic, and inspect nearest-neighbor visual mismatches. Fix glaring artifacts (harsh cutouts, unrealistic flat shadows, wrong text scale) before scaling to full 30K shards.
3. **Shard immutability:** Save deterministic WebDataset/tar or PNG+COCO shards (`shard_000.tar` .. `shard_029.tar`) with generator seed and config hash recorded in `synthetic_manifest.json`.

---

## 7. Step-by-Step Google Colab Execution Playbook

### 7.1 End-to-End Training & Export Workflow

```mermaid
flowchart LR
    LOC["Local PC (Phase 1): Audit + Split + SAM QC"] --> DRV["Private Google Drive (MyDrive/DocScanAI-v2-private)"]
    DRV --> NB1["NB 01: Prepare & Verify (Leakage + COCO QC)"]
    NB1 --> NB2["NB 02: Synthetic Factory (20K-30K + Critic)"]
    NB2 --> NB3["NB 03: Train (Real-Only -> Synth -> A/B Cand A vs B)"]
    NB1 --> NB3
    NB3 --> NB4["NB 04: Export Static ONNX Opset 17 + INT8 QDQ + Parity"]
    NB4 --> EVAL["Local Eval Harness (val + 0/90/180/270) & S25 FE Bench"]
```

### 7.2 Private Google Drive Directory Layout & Privacy Rules

```text
MyDrive/DocScanAI-v2-private/        # STRICTLY PRIVATE — never enable link sharing!
├── raw_private/                     # Uploaded ONLY when starting Phase 2 (no public HF/GitHub!)
│   ├── corpus_owner/
│   ├── bookspread_real_original/
│   └── gallery_audited/
├── manifests/
│   └── split_v1.json                # Immutable session-grouped manifest + SHA-256
├── annotations/
│   └── annotations_verified.json    # Human-verified COCO instances (page, gutter, hand)
├── synthetic/
│   ├── shards/                      # Deterministic tar/zip shards (20K-30K)
│   └── synthetic_manifest.json
├── checkpoints/
│   ├── stageA_real_only/            # Best + last epoch weights (resume-safe)
│   ├── stageB_candA_mobilenetv3/
│   └── stageB_candB_rfdetr_nano/
├── exports/
│   ├── v2_page_seg_512_fp32.onnx
│   ├── v2_page_seg_512_int8_qdq.onnx
│   ├── v2_page_seg_384_int8_qdq.onnx
│   └── model_meta.json              # Shapes, norm, class map, SHA-256, bytes
└── eval_reports/
    └── <run_id>/                    # eval_summary.json, per_photo.jsonl, contact sheets
```

> **Privacy hard rule:** Do NOT upload `raw_private/` to Hugging Face, public Google Drive links, Kaggle, GitHub, or third-party labeling SaaS. Only local disk and the owner's private Google Drive are authorized. Keep `sealed_test` images **excluded from training mounts** whenever possible (upload only `train` + `val` for Phase 2; run `sealed_test` strictly locally in Phase 4!).

### 7.3 The 4 Google Colab Notebooks (T4 / L4 / A100 Compatible)

Common requirements for all notebooks:
- Mount Google Drive at `/content/drive/MyDrive/DocScanAI-v2-private/`.
- Copy active shard/data to local ephemeral `/content/data/` SSD at startup for fast GPU I/O (never train reading thousands of small JPEGs directly over Drive FUSE).
- Use deterministic seeds (`torch`, `numpy`, `random`, CUDA determinism flag), AMP (`fp16` on T4, `bf16` on L4/A100), and **save resume-safe checkpoints directly to Drive after every epoch** (survives Colab disconnects).
- Pin exact library versions (`torch`, `torchvision`, `timm`, `onnx`, `onnxruntime`, `onnxsim`, `albumentations`) in Cell 1 and log `pip freeze`.

| Notebook | Purpose & Exact Steps | Key Outputs |
|---|---|---|
| **`01_prepare_and_verify.ipynb`** | Mount Drive → verify SHA-256 of every image and `split_v1.json` → **assert zero `session_id` overlap** across `train`/`val`/`sealed_test` → assert zero `sealed_test` access → validate all COCO polygons (no self-intersections, area > 0, valid class IDs `0,1,2`) → print class/tag distribution → render random annotated QC grids | `verify_report.json` + visual QC sheet |
| **`02_synthetic_factory.ipynb`** | Download/read real desk plates & fonts → generate **20K–30K** samples in deterministic shards covering §6.2 hard cases (spreads, fanned stacks, 0/90/180/270° rotations, inner stickers, frame-cut pages, hands, shadows) → run visual 64-sample audit & linear-probe realism critic → persist shards + manifest to Drive | `synthetic/shards/*.tar`, `synthetic_manifest.json`, `critic_report.json` |
| **`03_train_page_segmenter.ipynb`** | **Stage A (mandatory first):** Train Candidate A real-only baseline (0/90/180/270° rotation augs + photometric jitter + letterbox scaling) → evaluate on real `val` with Decision Layer. **Stage B:** Train Candidate A (`MobileNetV3-Large`/`RepViT` + `FPN`/`LRASPP` + Proto) with real + synthetic shards (ablate ratio `1:3` vs `1:5`) + low-LR real-only cooldown. **Stage C:** Train Candidate B (`RF-DETR-Seg Nano`, Apache-2.0) on identical splits/val protocol → save full per-photo JSON + checkpoints to Drive | Best weights + `eval_summary.json` + `per_photo.jsonl` per run |
| **`04_export_quantize_verify_onnx.ipynb`** | Export winning Candidate A (and B if competitive) to **static ONNX opset 17** at `512×512` (plus `384×384` fallback) → run `onnx.checker.check_model` + `onnxsim` → assert zero dynamic axes & zero custom ops → run **static INT8 QDQ quantization** (`onnxruntime.quantization`) calibrated strictly on **`train` split** (~200–500 representative images covering singles, spreads, rotations, hands — **never `val` or `sealed_test`!**) → run numerical parity check (**PyTorch vs ONNX FP32 vs ONNX INT8**) + **0°/90°/180°/270° rotation invariance** on real `val` → emit SHA-256 + byte-count `model_meta.json` ready for Android `ModelRegistry.kt` | Verified `.onnx` artifacts + `parity_report.json` + `model_meta.json` |

---

## 8. v2.1 Training Extension (Optional — After v2.0 Ships) `[OPTIONAL_V2_1]`

Once DocScan AI v2.0 passes all Phase 4 ship gates on Galaxy S25 FE, add a lightweight Colab notebook `05_train_illumination_map.ipynb`:
- **Architecture:** Compact frequency-aware shading estimator inspired by `FSENet` / `GCDRNet` (`~0.5–2 M` params, static `float32 [1, 3, 256, 256]` or `[1, 3, 384, 384]` input → low-res smooth illumination map `S` `[1, 3, H, W]` or `[1, 1, H, W]`).
- **Datasets:** `SD7K` + `RealDAE` + synthetic cast shadows over clean scanned pages (with explicit low-pass smoothness regularization on `S` so text edges never leak into the shading field).
- **Runtime fusion:** Upsample `S` smoothly and compute `I_clean = clip(I_orig / max(S, eps), 0, 255)` — keeping native camera text sharpness at 100%, with `ClassicalEnhancer` flat-field divide as instant fallback.
