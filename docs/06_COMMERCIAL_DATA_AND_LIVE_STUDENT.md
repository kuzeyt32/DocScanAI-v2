# 06 — Commercial-Safe Dataset Factory & 256×256 Dual-Head Live Student Spec

> **Purpose:** Preserve the 158-photo `corpus_owner` visual X-ray, the verified commercial-safe license registry (for a future closed-source / ad-supported Google Play Store build), the 5 targeted CPU synthesis recipes, and the exact drop-in integration contract for the `256×256` Dual-Head Live Student ONNX model.

---

## 1. 158-Photo `corpus_owner` Visual X-Ray (`ConvNeXt-Small 640 Ep 3` vs `FairScan v1.2.0`)

Measured on all **158** real photos in `C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner` (runtime: `133.5s` on desktop CPU EP):

| Metric | Value | Notes |
|---|---|---|
| `rot180 IoU` (median / mean / p10) | **`0.9854` / `0.9721` / `0.9597`** | Only **`3 / 158` (`1.9%`)** fell below `0.90` |
| `FairScan v1.2.0` agreement (median / mean) | `0.9360` / `0.9028` | `20` frames `< 0.85` (largest diffs inspected visually below) |

### Visual Proof: Where `ConvNeXt-Small 640` Already Crushes `FairScan v1.2.0`

| File | Scene | `ConvNeXt-Small 640` | `FairScan v1.2.0` |
|---|---|---|---|
| `20261024_185456.jpg` | Open 2-page spiral chemistry booklet on white desk | Full 2-page spread wrapped cleanly (`rot180 = 0.9942`, `s2Cov = 0.512`) | Missed half the spread (`fsCov = 0.355`) |
| `20261115_192445.jpg` | Open 2-page dark-green glossy `KonTak Fizik DENEME 11` cover | Full dark glossy spread intact (`rot180 = 0.9796`, `s2Cov = 0.337`) | Locked onto inner/half box (`fsCov = 0.168`) |

### Exact 2 Remaining Real-World Edge-Case Gaps Found Visually

1. **White desk edge vs. dark floor (`20261024_190154.jpg`, `uncert = 0.3173`, `rot180 = 0.0968`):**
   - When a dark/colored booklet sits near the edge of a large bright white desk next to a dark floor, the bright white desk slab itself looks like a giant white sheet of paper.
2. **Multi-document desk scenes (`20261024_190157.jpg`, `20261024_185425.jpg`):**
   - When two separate piles or books sit side-by-side on the same white desk, the detector can hesitate between targets. Addressed by targeted multi-document/off-center synthesis and center-priority selection.

---

## 2. Verified Commercial-Safe License Registry (Play Store / Ad-Supported Ready)

> **Policy:** Only `MIT`, `Apache-2.0`, `CC-BY-4.0`, `CC0-1.0`, `CDLA-Permissive-1.0` (plus strictly filtered Tier-2 `CC-BY-2.0` / `Flickr Commons` / `US-Gov-PD`). **Zero** `GPL-3.0`, `MIDV`, `CC-BY-NC`, `CC-BY-SA`, `CC-BY-ND`, or research-only data.

### Tier-1: Pure Commercial-Safe Sources

| Source | Role | Verified License | Access / Notes |
|---|---|---|---|
| **Owner `TrainingVault` / `corpus_owner`** | Real target books, spirals, white desks, phone optics | **100% Owner Copyright** | Highest real-world value; keep private |
| **`SmartDoc-2015` (Challenge 1)** | Real smartphone video frames + 4-corner GT | **CC-BY-4.0** | `dronefreak/SmartDoc2015-Page-Detection` (clip-strided) or `jchazalon/smartdoc15-ch1-dataset` releases. *(Do NOT use SmartDoc-2017 — it is CC-BY-SA-4.0.)* |
| **`UVDoc_raw.zip` (`samples/` ONLY)** | 1,008 real 3D physical curved paper geometries | **MIT** | Safe **only** for raw physical geometries; **DO NOT use `UVDoc_final.zip`** (bundles DTD + DeepFloyd IF NC + ACM TOG — see [`07_REAL_COMMERCIAL_DATA_FACTORY.md`](07_REAL_COMMERCIAL_DATA_FACTORY.md)) |
| **`Doc3D` raw RGB** | *BLOCKED for commercial builds* | **BLOCKED (NC textures)** | Raw RGB contains *Yes! Magazine* CC-NC textures — do **not** use for Play Store builds (see [`07_REAL_COMMERCIAL_DATA_FACTORY.md`](07_REAL_COMMERCIAL_DATA_FACTORY.md)) |
| **`DocLayNet`** (`docling-project/DocLayNet-v1.1`) | ~80K diverse PDF page foreground textures | **CDLA-Permissive-1.0** | Streamable via Hugging Face `datasets` |
| **`PubLayNet`** | ~360K two-column academic page textures | **CDLA-Permissive-1.0** | IBM / HF mirror (subsample 3–5K) |
| **`DocBank`** | Academic equations/tables/dense text textures | **Apache-2.0** | GitHub / HF (subsample 2–4K) |
| **`CORD v2`** (`naver-clova-ix/cord-v2`) | ~1K real camera-captured receipts (foreground texture) | **CC-BY-4.0** | Direct un-gated Hugging Face stream |
| **`Poly Haven`** | 878 real wood, marble, plaster, fabric, tile, floor PBR textures | **CC0-1.0** | Live API: `https://api.polyhaven.com/assets?t=textures` (`1k` JPG diffuse) |
| **`ambientCG`** | 2,075 CC0 PBR materials (laminate, wood, stone, fabric, carpet) | **CC0-1.0** | Live API v2: `https://ambientcg.com/api/v2/full_json?type=Material&limit=...` (`1K-JPG`) |

### Tier-2: Strictly Filtered Real Indoor Hard Negatives / Hands

| Source | Role | Verified License | Mandatory Filtering |
|---|---|---|---|
| **`COCO 2017`** | Real cluttered rooms, desks, floors, keyboards, laptops | **ONLY `license in {4, 7, 8}`** (`4`=CC-BY-2.0, `7`=Flickr Commons, `8`=US Gov PD) | **Must** parse `instances_train2017.json`, exclude `1,2,3,5,6` (NC/SA/ND), and exclude `book` (`category_id = 84`) for hard negatives |
| **`OpenImages v7`** | Indoor desks/floors/clutter + `Human hand` masks | **CC-BY-4.0** (masks) / **CC-BY-2.0** (images) | Target classes only; log IDs in `LICENSE_MANIFEST.json` |

### Rejected / Disqualified Sources (Do NOT Use for Commercial Builds)

| Source | Reason Disqualified |
|---|---|
| `FairScan v1.2.0` weights / dataset | **GPL-3.0** (strong copyleft; only OK if entire app is open-sourced under GPL-3.0) |
| `mapo80/DocCornerDataset` / `MIDV-500/2019/2020` | **CC-BY-SA** / mixed research-only aggregator |
| `SmartDoc-2017` | **CC-BY-SA-4.0** (ShareAlike banned) |
| Unfiltered `COCO 2017` | ~80% of images are `CC-BY-NC` / `SA` / `ND` |
| `Unsplash` / `Pexels` | Standard license & API ToS prohibit ML/AI training |
| `DTD`, `SD7K`, `RealDAE`, `FUNSD`, `WildReceipt`, `RVL-CDIP` | Research-only / non-commercial or unclear upstream rights |
| `HaGRID` | **CC-BY-SA-4.0** (ShareAlike banned) |
| `11k Hands`, `FreiHAND`, `DexYCB`, `EgoHands` (IU) | Academic / NC / non-commercial upstream terms |
| `MobileCLIP2-S0` | `apple-amlr` (research/personal terms) |

---

## 3. Five Targeted CPU Synthesis Recipes (`colab/build_commercial_dataset_cpu.ipynb`)

Runs **100% on free Colab CPU (0 CU)** using OpenCV/NumPy/Pillow and emits `commercial_data_640.tar` + `commercial_data_640_licenses.json` + QC contact sheet:

1. **White Desk Edge vs. Dark Floor (`gen_white_desk_edge`):** Perspective dark floor + diagonal bright white desk slab (`L* ∈ [82, 97]`, `2–5 px` bevel + cast shadow). **50%** off-center colored/white booklet (`mask = 1` ONLY on booklet, giant white desk = `0`); **50%** pure empty white-desk hard-negative (`mask = all 0`).
2. **Dark Glossy Colored Book Covers (`gen_dark_glossy_cover`):** Deep navy/burgundy/forest/charcoal/purple/teal covers with **1–3 deliberate bright white inner rectangles/ISBN boxes**, spine crease, and **linear-RGB specular glare**. `mask = 1` covers the ENTIRE outer book cover (zero holes).
3. **White Page on White Desk (`gen_white_on_white`):** Near-white page matched within `ΔL* ∈ [1, 8]` on bright white laminate desk + `1–3 px` AO edge + soft directional contact shadow (`σ ∈ [3, 14]`) + 30% partial lamp edge washout.
4. **Spiral Notebooks + Adjacent Partial Slivers (`gen_spiral_sliver`):** Wire-O punched holes showing desk underneath + metallic rings with specular ridge + **adjacent partial page sliver (`6–22%` width, strictly `mask = 0`)** + opposite fanned page stack (`mask = 0`).
5. **Curved Book Spreads + Thumbs (`gen_curved_spread`):** Analytical 3D book-arch mesh (`z(u,v) = A · |sin(π|u|)|^α`) projected via pinhole camera + `cv2.remap` on facing `DocLayNet` pages + Lambertian shading + exponential spine trough. **65%** centered 2-page spread (`mask = both pages`); **35%** off-center single leaf with partial sliver (`mask = target leaf only`).
6. **Flat/Warped Receipts & Single Pages (`gen_flat_receipt_doc`):** `CORD v2` receipts & `DocLayNet` pages warped onto CC0 textures with shadows, blur, ISO noise, and uniform `0°/90°/180°/270°` rotation.

---

## 4. Drop-In `256×256` Dual-Head Live Student ONNX Contract

Replaces **BOTH** `FairScan v1.2.0` (`17.49 MB`, GPL-3.0) **AND** `MobileCLIP2-S0` (`22.93 MB`, `apple-amlr`) with **one** self-contained Apache-2.0 model (`tu-convnext_atto.d2_in1k` + lightweight `FPN` decoder, `~6–10 MB` W16 ONNX).

### Exact ONNX Graph Contract
- **Format:** Single self-contained `.onnx` (no `.onnx.data` sidecar), **Opset 17**, constant-folded, strictly static shapes (`batch = 1`), weight-only FP16 (`W16`) with `FLOAT` (`float32`) graph I/O.
- **Asset path:** `app/src/main/assets/models/live_student_256_w16.onnx`

| Tensor | Direction | Name | Dtype | Static Shape | Semantics |
|---|---|---|---|---|---|
| Image | Input | `"input"` | `FLOAT` | `[1, 3, 256, 256]` | NCHW RGB, direct resize (no letterbox), ImageNet mean `[123.675, 116.28, 103.53]`, std `[58.395, 57.12, 57.375]` |
| Page mask | Output 0 | `"probs"` | `FLOAT` | `[1, 1, 256, 256]` | Post-`Sigmoid` probabilities in `[0.0, 1.0]` |
| Scene gate | Output 1 | `"doc_prob"` | `FLOAT` | `[1, 1]` | Post-`Sigmoid` document-presence probability in `[0.0, 1.0]` |

### Runtime Target (Galaxy S25 FE, Exynos 2400, ORT 1.22.0 XNNPACK 4T)
- `RgbTensorPrep.prepare(256)`: `1.5–2.5 ms` *(runs 1×/frame instead of 2×)*
- Dual-Head Student ONNX: `8–14 ms` *(hard ceiling `18 ms`)*
- Clean-room Apache-2.0 `MaskQuadExtractor`: `3–5 ms` *(`0 ms` on non-doc frames via `doc_prob` early-exit)*
- **Total Live Frame:** **`13–22 ms`** (`<= 25 ms` budget, sustained 30+ FPS)

### Android Swap Checklist (for when Play Store / Dual-Head Student lands)
- `ml/OnnxModel.kt`: add `runFloats(input, shape, outputNames): Map<String, FloatArray>?`.
- `detection/PageDetector.kt`: add `val docProb: Float? = null` to `DetectionResult`.
- Add clean-room Apache-2.0 `detection/QuadGeometry.kt` (`Vec2`, `orderQuadCw`, `isConvexQuad`, `fitLineTls`, `intersectLines`) and `detection/MaskQuadExtractor.kt` (multi-threshold convex hull + `approxPolyDP` + TLS line refit + Soft-IoU ranking; zero `ContourOrientation` code).
- Rename/replace `FairScanPageDetector.kt` → `SegmentationPageDetector.kt` (auto-checks `model.outputNames.contains("doc_prob")`; short-circuits on `fastLive && docProb < LIVE_DOC_PROB_MIN`).
- Update `capture/FrameAnalyzer.kt`, `models/ModelRegistry.kt`, `core/di/ServiceLocator.kt`, `ui/screens/camera/CameraScreen.kt`, `ui/screens/edit/PageEditScreen.kt`, `ui/screens/onboarding/ModelDownloadScreen.kt`, and `THIRD_PARTY_LICENSES.md`.
- Delete GPL-3.0 / `apple-amlr` assets: `FairScanMaskQuadExtractor.kt`, `FairScanPageDetector.kt`, `DocumentPresenceGate.kt`, `fairscan_v1.2.0_fp32.onnx`, `mobileclip2_s0_vision_w16.onnx`, `doc_gate_prompts_v1.bin`, `FAIRSCAN_GPL3_LICENSE.txt`.

---

## 5. Colab Notebooks Ready for 1-Click Execution

- **Free CPU Commercial Dataset Factory (0 CU):** `colab/build_commercial_dataset_cpu.ipynb`
  - `https://colab.research.google.com/github/kuzeyt32/DocScanAI-v2/blob/main/colab/build_commercial_dataset_cpu.ipynb`
- **Dual-Head `256×256` Live Student Trainer (G4 / A100 / L4):** `colab/train_live_student_256.ipynb`
  - `https://colab.research.google.com/github/kuzeyt32/DocScanAI-v2/blob/main/colab/train_live_student_256.ipynb`

---

## 6. Verified 2024–2026 SOTA Engineering Upgrades (Research Audit)

### 6.1 Pure-XNNPACK `256×256` Live Student Architecture
Experimentally verified locally (`torch`, `timm`, `onnxruntime` CPU 4T) — replacing `ConvNeXt-Atto + smp.FPN` with **`mobilenetv4_conv_small.e3600_r256_in1k` + custom `LiteBNFPN`**:
- **Why `smp.FPN` is slow on ARM64 XNNPACK:** `nn.GroupNorm(32, C)` exports to `7× InstanceNormalization + 14× Reshape + 7× Mul`, breaking XNNPACK fusion and causing NCHW↔NHWC layout thrashing.
- **Why `MobileNetV4-Conv-Small` wins:** Native `256×256` ImageNet weights, Apache-2.0, `~1.34M` params (`~5.3 MB` FP32 / `~2.7–3 MB` W16), **100% pure `{Conv DW/PW, ReLU, Add, static Resize}`** ops (zero `LayerNormalization`, `InstanceNormalization`, `Erf`, `Shape`, or `Slice`).
- **SOTA 3-Term KD Loss (`train_live_student_256.ipynb`):**
  1. **Hard GT Boundary-Weighted BCE** on ALL frames (including top-15% hard-pixel mining on negative frames to crush table-edge reflections).
  2. **NeurIPS 2023 Jaccard Metric Loss ($\overline{\Delta}_{\text{JML1}}$)** strictly gated to positive frames: works identically for hard `{0,1}` masks AND soft teacher targets.
  3. **Boundary-Weighted Response KD (`T = 2.0`, `T²`-scaled)** from `ConvNeXt-Small 640` logits downsampled with `mode='area'`, plus **Focal BCE** (`γ = 2.0`, `α_neg = 0.65`) on `doc_prob`.

### 6.2 Post-`UVDoc` Dewarp Upgrade: `AADD` (AAAI 2026 Oral, MIT)
- **`Chao-Yun/AADD` (`aadd_full.onnx`, `31.60 MB`, MIT license verified live on HF & GitHub):** Exact drop-in replacement for `UVDoc 45×31` (`8.0M` params, identical `(1,3,712,488) -> (1,2,45,31)` I/O, zero RGB synthesis). Adds Axis-Aligned Geometric Constraint Loss (`L_AL`) to keep text lines/tables strictly horizontal/vertical.
- **Curved-Book Dewarp Framing Bug Diagnosis (`NeuralGridDewarp.kt`, `WarpPolicy.kt`):**
  1. Tight 4-corner homography slices bowed book sagittas (`3–10%`) before `UVDoc` sees the frame.
  2. `BORDER_REPLICATE` conflicts with `UVDoc`/`AADD`'s expected dark context padding (`m_k = min(0.18, s_k) + 0.05`).
  3. Hard `[0, 1]` clamp in `WarpPolicy.kt` prevents sampling outside the straight chord.
  - **Fix:** Measure contour sagittas `(s_L, s_R, s_T, s_B)` → warp `H_model = A_pad · H` with `BORDER_CONSTANT(0)` → clamp boundary nodes to `[-s_k - 0.015, 1 + s_k + 0.015]` → compose once with `H_model^-1` into a single `INTER_CUBIC` `remap`.

### 6.3 Zero-Blur 5-Stage CIE `L*a*b*` "Magic Color" & Gutter-Shadow Design (`ClassicalEnhancer.kt`)
- Replaces per-channel BGR `MORPH_CLOSE` (which halos dark photos/figures and amplifies gutter paper grain) with:
  1. Photo-safe, spine-aware illumination map at `512 px` (adaptive chroma/variance exclusion + column-median spine protection + normalized convolution hole-fill + anisotropic Gaussian + 1-pass **Fast Guided Filter**).
  2. Gain-bounded `L*` shadow-ratio division (`g <= 2.8`).
  3. Chroma-protected local paper white-balance neutralization + selective colored-ink/highlighter boost (`k_sat = 0.25`, excluding photos).
  4. Photo-protected tone curve collapsing shadow grain smoothly into crisp white.
  5. Gain-damped, edge-gated `L*` unsharp mask (`w_sharp = (1 - w_neu) · min(1.0, 1.4 / g)`).

### 6.4 Clean-Room Apache-2.0 Mask-to-Quad Algorithm
- Replaces GPL-3.0 `ContourOrientation` with: morph-open cleanup → **Greedy Minimum-Area Circumscribing Edge-Collapse MEQ** (mathematically encloses bowed book spines in `O(m log m)`) + **Multi-ε Hull RDP + IRLS Huber TLS Refit with `quantile_0.96` outward sagitta shift** → arbitrated by **Asymmetric Soft-Mask Coverage-IoU** (`γ_fn = 1.6`).

