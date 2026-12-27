# 07 — Real-Photo Commercial Data Factory & VLM+SAM 2.1 Auto-Labeling Spec

> Verified by 7 independent primary-source audits (2026-12-27). Every license, URL, MID code,
> noise-rate measurement, and excluded trap below was verified live against primary repos,
> HuggingFace APIs, OpenImages V7 CSVs/PNG masks, Kaggle file trees, and official `LICENSE` files.

## 1. Why This Exists (Root Cause From Empirical Tests)

Our first commercial-clean dataset (`commercial_data_640.tar`, `23,131` samples) was **~89% synthetic/composite** (`16,700` synthetic vs only `2,131` flat `SmartDoc15` desk shots, zero real curved books). When trained on `MobileNetV4-Conv-Medium`:
- It **crushed** unseen negative tests (`open_wardrobe`: `0.000` / `doc=0.003–0.030`; `sock_on_desk`: `0.000` / `doc=0.047–0.105`; unseen real laptops `wm_0020`/`wm_0058`: `cov=0.0000`!).
- It **failed** unseen real curved books (`page57` IoU `0.00–0.17`, `corpus_owner` `86/158 >= 0.50`) — textbook synthetic domain gap.

**Target balance rule:** Real camera photos must be **≥ 55–65%** of positives, composite/synthetic **≤ 35–45%**, and overall split **~70–75% positive / ~25–30% hard negative**.

---

## 2. Verified SAFE Commercial Sources (Play Store + Ad-Supported Clean)

### A. Directly Labeled Real-Photo Sources
| Source | License | Real Volume & Annotations | Mandatory Hygiene Filter |
|---|---|---|---|
| **`humansintheloop/arabic-documents-ocr-dataset`** (Kaggle, 8.88 GB) | **CC0 1.0** | **10,045** smartphone photos (Techfugees Lebanon) across 12 doc types; Supervisely `"Page"` polygons | Drop `.png` (`163`), `<50 KB` (`773`), `Comics`/`Map`/`Business card`, and full-frame `area > 0.95` or `< 0.05`; visually verify 30 samples/class |
| **OpenImages V7** (`Book` `/m/0bt_c3` + Hard Negatives) | Images **CC BY 2.0**; Masks **CC BY 4.0** | Public CVDF S3 JPEGs + `RemoteZip` on GCS `train-masks-{h}.zip` (zero API key!) | **5-stage Book funnel** (see §3); **21-MID zero-leak** filter for `Laptop`/`Desk`/`Phone`/`Keyboard` hard negatives |
| **SmartDoc 2015 Ch. 1** (`zenodo.org/records/1230218`) | **CC BY 4.0** | `2,131` sampled smartphone frames + exact 4-corner quads (already in `commercial_data_640.tar`) | Sample keyframes/clip to avoid near-duplicate frames |
| **`UVDoc_raw.zip` → `samples/` ONLY** (`igl.ethz.ch/projects/uvdoc/UVDoc_raw.zip`, 22.87 GiB) | **MIT** | `1,008` real 3D physical paper geometries + native `seg/*.mat`, `uvmap/*.mat`, `grid2d/3d` | **DELETE** bundled `backgrounds/` (DTD) and `textures/` (DeepFloyd IF NC / ACM TOG); re-composite strictly with own CC0/permissive textures |
| **Roboflow Universe (verified CC-BY-4.0 / PD)** | **CC BY 4.0 / PD** | `page_segmentation` (1,430 open books), `blank-sheet-segmentation` (1,577 white sheets), `receipt-segmentation` (2,100+ receipts) | Spot-check random samples to confirm zero community MIDV-500 spillover |

### B. Unlabeled Real-Photo Sources (For 4-Stage VLM + SAM 2.1 Auto-Labeling)
| Source | License | Volume & Notes |
|---|---|---|
| **SmartDoc-QA** (`zenodo.org/records/5293200`, 13.6 GB) | **CC BY 4.0** | **4,260** real mobile photos with blur, perspective, and lighting variations |
| **CORD-v2** (`naver-clova-ix/cord-v2`) | **CC BY 4.0** | **1,000** real bent/crumpled camera receipts |
| **Wikimedia Commons API** (`tools/harvest_wikimedia_books.py`) | Filtered **CC0 / PD / CC-BY** | 204 harvested (`39` gold, `13` SAM 2.1 gold, `106` review queue); screen denylist active |
| **Spawning/PD12M** (`huggingface.co/datasets/Spawning/PD12M`) | **CC0 / PDM 1.0** | **97–99%** of raw `book`/`paper` hits are engravings/museum scans/taxidermy; **use strictly `source=="Wikimedia Commons"` + `CC0`** primarily for indoor `desk/laptop/table` hard negatives |
| **TextOCR** / **CommonCatalog-CC-BY** | **CC BY 2.0 / 4.0** | Optional expansion pools (strictly `-cc-by` split; keep attribution manifest) |

---

## 3. OpenImages V7 Verified URLs, MIDs & Gotchas

- **Mixed version paths (verified HTTP 200):**
  - `https://storage.googleapis.com/openimages/v5/train-annotations-object-segmentation.csv`
  - `https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv`
  - `https://storage.googleapis.com/openimages/v7/oidv7-train-annotations-human-imagelabels.csv` *(exact filename verified per split)*
  - `https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv`
  - JPEGs: `https://s3.amazonaws.com/open-images-dataset/train/{ImageID}.jpg`
  - Masks: `https://storage.googleapis.com/openimages/v5/train-masks/train-masks-{h}.zip` (`h = ImageID[0]`; **must use `RemoteZip`**, direct PNG URLs return HTTP 403!)
- **Orientation gotcha:** S3 JPEGs and mask PNGs share the same **pre-rotation** coordinate space, at different resolutions (~1024 px vs ~1600 px). Always resize mask to `(img_w, img_h)` with `NEAREST` **before** rotating **both** together by `Rotation` CCW.
- **5-Stage `Book` (`/m/0bt_c3`) Funnel (cuts bookshelves from 59% → 0%):**
  1. Exclude `Bookcase` (`/m/03__z0`), `Shelf` (`/m/0gjbg72`), `Cabinetry` (`/m/01s105`), `Library` (`/m/04h8h`), `Public library` (`/m/018w1s`), `Shelving` (`/m/0h8n982`) via `bbox` + `human-imagelabels`.
  2. Reject `IsGroupOf == 1` or `IsDepiction == 1`; require `1 <= count(Book) <= 2`.
  3. `(split != "train") or (PredictedIoU >= 0.80)`.
  4. Box geometry: `0.08 <= area <= 0.88`, `aspect <= 2.5`.
  5. Decoded PNG mask geometry: `0.08 <= mask_area <= 0.85`, `largest_comp >= 0.95`, `solidity >= 0.86`, `rot_extent >= 0.72`, `rot_aspect <= 2.2`, `border_frac <= 0.15`.
- **21-MID Zero-Leak Hard-Negative Exclusion (prevents 9–11.5% unboxed paper leakage into `Laptop`/`Desk`):**
  - Boxable (8): `/m/0bt_c3`, `/m/0frqm`, `/m/02d9qx`, `/m/01n5jq`, `/m/06z37_`, `/m/04zwwv`, `/m/02rdsp`, `/m/0bh9flk`
  - Non-boxable image-level (13): `/m/0641k`, `/m/015bv3`, `/m/016vv0`, `/m/05jnl`, `/m/058sv`, `/m/04gcl9`, `/m/05y_mz`, `/m/0218rg`, `/m/01h1dd`, `/m/0h8p59j`, `/m/01cndb`, `/m/01vnb`, `/m/02v0m2`

---

## 4. Verified BLOCKED / EXCLUDED Traps (Do NOT Use)

| Dataset / Model | Why Blocked |
|---|---|
| **`DIW` (`PaperEdge`, 2.13 GB)** | Already tightly cropped & squashed to 512×512 (no real desk/framing), 5s box GrabCut masks, only ~10 books (47% receipts), unspecified external GDrive data license |
| **`UVDoc_final.zip` / `UVDoc_benchmark.zip`** | Bundles `DTD` backgrounds + `DeepFloyd IF` (Non-Commercial) + copyrighted ACM TOG PDFs (only `UVDoc_raw/samples/` is MIT-safe) |
| **`Doc3D` raw RGB** | MIT wrapper, but includes *Yes! Magazine* (CC-NC) textures |
| **`Inv3D` / `Inv3DReal`** | Explicitly `CC BY-NC-SA 4.0` on RADAR4KIT |
| **`DIR300` / `DocTr++` / `DocScanner`** | Custom 2024 Non-Commercial license covering code & data |
| **`DocUNet` / `WarpDoc` / `WildReceipt` / `FUNSD` / `RVL-CDIP`** | Unspecified, non-commercial, or unclear upstream copyright |
| **`HierText` / `fairscan-dataset` / `DocCornerDataset`** | `CC-BY-SA`, `CC-BY-NC-SA`, or `MIDV-500` spillover |
| **`Unsplash` / `Pexels` / `Pixabay` / `Openverse bulk`** | ToS explicitly prohibit ML dataset creation / bulk scraping |
| **`Qwen2.5-VL-3B-Instruct`** | Qwen Research License (**NC**) — use `Qwen3-VL-4B-Instruct` or `Qwen2.5-VL-7B-Instruct` (**Apache-2.0**) |
| **`RMBG-2.0`** / **`BiRefNet-V2`** / **`SAM 3`** | `CC-BY-NC 4.0` / Meta DINOv3 / custom SAM License — stay on **`SAM 2.1 Hiera Large` (Apache-2.0)** & **`BiRefNet v1` (MIT)** |

---

## 5. 4-Stage `< 1%` Noise Apache-2.0 / MIT Auto-Labeling Pipeline (`colab/build_real_commercial_dataset_l4.ipynb`)

Runs **stage-by-stage** on Colab **L4 (22 GB VRAM)** keeping peak VRAM `< 15 GB`:
1. **Stage 1A — Semantic VLM Judge (`Qwen/Qwen3-VL-4B-Instruct`, Apache-2.0, BF16):** Returns strict JSON `{is_physical_paper_doc, doc_type, box_2d}` explicitly rejecting screens, TVs, phones, bookshelves, and walls.
2. **Stage 1B — Anti-Screen & Cross-Detector Box Consensus (`IDEA-Research/grounding-dino-base`, Apache-2.0):** Rejects any candidate overlapping a detected `laptop screen / monitor / tv / tablet / smartphone` with `IoU >= 0.40`; requires box consensus `IoU >= 0.70`.
3. **Stage 2 — Constrained `SAM 2.1 Hiera Large` (`Apache-2.0`, `0°` + `180°` Equivariance):** Consensus box + 3 interior positive points + 4 exterior negative margin points; requires `IoU(M_0, M_180_inv) >= 0.92`.
4. **Stage 3 — Geometric Quad-Fidelity Gate:** Requires single connected component, `IoU(mask, convex_quad) >= 0.88`, and border-bleed guard.

Expected throughput on Colab L4: **~35–55 min (~1.7–2.7 CU)** per 5,000 unlabeled photos.

---

## 6. Play Store Pre-Launch Checklist (Verified 2026-12-27)

- [ ] Replace `debug` signing config in `app/build.gradle.kts` (`buildTypes.release`) with upload keystore + Play App Signing.
- [ ] Strip/disable `TrainingVault` (and `"Vault"` UI pill) in release builds (`BuildConfig.DEBUG` / `debug` source set).
- [ ] Delete unused GPL `FairScanMaskQuadExtractor.kt` (+ test) and `assets/licenses/FAIRSCAN_GPL3_LICENSE.txt`; rewrite `THIRD_PARTY_LICENSES.md`.
- [ ] Move `stage2_convnext_small_640` to **Play Asset Delivery** (or optional download) so base AAB stays well under 150 MB.
- [ ] Swap both bundled `.onnx` weights to `commercial_clean` weights trained on `real_commercial_640.tar` + `distractor_pack_640.tar`.
- [ ] Add an in-app Open Source Licenses screen (Apache-2.0 / MIT / CC-BY-4.0 / CC-BY-2.0 attributions).
- [x] `FOREGROUND_SERVICE` unused permission stripped via `tools:node="remove"`.
- [x] Release PDF filename `Log.i` gated on `BuildConfig.DEBUG`.
- [x] 16 KB ELF page alignment verified (`8/8 .so` pass `p_align = 0x4000`, `extractNativeLibs="false"`).
- [x] R8/ProGuard keep rules verified (ORT, OpenCV, CameraX, WorkManager, DataStore intact).
