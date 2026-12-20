# 03 — DocScan AI v2 System Architecture & Working Logic

> [!IMPORTANT]
> **Architecture Decision Update (2026-12-20) — Active v2.0 Shipped Architecture**
> Following empirical zero-training benchmarking on `owner110`, `holdout42`, `bookspread16`, and lossless `0°/90°/180°/270°` rotations ([`eval/benchmark_pretrained.py`](../eval/benchmark_pretrained.py)), **DocScan AI v2.0** adopts the following simplified, immediately shippable architecture (superseding the custom Stage 2 3-class segmenter design below, which is retained as a historical / v2.1 reference):
> - **Product scope:** Single smart boundary mode (no dual-leaf spread splitting). When framing a single page with a partial sliver/spiral of the adjacent page, wrap only the target page; when two open pages are centered together, wrap the full spread.
> - **License policy:** Personal-use priority — **GPL-3.0 is acceptable** for the bundled **FairScan v1.2.0** segmentation model and its `ContourOrientation` quad extractor (with full GPL-3.0 attribution in `THIRD_PARTY_LICENSES.md` and `app/src/main/assets/licenses/FAIRSCAN_GPL3_LICENSE.txt`). All other components remain Apache-2.0 / MIT.
> - **Primary detector:** **FairScan v1.2.0 (`DeepLabV3+ MobileNetV2`)** exported from `.pt` to **static FP32 ONNX opset 17** (`[1, 3, 256, 256]` NCHW RGB ImageNet-normalized, direct resize — never letterboxed — → `[1, 1, 256, 256]` sigmoid probabilities, ~17.8 MB, zero quantization loss), bundled inside APK assets (`app/src/main/assets/models/fairscan_v1.2.0_fp32.onnx`, git-ignored, generated reproducibly by [`tools/export_fairscan_onnx.py`](../tools/export_fairscan_onnx.py)) and executed on ONNX Runtime CPU EP (`allowXnnpack = false`, deterministic compute).
> - **Live tracking & capture:** CameraX with **all 3 streams (`Preview`, `ImageAnalysis`, `ImageCapture`) pinned to 4:3** (`PreviewView.ScaleType.FIT_CENTER`), 8-state **Kalman filter** (`QuadKalmanFilter`), **IMU + content-MAD** dual motion gate (`ImuMotionMonitor` + `FrameAnalyzer`), segmentation-aware `PagePlausibility`, and **interactive 4-corner manual drag re-crop** in `PageEditScreen`.
> - **Dewarp, enhancement & PDF:** Clean ports of v1's proven `UVDoc 45×31` single-remap (`NeuralGridDewarp` + `WarpPolicy`), `ClassicalEnhancer`, and `AndroidPdfExporter`. Only `UVDoc 45×31` (~31.8 MB) remains an optional one-time download; FairScan detection works offline immediately out of the box.
> - **Target device & packaging:** **Samsung Galaxy S25 FE** (`arm64-v8a`, Exynos 2400, 8 GB RAM, Android 15, 16 KB ELF alignment via `onnxruntime 1.22.0` and `opencv 4.12.0`), `applicationId = "com.docscanai.v2"` for side-by-side install alongside v1.
> - **Custom training / Colab:** Repositioned as optional **v2.1 fine-tuning** starting from FairScan v1.2.0 `.pt` weights if field usage reveals stubborn cases (e.g., glossy colored covers or tight spiral crops).

> **Purpose:** Define the complete, clean-slate technical architecture of **DocScan AI v2** — covering the live preview loop, capture-time segmentation, quad extraction, single-remap geometric dewarping, enhancement strategy, clean Android package layout, threading/memory/latency budgets, and ONNX Runtime platform contracts.
> **Related reading:** [`01_INDUSTRY_RESEARCH.md`](01_INDUSTRY_RESEARCH.md) (industry consensus & license audit) · [`02_V1_POSTMORTEM_AND_GRAVEYARD.md`](02_V1_POSTMORTEM_AND_GRAVEYARD.md) (v1 baseline, proven modules & rejected dead ends) · [`04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md`](04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md) (model training & Colab export) · [`05_EVALUATION_AND_AGENT_PROTOCOL.md`](05_EVALUATION_AND_AGENT_PROTOCOL.md) (ship gates & verification protocol).

## Status & Evidence Tags Used in This Document

| Tag | Meaning |
|---|---|
| `[LOCKED_V2]` | Non-negotiable architectural decision for DocScan AI v2.0 |
| `[PORTED_V1]` | Proven component carried over cleanly from DocScan AI v1 (`0.3.18`) |
| `[MEASURED_V1]` | Directly measured in DocScan AI v1 (`C:\Users\Kuzey\Desktop\DocScanAI`) |
| `[TARGET_V2]` | Quantitative budget/target to be verified in Phase 2–4 scripts and S25 FE benchmarks |
| `[OPTIONAL_V2_1]` | Deferred enhancement upgrade planned after v2.0 passes all ship gates |

---

## 1. System Overview & Design Principles

DocScan AI v1 hit a **formulation wall**, not a backbone wall: its off-the-shelf single-page 4-corner heatmap (`DocAligner LCNet100`) achieved only **23/42 (55%)** on `holdout42` even though the 4-corner geometric ceiling on the same photos is **40/42 (95%)** with a median IoU of **0.98** `[MEASURED_V1]`. Open two-page spreads caused **10–14%** one-leaf lock failures, and post-hoc classical heuristics (`M-LSD`, luma walks, ink/enclosure rings) damaged real photos `[MEASURED_V1]`.

**DocScan AI v2** resolves this structurally with five `[LOCKED_V2]` design principles:

1. **Two-stage decoupled detection:** A tiny, fast Stage 1 tracker runs at **20–30 FPS** on the live viewfinder with Kalman smoothing and IMU/MAD motion gating; a richer Stage 2 **3-class instance segmenter** (`page`, `gutter`, `hand`) runs asynchronously on the captured full-res still.
2. **Object-level instance semantics replace 4-corner guessing:** Every physical book leaf is predicted as its own `page` instance mask alongside explicit `gutter` and `hand` masks. Spread splitting, inner-panel rejection, and frame-cut suppression become deterministic pure-logic set operations rather than brittle intensity thresholds.
3. **Single-resample pixel preservation:** Full-resolution text never passes through an RGB encoder-decoder. All geometry (`H⁻¹ ∘ UVDoc 45×31`) collapses into **one `Imgproc.remap()`** directly on the original still `[PORTED_V1]`.
4. **Enhance *after* geometry, binarize last:** Always execute `detect -> decide -> quad/dewarp -> enhance -> (optional) Sauvola B&W`. Never warp sharpened or binarized pixels.
5. **100% offline, fail-soft, commercial-safe:** Every stage has a clean contract, deterministic CPU EP default, zero cloud/Play Services runtime dependency, and Apache-2.0 / MIT code and weights only.

### v1 → v2 Architectural Shift

| Layer | DocScan AI v1 (`0.3.18`) | DocScan AI v2 (`[LOCKED_V2]`) | Why It Changes |
|---|---|---|---|
| **Live Preview** | Corner model + classical fallback + MAD guard | **Stage 1 lightweight letterboxed tracker** + **8-state Kalman filter** + **IMU + MAD dual motion gate** | Smooth 20–30 FPS overlay, zero aspect-squash distortion, instant pause when phone moves |
| **Still Detection** | `DocAligner LCNet100` 4-corner heatmap (single page) | **Custom `v2_page_seg` 3-class instance segmenter** (`page`, `gutter`, `hand`) | Solves open spreads, 0/90/180/270° rotations, inner sticker panels, frame-cut stacks, fingers |
| **Selection Logic** | Corner peaks + ad-hoc heuristics (graveyard) | **Pure-logic deterministic Decision Layer** (`AUTO` / `SINGLE` / `SPREAD` mode override) | Zero OpenCV/Android deps, 100% JVM unit-testable, zero luma/M-LSD regressions |
| **Dewarp Geometry** | `UVDoc 45×31` single `Imgproc.remap()` + `WarpPolicy` | **Same (`[PORTED_V1]`)** | Already achieved `1.0067×` sharpness & `290.5 MB` peak heap |
| **Enhancement** | `ClassicalEnhancer` (flat-field, WB, CLAHE, Sauvola) | **Same default (`[PORTED_V1]`)** + v2.1 optional illumination map & margin finger inpaint | Crisp deterministic baseline; optional neural upgrade divides full-res original |
| **PDF & Downloads** | `AndroidPdfExporter`, `ModelDownloadWorker` | **Same (`[PORTED_V1]`)** | Zero-dependency MediaStore PDF + resumable multi-file SHA-256 verification |

---

## 2. End-to-End Working Logic

### 2.1 Live Preview Loop (Stage 1 — 20–30 FPS, `≤ 25 ms/frame`)

```mermaid
flowchart LR
    CAM["CameraX Preview 4:3 (FIT_CENTER)"] --> VIEW["Viewfinder UI + Quad Overlay"]
    ANA["ImageAnalysis RGBA_8888 (KEEP_ONLY_LATEST)"] --> CVT["Explicit COLOR_RGBA2RGB + Non-Empty Tensor Guard"]
    CVT --> LB["Aspect-Preserving Letterbox (256x256 or 320x320)"]
    LB --> S1["Stage 1 Tracker (Static ONNX, CPU EP)"]
    S1 --> KF["Constant-Velocity Kalman Filter (4 Corners)"]
    IMU["IMU Sensors (Gyro + Linear Accel)"] --> GATE["Dual Motion Gate (IMU + 16x16 Content MAD)"]
    CVT --> MAD["16x16 Luma Fingerprint (MAD)"]
    MAD --> GATE
    KF --> STAB["AutoCaptureStability (3 Frames, IoU >= 0.85)"]
    GATE --> STAB
    STAB --> SM["CaptureStateMachine (Hold >= 350 ms, Cooldown 2.5 s)"]
    KF --> VIEW
    SM --> VIEW
```

### 2.2 Still Capture & Post-Processing Pipeline (Stage 2 — Async, `≤ 700 ms`)

```mermaid
flowchart TD
    TRIG["Auto-Capture Trigger or Manual Shutter"] --> CAP["ImageCapture 4:3 (MAXIMIZE_QUALITY, JPEG q95)"]
    CAP --> DEC["Upright EXIF Bitmap Decode (ARGB_8888 / Full-Res)"]
    DEC --> CVT2["Explicit COLOR_RGBA2RGB + Non-Empty Tensor Guard"]
    CVT2 --> LB2["Aspect-Preserving Letterbox (INTER_AREA / INTER_CUBIC, 512x512)"]
    LB2 --> S2["Stage 2: v2_page_seg (Static ONNX Opset 17, CPU EP)"]
    S2 --> DECIDE["Pure-Logic Decision Layer (AUTO / SINGLE / SPREAD)"]
    DECIDE --> FILTER["Drop Inner Panels, Frame-Cut Stacks, Subtract Hand Mask"]
    FILTER --> SPLIT["Leaf Resolution (0 / 1 / 2 Ordered Leaves via Gutter)"]
    SPLIT --> QUAD["Contour -> Convex Ordered Quad + Bounded Subpixel Edge Refine"]
    QUAD --> WPOL["WarpPolicy Curvature Gate (Flat <= 1.5% Diag)"]
    WPOL -->|"Flat Page (strength = 0.0)"| HOMO["Homography Only (Single Sample from Original)"]
    WPOL -->|"Curved Page (strength > 0.0)"| GRID["UVDoc 45x31 Grid + H^-1 Single Imgproc.remap()"]
    HOMO --> ENH["Enhancement: ClassicalEnhancer (ORIGINAL / ENHANCED / BW)"]
    GRID --> ENH
    ENH --> V21["Optional v2.1: Neural Illumination Map / Hand-Margin Inpaint"]
    V21 --> SAVE["Session Store + Thumbnail (~1 s Toast) + Return to Preview"]
    SAVE --> PDF["MediaStore AndroidPdfExporter (Multi-Page PDF)"]
```

### 2.3 Auto-Capture State Machine

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> DETECTING : onCameraBound
    DETECTING --> LOCKED : valid quad and stable count > 0
    LOCKED --> DETECTING : quad lost or motion gate triggered
    DETECTING --> CAPTURING : manual shutter bypass
    LOCKED --> CAPTURING : manual shutter bypass
    LOCKED --> CAPTURING : auto-capture gates passed
    CAPTURING --> PROCESSING : still bitmap decoded
    CAPTURING --> DETECTING : capture failed
    PROCESSING --> THUMBNAIL_1S : leaf pages saved
    THUMBNAIL_1S --> DETECTING : toast timer elapsed
    DETECTING --> IDLE : onCameraReleased
    LOCKED --> IDLE : onCameraReleased
    CAPTURING --> IDLE : onCameraReleased
    PROCESSING --> IDLE : onCameraReleased
    THUMBNAIL_1S --> IDLE : onCameraReleased
    LOCKED --> DETECTING : user reset
    THUMBNAIL_1S --> DETECTING : user reset
```

> **Invariant `[PORTED_V1]`:** `requestManualCapture()` from `DETECTING` or `LOCKED` **always** bypasses the stability window, IMU/MAD motion gates, duplicate suppression, and cooldown. Explicit user intent always wins.

---

## 3. Stage 1 — Live Preview Tracker, Kalman Filter & Dual Motion Gate

### 3.1 Single-Stream 4:3 WYSIWYG Parity `[PORTED_V1]`

Ported directly from v1 `CameraController.kt` and `PreviewFrameMapping.kt`:
- **`Preview`:** Pinned to `AspectRatio.RATIO_4_3` (`FALLBACK_RULE_AUTO`), rendered in `PreviewView` with `ScaleType.FIT_CENTER` (letterboxed full FOV — no center-crop surprise).
- **`ImageCapture`:** Pinned to `AspectRatio.RATIO_4_3`, `CAPTURE_MODE_MAXIMIZE_QUALITY`, JPEG quality `95`.
- **`ImageAnalysis`:** `OUTPUT_IMAGE_FORMAT_RGBA_8888`, `STRATEGY_KEEP_ONLY_LATEST`, target `1280×720` mapped onto the 4:3 upright preview/still frame via `PreviewFrameMapping`.
- **Single-stream invariant:** Because `Preview` and `ImageCapture` share the exact same 4:3 sensor FOV, what the user aligns inside the viewfinder is identically what the still pipeline receives.

### 3.2 Lightweight Stage 1 Tracker (`[LOCKED_V2]`)

- **Model:** Lightweight distilled tracker (`v2_preview_track`, e.g., `MobileNetV3-Small` or `RepViT` backbone, static ONNX opset 17, CPU EP) outputting a coarse primary mask or 1–2 candidate quads — see [`04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md`](04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md) §2.
- **Preprocessing:** Explicit `COLOR_RGBA2RGB`, **aspect-preserving letterbox** (`256×256` or `320×320` static input, gray pad `114/255`). **Never** use `Bitmap.createScaledBitmap(256, 256)` aspect-squashing — v1 measured that fixing the 33% vertical squash nearly doubled raw AI locks (`30 -> 61`) `[MEASURED_V1]`.
- **Budget:** `≤ 25 ms/frame` median on Galaxy S25 FE ARM64 CPU EP (target `12–20 ms`), running on a dedicated single-thread `docscan-analysis` executor.
- **Fallback before Phase 2 tracker is ready:** While prototyping Phase 3, `v2_page_seg` (`384×384` throttled at 6–10 FPS) or the donor `DocAligner LCNet100` can temporarily sit behind the `PreviewTracker` interface.

### 3.3 8-State Constant-Velocity Kalman Filter (`[LOCKED_V2]`)

Raw frame-to-frame corner predictions jitter by 1–3% of the screen diagonal under autofocus breathing and hand tremor. Stage 1 runs a **pure-Kotlin constant-velocity Kalman filter** (4 independent 2D corner filters, total state 16 floats: `[x_i, y_i, vx_i, vy_i]` for `i ∈ {TL, TR, BR, BL}` — or equivalently one coupled 8-position + 8-velocity state vector):

- **Prediction step (per frame with elapsed `dt`):** `x_k = x_{k-1} + vx_{k-1} · dt`, `y_k = y_{k-1} + vy_{k-1} · dt`, with mild velocity damping (`λ = 0.85`) so corners do not overshoot when a moving phone stops.
- **Measurement update:** Update with raw Stage 1 corners in normalized upright `[0, 1]` FOV coordinates. Measurement noise `R` increases when detector confidence is low.
- **Innovation / jump reset gate:** Compute polygon IoU between predicted quad and new measured quad. If `IoU < 0.55` (or normalized corner jump `> 0.12` diag, or 2 consecutive missed frames), **hard-reset** filter state to the new measurement (or clear overlay on miss) so the quad never smears across a turned page.
- **Single-frame spread preview:** When Stage 1 flags a candidate spread, the filter tracks the outer bounding quad in preview (or two leaf quads when confidence is high) and marks the viewfinder badge as `SPREAD` vs `SINGLE`.

### 3.4 Dual Motion Gate (IMU + Content MAD)

Neither sensor alone is sufficient:

| Signal | Source | Threshold (`[TARGET_V2]`) | What It Catches | What It Misses |
|---|---|---|---|---|
| **Angular velocity** | `Sensor.TYPE_GYROSCOPE` (`SENSOR_DELAY_GAME`) | `‖ω‖ > 0.35 rad/s` | Handheld panning, wrist tilt, walking | Page turned beneath a tripod/stand |
| **Linear acceleration** | `Sensor.TYPE_LINEAR_ACCELERATION` (fallback: high-pass `TYPE_ACCELEROMETER`) | `‖a‖ > 0.8 m/s²` | Phone lifting, tapping, bumping desk | Slow page turn with stationary camera |
| **Content MAD** `[PORTED_V1]` | 16×16 downscaled grayscale luma fingerprint | `MOTION_MAD > 0.035` (~9 grey levels) | Page turn, book closing, hand entering frame | Slight shake when desk texture looks similar |

- **Fusion rule:** If **any** active signal trips (`gyroTripped || accelTripped || madTripped`), emit a motion-reset event into `AutoCaptureStability` so the hold timer restarts cleanly.
- **Graceful sensor degradation:** On emulators or devices missing `TYPE_GYROSCOPE` / `TYPE_LINEAR_ACCELERATION`, log once and degrade cleanly to the remaining signals (content MAD is always available).

### 3.5 Auto-Capture Stability & UX Timing Invariants `[PORTED_V1]`

Carried directly from v1 `AutoCaptureStability.kt` and `CaptureStateMachine.kt` (proven against 18 false shots in 100 s of static room footage `[MEASURED_V1]`):

- **Minimum consecutive frames:** `DEFAULT_REQUIRED_FRAMES = 3`, all passing the page-ness / confidence gate.
- **Frame-to-frame quad agreement:** `DEFAULT_MIN_IOU = 0.85` (Sutherland–Hodgman convex quad IoU).
- **Minimum unbroken hold time:** `DEFAULT_MIN_HOLD_MS = 350 ms` measured on the **frame clock** (`elapsedRealtime`), never mixing frame timestamps with wall clock.
- **Duplicate suppression:** Suppress auto-capture when `quadIoU >= 0.95` AND `contentMAD <= 0.02` relative to the last captured shot.
- **Post-capture cooldown:** `DEFAULT_POST_CAPTURE_COOLDOWN_MS = 2500 ms` after any capture (auto or manual) before the next auto-capture can fire.
- **Fast continuous loop:** Show captured-page thumbnail toast for **`1000–1400 ms`** (`v1` shipped `1400 ms`; tune toward `~1000 ms` for snappy multi-page scanning) and immediately return to `DETECTING`.
- **Manual reset:** User-accessible reset clears stability window, Kalman state, hold timer, cooldown, and duplicate fingerprint immediately.

---

## 4. Stage 2 — 3-Class Instance Segmenter & Pure-Logic Decision Layer

### 4.1 Stage 2 Model Contract (`v2_page_seg`) `[LOCKED_V2]`

| Field | Contract |
|---|---|
| **Classes** | `0: page` (one instance per individual physical leaf), `1: gutter` (spine crease/valley between facing pages), `2: hand` (fingers/thumbs/hands occluding page or margin) |
| **Input tensor** | Static `float32 [1, 3, 512, 512]` primary (plus `384×384` fast fallback), **RGB `[0, 1]`** (or exact normalization pinned in model metadata JSON), aspect-preserving **letterbox** with flat gray padding (`114/255`) |
| **Output tensor** | Static ONNX opset 17, fixed top-`K` (`K = 16` or `32`) scores/classes/boxes + prototype masks `[1, 32, 128, 128]` & coefficients `[1, K, 32]` (or direct `[1, K, 128, 128]` masks for `RF-DETR-Seg`). No dynamic NMS, no custom ops |
| **Runtime** | Plain ORT **CPU EP**, serialized single session, deterministic preprocessing with `INTER_AREA` (downscale) / `INTER_CUBIC` (upscale) |
| **Mask un-letterboxing** | Slice out padding region before resizing binary/soft masks back to original still coordinates (`(origW, origH)`) — never map normalized `[0,1]` coordinates directly across padded borders |

### 4.2 Pure-Logic Deterministic Decision Layer (`[LOCKED_V2]`)

The Decision Layer lives in `com.docscanai.decision` as **pure Kotlin** (zero Android, zero OpenCV, zero ORT imports) operating on rasterized/polygonized instance representations, so **every edge case is JVM unit-tested in milliseconds**.

**Graveyard rule:** No `M-LSD` line splitting, no luma walks, no ink/enclosure ring guards, and no `DexiNed` contours are allowed here (`docs/02_V1_POSTMORTEM_AND_GRAVEYARD.md` §3).

#### User Mode Override
The camera UI exposes three capture modes:
- **`AUTO` (default):** Emits 1 leaf or 2 ordered leaves based on geometric evidence below.
- **`SINGLE`:** Always emits at most 1 leaf (dominant centered leaf; never splits a page on `gutter`).
- **`SPREAD`:** Prefers 2 ordered leaves; actively invokes gutter-based splitting on a wide single `page` mask whenever a valid bisecting `gutter` exists.

#### Ordered Deterministic Decision Rules

1. **Confidence & minimum-area filter:**
   - Keep `page` instances with `score >= 0.40` and `area >= 0.02 * frameArea`.
   - Keep `gutter` masks with `score >= 0.35`.
   - Keep `hand` masks with `score >= 0.40`.
   - Also record `frameCoverage = area / frameArea` and `centrality = 1.0 - dist(centroid, frameCenter) / (0.5 * frameDiag)`.
   - Deduplicate overlapping identical `page` predictions via mask IoU (`maskIoU >= 0.65` → keep higher score).

2. **Inner panel / sticker rejection (fixes v1 `192444`):**
   - For every pair of `page` instances `(P_i, P_j)` with `area(P_j) < area(P_i)`:
   - Compute containment `c(P_j in P_i) = |P_j ∩ P_i| / |P_j|`.
   - If `c >= 0.80`, **drop `P_j`**. Inner sticker panels, photographs, callout boxes, or printed diagram frames sitting inside a real page are never selected as the scan boundary.

3. **Frame-cut background leaf & fanned-stack suppression:**
   - Count how many image borders (`top`, `bottom`, `left`, `right`, tolerance `1.5%` of dimension) each `page` mask touches (`touchingEdges ∈ [0, 4]`).
   - Define a **primary foreground cluster** anchored by the highest-ranked leaf using `rank(P) = 0.50 * score + 0.30 * centrality + 0.20 * min(1.0, area / (0.35 * frameArea))`.
   - Drop any **secondary** leaf `P_s` (when a stronger primary candidate already exists) if:
     - `touchingEdges(P_s) >= 2` AND `area(P_s) < 0.45 * area(P_primary)` (partial corner/border background leaf), **OR**
     - `P_s` touches a frame edge AND is disconnected from `P_primary` (gap `> 0.04 * frameDiag` with no bridging `gutter` mask), **OR**
     - `P_s` is a narrow peripheral sliver (`minDim / maxDim < 0.22` and `area(P_s) < 0.20 * area(P_primary)` — typical fanned stack or desk magazine edge).
   - **Important exception:** A **sole** close-up overhead page touching 1–4 edges is NEVER dropped by this rule — the user intentionally filled the frame.

4. **`SINGLE` vs `SPREAD` leaf resolution:**
   Let `N` be the number of surviving valid `page` instances (sort by `rank` descending; keep top 2 foreground candidates).
   - **Case D (`N == 0`):** Return `NO_DOCUMENT`. Auto-capture stays blocked; manual shutter saves full frame with user-editable corners.
   - **Case A (`N >= 2` adjacent foreground leaves `P_a, P_b`):**
     Check spread pairing validity:
     - Size balance: `min(area(P_a), area(P_b)) / max(area(P_a), area(P_b)) >= 0.35`.
     - Adjacency / spine evidence: either a `gutter` mask `G` overlaps/bridges the gap between `P_a` and `P_b` (minimum gap `<= 0.06 * frameDiag`), OR their nearest opposing edges are nearly parallel (angle diff `<= 18°`) and overlap longitudinally by `>= 0.60` of the shorter opposing edge.
     - Orientation compatibility: principal-axis angle difference `<= 20°`.
     - If valid AND `mode ∈ {AUTO, SPREAD}` → emit **2 ordered leaves** sorted along the axis perpendicular to the gutter line (left→right in canonical reading vector; invariant to 0°/90°/180°/270° rotation, never assuming `x` is always horizontal!).
     - If valid AND `mode == SINGLE` → emit the **1 leaf** with higher `rank(P)` (preferring centrality).
     - If pairing check fails (e.g., an unrelated notebook sitting beside the main sheet) → emit only the top-ranked `P_a`.
   - **Case B (`N == 1` wide merged `page` instance `P_0` + bisecting `gutter` `G`):**
     - Project `G ∩ dilate(P_0)` along `P_0`'s major/minor axes. Fit the principal axis (centerline) of `G`.
     - `G` qualifies as a true bisecting spine iff:
       - `G` spans `>= 50%` of the extent of `P_0` along the gutter direction, AND
       - `G`'s centroid projects into the central **`[0.30, 0.70]`** band of `P_0`'s orthogonal axis, AND
       - Splitting `P_0` along the fitted centerline produces two halves with `minArea / maxArea >= 0.35`.
     - If qualifying AND `mode ∈ {AUTO, SPREAD}` → split `P_0` cleanly along the gutter centerline (with `0.5%` optional margin trim on the dark crease if desired in dewarp) into **2 ordered leaves**.
     - Otherwise (or if `mode == SINGLE`) → emit `P_0` as **1 leaf**.
   - **Case C (`N == 1`, no bisecting `gutter`):** Emit `P_0` as **1 leaf**.

5. **`hand`-mask exclusion:**
   - Dilate the `hand` mask slightly (radius `~0.4%` of frame diagonal) and subtract it from the outer boundary points of each leaf mask before fitting contour edges/quads.
   - Prevents a thumb gripping a side margin from denting the page border inward. Missing boundary segments under a finger are completed naturally by intersecting the adjacent straight edge lines.

6. **Contour → convex ordered quad fit + bounded subpixel edge refinement:**
   - Extract largest external contour per leaf; compute convex hull → fit 4-sided minimum-area / maximum-area inscribed-or-Hough-line-intersection quadrilateral. Backed by `[MEASURED_V1]` `h66`: **40/42 (95%)** of real photos reach IoU ≥ 0.85 with a 4-corner quad (median IoU **0.98**).
   - Order corners strictly `[TL, TR, BR, BL]` in image space (clockwise winding, deterministic minimum `x + y` anchor — note: upright text orientation is separate from geometric winding). Reject degenerate quads (area `< 0.02`, non-convex, internal angle `< 35°` or `> 145°`, aspect ratio `> 5:1`).
   - **Bounded subpixel edge refinement (`[TARGET_V2]`, feature-flagged):** Sample perpendicular Sobel gradients along the non-hand-occluded, non-gutter-interior segments of each edge (ignoring the outer 10% near corners), fit robust RANSAC/Huber lines, and intersect. **Hard clamp:** every refined corner must move **`<= 1.5%` of the page diagonal** from the mask-derived quad; if exceeded or inlier ratio `< 0.60`, revert to the mask quad. *Guard:* Must prove improvement on Phase 1/2 `val` ablation before enabling by default (v1 `H18` showed naive corner refinement regressed corner error `[MEASURED_V1]`).

---

## 5. Single-Remap Geometric Dewarp `[PORTED_V1]`

Port `NeuralGridDewarp.kt` and `WarpPolicy.kt` cleanly from DocScan AI v1.

### 5.1 Locked Primary Model (`m2_dewarp_grid` — `UVDoc 45×31`)

Verified from v1 `ModelRegistry.kt` (Apache-2.0, two files in the same model directory because the graph references its sidecar by relative path):

| Artifact File | Exact Size | SHA-256 |
|---|---|---|
| `UVDoc_grid.onnx` | `242,890 B` | `044b406398e8accf2b8c896043f22d318221e443bb095c55d184e97f3eb003f7` |
| `UVDoc_grid.onnx.data` | `31,588,352 B` | `3a58a04944e59578200d7b0ed02ccb3ade934e9d88efa21454fbb8b53fa40f02` |
| **Total** | **`31,831,242 B` (~31.8 MB)** | Fixed I/O: input `"image"` `float32 [1,3,720,496]` RGB `[0,1]` NCHW; output `"grid_2d"` `float32 [1,2,45,31]` in `[-1,1]` |

### 5.2 Coordinate Composition (ONE `Imgproc.remap()`)

1. Render a small perspective-rectified preview directly from the original still using `M' = S · H`, where `S = diag(496 / pageW, 720 / pageH, 1)`.
2. Run `UVDoc_grid.onnx` on CPU EP (`deterministicCompute = true`) → validate finite values, range `|x|,|y| <= 4.0`, and non-degenerate span.
3. Compose each output page pixel coordinate `page(x, y)` through the upsampled grid `(u, v)` and inverted homography `H⁻¹` straight back into **original full-res camera pixel coordinates**.
4. Execute **exactly one** `Imgproc.remap(original, dst, mapX, mapY, interp, BORDER_REPLICATE)`. Never deliver an intermediate rectified bitmap before remapping.

**Measured v1 proof `[MEASURED_V1]`:** Sharpness ratio **`1.0067×`** (vs `0.754×` image→image at 2048 px), peak native heap **`290.5 MB`** (vs `638 MB`), bit-deterministic outputs across repeated runs.

### 5.3 Adaptive Residual Clamping (`WarpPolicy.kt` Exact Constants)

| Constant | Value | Meaning |
|---|---|---|
| `RESIDUAL_FLAT_MEAN` | `0.015` (1.5% diag) | Mean grid displacement `<= 1.5%` → **`strength = 0.0`** (pure homography only; avoids wobbling flat documents) |
| `RESIDUAL_FULL_MEAN` | `0.050` (5.0% diag) | Linear ramp from `0.0` at `1.5%` to `1.0` at `5.0%` |
| `RESIDUAL_MAX_CLAMP` | `0.060` (6.0% diag) | Per-vector clamp before applying strength so diverged grids cannot tear text |
| `RESIDUAL_FIT` | `"raw"` | Kept from v1 H16 A/B winner (`bicubic`/`poly2`/`poly3` remain available for future ablation only) |
| **Fold guard** | `minJacobian > 0.0` | Rejects composed sampling map if any cell folds/inverts; falls back to homography |
| **No-invented-pixels guard** | `outLong <= srcLong` | Output long edge never exceeds source still long edge |

> **Per-leaf spread handling:** In `SPREAD` mode, each of the 2 split leaves gets its own quad `H` and its own `UVDoc 45×31` single-remap pass directly from the original high-res still (no double crop!).

---

## 6. Enhancement Pipeline & v2.1 Neural Upgrades

### 6.1 v2.0 Default — `ClassicalEnhancer` `[PORTED_V1]`

Enhancement runs strictly **after** geometry, supports three user modes (`ORIGINAL`, `ENHANCED`, `BW`), and never throws (returns unmodified copy on error):

| Mode | Exact Pipeline Stages (OpenCV, Deterministic, 0 MB Model Weight) |
|---|---|
| **`ORIGINAL`** | Unmodified copy of the dewarped full-res bitmap |
| **`ENHANCED` (default)** | **1.** Gaussian flat-field divide (gray downscaled to `512 px` long edge, odd kernel `max(15, min(sw, sh) / 6)`, floor `+8.0`, `src * 255 / (bg + 8)`) · **2.** Gray-world white balance with per-channel gain clamped to **`[0.85, 1.18]`** · **3.** Per-channel **`0.5% / 99.5%`** histogram auto-levels · **4.** LAB **`L`** channel CLAHE (`clip = 2.0`, `8×8` tiles) · **5.** Optional user contrast/gamma 256-entry LUT · **6.** Mild unsharp mask (`σ = 1.2`, `amount = 0.5`) |
| **`BW`** | Stages 1–3 above → `medianBlur(3)` → **Sauvola** local binarization (window `(min(w, h) / 40).coerceIn(15, 101)`, `k = 0.2`, `R = 128.0`) → **`0.4 px` Gaussian anti-alias** (v1 H27 fix: softens 0↔255 cliff without tinting paper or overshooting) |

> **Graveyard guard:** Do NOT re-introduce v1's classical faint-pencil Frangi/Hessian mode (`H23`/`H25`: +134% paper noise, 3.5× fragmented components `[MEASURED_V1]`). Keep `E:\DocScanAI-cache\pencil\` strictly as an enhancement regression test set.

### 6.2 v2.1 Optional Neural Illumination Map `[OPTIONAL_V2_1]`

- **Inspiration:** `FSENet` (frequency-aware separation) / `GCDRNet` (`GC-Net` global illumination), trained in Colab on `SD7K` + `RealDAE` + synthetic cast shadows (see [`04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md`](04_MODEL_TRAINING_AND_COLAB_PLAYBOOK.md) §8).
- **Principle:** Predict a **smooth low-resolution shading/illumination map `S`** (`256×256` or `384×384`), bilinearly/bicubically upsample `S` to full page size, and divide the original image:
  `I_clean = clip(I_orig / max(S, eps), 0, 255)`
- **Why this wins:** Because `S` is strictly low-frequency, high-frequency text strokes and faint pencil graphite come straight from `I_orig` with **zero encoder-decoder blur and zero hallucination**.
- **Bonus gutter integration:** The warped Stage 2 `gutter` mask can optionally feed a targeted spine `L*` illumination lift so thick-book center shadows vanish cleanly.

### 6.3 v2.1 Optional `hand`-Mask Margin Finger Removal `[OPTIONAL_V2_1]`

- Project the Stage 2 `hand` mask through the exact same composed `H⁻¹ ∘ UVDoc` remap onto the dewarped leaf.
- Only trigger if `hand` overlaps the outer page margin (`<= 12%` edge band) and does not cover dense center text.
- Replace masked margin pixels via surrounding local paper color interpolation (or lightweight fast Navier-Stokes/Telea inpainting) — zero extra detection model needed. Always keep a toggleable original leaf backup.

---

## 7. Clean Android Package Blueprint & Porting Matrix

### 7.1 Target Package Structure (`app/src/main/java/com/docscanai/`)

Pure-Kotlin, JVM-unit-testable packages are strictly isolated from Android/OpenCV/ORT dependencies:

```text
app/src/main/java/com/docscanai/
├── camera/          # [PORTED_V1] CameraController (4:3 WYSIWYG), PreviewFrameMapping, AutoCaptureStability, CaptureStateMachine
├── tracking/        # [NEW_V2, Pure Kotlin] CornerKalmanFilter, DualMotionGatePolicy, PreviewTracker interface
│   └── ImuMotionMonitor.kt  # Android SensorManager adapter (gyro + linear accel)
├── ml/              # [NEW_V2 + PORTED_V1] OrtSessionFactory, OnnxModel, TensorGuards (RGBA->RGB + non-empty assertions)
│   ├── Stage1PreviewTracker.kt   # Lightweight letterboxed tracker
│   └── Stage2InstanceSegmenter.kt # Static ONNX v2_page_seg decoder
├── decision/        # [NEW_V2, Pure Kotlin] PageDecisionEngine, SpreadResolver, InnerPanelFilter, FrameCutFilter, ScanMode
├── geometry/        # [PORTED_V1 + NEW_V2] WarpPolicy (Pure Kotlin), QuadFit, BoundedSubpixelRefiner, NeuralGridDewarp
├── imaging/         # [PORTED_V1] ClassicalEnhancer, Enhancer interface, (v2.1 IlluminationMapEnhancer, MarginFingerInpainter)
├── models/          # [PORTED_V1] ModelRegistry, ModelDownloadWorker (multi-file Range + SHA-256)
├── pdf/             # [PORTED_V1] AndroidPdfExporter (PdfDocument + MediaStore fallback chain)
├── data/            # SessionModels, ScanSessionRepository, SettingsRepository (ScanMode, EnhanceMode, DataStore)
├── ui/              # Jetpack Compose screens (camera, review, edit, library, export, onboarding, viewer, theme)
└── core/            # DI ServiceLocator, Diag structured logging, BitmapUtils (EXIF upright), Hashing
```

### 7.2 v1 → v2 Porting & Deletion Matrix

| Disposition | Modules | Notes |
|---|---|---|
| **Port cleanly `[PORTED_V1]`** | `NeuralGridDewarp.kt`, `WarpPolicy.kt`, `ClassicalEnhancer.kt`, `CameraController.kt`, `PreviewFrameMapping.kt`, `AutoCaptureStability.kt`, `CaptureStateMachine.kt`, `ModelDownloadWorker.kt`, `ModelRegistry.kt`, `AndroidPdfExporter.kt`, `OnnxModel.kt`, `OrtSessionFactory.kt` | Strip dead M-LSD / DexiNed / image→image fallback clutter; enforce `TensorGuards` |
| **Build new `[LOCKED_V2]`** | `Stage1PreviewTracker`, `CornerKalmanFilter`, `ImuMotionMonitor`, `Stage2InstanceSegmenter`, `decision/*`, `QuadFit`, `BoundedSubpixelRefiner` | Pure Kotlin logic in `decision/` and `tracking/` with full JUnit test suites |
| **Delete permanently (Graveyard)** | `MlsdGeometry.kt`, DexiNed boundary path (`m1_boundary`), `HandwritingEnhancer.kt` (Frangi/Hessian), old `OpenCvQuadPageDetector` heuristics (luma walk, ink/enclosure ring guards), `FastViT-SA24` config | Do not port any item from `docs/02_V1_POSTMORTEM_AND_GRAVEYARD.md` §3 |

---

## 8. Platform Contracts, Threading, Memory, Latency & ORT Policy

### 8.1 Silent OpenCV RGBA Bug Guard (`[LOCKED_V2]`)

> **Mandatory check (caught in v1):** Android `Utils.bitmapToMat(bitmap, mat)` outputs **4-channel `CV_8UC4` (RGBA)**. Copying directly into a 3-channel RGB/BGR buffer fails **silently without throwing** in OpenCV, feeding solid gray padding to the model.

Every tensor-preparation helper (`TensorGuards.kt`) must enforce:
1. Check `mat.channels() == 4` and explicitly call `Imgproc.cvtColor(src, rgb, Imgproc.COLOR_RGBA2RGB)` (or `COLOR_RGBA2BGR` for `ClassicalEnhancer`).
2. Assert `tensor.capacity() == 1 * 3 * inH * inW` and verify non-empty / non-constant input stats in debug & test builds (e.g., `variance > 1e-5` on non-blank camera frames).
3. Release every `Mat` inside a `finally` block (including failure paths) and recycle temporary `Bitmap` instances deterministically.

### 8.2 Android 15 / 16 KB ELF Page-Size & Toolchain Pins

| Requirement | Pinned Setting | Reason |
|---|---|---|
| **Target device** | Samsung Galaxy S25 FE (`arm64-v8a`) | Exynos 2400, 8 GB RAM, Android 15 (One UI 8 class), **16 KB ELF page-size kernel** |
| **ONNX Runtime** | `com.microsoft.onnxruntime:onnxruntime-android >= 1.22.0` | `1.20`/`1.21` shipped 4 KB `p_align=0x1000` JNI libs that fail on 16 KB kernels; `1.22.0` verified `p_align=0x4000` `[MEASURED_V1]` |
| **OpenCV** | `org.opencv:opencv >= 4.12.0` | Minimum version shipping BOTH `libopencv_java4.so` and `libc++_shared.so` at `p_align=0x4000` `[MEASURED_V1]` |
| **Host JDK** | `org.gradle.java.home=C:/Program Files/Java/jdk-21` | Machine default JDK 25 breaks Gradle 8.10.2 `[MEASURED_V1]` |
| **SDK / ABIs** | `compileSdk = 35`, `minSdk = 26`, `targetSdk = 35`, ABIs `arm64-v8a` + `x86_64` | Small APK while keeping emulator test coverage |
| **Release signing** | Keystore cert SHA-256 `7a6977076f2c16e1c521b9301339ec9196aaac6f6a7641d7ec3fc965854253dc` | Preserves in-place upgrade continuity over v1 `com.docscanai` (`versionCode > 21`) |

### 8.3 ORT Static-Shape CPU-EP Policy (`[LOCKED_V2]`)

Ported & hardened from v1 `OrtSessionFactory.kt`:
- **Static shapes everywhere:** Export every v2 ONNX graph with fixed batch=1 static spatial dimensions (ONNX opset 17). No dynamic spatial axes in production graphs.
- **Plain CPU EP default:** Implicit ORT CPU execution provider with `OptLevel.ALL_OPT`, `memoryPatternOptimization = true`, `intraOpNumThreads = availableProcessors().coerceIn(2, 4)`, one lazily created and `synchronized`-serialized `OrtSession` per model.
- **Determinism:** `setDeterministicCompute(true)` enabled on `UVDoc_grid` (and verified on `v2_page_seg` during Phase 4).
- **Explicitly banned providers:**
  - **No `NNAPI`:** Deprecated on Android 15 and unpredictable across Exynos/Qualcomm drivers.
  - **No `XNNPACK` on dynamic graphs:** Observed uncatchable native `SIGABRT` on dynamic UVDoc in v1 `[MEASURED_V1]`. Any future XNNPACK opt-in for static `v2_page_seg` / `v2_preview_track` requires passing both a 100-shot crash-free run and a measured latency win on the physical S25 FE.

### 8.4 Threading & End-to-End Budgets (Galaxy S25 FE, ARM64 CPU EP)

| Thread / Executor | Workload | Latency Budget (`[TARGET_V2]`) | Memory / Concurrency Note |
|---|---|---|---|
| **Main / UI Thread** | Compose UI, quad overlay drawing, toast, gesture handling | `<= 8 ms/frame` (60/120 Hz) | Zero bitmap decode, OpenCV, or ORT work on main thread |
| **`docscan-analysis`** (1 thread) | RGBA→RGB, letterbox, Stage 1 tracker, Kalman, MAD | **`<= 25 ms/frame`** (target `12–20 ms`, 20–30 FPS) | `KEEP_ONLY_LATEST` drops stale frames cleanly; zero queue buildup |
| **Sensor Callback** | Gyro + linear accel magnitude EMA | `< 0.1 ms` | Lock-free atomic snapshot read by analysis thread |
| **`docscan-capture`** (1 thread) | JPEG decode, EXIF upright rotation | `<= 60 ms` | Immediate `imageProxy.close()` in `finally` |
| **`docscan-pipeline`** (1 thread, async) | Stage 2 `v2_page_seg` (`512×512` static) | **`<= 180 ms`** | Single serialized ORT session; return viewfinder ASAP |
| **`docscan-pipeline`** (same) | Decision Layer + contour + quad fit + bounded subpixel | **`<= 15 ms`** | Pure Kotlin decision + fast contour ops |
| **`docscan-pipeline`** (same) | `UVDoc 45×31` inference + single `Imgproc.remap()` | **`<= 250 ms`** (0 ms on flat pages if skipped*) | *`WarpPolicy` skips residual warps when flat; future curvature pre-check can skip `UVDoc` too |
| **`docscan-pipeline`** (same) | `ClassicalEnhancer` (`ENHANCED` / `BW`) + JPEG persist | **`<= 150 ms`** | Native OpenCV on full-res leaf; recycle input immediately |
| **Total Still End-to-End** | Shutter → saved enhanced leaf(s) (async) | **`<= 700 ms`** (target `400–600 ms`) | Single-page budget; 2-leaf spread runs Stage 2 once + 2× leaf dewarp/enhance |
| **Peak Process Heap** | Native + Java combined (all active sessions + full-res still) | **`<= 350 MB`** | `[MEASURED_V1]` baseline was `290.5 MB` with UVDoc single remap; never retain >1 full-res `Mat` per active leaf |
