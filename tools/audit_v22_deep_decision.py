#!/usr/bin/env python3
"""
100%-Coverage Deep Decision-Model Audit for DocScan AI v2.2 clean pool (PC CPU parallel).

Runs:
  - Stage A: 100% of 11,875 synthetic positives (commercial_data_640/synth_* excluding
    dropped synth_curved_spread) through live_student_256_w16.onnx (4 workers x 2 threads).
  - Stage B: stage2_convnext_small_640_int8.onnx (0.9884 FairScan IoU, 4 workers x 2 threads) on:
      B1: 100% of commercial_data_640/coco_neg (2,500)
      B2: top-100 live_v21 suspects + 150 random indoor_rooms (250)
      B3: worst-100 school_notebooks_RU + worst-100 sd15 (200)
  - ABO check: prints filenames in abo_rooms matching green/white badge area in top-right corner
    plus top suspects around index 65-82.

Saves `eval_out/audit_v22_deep/deep_audit_summary.json` and contact sheets under
`eval_out/audit_v22_deep/`.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACTED_ROOT = Path(r"E:\DocScanAI-cache\clean_v22_audit\extracted")
LIVE_MODEL = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "live_student_256_w16.onnx"
STAGE2_MODEL = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "stage2_convnext_small_640_int8.onnx"
PRIOR_SUMMARY = REPO_ROOT / "eval_out" / "audit_v22_full" / "audit_summary.json"
OUT_DIR = REPO_ROOT / "eval_out" / "audit_v22_deep"

FS_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
FS_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
NUM_WORKERS = 4
THREADS_PER_WORKER = 2
SEED = 42

SYNTH_POS_BUCKETS = [
    "synth_white_desk_pos",
    "synth_dark_cover",
    "synth_white_on_white",
    "synth_spiral_sliver",
    "synth_flat_receipt",
]

# Worker-local globals (Windows spawn safe)
_SESS: ort.InferenceSession | None = None
_IN_NAME: str = ""
_PROBS_NAME: str = ""
_DOC_NAME: str = ""
_IMG_SIZE: int = 256


def _init_worker(model_path_str: str, img_size: int, threads: int) -> None:
    global _SESS, _IN_NAME, _PROBS_NAME, _DOC_NAME, _IMG_SIZE
    cv2.setNumThreads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _SESS = ort.InferenceSession(model_path_str, sess_options=opts, providers=["CPUExecutionProvider"])
    _IN_NAME = _SESS.get_inputs()[0].name
    out_names = [o.name for o in _SESS.get_outputs()]
    _PROBS_NAME = "probs" if "probs" in out_names else out_names[0]
    _DOC_NAME = "doc_prob" if "doc_prob" in out_names else (out_names[1] if len(out_names) > 1 else "")
    _IMG_SIZE = img_size


def _infer_current(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    assert _SESS is not None
    h, w = bgr.shape[:2]
    interp = cv2.INTER_AREA if (w > _IMG_SIZE or h > _IMG_SIZE) else cv2.INTER_LINEAR
    rgb = cv2.cvtColor(cv2.resize(bgr, (_IMG_SIZE, _IMG_SIZE), interpolation=interp), cv2.COLOR_BGR2RGB).astype(np.float32)
    inp = np.ascontiguousarray(np.transpose((rgb - FS_MEAN) / FS_STD, (2, 0, 1))[None, ...], dtype=np.float32)
    req = [_PROBS_NAME, _DOC_NAME] if _DOC_NAME else [_PROBS_NAME]
    outs = _SESS.run(req, {_IN_NAME: inp})
    probs = outs[0][0, 0]
    probs = np.where(np.isfinite(probs), probs, 0.0).astype(np.float32)
    if float(probs.min()) < -0.01 or float(probs.max()) > 1.01:
        probs = 1.0 / (1.0 + np.exp(-np.clip(probs, -30.0, 30.0)))
    probs = np.clip(probs, 0.0, 1.0)
    doc_p = float(outs[1].reshape(-1)[0]) if _DOC_NAME else 0.0
    if not np.isfinite(doc_p):
        doc_p = 0.0
    return probs, doc_p


def _border_stats(bgr: np.ndarray) -> tuple[bool, bool, float]:
    h, w = bgr.shape[:2]
    b8 = min(8, max(1, h // 10), max(1, w // 10))
    black_pad = (
        float(bgr[:b8, :, :].mean()) < 12.0
        or float(bgr[-b8:, :, :].mean()) < 12.0
        or float(bgr[:, :b8, :].mean()) < 12.0
        or float(bgr[:, -b8:, :].mean()) < 12.0
    )
    b6 = min(6, max(1, h // 10), max(1, w // 10))
    ring = np.zeros((h, w), dtype=bool)
    ring[:b6, :] = True
    ring[-b6:, :] = True
    ring[:, :b6] = True
    ring[:, -b6:] = True
    white_frac = float((bgr[ring].min(axis=1) >= 242).mean())
    return black_pad, (white_frac >= 0.40), white_frac


def _worker_synth_pos(task: tuple[str, str, str]) -> dict[str, Any]:
    bucket, ip_str, mp_str = task
    ip = Path(ip_str)
    mp = Path(mp_str)
    bgr = cv2.imread(ip_str, cv2.IMREAD_COLOR)
    mk = cv2.imread(mp_str, cv2.IMREAD_GRAYSCALE)
    if bgr is None or mk is None:
        return {"bucket": bucket, "file": ip.name, "path": ip_str, "mask_path": mp_str, "iou": -1.0, "doc_p": 0.0, "area": 0.0}
    h, w = bgr.shape[:2]
    if mk.shape[:2] != (h, w):
        mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST)
    gt_b = mk > 127
    probs, doc_p = _infer_current(bgr)
    pred = cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5
    inter = int((pred & gt_b).sum())
    union = int((pred | gt_b).sum())
    iou_v = float(inter / union) if union > 0 else 0.0
    return {
        "bucket": bucket,
        "file": ip.name,
        "path": ip_str,
        "mask_path": mp_str,
        "iou": round(iou_v, 4),
        "doc_p": round(doc_p, 4),
        "area": round(float(gt_b.mean()), 4),
    }


def _worker_stage2_neg(task: tuple[str, str]) -> dict[str, Any]:
    bucket, ip_str = task
    ip = Path(ip_str)
    bgr = cv2.imread(ip_str, cv2.IMREAD_COLOR)
    if bgr is None:
        return {"bucket": bucket, "file": ip.name, "path": ip_str, "s2_area": 1.0, "s2_maxp": 1.0, "s2_p95": 1.0, "black_pad": False, "white_cutout": False, "white_frac": 0.0}
    bp, wc, wf = _border_stats(bgr)
    probs, _ = _infer_current(bgr)
    s2_area = float((probs >= 0.5).mean())
    s2_maxp = float(probs.max())
    s2_p95 = float(np.percentile(probs, 95))
    return {
        "bucket": bucket,
        "file": ip.name,
        "path": ip_str,
        "s2_area": round(s2_area, 5),
        "s2_maxp": round(s2_maxp, 4),
        "s2_p95": round(s2_p95, 4),
        "black_pad": bp,
        "white_cutout": wc,
        "white_frac": round(wf, 3),
    }


def _worker_stage2_pos(task: tuple[str, str, str]) -> dict[str, Any]:
    bucket, ip_str, mp_str = task
    ip = Path(ip_str)
    bgr = cv2.imread(ip_str, cv2.IMREAD_COLOR)
    mk = cv2.imread(mp_str, cv2.IMREAD_GRAYSCALE)
    if bgr is None or mk is None:
        return {"bucket": bucket, "file": ip.name, "path": ip_str, "mask_path": mp_str, "s2_iou": -1.0, "area": 0.0}
    h, w = bgr.shape[:2]
    if mk.shape[:2] != (h, w):
        mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST)
    gt_b = mk > 127
    probs, _ = _infer_current(bgr)
    pred = cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5
    inter = int((pred & gt_b).sum())
    union = int((pred | gt_b).sum())
    iou_v = float(inter / union) if union > 0 else 0.0
    return {
        "bucket": bucket,
        "file": ip.name,
        "path": ip_str,
        "mask_path": mp_str,
        "s2_iou": round(iou_v, 4),
        "area": round(float(gt_b.mean()), 4),
    }


def render_sheet(
    items: list[dict[str, Any]],
    out_path: Path,
    mode: str,
    s2_sess: ort.InferenceSession | None = None,
    s2_in: str = "",
    s2_out: str = "",
    cols: int = 8,
    rows: int = 6,
    tile: int = 240,
) -> None:
    tiles = []
    for rec in items[: cols * rows]:
        ip = Path(rec["path"])
        bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if bgr is None:
            canvas = np.full((tile, tile, 3), 40, dtype=np.uint8)
            cv2.putText(canvas, f"BAD {ip.name[:16]}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1, cv2.LINE_AA)
            tiles.append(canvas)
            continue

        h, w = bgr.shape[:2]
        ov = bgr.copy()

        def run_s2_mask() -> np.ndarray:
            assert s2_sess is not None
            interp = cv2.INTER_AREA if (w > 640 or h > 640) else cv2.INTER_LINEAR
            rgb = cv2.cvtColor(cv2.resize(bgr, (640, 640), interpolation=interp), cv2.COLOR_BGR2RGB).astype(np.float32)
            inp = np.ascontiguousarray(np.transpose((rgb - FS_MEAN) / FS_STD, (2, 0, 1))[None, ...], dtype=np.float32)
            p = s2_sess.run([s2_out], {s2_in: inp})[0][0, 0]
            p = np.where(np.isfinite(p), p, 0.0).astype(np.float32)
            if float(p.min()) < -0.01 or float(p.max()) > 1.01:
                p = 1.0 / (1.0 + np.exp(-np.clip(p, -30.0, 30.0)))
            return cv2.resize(np.clip(p, 0.0, 1.0), (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5

        if mode == "pos_gt" and rec.get("mask_path"):
            mk = cv2.imread(str(rec["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if mk is not None:
                if mk.shape[:2] != (h, w):
                    mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST)
                m = mk > 127
                ov[m] = (0.65 * ov[m] + 0.35 * np.array([0, 230, 80])).astype(np.uint8)
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(ov, cnts, -1, (0, 255, 255), 2)
        elif mode == "pos_gt_vs_s2" and rec.get("mask_path") and s2_sess is not None:
            mk = cv2.imread(str(rec["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if mk is not None:
                if mk.shape[:2] != (h, w):
                    mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST)
                m = mk > 127
                ov[m] = (0.65 * ov[m] + 0.35 * np.array([0, 230, 80])).astype(np.uint8)
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(ov, cnts, -1, (0, 255, 255), 2)
            sm = run_s2_mask()
            scnts, _ = cv2.findContours(sm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov, scnts, -1, (0, 0, 255), 2)
        elif mode == "neg_s2" and s2_sess is not None:
            sm = run_s2_mask()
            if np.any(sm):
                ov[sm] = (0.60 * ov[sm] + 0.40 * np.array([0, 230, 80])).astype(np.uint8)
                scnts, _ = cv2.findContours(sm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(ov, scnts, -1, (0, 255, 255), 2)

        sc = tile / float(max(w, h))
        nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        canvas = np.full((tile, tile, 3), 24, dtype=np.uint8)
        ox, oy = (tile - nw) // 2, (tile - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(ov, (nw, nh), interpolation=cv2.INTER_AREA)

        lbl = rec.get("label", ip.stem[:20])
        cv2.putText(canvas, lbl[:34], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, lbl[:34], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(canvas)

    if not tiles:
        return
    while len(tiles) < cols * rows:
        tiles.append(np.full((tile, tile, 3), 24, dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def inspect_abo_badges() -> list[dict[str, Any]]:
    abo_dir = EXTRACTED_ROOT / "clean_v22" / "abo_rooms" / "images"
    if not abo_dir.is_dir():
        abo_dir = EXTRACTED_ROOT / "clean_v22" / "abo_rooms"
    hits = []
    for p in sorted(abo_dir.glob("*.jpg")):
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            continue
        h, w = im.shape[:2]
        # Green circular "QUALITY VERIFIED" badge sits in top-right quadrant on white studio shots.
        tr = im[: h // 4, (3 * w) // 4 :, :]
        hsv = cv2.cvtColor(tr, cv2.COLOR_BGR2HSV)
        green_mask = (hsv[:, :, 0] >= 55) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 80)
        white_mask = tr.min(axis=2) >= 242
        g_frac = float(green_mask.mean())
        w_frac = float(white_mask.mean())
        if g_frac >= 0.02 and w_frac >= 0.30:
            hits.append({"file": p.name, "green_tr": round(g_frac, 4), "white_tr": round(w_frac, 4)})
    print(f"[ABO] Detected top-right white+green badge candidates: {hits}")
    return hits


def main() -> int:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    prior = json.loads(PRIOR_SUMMARY.read_text(encoding="utf-8"))["buckets"]

    print(f"=== Deep Decision-Model Audit (workers={NUM_WORKERS}, threads/w={THREADS_PER_WORKER}) ===")
    abo_badge_hits = inspect_abo_badges()

    # ---------------- STAGE A: 100% synthetic positives via live_student_256_w16 ----------------
    synth_tasks: list[tuple[str, str, str]] = []
    for b in SYNTH_POS_BUCKETS:
        im_dir = EXTRACTED_ROOT / "commercial_data_640" / b / "images"
        mk_dir = EXTRACTED_ROOT / "commercial_data_640" / b / "masks"
        for ip in sorted(im_dir.glob("*.jpg")):
            mp = mk_dir / f"{ip.stem}.png"
            if mp.is_file():
                synth_tasks.append((b, str(ip), str(mp)))

    print(f"\n[STAGE A] Scanning {len(synth_tasks)} synthetic positives with {LIVE_MODEL.name}...")
    ta = time.time()
    synth_results: list[dict[str, Any]] = []
    with cf.ProcessPoolExecutor(max_workers=NUM_WORKERS, initializer=_init_worker, initargs=(str(LIVE_MODEL), 256, THREADS_PER_WORKER)) as ex:
        for i, res in enumerate(ex.map(_worker_synth_pos, synth_tasks, chunksize=32), start=1):
            synth_results.append(res)
            if i % 1000 == 0 or i == len(synth_tasks):
                dt = time.time() - ta
                eta = (dt / i) * (len(synth_tasks) - i)
                print(f"  Stage A progress: {i:5d}/{len(synth_tasks)} ({dt:.1f}s elapsed, ETA {eta:.1f}s)")

    synth_summary: dict[str, Any] = {}
    for b in SYNTH_POS_BUCKETS:
        arr = [r for r in synth_results if r["bucket"] == b]
        ious = [r["iou"] for r in arr if r["iou"] >= 0]
        lt80 = [r["file"] for r in arr if r["iou"] < 0.80]
        lt70 = [r["file"] for r in arr if r["iou"] < 0.70]
        synth_summary[b] = {
            "count": len(arr),
            "v21_iou_mean": round(statistics.mean(ious), 4) if ious else 0.0,
            "v21_iou_p10": round(float(np.percentile(ious, 10)), 4) if ious else 0.0,
            "v21_iou_min": round(min(ious), 4) if ious else 0.0,
            "iou_lt_080_count": len(lt80),
            "iou_lt_070_count": len(lt70),
            "iou_lt_080_files": sorted(lt80),
        }
        print(
            f"  [SYNTH] {b:24s}: n={len(arr):5d} mean={synth_summary[b]['v21_iou_mean']:.4f} "
            f"p10={synth_summary[b]['v21_iou_p10']:.4f} min={synth_summary[b]['v21_iou_min']:.4f} "
            f"<0.80={len(lt80):4d} <0.70={len(lt70):4d}"
        )

    synth_worst = sorted(synth_results, key=lambda r: r["iou"])[:48]
    for r in synth_worst:
        short_b = r["bucket"].replace("synth_", "")[:10]
        r["label"] = f"{short_b} {r['file'][:10]} i={r['iou']:.2f}"
    render_sheet(synth_worst, OUT_DIR / "synth_all_worst_48.jpg", mode="pos_gt")

    # ---------------- STAGE B: stage2_convnext_small_640_int8.onnx ----------------
    coco_dir = EXTRACTED_ROOT / "commercial_data_640" / "coco_neg"
    if (coco_dir / "images").is_dir():
        coco_dir = coco_dir / "images"
    coco_tasks = [("coco_neg", str(p)) for p in sorted(coco_dir.glob("*.jpg"))]

    ir_dir = EXTRACTED_ROOT / "clean_v22" / "indoor_rooms"
    if (ir_dir / "images").is_dir():
        ir_dir = ir_dir / "images"
    ir_all = sorted(ir_dir.glob("*.jpg"))
    ir_top100_names = {r["file"] for r in prior["indoor_rooms"]["top_suspects"][:100]}
    ir_rest = [p for p in ir_all if p.name not in ir_top100_names]
    ir_sample = [ir_dir / r["file"] for r in prior["indoor_rooms"]["top_suspects"][:100] if (ir_dir / r["file"]).is_file()]
    ir_sample += rng.sample(ir_rest, min(150, len(ir_rest)))
    ir_tasks = [("indoor_rooms", str(p)) for p in ir_sample]

    def build_pos_tasks(bkey: str, folder: Path, names: list[str]) -> list[tuple[str, str, str]]:
        out = []
        for fn in names:
            ip = folder / "images" / fn
            mp = folder / "masks" / f"{Path(fn).stem}.png"
            if ip.is_file() and mp.is_file():
                out.append((bkey, str(ip), str(mp)))
        return out

    sn_names = [r["file"] for r in prior["school_notebooks_RU"]["top_suspects"][:100]]
    sd_names = [r["file"] for r in prior["commercial_data_640/sd15"]["top_suspects"][:100]]
    pos_s2_tasks = (
        build_pos_tasks("school_notebooks_RU", EXTRACTED_ROOT / "clean_v22" / "school_notebooks_RU", sn_names)
        + build_pos_tasks("sd15", EXTRACTED_ROOT / "commercial_data_640" / "sd15", sd_names)
    )

    total_b = len(coco_tasks) + len(ir_tasks) + len(pos_s2_tasks)
    print(f"\n[STAGE B] Scanning {total_b} images (coco={len(coco_tasks)}, ir={len(ir_tasks)}, real_pos={len(pos_s2_tasks)}) with {STAGE2_MODEL.name}...")
    tb = time.time()
    coco_results: list[dict[str, Any]] = []
    ir_results: list[dict[str, Any]] = []
    pos_s2_results: list[dict[str, Any]] = []
    done_b = 0

    with cf.ProcessPoolExecutor(max_workers=NUM_WORKERS, initializer=_init_worker, initargs=(str(STAGE2_MODEL), 640, THREADS_PER_WORKER)) as ex:
        # B1: coco_neg
        for i, res in enumerate(ex.map(_worker_stage2_neg, coco_tasks, chunksize=8), start=1):
            coco_results.append(res)
            done_b += 1
            if i == 100 or i % 250 == 0 or i == len(coco_tasks):
                dt = time.time() - tb
                eta = (dt / done_b) * (total_b - done_b)
                print(f"  Stage B [coco_neg]: {i:4d}/{len(coco_tasks)} ({dt:.1f}s elapsed, {dt/done_b:.2f}s/img eff, ETA {eta/60:.1f} min)")
        # B2: indoor_rooms
        for i, res in enumerate(ex.map(_worker_stage2_neg, ir_tasks, chunksize=8), start=1):
            ir_results.append(res)
            done_b += 1
            if i % 100 == 0 or i == len(ir_tasks):
                dt = time.time() - tb
                eta = (dt / done_b) * (total_b - done_b)
                print(f"  Stage B [indoor_rooms]: {i:3d}/{len(ir_tasks)} ({dt:.1f}s elapsed, ETA {eta/60:.1f} min)")
        # B3: real pos
        for i, res in enumerate(ex.map(_worker_stage2_pos, pos_s2_tasks, chunksize=8), start=1):
            pos_s2_results.append(res)
            done_b += 1
            if i % 100 == 0 or i == len(pos_s2_tasks):
                dt = time.time() - tb
                print(f"  Stage B [real_pos]: {i:3d}/{len(pos_s2_tasks)} ({dt:.1f}s elapsed)")

    # Print Stage B stats
    coco_ge02 = [r for r in coco_results if r["s2_area"] >= 0.02]
    coco_ge03 = [r for r in coco_results if r["s2_area"] >= 0.03]
    coco_ge05 = [r for r in coco_results if r["s2_area"] >= 0.05]
    coco_ge10 = [r for r in coco_results if r["s2_area"] >= 0.10]
    coco_bp = [r for r in coco_results if r["black_pad"]]
    coco_wc = [r for r in coco_results if r["white_cutout"]]
    print(
        f"\n  [B1] coco_neg (n={len(coco_results)}): s2>=2%:{len(coco_ge02)} s2>=3%:{len(coco_ge03)} "
        f"s2>=5%:{len(coco_ge05)} s2>=10%:{len(coco_ge10)} | black_pad={len(coco_bp)} white_cutout={len(coco_wc)}"
    )

    ir_ge03 = [r for r in ir_results if r["s2_area"] >= 0.03]
    ir_ge05 = [r for r in ir_results if r["s2_area"] >= 0.05]
    print(f"  [B2] indoor_rooms (n={len(ir_results)}): s2>=3%:{len(ir_ge03)} s2>=5%:{len(ir_ge05)}")

    rp_lt85 = [r for r in pos_s2_results if r["s2_iou"] < 0.85]
    print(f"  [B3] real_pos worst-200 (n={len(pos_s2_results)}): s2_iou<0.85:{len(rp_lt85)}")

    # Main-process Stage-2 session for rendering crisp overlay sheets
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s2_sess = ort.InferenceSession(str(STAGE2_MODEL), sess_options=opts, providers=["CPUExecutionProvider"])
    s2_in = s2_sess.get_inputs()[0].name
    s2_out = s2_sess.get_outputs()[0].name

    coco_by_s2 = sorted(coco_results, key=lambda r: (-r["s2_area"], -r["s2_maxp"]))
    for r in coco_by_s2[:96]:
        r["label"] = f"{r['file'][:12]} s2a={100*r['s2_area']:.1f}% m={r['s2_maxp']:.2f}"
    render_sheet(coco_by_s2[:48], OUT_DIR / "coco_neg_stage2_suspects_1.jpg", mode="neg_s2", s2_sess=s2_sess, s2_in=s2_in, s2_out=s2_out)
    render_sheet(coco_by_s2[48:96], OUT_DIR / "coco_neg_stage2_suspects_2.jpg", mode="neg_s2", s2_sess=s2_sess, s2_in=s2_in, s2_out=s2_out)

    border_cands = [r for r in coco_results if r["black_pad"] or r["white_cutout"]]
    border_sample = rng.sample(border_cands, min(48, len(border_cands)))
    for r in border_sample:
        fl = ("B" if r["black_pad"] else "") + ("W" if r["white_cutout"] else "")
        r["label"] = f"{r['file'][:13]} [{fl}] a={100*r['s2_area']:.1f}%"
    render_sheet(border_sample, OUT_DIR / "coco_neg_border_artifacts_48.jpg", mode="plain")

    ir_by_s2 = sorted(ir_results, key=lambda r: (-r["s2_area"], -r["s2_maxp"]))
    for r in ir_by_s2[:48]:
        r["label"] = f"{r['file'][:12]} s2a={100*r['s2_area']:.1f}% m={r['s2_maxp']:.2f}"
    render_sheet(ir_by_s2[:48], OUT_DIR / "indoor_rooms_stage2_suspects_48.jpg", mode="neg_s2", s2_sess=s2_sess, s2_in=s2_in, s2_out=s2_out)

    rp_worst = sorted(pos_s2_results, key=lambda r: r["s2_iou"])[:48]
    for r in rp_worst:
        btag = "sn" if r["bucket"] == "school_notebooks_RU" else "sd"
        r["label"] = f"{btag} {r['file'][:12]} s2i={r['s2_iou']:.3f}"
    render_sheet(rp_worst, OUT_DIR / "real_pos_stage2_worst_48.jpg", mode="pos_gt_vs_s2", s2_sess=s2_sess, s2_in=s2_in, s2_out=s2_out)

    summary = {
        "elapsed_sec": round(time.time() - t_start, 1),
        "abo_badge_hits": abo_badge_hits,
        "stage_a_synth_live256": synth_summary,
        "stage_b_coco_neg_stage2": {
            "count": len(coco_results),
            "s2_area_ge_002": len(coco_ge02),
            "s2_area_ge_003": len(coco_ge03),
            "s2_area_ge_005": len(coco_ge05),
            "s2_area_ge_010": len(coco_ge10),
            "black_pad_count": len(coco_bp),
            "white_cutout_count": len(coco_wc),
            "s2_area_ge_003_files": sorted(r["file"] for r in coco_ge03),
            "black_pad_files": sorted(r["file"] for r in coco_bp),
            "white_cutout_files": sorted(r["file"] for r in coco_wc),
            "top_96": [{k: r[k] for k in ("file", "s2_area", "s2_maxp", "s2_p95", "black_pad", "white_cutout")} for r in coco_by_s2[:96]],
        },
        "stage_b_indoor_rooms_stage2": {
            "count": len(ir_results),
            "s2_area_ge_003": len(ir_ge03),
            "s2_area_ge_005": len(ir_ge05),
            "s2_area_ge_003_files": sorted(r["file"] for r in ir_ge03),
            "top_48": [{k: r[k] for k in ("file", "s2_area", "s2_maxp", "s2_p95", "black_pad", "white_cutout")} for r in ir_by_s2[:48]],
        },
        "stage_b_real_pos_stage2": {
            "count": len(pos_s2_results),
            "s2_iou_lt_085": len(rp_lt85),
            "s2_iou_lt_085_items": [{"bucket": r["bucket"], "file": r["file"], "s2_iou": r["s2_iou"], "area": r["area"]} for r in sorted(rp_lt85, key=lambda x: x["s2_iou"])],
            "worst_48": [{"bucket": r["bucket"], "file": r["file"], "s2_iou": r["s2_iou"], "area": r["area"]} for r in rp_worst],
        },
    }
    out_json = OUT_DIR / "deep_audit_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sheets = sorted(p.name for p in OUT_DIR.glob("*.jpg"))
    print(f"\nDONE in {summary['elapsed_sec']}s -> {out_json}")
    print(f"Generated {len(sheets)} contact sheets:")
    for s in sheets:
        print(f"  - {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
