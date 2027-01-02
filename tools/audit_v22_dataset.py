#!/usr/bin/env python3
"""
Full 100% structural + geometric + neural-suspicion audit for DocScan AI v2.2 dataset.

Scans every bucket under `E:\\DocScanAI-cache\\clean_v22_audit\\extracted\\`, runs
`app/src/main/assets/models/live_student_256_w16.onnx` (CPU EP, 4 threads) on 100% of
real positives & 100% of negatives (plus 300 random samples per synthetic positive bucket),
saves `eval_out/audit_v22_full/audit_summary.json`, and renders crisp contact sheets for
visual inspection.
"""
from __future__ import annotations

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
MODEL_PATH = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "live_student_256_w16.onnx"
OUT_DIR = REPO_ROOT / "eval_out" / "audit_v22_full"

FS_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
FS_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
IMG_SIZE = 256
SEED = 42


def make_session() -> tuple[ort.InferenceSession, str, str, str]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    probs_name = "probs" if "probs" in out_names else out_names[0]
    doc_name = "doc_prob" if "doc_prob" in out_names else (out_names[1] if len(out_names) > 1 else "")
    return sess, in_name, probs_name, doc_name


def infer_live(
    sess: ort.InferenceSession,
    in_name: str,
    probs_name: str,
    doc_name: str,
    bgr: np.ndarray,
) -> tuple[np.ndarray, float]:
    h, w = bgr.shape[:2]
    interp = cv2.INTER_AREA if (w > IMG_SIZE or h > IMG_SIZE) else cv2.INTER_LINEAR
    rgb = cv2.cvtColor(cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=interp), cv2.COLOR_BGR2RGB).astype(np.float32)
    inp = np.ascontiguousarray(np.transpose((rgb - FS_MEAN) / FS_STD, (2, 0, 1))[None, ...], dtype=np.float32)
    req = [probs_name, doc_name] if doc_name else [probs_name]
    outs = sess.run(req, {in_name: inp})
    probs = np.clip(np.where(np.isfinite(outs[0][0, 0]), outs[0][0, 0], 0.0).astype(np.float32), 0.0, 1.0)
    doc_p = float(outs[1].reshape(-1)[0]) if doc_name else 0.0
    if not np.isfinite(doc_p):
        doc_p = 0.0
    return probs, doc_p


def border_stats(bgr: np.ndarray) -> tuple[bool, bool, float]:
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
    white_cutout = white_frac >= 0.40
    return black_pad, white_cutout, white_frac


def render_sheet(
    items: list[dict[str, Any]],
    out_path: Path,
    mode: str,
    sess: ort.InferenceSession | None = None,
    in_name: str = "",
    probs_name: str = "",
    doc_name: str = "",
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
            cv2.putText(canvas, f"UNREADABLE {ip.name[:16]}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1, cv2.LINE_AA)
            tiles.append(canvas)
            continue

        h, w = bgr.shape[:2]
        ov = bgr.copy()
        if mode == "pos_gt" and rec.get("mask_path"):
            mk = cv2.imread(str(rec["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if mk is not None:
                if mk.shape[:2] != (h, w):
                    mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST)
                m = mk > 127
                ov[m] = (0.65 * ov[m] + 0.35 * np.array([0, 230, 80])).astype(np.uint8)
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(ov, cnts, -1, (0, 255, 255), 2)
        elif mode == "neg_pred" and sess is not None:
            probs, _ = infer_live(sess, in_name, probs_name, doc_name, bgr)
            m = cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5
            if np.any(m):
                ov[m] = (0.60 * ov[m] + 0.40 * np.array([0, 230, 80])).astype(np.uint8)
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(ov, cnts, -1, (0, 255, 255), 2)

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


def audit_cc0_textures(tex_dir: Path, rng: random.Random) -> dict[str, Any]:
    paths = sorted(tex_dir.glob("*.jpg"))
    recs = []
    unreadable = 0
    black_cnt = white_cnt = flat_cnt = 0
    for p in paths:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None or im.shape[0] < 64 or im.shape[1] < 64:
            unreadable += 1
            recs.append({"file": p.name, "path": str(p), "suspect": 10.0, "label": f"BAD {p.stem[:16]}"})
            continue
        b8 = min(8, max(1, im.shape[0] // 10), max(1, im.shape[1] // 10))
        min_edge = min(
            float(im[:b8, :, :].mean()),
            float(im[-b8:, :, :].mean()),
            float(im[:, :b8, :].mean()),
            float(im[:, -b8:, :].mean()),
        )
        max_edge = max(
            float(im[:b8, :, :].mean()),
            float(im[-b8:, :, :].mean()),
            float(im[:, :b8, :].mean()),
            float(im[:, -b8:, :].mean()),
        )
        std_val = float(im.std())
        is_black = min_edge < 12.0
        is_white = max_edge > 245.0
        is_flat = std_val < 5.0
        if is_black:
            black_cnt += 1
        if is_white:
            white_cnt += 1
        if is_flat:
            flat_cnt += 1
        suspect = (
            (3.0 if is_black else 0.0)
            + (2.0 if is_white else 0.0)
            + (2.0 if is_flat else 0.0)
            + max(0.0, (40.0 - min_edge) / 40.0)
            + max(0.0, (12.0 - std_val) / 12.0)
        )
        flags = ("B" if is_black else "") + ("W" if is_white else "") + ("F" if is_flat else "")
        recs.append({
            "file": p.name,
            "path": str(p),
            "min_edge": round(min_edge, 1),
            "max_edge": round(max_edge, 1),
            "std": round(std_val, 1),
            "suspect": round(suspect, 3),
            "label": f"{p.stem[:15]} {flags} e={min_edge:.0f} s={std_val:.0f}",
        })

    by_sus = sorted(recs, key=lambda r: -r["suspect"])
    rand48 = rng.sample(recs, min(48, len(recs)))
    render_sheet(by_sus[:48], OUT_DIR / "cc0_textures_suspects_48.jpg", mode="plain")
    render_sheet(rand48, OUT_DIR / "cc0_textures_random_48.jpg", mode="plain")
    print(f"  [TEX] cc0_textures_flat: n={len(paths)} unread={unreadable} black={black_cnt} white={white_cnt} flat={flat_cnt}")
    return {
        "kind": "texture",
        "count": len(paths),
        "unreadable": unreadable,
        "black_pad": black_cnt,
        "white_pad": white_cnt,
        "ultra_flat": flat_cnt,
        "top_suspects": [{k: r[k] for k in ("file", "suspect", "min_edge", "max_edge", "std") if k in r} for r in by_sus[:100]],
    }


def audit_positive_bucket(
    key: str,
    folder: Path,
    sess: ort.InferenceSession,
    in_name: str,
    probs_name: str,
    doc_name: str,
    rng: random.Random,
    score_all: bool,
    synth_sample_n: int = 300,
    sheet_prefix: str | None = None,
    render_all_pages: bool = False,
) -> dict[str, Any]:
    im_dir, mk_dir = folder / "images", folder / "masks"
    imgs = sorted(im_dir.glob("*.jpg")) if im_dir.is_dir() else []
    sample_set = None
    if not score_all and len(imgs) > synth_sample_n:
        sample_set = {p.name for p in rng.sample(imgs, synth_sample_n)}

    unreadable = mismatch = tiny = 0
    low_area = high_area = multi_cc = 0
    areas, ious = [], []
    iou_lt_070 = 0
    recs: list[dict[str, Any]] = []

    for ip in imgs:
        mp = mk_dir / f"{ip.stem}.png"
        bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if mp.is_file() else None
        if bgr is None or mk is None:
            unreadable += 1
            recs.append({"file": ip.name, "path": str(ip), "mask_path": str(mp), "iou": -1.0, "area": 0.0, "doc_p": 0.0, "label": f"BAD {ip.stem[:16]}"})
            continue
        h, w = bgr.shape[:2]
        if h < 64 or w < 64:
            tiny += 1
        if mk.shape[:2] != (h, w):
            mismatch += 1
            mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST)

        m_bin = (mk > 127).astype(np.uint8)
        area = float(m_bin.mean())
        areas.append(area)
        if area < 0.02:
            low_area += 1
        if area > 0.985:
            high_area += 1

        n_lab, _labels, stats, _ = cv2.connectedComponentsWithStats(m_bin, connectivity=8)
        big_cc = sum(1 for i in range(1, n_lab) if stats[i, cv2.CC_STAT_AREA] / float(h * w) > 0.005)
        if big_cc > 1:
            multi_cc += 1

        ys, xs = np.where(m_bin > 0)
        bbox_fill = float(ys.size) / float(max(1, (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))) if ys.size else 0.0

        iou_v = None
        doc_p = None
        if score_all or (sample_set is None) or (ip.name in sample_set):
            probs, dp = infer_live(sess, in_name, probs_name, doc_name, bgr)
            pred = cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5
            gt_b = m_bin > 0
            inter = int((pred & gt_b).sum())
            union = int((pred | gt_b).sum())
            iou_v = float(inter / union) if union > 0 else 0.0
            doc_p = round(dp, 3)
            ious.append(iou_v)
            if iou_v < 0.70:
                iou_lt_070 += 1

        lbl_iou = f"iou={iou_v:.2f}" if iou_v is not None else f"f={bbox_fill:.2f}"
        recs.append({
            "file": ip.name,
            "path": str(ip),
            "mask_path": str(mp),
            "area": round(area, 4),
            "cc": big_cc,
            "bbox_fill": round(bbox_fill, 3),
            "iou": round(iou_v, 4) if iou_v is not None else None,
            "doc_p": doc_p,
            "label": f"{ip.stem[:14]} {lbl_iou} a={area:.2f}",
        })

    scored_recs = [r for r in recs if r["iou"] is not None]
    worst = sorted(scored_recs, key=lambda r: r["iou"])
    if render_all_pages and sheet_prefix:
        page_sz = 48
        for idx, start in enumerate(range(0, len(worst), page_sz), start=1):
            render_sheet(worst[start : start + page_sz], OUT_DIR / f"{sheet_prefix}_all_{idx}.jpg", mode="pos_gt")
    elif sheet_prefix:
        rand48 = rng.sample(recs, min(48, len(recs)))
        render_sheet(rand48, OUT_DIR / f"{sheet_prefix}_random_48.jpg", mode="pos_gt")
        if score_all:
            render_sheet(worst[:48], OUT_DIR / f"{sheet_prefix}_worst_48.jpg", mode="pos_gt")

    a_p5 = round(float(np.percentile(areas, 5)), 3) if areas else 0.0
    a_med = round(float(np.median(areas)), 3) if areas else 0.0
    a_p95 = round(float(np.percentile(areas, 95)), 3) if areas else 0.0
    iou_mean = round(statistics.mean(ious), 4) if ious else None
    iou_p10 = round(float(np.percentile(ious, 10)), 4) if ious else None
    print(
        f"  [POS] {key:36s}: n={len(imgs):5d} unread={unreadable} mis={mismatch} <2%={low_area} >98.5%={high_area} "
        f"multiCC={multi_cc} | area(p5/med/p95)={a_p5:.2f}/{a_med:.2f}/{a_p95:.2f} | "
        f"v21_iou(n={len(ious)}) mean={iou_mean} p10={iou_p10} <0.70={iou_lt_070}"
    )
    return {
        "kind": "positive",
        "count": len(imgs),
        "unreadable": unreadable,
        "shape_mismatch": mismatch,
        "tiny": tiny,
        "area_lt_002": low_area,
        "area_gt_0985": high_area,
        "multi_cc": multi_cc,
        "area_p5_med_p95": [a_p5, a_med, a_p95],
        "neural_scored_n": len(ious),
        "v21_iou_mean": iou_mean,
        "v21_iou_p10": iou_p10,
        "v21_iou_lt_070": iou_lt_070,
        "top_suspects": [{k: r[k] for k in ("file", "iou", "doc_p", "area", "cc", "bbox_fill")} for r in worst[:100]],
    }


def audit_negative_bucket(
    key: str,
    folder: Path,
    sess: ort.InferenceSession,
    in_name: str,
    probs_name: str,
    doc_name: str,
    rng: random.Random,
    sheet_prefix: str | None = None,
    render_all_pages: bool = False,
) -> dict[str, Any]:
    im_dir = folder / "images" if (folder / "images").is_dir() else folder
    imgs = sorted(im_dir.glob("*.jpg")) if im_dir.is_dir() else []

    unreadable = tiny = black_pad = white_cutout = 0
    doc_ge_050 = area_ge_008 = 0
    recs: list[dict[str, Any]] = []

    for ip in imgs:
        bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if bgr is None:
            unreadable += 1
            recs.append({"file": ip.name, "path": str(ip), "doc_p": 1.0, "mask_area": 1.0, "suspect": 2.0, "label": f"BAD {ip.stem[:16]}"})
            continue
        h, w = bgr.shape[:2]
        if h < 64 or w < 64:
            tiny += 1
        bp, wc, wf = border_stats(bgr)
        if bp:
            black_pad += 1
        if wc:
            white_cutout += 1

        probs, doc_p = infer_live(sess, in_name, probs_name, doc_name, bgr)
        m_area = float((probs >= 0.5).mean())
        if doc_p >= 0.50:
            doc_ge_050 += 1
        if m_area >= 0.08:
            area_ge_008 += 1
        suspect = max(doc_p, m_area * 2.0)
        recs.append({
            "file": ip.name,
            "path": str(ip),
            "doc_p": round(doc_p, 4),
            "mask_area": round(m_area, 4),
            "suspect": round(suspect, 4),
            "black_pad": bp,
            "white_cutout": wc,
            "white_frac": round(wf, 3),
            "label": f"{ip.stem[:13]} d={doc_p:.2f} a={m_area:.2f}",
        })

    by_sus = sorted(recs, key=lambda r: -r["suspect"])
    if render_all_pages and sheet_prefix:
        for idx, start in enumerate(range(0, len(by_sus), 48), start=1):
            render_sheet(
                by_sus[start : start + 48],
                OUT_DIR / f"{sheet_prefix}_all_{idx}.jpg",
                mode="neg_pred",
                sess=sess, in_name=in_name, probs_name=probs_name, doc_name=doc_name,
            )
    elif sheet_prefix:
        if (OUT_DIR / f"{sheet_prefix}_random_48.jpg").name in {
            "indoor_rooms_random_48.jpg",
            "coco_neg_random_48.jpg",
        }:
            rand48 = rng.sample(recs, min(48, len(recs)))
            render_sheet(
                rand48,
                OUT_DIR / f"{sheet_prefix}_random_48.jpg",
                mode="neg_pred",
                sess=sess, in_name=in_name, probs_name=probs_name, doc_name=doc_name,
            )
        render_sheet(
            by_sus[:48],
            OUT_DIR / f"{sheet_prefix}_suspects_48.jpg",
            mode="neg_pred",
            sess=sess, in_name=in_name, probs_name=probs_name, doc_name=doc_name,
        )

    print(
        f"  [NEG] {key:36s}: n={len(imgs):5d} unread={unreadable} black={black_pad} whiteCut={white_cutout} | "
        f"docP>=0.50={doc_ge_050:4d} mask>=8%={area_ge_008:4d}"
    )
    return {
        "kind": "negative",
        "count": len(imgs),
        "unreadable": unreadable,
        "tiny": tiny,
        "black_pad": black_pad,
        "white_cutout": white_cutout,
        "doc_prob_ge_050": doc_ge_050,
        "mask_area_ge_008": area_ge_008,
        "top_suspects": [
            {k: r[k] for k in ("file", "suspect", "doc_p", "mask_area", "black_pad", "white_cutout", "white_frac") if k in r}
            for r in by_sus[:100]
        ],
    }


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    sess, in_name, probs_name, doc_name = make_session()
    print(f"Loaded neural auditor: {MODEL_PATH.name} (outputs: {probs_name}, {doc_name})")

    summary: dict[str, Any] = {"buckets": {}}

    # 1. CC0 textures
    summary["buckets"]["cc0_textures_flat"] = audit_cc0_textures(EXTRACTED_ROOT / "clean_v22" / "cc0_textures_flat", rng)

    # 2. Real positive buckets (100% neural scored)
    summary["buckets"]["owner_real"] = audit_positive_bucket(
        "owner_real", EXTRACTED_ROOT / "clean_v22" / "owner_real",
        sess, in_name, probs_name, doc_name, rng,
        score_all=True, sheet_prefix="owner_real", render_all_pages=True,
    )
    summary["buckets"]["school_notebooks_RU"] = audit_positive_bucket(
        "school_notebooks_RU", EXTRACTED_ROOT / "clean_v22" / "school_notebooks_RU",
        sess, in_name, probs_name, doc_name, rng,
        score_all=True, sheet_prefix="school_notebooks_RU",
    )
    summary["buckets"]["commercial_data_640/sd15"] = audit_positive_bucket(
        "commercial_data_640/sd15", EXTRACTED_ROOT / "commercial_data_640" / "sd15",
        sess, in_name, probs_name, doc_name, rng,
        score_all=True, sheet_prefix="sd15",
    )

    # 3. Negative buckets (100% neural scored)
    neg_specs = [
        ("indoor_rooms", EXTRACTED_ROOT / "clean_v22" / "indoor_rooms", "indoor_rooms", False),
        ("abo_rooms", EXTRACTED_ROOT / "clean_v22" / "abo_rooms", "abo_rooms", True),
        ("commercial_data_640/coco_neg", EXTRACTED_ROOT / "commercial_data_640" / "coco_neg", "coco_neg", False),
        ("commercial_data_640/synth_white_desk_neg", EXTRACTED_ROOT / "commercial_data_640" / "synth_white_desk_neg", "synth_white_desk_neg", False),
        ("distractor_pack_640/synth_tech_neg", EXTRACTED_ROOT / "distractor_pack_640" / "synth_tech_neg", "distractor_neg", False),
    ]
    for key, folder, prefix, all_pages in neg_specs:
        summary["buckets"][key] = audit_negative_bucket(
            key, folder, sess, in_name, probs_name, doc_name, rng,
            sheet_prefix=prefix, render_all_pages=all_pages,
        )

    # 4. Synthetic positive buckets (100% structural + 300 random neural scored)
    synth_pos_specs = [
        ("commercial_data_640/synth_white_desk_pos", EXTRACTED_ROOT / "commercial_data_640" / "synth_white_desk_pos", "synth_white_desk_pos"),
        ("commercial_data_640/synth_dark_cover", EXTRACTED_ROOT / "commercial_data_640" / "synth_dark_cover", "synth_dark_cover"),
        ("commercial_data_640/synth_white_on_white", EXTRACTED_ROOT / "commercial_data_640" / "synth_white_on_white", "synth_white_on_white"),
        ("commercial_data_640/synth_spiral_sliver", EXTRACTED_ROOT / "commercial_data_640" / "synth_spiral_sliver", "synth_spiral_sliver"),
        ("commercial_data_640/synth_curved_spread", EXTRACTED_ROOT / "commercial_data_640" / "synth_curved_spread", "synth_curved_spread"),
        ("commercial_data_640/synth_flat_receipt", EXTRACTED_ROOT / "commercial_data_640" / "synth_flat_receipt", "synth_flat_receipt"),
        ("distractor_pack_640/synth_doc_plus_distractors", EXTRACTED_ROOT / "distractor_pack_640" / "synth_doc_plus_distractors", "distractor_pos"),
    ]
    for key, folder, prefix in synth_pos_specs:
        summary["buckets"][key] = audit_positive_bucket(
            key, folder, sess, in_name, probs_name, doc_name, rng,
            score_all=False, synth_sample_n=300, sheet_prefix=prefix,
        )

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = OUT_DIR / "audit_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sheets = sorted(p.name for p in OUT_DIR.glob("*.jpg"))
    print(f"\nDONE in {summary['elapsed_sec']}s -> {out_json}")
    print(f"Generated {len(sheets)} contact sheets:")
    for s in sheets:
        print(f"  - {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
