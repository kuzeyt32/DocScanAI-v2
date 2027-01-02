#!/usr/bin/env python3
"""
Reproducible external benchmark on official FairScan Dataset v2.1 (CC BY-NC-SA 4.0,
strictly EVALUATION-ONLY — never used in v2.2 training, cached outside git repo under
`E:\\DocScanAI-cache\\eval_only_fairscan_v21\\`).

Usage:
  python eval/bench_fairscan_val.py --split val
  python eval/bench_fairscan_val.py --split all --extra-model v22_live=path/to/live_v22.onnx
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "eval"))
import run_field_regressions as rfr  # noqa: E402

CACHE_DIR = Path(r"E:\DocScanAI-cache\eval_only_fairscan_v21")
ZIP_URL = "https://github.com/pynicolas/fairscan-dataset/releases/download/v2.1/fairscan-dataset-v2.1.zip"
OUT_DIR = REPO_ROOT / "eval_out" / "fairscan_val_bench"

DEFAULT_MODELS = [
    ("fairscan_v12_fp32", Path(r"E:\DocScanAI-cache\v2_bench_models\fairscan_v1.2.0_fp32.onnx")),
    ("live_student_256_w16", REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "live_student_256_w16.onnx"),
    ("stage2_640_w16", Path(r"E:\DocScanAI-cache\v2_bench_models\stage2_convnext_small_640_w16_final.onnx")),
    ("stage2_640_int8", REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "stage2_convnext_small_640_int8.onnx"),
]


def ensure_dataset() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Check if already extracted.
    for cand in (CACHE_DIR, *sorted(p for p in CACHE_DIR.iterdir() if p.is_dir())):
        if (cand / "val" / "images").is_dir() and (cand / "val" / "masks").is_dir():
            return cand

    zip_path = CACHE_DIR / "fairscan-dataset-v2.1.zip"
    if not zip_path.is_file() or zip_path.stat().st_size < 10_000_000:
        tmp_zip = zip_path.with_suffix(".zip.tmp")
        print(f"Downloading {ZIP_URL} -> {zip_path} ...")
        try:
            req = urllib.request.Request(ZIP_URL, headers={"User-Agent": "DocScanAI-v2-Eval/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, tmp_zip.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp_zip, zip_path)
            print(f"Downloaded {zip_path.stat().st_size / (1024*1024):.1f} MB")
        except Exception:
            tmp_zip.unlink(missing_ok=True)
            raise

    print(f"Extracting {zip_path} -> {CACHE_DIR} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(CACHE_DIR)

    for cand in (CACHE_DIR, *sorted(p for p in CACHE_DIR.iterdir() if p.is_dir())):
        if (cand / "val" / "images").is_dir() and (cand / "val" / "masks").is_dir():
            return cand
    raise RuntimeError(f"Could not find val/images & val/masks inside {CACHE_DIR}")


def load_bgr_exif(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def load_pairs(root: Path, split: str) -> list[tuple[str, Path, Path]]:
    sub_splits = ["val"] if split == "val" else ["train", "val"]
    pairs: list[tuple[str, Path, Path]] = []
    for sp in sub_splits:
        im_dir = root / sp / "images"
        mk_dir = root / sp / "masks"
        if not im_dir.is_dir() or not mk_dir.is_dir():
            continue
        for ip in sorted(p for p in im_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
            mp = mk_dir / f"{ip.stem}.png"
            if mp.is_file():
                pairs.append((f"{sp}/{ip.name}", ip, mp))
    return pairs


def make_session(path: Path) -> tuple[ort.InferenceSession, str, str, int]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_info = sess.get_inputs()[0]
    in_name = in_info.name
    out_names = [o.name for o in sess.get_outputs()]
    out_name = "probs" if "probs" in out_names else out_names[0]
    shp = in_info.shape
    img_size = int(shp[2]) if len(shp) == 4 and isinstance(shp[2], int) else 256
    return sess, in_name, out_name, img_size


def predict_prob_map(sess: ort.InferenceSession, in_name: str, out_name: str, bgr: np.ndarray, img_size: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    interp = cv2.INTER_AREA if (w > img_size or h > img_size) else cv2.INTER_LINEAR
    rgb = cv2.cvtColor(cv2.resize(bgr, (img_size, img_size), interpolation=interp), cv2.COLOR_BGR2RGB).astype(np.float32)
    inp = np.ascontiguousarray(np.transpose((rgb - rfr.FS_MEAN) / rfr.FS_STD, (2, 0, 1))[None, ...], dtype=np.float32)
    out = sess.run([out_name], {in_name: inp})[0][0, 0]
    out = np.where(np.isfinite(out), out, 0.0).astype(np.float32)
    if float(out.min()) < -0.01 or float(out.max()) > 1.01:
        out = 1.0 / (1.0 + np.exp(-np.clip(out, -30.0, 30.0)))
    return np.clip(out, 0.0, 1.0)


def render_worst8(
    worst: list[dict[str, Any]],
    pairs_map: dict[str, tuple[Path, Path]],
    sess: ort.InferenceSession,
    in_name: str,
    out_name: str,
    img_size: int,
    fs_map: dict[str, float],
    out_path: Path,
) -> None:
    tiles = []
    tile = 340
    for rec in worst[:8]:
        key = rec["name"]
        ip, mp = pairs_map[key]
        bgr = load_bgr_exif(ip)
        gt = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127
        h, w = bgr.shape[:2]
        probs = predict_prob_map(sess, in_name, out_name, bgr, img_size)
        pred = cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5

        ov = bgr.copy()
        ov[pred] = (0.62 * ov[pred] + 0.38 * np.array([0, 230, 80])).astype(np.uint8)
        gt_cnts, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, gt_cnts, -1, (255, 110, 0), 3)

        sc = tile / float(max(w, h))
        nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        canvas = np.full((tile, tile, 3), 24, dtype=np.uint8)
        ox, oy = (tile - nw) // 2, (tile - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(ov, (nw, nh), interpolation=cv2.INTER_AREA)

        fs_v = fs_map.get(key)
        fs_s = f" fs={fs_v:.3f}" if fs_v is not None else ""
        lbl = f"{Path(key).stem[:14]} s2={rec['mask_gt_iou']:.3f} q={rec['quad_gt_iou']:.3f}{fs_s}"
        cv2.putText(canvas, lbl, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, lbl, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(canvas)

    while len(tiles) < 8:
        tiles.append(np.full((tile, tile, 3), 24, dtype=np.uint8))
    sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "all"], default="val")
    ap.add_argument("--extra-model", action="append", default=[], help="NAME=PATH extra ONNX model to benchmark")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    root = ensure_dataset()
    pairs = load_pairs(root, args.split)
    if not pairs:
        print(f"ERROR: no pairs found for split={args.split} under {root}")
        return 1

    # Preload images & GT masks once.
    items = []
    pos_n = neg_n = 0
    pairs_map: dict[str, tuple[Path, Path]] = {}
    for key, ip, mp in pairs:
        bgr = load_bgr_exif(ip)
        gt = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            continue
        if gt.shape[:2] != bgr.shape[:2]:
            gt = cv2.resize(gt, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        gt_bool = gt > 127
        is_pos = float(gt_bool.mean()) >= 0.005
        if is_pos:
            pos_n += 1
        else:
            neg_n += 1
        items.append({"name": key, "bgr": bgr, "gt_bool": gt_bool, "is_pos": is_pos})
        pairs_map[key] = (ip, mp)

    print(f"=== FairScan v2.1 External Benchmark (split={args.split}, total={len(items)}, pos={pos_n}, neg={neg_n}) ===")

    models = list(DEFAULT_MODELS)
    for spec in args.extra_model:
        name, p_str = spec.split("=", 1)
        models.append((name.strip(), Path(p_str.strip())))

    report: dict[str, Any] = {"split": args.split, "total": len(items), "pos": pos_n, "neg": neg_n, "models": {}, "h2h": {}}
    per_model_mask_iou: dict[str, dict[str, float]] = {}
    int8_sess_cache = None

    for name, mpath in models:
        if not mpath.is_file():
            print(f"[SKIP] {name}: missing {mpath}")
            continue
        sess, in_name, out_name, img_size = make_session(mpath)
        pos_mask_ious, pos_quad_ious = [], []
        neg_fps = []
        pos_records = []
        per_model_mask_iou[name] = {}

        for it in items:
            if it["is_pos"]:
                rep = rfr.eval_mask_crop(sess, in_name, out_name, it["bgr"], img_size=img_size)
                # Ensure logits-vs-sigmoid parity if needed.
                probs_raw = rep.get("_probs_c")
                if probs_raw is not None:
                    gt_res = rfr.eval_vs_gt_mask(rep, it["gt_bool"])
                    m_iou = float(gt_res["mask_gt_iou"])
                    q_iou = float(gt_res["quad_gt_iou"])
                else:
                    m_iou = q_iou = 0.0
                pos_mask_ious.append(m_iou)
                pos_quad_ious.append(q_iou)
                per_model_mask_iou[name][it["name"]] = m_iou
                pos_records.append({"name": it["name"], "mask_gt_iou": m_iou, "quad_gt_iou": q_iou})
            else:
                probs = predict_prob_map(sess, in_name, out_name, it["bgr"], img_size)
                neg_fps.append(float((probs >= 0.5).mean()))

        worst8 = sorted(pos_records, key=lambda r: r["mask_gt_iou"])[:8]
        summary: dict[str, Any] = {
            "path": str(mpath),
            "img_size": img_size,
            "mean_mask_iou": round(statistics.mean(pos_mask_ious), 4) if pos_mask_ious else 0.0,
            "median_mask_iou": round(statistics.median(pos_mask_ious), 4) if pos_mask_ious else 0.0,
            "p10_mask_iou": round(float(np.percentile(pos_mask_ious, 10)), 4) if pos_mask_ious else 0.0,
            "pct_ge_090": round(100.0 * sum(1 for v in pos_mask_ious if v >= 0.90) / max(1, len(pos_mask_ious)), 1),
            "pct_ge_095": round(100.0 * sum(1 for v in pos_mask_ious if v >= 0.95) / max(1, len(pos_mask_ious)), 1),
            "mean_quad_iou": round(statistics.mean(pos_quad_ious), 4) if pos_quad_ious else 0.0,
            "median_quad_iou": round(statistics.median(pos_quad_ious), 4) if pos_quad_ious else 0.0,
            "p10_quad_iou": round(float(np.percentile(pos_quad_ious, 10)), 4) if pos_quad_ious else 0.0,
            "neg_count": len(neg_fps),
            "neg_mean_fp": round(statistics.mean(neg_fps), 5) if neg_fps else None,
            "neg_max_fp": round(max(neg_fps), 5) if neg_fps else None,
            "neg_fpr_at_002": round(sum(1 for v in neg_fps if v >= 0.02) / len(neg_fps), 4) if neg_fps else None,
            "worst8": worst8,
        }
        report["models"][name] = summary
        print(
            f"  {name:24s} ({img_size}px) | maskIoU mean={summary['mean_mask_iou']:.4f} med={summary['median_mask_iou']:.4f} p10={summary['p10_mask_iou']:.4f} "
            f">=0.90:{summary['pct_ge_090']}% >=0.95:{summary['pct_ge_095']}% | quadIoU mean={summary['mean_quad_iou']:.4f} | negFPR@2%={summary['neg_fpr_at_002']}"
        )
        if name == "stage2_640_int8":
            int8_sess_cache = (sess, in_name, out_name, img_size, worst8)

    # Head-to-head photo-by-photo win/loss counts (delta > 0.005).
    for a, b in [("stage2_640_int8", "fairscan_v12_fp32"), ("stage2_640_int8", "stage2_640_w16"), ("live_student_256_w16", "fairscan_v12_fp32")]:
        if a in per_model_mask_iou and b in per_model_mask_iou:
            wins = losses = ties = 0
            for k, va in per_model_mask_iou[a].items():
                vb = per_model_mask_iou[b][k]
                if va - vb > 0.005:
                    wins += 1
                elif vb - va > 0.005:
                    losses += 1
                else:
                    ties += 1
            report["h2h"][f"{a}_vs_{b}"] = {"wins": wins, "losses": losses, "ties": ties}
            print(f"  H2H {a} vs {b}: wins={wins}, losses={losses}, ties={ties}")

    if int8_sess_cache is not None:
        sess, in_name, out_name, img_size, worst8 = int8_sess_cache
        sheet_p = OUT_DIR / "worst8_stage2_int8.jpg"
        render_worst8(worst8, pairs_map, sess, in_name, out_name, img_size, per_model_mask_iou.get("fairscan_v12_fp32", {}), sheet_p)
        print(f"Saved worst-8 error sheet -> {sheet_p}")

    out_json = OUT_DIR / f"report_{args.split}.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved full report -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
