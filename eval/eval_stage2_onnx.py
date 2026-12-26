#!/usr/bin/env python3
"""
Head-to-head evaluation comparing an exported Stage-2 ONNX document segmenter
(`[1, 3, S, S] -> [1, 1, S, S]`, e.g., 512x512 ConvNeXt-Nano FPN) against the
bundled `fairscan_v1.2.0_fp32.onnx` (256x256).

Evaluates on:
  1. Private field-regression cases (`data_private/field_regressions/manifest.json`)
     across 0 / 90 / 180 / 270 deg, saving side-by-side heatmap overlays under
     git-ignored `eval_out/stage2_compare/`.
  2. Manual `bookspread16` GT (if present locally on disk).
  3. Desktop CPU latency (median & p95 ms).

Usage:
  E:\\DocScanAI-cache\\export-venv\\Scripts\\python.exe eval\\eval_stage2_onnx.py --model path\\to\\stage2_convnext_nano_512_w16.onnx
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
FAIRSCAN_ONNX = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "fairscan_v1.2.0_fp32.onnx"
FIELD_MANIFEST = REPO_ROOT / "data_private" / "field_regressions" / "manifest.json"
FIELD_DIR = REPO_ROOT / "data_private" / "field_regressions"
BOOKSPREAD_MANIFEST = Path(os.environ.get("DOCSCAN_BOOKSPREAD_MANIFEST", r"C:\Users\Kuzey\Desktop\DocScanAI\tooling\out\h32\gt_final.json"))
OWNER_CORPUS_DIR = Path(os.environ.get("DOCSCAN_OWNER_DIR", r"C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner"))
OUT_DIR = REPO_ROOT / "eval_out" / "stage2_compare"

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def load_session(path: Path) -> tuple[ort.InferenceSession, str, str, int]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]
    shape = in_meta.shape
    size = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 256
    return sess, in_meta.name, out_meta.name, size


def predict_probs(
    sess: ort.InferenceSession,
    in_name: str,
    out_name: str,
    img_size: int,
    bgr: np.ndarray,
) -> tuple[np.ndarray, float]:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)
    norm = (resized - IMAGENET_MEAN) / IMAGENET_STD
    inp = np.ascontiguousarray(np.transpose(norm, (2, 0, 1))[None, ...], dtype=np.float32)
    t0 = time.perf_counter()
    out = sess.run([out_name], {in_name: inp})[0]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    probs = np.clip(np.asarray(out[0, 0], dtype=np.float32), 0.0, 1.0)
    return probs, dt_ms


def rotate_bgr(bgr: np.ndarray, deg: int) -> np.ndarray:
    if deg == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def make_heatmap_overlay(bgr: np.ndarray, probs: np.ndarray, out_h: int = 720) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = out_h / max(1, h)
    nw = max(1, int(round(w * scale)))
    small = cv2.resize(bgr, (nw, out_h), interpolation=cv2.INTER_AREA)
    heat_u8 = np.clip(probs * 255.0, 0, 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(cv2.resize(heat_u8, (nw, out_h), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_JET)
    return cv2.addWeighted(small, 0.55, heat_color, 0.45, 0.0)


def polygon_to_mask(pts: list[list[float]], h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    arr = np.round(np.array(pts, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [arr], 1)
    return mask > 0


def mask_iou(pred_probs: np.ndarray, gt_mask: np.ndarray, thr: float = 0.5) -> float:
    ph, pw = gt_mask.shape
    resized = cv2.resize(pred_probs, (pw, ph), interpolation=cv2.INTER_LINEAR)
    pred = resized >= thr
    inter = int(np.logical_and(pred, gt_mask).sum())
    union = int(np.logical_or(pred, gt_mask).sum())
    return float(inter) / float(union) if union > 0 else 0.0


def eval_field_regressions(
    base_pack: tuple[ort.InferenceSession, str, str, int],
    cand_pack: tuple[ort.InferenceSession, str, str, int],
) -> dict[str, Any]:
    if not FIELD_MANIFEST.is_file():
        return {"skipped": True, "reason": "manifest missing"}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(FIELD_MANIFEST.read_text(encoding="utf-8"))
    results = []
    base_lats: list[float] = []
    cand_lats: list[float] = []

    for case in manifest.get("cases", []):
        img_path = FIELD_DIR / case["file"]
        bgr0 = cv2.imread(str(img_path))
        if bgr0 is None:
            continue
        kind = case.get("kind", "")
        per_rot = []
        for deg in (0, 90, 180, 270):
            bgr = rotate_bgr(bgr0, deg)
            bp, bms = predict_probs(*base_pack, bgr)
            cp, cms = predict_probs(*cand_pack, bgr)
            base_lats.append(bms)
            cand_lats.append(cms)
            per_rot.append({
                "deg": deg,
                "base_cov50": round(float((bp >= 0.5).mean()), 4),
                "cand_cov50": round(float((cp >= 0.5).mean()), 4),
                "base_max": round(float(bp.max()), 4),
                "cand_max": round(float(cp.max()), 4),
            })
            if deg == 0:
                left = make_heatmap_overlay(bgr, bp)
                right = make_heatmap_overlay(bgr, cp)
                cv2.putText(left, "FairScan 256", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                cv2.putText(right, f"Stage2 {cand_pack[3]}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                cv2.imwrite(str(OUT_DIR / f"{case['id']}_compare.jpg"), np.hstack([left, right]))
        entry = {"id": case["id"], "kind": kind, "rotations": per_rot}
        results.append(entry)
        cov_b = [r["base_cov50"] for r in per_rot]
        cov_c = [r["cand_cov50"] for r in per_rot]
        print(f"[field] {case['id']:35s} ({kind:16s}) cov50 base={cov_b} | cand={cov_c}")

    return {
        "cases": results,
        "base_lat_ms": {"median": round(float(np.median(base_lats)), 2), "p95": round(float(np.percentile(base_lats, 95)), 2)} if base_lats else {},
        "cand_lat_ms": {"median": round(float(np.median(cand_lats)), 2), "p95": round(float(np.percentile(cand_lats, 95)), 2)} if cand_lats else {},
    }


def _to_pixel_quad(quad: list[list[float]], w: int, h: int, quad_space: str) -> list[list[float]]:
    if quad_space == "frac":
        return [[float(p[0]) * w, float(p[1]) * h] for p in quad]
    return [[float(p[0]), float(p[1])] for p in quad]


def eval_bookspread16(
    base_pack: tuple[ort.InferenceSession, str, str, int],
    cand_pack: tuple[ort.InferenceSession, str, str, int],
) -> dict[str, Any]:
    if not BOOKSPREAD_MANIFEST.is_file():
        return {"skipped": True, "reason": "bookspread16 manifest not found"}
    data = json.loads(BOOKSPREAD_MANIFEST.read_text(encoding="utf-8"))
    items = data.get("items", data) if isinstance(data, dict) else data
    if not isinstance(items, list):
        return {"skipped": True, "reason": "unexpected bookspread16 schema"}

    rows = []
    for item in items:
        if item.get("excluded"):
            continue
        img_path = Path(item.get("local_path") or item.get("path") or item.get("image") or "")
        quad = item.get("gt_target_quad") or item.get("gt_quad") or item.get("quad") or item.get("union_quad")
        if not img_path.is_file() or not quad or len(quad) != 4:
            continue
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        qspace = str(item.get("quad_space") or "px")
        gt_target = polygon_to_mask(_to_pixel_quad(quad, w, h, qspace), h, w)
        facing = item.get("facing_quad_visible")
        gt_union = (
            np.logical_or(gt_target, polygon_to_mask(_to_pixel_quad(facing, w, h, qspace), h, w))
            if facing and len(facing) == 4
            else None
        )

        bp, _ = predict_probs(*base_pack, bgr)
        cp, _ = predict_probs(*cand_pack, bgr)
        b_target = mask_iou(bp, gt_target)
        c_target = mask_iou(cp, gt_target)
        b_best = max(b_target, mask_iou(bp, gt_union)) if gt_union is not None else b_target
        c_best = max(c_target, mask_iou(cp, gt_union)) if gt_union is not None else c_target
        rows.append({
            "stem": img_path.stem,
            "base_target_iou": round(b_target, 4),
            "cand_target_iou": round(c_target, 4),
            "base_best_iou": round(b_best, 4),
            "cand_best_iou": round(c_best, 4),
            "delta_target": round(c_target - b_target, 4),
            "delta_best": round(c_best - b_best, 4),
        })

    if not rows:
        return {"skipped": True, "reason": "no readable bookspread16 images"}
    med_bt = float(np.median([r["base_target_iou"] for r in rows]))
    med_ct = float(np.median([r["cand_target_iou"] for r in rows]))
    med_bb = float(np.median([r["base_best_iou"] for r in rows]))
    med_cb = float(np.median([r["cand_best_iou"] for r in rows]))
    improved = sum(1 for r in rows if r["delta_best"] > 0.02)
    regressed = sum(1 for r in rows if r["delta_best"] < -0.02)
    print(
        f"[bookspread16] n={len(rows)} targetMedIoU base={med_bt:.4f}->cand={med_ct:.4f} | "
        f"bestMedIoU base={med_bb:.4f}->cand={med_cb:.4f} (improved={improved} regressed={regressed})"
    )
    return {
        "n": len(rows),
        "base_med_target_iou": round(med_bt, 4),
        "cand_med_target_iou": round(med_ct, 4),
        "base_med_best_iou": round(med_bb, 4),
        "cand_med_best_iou": round(med_cb, 4),
        "improved": improved,
        "regressed": regressed,
        "rows": rows,
    }


def _binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(inter) / float(union) if union > 0 else 1.0


def eval_corpus_owner(
    base_pack: tuple[ort.InferenceSession, str, str, int],
    cand_pack: tuple[ort.InferenceSession, str, str, int],
    limit: int = 30,
) -> dict[str, Any]:
    if not OWNER_CORPUS_DIR.is_dir() or limit <= 0:
        return {"skipped": True, "reason": "corpus_owner missing or limit<=0"}
    all_imgs = sorted(OWNER_CORPUS_DIR.glob("*.jpg"))
    if not all_imgs:
        return {"skipped": True, "reason": "no jpg images in corpus_owner"}
    if len(all_imgs) > limit:
        idxs = np.linspace(0, len(all_imgs) - 1, limit, dtype=int)
        chosen = [all_imgs[int(i)] for i in idxs]
    else:
        chosen = all_imgs

    diff_dir = OUT_DIR / "owner_diffs"
    diff_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    cached_for_diff: list[tuple[float, str, np.ndarray, np.ndarray, np.ndarray]] = []
    common_size = 256

    for img_path in chosen:
        bgr0 = cv2.imread(str(img_path))
        if bgr0 is None:
            continue
        bgr180 = cv2.rotate(bgr0, cv2.ROTATE_180)
        bp0, _ = predict_probs(*base_pack, bgr0)
        bp180, _ = predict_probs(*base_pack, bgr180)
        cp0, _ = predict_probs(*cand_pack, bgr0)
        cp180, _ = predict_probs(*cand_pack, bgr180)

        b_rot_iou = _binary_iou(bp0 >= 0.5, cv2.rotate((bp180 >= 0.5).astype(np.uint8), cv2.ROTATE_180) > 0)
        c_rot_iou = _binary_iou(cp0 >= 0.5, cv2.rotate((cp180 >= 0.5).astype(np.uint8), cv2.ROTATE_180) > 0)

        b_uncert = float(((bp0 >= 0.15) & (bp0 <= 0.85)).mean())
        c_uncert = float(((cp0 >= 0.15) & (cp0 <= 0.85)).mean())

        bp_c = cv2.resize(bp0, (common_size, common_size), interpolation=cv2.INTER_LINEAR)
        cp_c = cv2.resize(cp0, (common_size, common_size), interpolation=cv2.INTER_LINEAR)
        agree_iou = _binary_iou(bp_c >= 0.5, cp_c >= 0.5)

        rows.append({
            "name": img_path.name,
            "base_rot180_iou": round(b_rot_iou, 4),
            "cand_rot180_iou": round(c_rot_iou, 4),
            "base_uncert_band": round(b_uncert, 4),
            "cand_uncert_band": round(c_uncert, 4),
            "agree_iou": round(agree_iou, 4),
        })
        cached_for_diff.append((1.0 - agree_iou, img_path.stem, bgr0, bp0, cp0))

    cached_for_diff.sort(key=lambda x: -x[0])
    for _, stem, bgr0, bp0, cp0 in cached_for_diff[:6]:
        left = make_heatmap_overlay(bgr0, bp0)
        right = make_heatmap_overlay(bgr0, cp0)
        cv2.putText(left, "FairScan 256", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(right, f"Stage2 {cand_pack[3]}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imwrite(str(diff_dir / f"{stem}_diff.jpg"), np.hstack([left, right]))

    b_rot_med = float(np.median([r["base_rot180_iou"] for r in rows]))
    c_rot_med = float(np.median([r["cand_rot180_iou"] for r in rows]))
    b_unc_mean = float(np.mean([r["base_uncert_band"] for r in rows]))
    c_unc_mean = float(np.mean([r["cand_uncert_band"] for r in rows]))
    agree_med = float(np.median([r["agree_iou"] for r in rows]))
    print(
        f"[corpus_owner] n={len(rows)} rot180MedIoU base={b_rot_med:.4f}->cand={c_rot_med:.4f} | "
        f"uncertBandMean base={b_unc_mean:.4f}->cand={c_unc_mean:.4f} | agreeMedIoU={agree_med:.4f}"
    )
    return {
        "n": len(rows),
        "base_rot180_med_iou": round(b_rot_med, 4),
        "cand_rot180_med_iou": round(c_rot_med, 4),
        "base_uncert_mean": round(b_unc_mean, 4),
        "cand_uncert_mean": round(c_unc_mean, 4),
        "agree_med_iou": round(agree_med, 4),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path, help="Path to exported Stage-2 ONNX model")
    parser.add_argument("--baseline", default=FAIRSCAN_ONNX, type=Path, help="Path to baseline FairScan ONNX")
    parser.add_argument("--owner-limit", default=30, type=int, help="Number of corpus_owner photos to evaluate (0 to skip)")
    args = parser.parse_args()

    if not args.model.is_file():
        print(f"ERROR: model not found: {args.model}", file=sys.stderr)
        return 1
    if not args.baseline.is_file():
        print(f"ERROR: baseline not found: {args.baseline}", file=sys.stderr)
        return 1

    base_pack = load_session(args.baseline)
    cand_pack = load_session(args.model)
    print(f"Baseline: {args.baseline.name} ({base_pack[3]}x{base_pack[3]}, {args.baseline.stat().st_size/1e6:.2f} MB)")
    print(f"Candidate: {args.model.name} ({cand_pack[3]}x{cand_pack[3]}, {args.model.stat().st_size/1e6:.2f} MB)")

    report = {
        "baseline": str(args.baseline),
        "candidate": str(args.model),
        "field_regressions": eval_field_regressions(base_pack, cand_pack),
        "bookspread16": eval_bookspread16(base_pack, cand_pack),
        "corpus_owner": eval_corpus_owner(base_pack, cand_pack, limit=args.owner_limit),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_json}")
    print(f"Saved visual comparisons -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
