#!/usr/bin/env python3
"""
Head-to-head benchmark for the 256x256 Dual-Head Live Student ONNX (`probs` + `doc_prob`)
against bundled `fairscan_v1.2.0_fp32.onnx` (+ `MobileCLIP2-S0` gate) and the Stage-2
`ConvNeXt-Small 640` teacher reference.

Evaluates on:
  1. Private field-regression cases (0/90/180/270 deg) + side-by-side heatmap overlays
  2. Manual `bookspread16` GT (targetMedIoU, bestMedIoU)
  3. Owner corpus 30-photo stride (rot180MedIoU, uncertBandMean, doc_prob)
  4. ONNX operator purity + desktop CPU 4T latency (median / p95 ms)

Usage:
  E:\\DocScanAI-cache\\export-venv\\Scripts\\python.exe eval\\benchmark_live_student.py
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
FAIRSCAN_ONNX = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "fairscan_v1.2.0_fp32.onnx"
if not FAIRSCAN_ONNX.is_file():
    FAIRSCAN_ONNX = Path(r"E:\DocScanAI-cache\v2_bench_models\fairscan_v1.2.0_fp32.onnx")
STAGE2_ONNX = Path(r"E:\DocScanAI-cache\v2_bench_models\stage2_convnext_small_640_w16_final.onnx")
DEFAULT_STUDENT = Path(r"E:\DocScanAI-cache\v2_bench_models\live_student_256_mnv4_distill_hybrid_w16.onnx")
CLIP_DIR = Path(r"E:\DocScanAI-cache\v2_bench_models\mobileclip2_s0")

FIELD_MANIFEST = REPO_ROOT / "data_private" / "field_regressions" / "manifest.json"
FIELD_DIR = REPO_ROOT / "data_private" / "field_regressions"
BOOKSPREAD_MANIFEST = Path(os.environ.get("DOCSCAN_BOOKSPREAD_MANIFEST", r"C:\Users\Kuzey\Desktop\DocScanAI\tooling\out\h32\gt_final.json"))
OWNER_CORPUS_DIR = Path(os.environ.get("DOCSCAN_OWNER_DIR", r"C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner"))
OUT_DIR = REPO_ROOT / "eval_out" / "live_student_compare"

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
BANNED_OPS = {"LayerNormalization", "InstanceNormalization", "Erf", "Shape", "Slice", "GroupNormalization"}


def make_session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def audit_ops(path: Path) -> dict[str, Any]:
    m = onnx.load(str(path))
    counts: dict[str, int] = {}
    for n in m.graph.node:
        counts[n.op_type] = counts.get(n.op_type, 0) + 1
    banned_found = {k: v for k, v in counts.items() if k in BANNED_OPS}
    return {
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "inputs": [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input],
        "outputs": [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in m.graph.output],
        "total_nodes": len(m.graph.node),
        "banned_ops": banned_found,
    }


def preprocess(bgr: np.ndarray, size: int) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    norm = (resized - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(norm, (2, 0, 1))[None, ...], dtype=np.float32)


def run_seg(sess: ort.InferenceSession, size: int, bgr: np.ndarray) -> tuple[np.ndarray, float | None, float]:
    inp = preprocess(bgr, size)
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    t0 = time.perf_counter()
    outs = sess.run(out_names, {in_name: inp})
    dt_ms = (time.perf_counter() - t0) * 1000.0
    probs = np.clip(np.asarray(outs[0][0, 0], dtype=np.float32), 0.0, 1.0)
    doc_prob = None
    if len(outs) > 1:
        doc_prob = float(np.asarray(outs[1]).reshape(-1)[0])
    return probs, doc_prob, dt_ms


def rotate_bgr(bgr: np.ndarray, deg: int) -> np.ndarray:
    if deg == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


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


def soft_uncert_frac(probs: np.ndarray) -> float:
    return float(np.mean((probs > 0.15) & (probs < 0.85)))


def bench_latency(sess: ort.InferenceSession, size: int, n_warmup: int = 10, n_runs: int = 50) -> dict[str, float]:
    inp = np.random.randn(1, 3, size, size).astype(np.float32)
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    for _ in range(n_warmup):
        sess.run(out_names, {in_name: inp})
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(out_names, {in_name: inp})
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return {"median_ms": round(float(np.median(arr)), 2), "p95_ms": round(float(np.percentile(arr, 95)), 2)}


def make_overlay(bgr: np.ndarray, probs: np.ndarray, label: str, out_h: int = 540) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = out_h / max(1, h)
    nw = max(1, int(round(w * scale)))
    small = cv2.resize(bgr, (nw, out_h), interpolation=cv2.INTER_AREA)
    heat_u8 = np.clip(probs * 255.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(cv2.resize(heat_u8, (nw, out_h), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_JET)
    ov = cv2.addWeighted(small, 0.55, heat, 0.45, 0.0)
    cv2.putText(ov, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(ov, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
    return ov


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", type=Path, default=DEFAULT_STUDENT)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Live Student Head-to-Head Benchmark ===")
    print(f"Student : {args.student.name}")
    print(f"FairScan: {FAIRSCAN_ONNX.name}")

    stu_audit = audit_ops(args.student)
    fs_audit = audit_ops(FAIRSCAN_ONNX)
    print(f"\n[ONNX Audit]")
    print(f"  Student : {stu_audit['size_mb']} MB | nodes={stu_audit['total_nodes']} | banned={stu_audit['banned_ops']} | outs={stu_audit['outputs']}")
    print(f"  FairScan: {fs_audit['size_mb']} MB | nodes={fs_audit['total_nodes']} | banned={fs_audit['banned_ops']} | outs={fs_audit['outputs']}")

    stu_sess = make_session(args.student)
    fs_sess = make_session(FAIRSCAN_ONNX)
    s2_sess = make_session(STAGE2_ONNX) if STAGE2_ONNX.is_file() else None

    stu_lat = bench_latency(stu_sess, 256)
    fs_lat = bench_latency(fs_sess, 256)
    print(f"\n[Desktop CPU 4T Latency]")
    print(f"  Student  256: median={stu_lat['median_ms']} ms | p95={stu_lat['p95_ms']} ms")
    print(f"  FairScan 256: median={fs_lat['median_ms']} ms | p95={fs_lat['p95_ms']} ms")
    print(f"  Speedup     : {fs_lat['median_ms'] / max(0.01, stu_lat['median_ms']):.2f}x faster")

    # 1. Field regressions (4 cases x 4 rotations)
    field_results = []
    print(f"\n[1] Field Regressions (0/90/180/270 deg)")
    manifest = json.loads(FIELD_MANIFEST.read_text(encoding="utf-8"))
    for case in manifest["cases"]:
        img_path = FIELD_DIR / case["file"]
        bgr0 = cv2.imread(str(img_path))
        if bgr0 is None:
            print(f"  SKIP missing {img_path}")
            continue
        is_pos = case["kind"] == "positive_crop"
        fs_covs, stu_covs, s2_covs, stu_docs, fs_vs_s2, stu_vs_s2 = [], [], [], [], [], []
        for deg in (0, 90, 180, 270):
            bgr = rotate_bgr(bgr0, deg)
            p_fs, _, _ = run_seg(fs_sess, 256, bgr)
            p_st, d_st, _ = run_seg(stu_sess, 256, bgr)
            fs_covs.append(round(float((p_fs >= 0.5).mean()), 4))
            stu_covs.append(round(float((p_st >= 0.5).mean()), 4))
            stu_docs.append(round(d_st if d_st is not None else -1.0, 4))
            if s2_sess is not None:
                p_s2, _, _ = run_seg(s2_sess, 640, bgr)
                s2_covs.append(round(float((p_s2 >= 0.5).mean()), 4))
                if is_pos:
                    gt_r = cv2.resize(p_s2, (256, 256), interpolation=cv2.INTER_AREA) >= 0.5
                    fs_vs_s2.append(round(mask_iou(p_fs, gt_r), 4))
                    stu_vs_s2.append(round(mask_iou(p_st, gt_r), 4))
            if deg == 0:
                ov_fs = make_overlay(bgr, p_fs, f"FS cov={fs_covs[-1]:.3f}")
                ov_st = make_overlay(bgr, p_st, f"STU cov={stu_covs[-1]:.3f} doc={stu_docs[-1]:.3f}")
                cv2.imwrite(str(OUT_DIR / f"{case['id']}_deg0.jpg"), np.hstack([ov_fs, ov_st]))
        rec = {
            "id": case["id"],
            "kind": case["kind"],
            "fs_cov": fs_covs,
            "stu_cov": stu_covs,
            "s2_cov": s2_covs,
            "stu_doc_prob": stu_docs,
        }
        if is_pos:
            rec.update({"fs_vs_s2_iou": fs_vs_s2, "stu_vs_s2_iou": stu_vs_s2})
            print(f"  POS {case['id']:32s} | FS_vs_S2={fs_vs_s2} | STU_vs_S2={stu_vs_s2} | STU_doc={stu_docs}")
        else:
            print(f"  NEG {case['id']:32s} | FS_cov={fs_covs} | STU_cov={stu_covs} | S2_cov={s2_covs} | STU_doc={stu_docs}")
        field_results.append(rec)

    # 2. bookspread16
    bs_summary: dict[str, Any] = {"skipped": True}
    if BOOKSPREAD_MANIFEST.is_file():
        print(f"\n[2] bookspread16 (manual GT)")
        gt_data = json.loads(BOOKSPREAD_MANIFEST.read_text(encoding="utf-8"))
        items = gt_data if isinstance(gt_data, list) else gt_data.get("items", gt_data.get("images", []))
        fs_tgt, stu_tgt, fs_best, stu_best = [], [], [], []
        bs_rows = []
        for it in items:
            p = Path(it.get("path", it.get("image", "")))
            if not p.is_file():
                p = BOOKSPREAD_MANIFEST.parent / p.name
            if not p.is_file():
                continue
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            p_fs, _, _ = run_seg(fs_sess, 256, bgr)
            p_st, d_st, _ = run_seg(stu_sess, 256, bgr)
            tgt_pts = it.get("target_quad") or it.get("quad") or it.get("gt_quad")
            if tgt_pts is None:
                continue
            gt_t = polygon_to_mask(tgt_pts, h, w)
            i_fs_t = mask_iou(p_fs, gt_t)
            i_st_t = mask_iou(p_st, gt_t)
            fs_tgt.append(i_fs_t)
            stu_tgt.append(i_st_t)
            i_fs_b, i_st_b = i_fs_t, i_st_t
            alt_pts = it.get("spread_quad") or it.get("alt_quad")
            if alt_pts is not None:
                gt_a = polygon_to_mask(alt_pts, h, w)
                i_fs_b = max(i_fs_b, mask_iou(p_fs, gt_a))
                i_st_b = max(i_st_b, mask_iou(p_st, gt_a))
            fs_best.append(i_fs_b)
            stu_best.append(i_st_b)
            bs_rows.append({"file": p.name, "fs_tgt": round(i_fs_t, 4), "stu_tgt": round(i_st_t, 4), "stu_doc": round(d_st or 0.0, 4)})
        if fs_tgt:
            bs_summary = {
                "n": len(fs_tgt),
                "fs_target_med_iou": round(float(np.median(fs_tgt)), 4),
                "stu_target_med_iou": round(float(np.median(stu_tgt)), 4),
                "fs_best_med_iou": round(float(np.median(fs_best)), 4),
                "stu_best_med_iou": round(float(np.median(stu_best)), 4),
                "stu_target_mean_iou": round(float(np.mean(stu_tgt)), 4),
                "fs_target_mean_iou": round(float(np.mean(fs_tgt)), 4),
                "rows": bs_rows,
            }
            print(f"  n={len(fs_tgt)} | FS targetMed={bs_summary['fs_target_med_iou']} bestMed={bs_summary['fs_best_med_iou']} | STU targetMed={bs_summary['stu_target_med_iou']} bestMed={bs_summary['stu_best_med_iou']}")

    # 3. corpus_owner (30 evenly strided photos)
    owner_summary: dict[str, Any] = {"skipped": True}
    if OWNER_CORPUS_DIR.is_dir():
        print(f"\n[3] corpus_owner (30 photos, rot180 consistency + doc_prob)")
        all_jpgs = sorted(OWNER_CORPUS_DIR.glob("*.jpg"))
        step = max(1, len(all_jpgs) // 30)
        sample = all_jpgs[::step][:30]
        fs_rot, stu_rot, fs_unc, stu_unc, stu_docs = [], [], [], [], []
        stu_covs, fs_covs = [], []
        for p in sample:
            bgr0 = cv2.imread(str(p))
            if bgr0 is None:
                continue
            bgr180 = cv2.rotate(bgr0, cv2.ROTATE_180)
            p_fs0, _, _ = run_seg(fs_sess, 256, bgr0)
            p_fs180, _, _ = run_seg(fs_sess, 256, bgr180)
            p_fs180_back = cv2.rotate(p_fs180, cv2.ROTATE_180)
            fs_rot.append(mask_iou(p_fs0, p_fs180_back >= 0.5))
            fs_unc.append(soft_uncert_frac(p_fs0))
            fs_covs.append(float((p_fs0 >= 0.5).mean()))

            p_st0, d_st0, _ = run_seg(stu_sess, 256, bgr0)
            p_st180, _, _ = run_seg(stu_sess, 256, bgr180)
            p_st180_back = cv2.rotate(p_st180, cv2.ROTATE_180)
            stu_rot.append(mask_iou(p_st0, p_st180_back >= 0.5))
            stu_unc.append(soft_uncert_frac(p_st0))
            stu_covs.append(float((p_st0 >= 0.5).mean()))
            stu_docs.append(d_st0 if d_st0 is not None else -1.0)
        d_arr = np.array(stu_docs)
        owner_summary = {
            "n": len(sample),
            "fs_rot180_med_iou": round(float(np.median(fs_rot)), 4),
            "stu_rot180_med_iou": round(float(np.median(stu_rot)), 4),
            "fs_uncert_mean": round(float(np.mean(fs_unc)), 4),
            "stu_uncert_mean": round(float(np.mean(stu_unc)), 4),
            "fs_cov_mean": round(float(np.mean(fs_covs)), 4),
            "stu_cov_mean": round(float(np.mean(stu_covs)), 4),
            "stu_doc_min": round(float(d_arr.min()), 4),
            "stu_doc_med": round(float(np.median(d_arr)), 4),
            "stu_doc_pass_50": int((d_arr >= 0.50).sum()),
            "stu_doc_pass_75": int((d_arr >= 0.75).sum()),
        }
        print(f"  n={len(sample)} | FS rot180={owner_summary['fs_rot180_med_iou']} unc={owner_summary['fs_uncert_mean']} cov={owner_summary['fs_cov_mean']}")
        print(f"  n={len(sample)} | STU rot180={owner_summary['stu_rot180_med_iou']} unc={owner_summary['stu_uncert_mean']} cov={owner_summary['stu_cov_mean']}")
        print(f"  STU doc_prob: min={owner_summary['stu_doc_min']} med={owner_summary['stu_doc_med']} pass@0.50={owner_summary['stu_doc_pass_50']}/{len(sample)} pass@0.75={owner_summary['stu_doc_pass_75']}/{len(sample)}")

    report = {
        "student_model": str(args.student),
        "onnx_audit": {"student": stu_audit, "fairscan": fs_audit},
        "latency_cpu_4t": {"student": stu_lat, "fairscan": fs_lat},
        "field_regressions": field_results,
        "bookspread16": bs_summary,
        "corpus_owner_30": owner_summary,
    }
    out_json = OUT_DIR / "latest.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {out_json}")


if __name__ == "__main__":
    main()
