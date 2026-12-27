#!/usr/bin/env python3
"""
Guided SAM 2.1 refinement over uncertain Wikimedia CC0/CC-BY/PD book photos.

Uses `stage2_convnext_small_640_w16.onnx` (0/180 deg averaged) to generate tight box +
positive/negative point prompts for SAM 2.1 Hiera Large ONNX (`E:\\DocScanAI-cache\\sam\\`),
promotes high-agreement masks (`IoU >= 0.82` and `sam_iou_score >= 0.85`) into
git-ignored `data_private/wikimedia_cc_books/gold_sam2/`, and writes a visual QC sheet to
`eval_out/wikimedia_sam2_qc.jpg`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
WM_DIR = REPO_ROOT / "data_private" / "wikimedia_cc_books"
REVIEW_JSON = WM_DIR / "review_queue.json"
RAW_DIR = WM_DIR / "raw"
GOLD_SAM2_DIR = WM_DIR / "gold_sam2"
GOLD_IMG_DIR = GOLD_SAM2_DIR / "images"
GOLD_MSK_DIR = GOLD_SAM2_DIR / "masks"
QC_OUT = REPO_ROOT / "eval_out" / "wikimedia_sam2_qc.jpg"

S2_ONNX = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "stage2_convnext_small_640_w16.onnx"
SAM_DIR = Path(r"E:\DocScanAI-cache\sam")
SAM_ENC_ONNX = SAM_DIR / "vision_encoder.onnx"
SAM_DEC_ONNX = SAM_DIR / "prompt_encoder_mask_decoder.onnx"

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def make_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def norm_nchw(bgr: np.ndarray, size: int) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    norm = (resized - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(norm, (2, 0, 1))[None, ...], dtype=np.float32)


def run_stage2_avg(sess: ort.InferenceSession, bgr: np.ndarray) -> np.ndarray:
    in_n = sess.get_inputs()[0].name
    out_n = sess.get_outputs()[0].name
    p0 = np.asarray(sess.run([out_n], {in_n: norm_nchw(bgr, 640)})[0][0, 0], dtype=np.float32)
    p180 = np.asarray(sess.run([out_n], {in_n: norm_nchw(cv2.rotate(bgr, cv2.ROTATE_180), 640)})[0][0, 0], dtype=np.float32)
    p180_back = cv2.rotate(p180, cv2.ROTATE_180)
    return np.clip(0.5 * (p0 + p180_back), 0.0, 1.0)


def sample_prompts_1024(prob_640: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build tight box [1,1,4] + 3 interior pos pts + 2 exterior neg pts in 1024-space."""
    bin_m = (prob_640 >= 0.5).astype(np.uint8)
    ys, xs = np.where(bin_m > 0)
    if ys.size < 20:
        return None
    scale = 1024.0 / 640.0
    x0, x1 = float(xs.min()) * scale, float(xs.max()) * scale
    y0, y1 = float(ys.min()) * scale, float(ys.max()) * scale
    box = np.array([[[max(0.0, x0 - 8.0), max(0.0, y0 - 8.0), min(1023.0, x1 + 8.0), min(1023.0, y1 + 8.0)]]], dtype=np.float32)

    pts: list[list[float]] = []
    lbls: list[int] = []
    # 3 high-confidence interior positive points spread across mask
    pos_y, pos_x = np.where(prob_640 > 0.85)
    if pos_y.size >= 3:
        order = np.argsort(pos_x)
        picks = [order[len(order) // 6], order[len(order) // 2], order[(5 * len(order)) // 6]]
        for idx in picks:
            pts.append([float(pos_x[idx]) * scale, float(pos_y[idx]) * scale])
            lbls.append(1)
    else:
        pts.append([0.5 * (x0 + x1), 0.5 * (y0 + y1)])
        lbls.append(1)

    # 2 confident exterior background points
    neg_y, neg_x = np.where(prob_640 < 0.05)
    if neg_y.size >= 2:
        pts.append([float(neg_x[0]) * scale, float(neg_y[0]) * scale])
        lbls.append(0)
        pts.append([float(neg_x[-1]) * scale, float(neg_y[-1]) * scale])
        lbls.append(0)

    input_points = np.array([[pts]], dtype=np.float32)  # [1, 1, N, 2]
    input_labels = np.array([[lbls]], dtype=np.int64)   # [1, 1, N]
    return input_points, input_labels, box


def main() -> int:
    if not REVIEW_JSON.is_file():
        print(f"Missing {REVIEW_JSON}")
        return 1
    GOLD_IMG_DIR.mkdir(parents=True, exist_ok=True)
    GOLD_MSK_DIR.mkdir(parents=True, exist_ok=True)
    QC_OUT.parent.mkdir(parents=True, exist_ok=True)

    items = json.loads(REVIEW_JSON.read_text(encoding="utf-8"))
    print(f"=== Guided SAM 2.1 Refinement ({len(items)} Wikimedia review items) ===")
    t_load = time.time()
    s2_sess = make_session(S2_ONNX, threads=4)
    enc_sess = make_session(SAM_ENC_ONNX, threads=4)
    dec_sess = make_session(SAM_DEC_ONNX, threads=4)
    print(f"Models loaded in {time.time() - t_load:.1f}s")

    promoted: list[dict[str, Any]] = []
    qc_rows: list[np.ndarray] = []
    skipped = 0
    rejected = 0

    for idx, it in enumerate(items):
        fpath = RAW_DIR / it["file"]
        bgr = cv2.imread(str(fpath))
        if bgr is None:
            skipped += 1
            continue
        p_s2 = run_stage2_avg(s2_sess, bgr)
        cov = float((p_s2 >= 0.5).mean())
        if cov < 0.03 or cov > 0.96:
            skipped += 1
            print(f"  [{idx+1:02d}/{len(items)}] SKIP {it['file']} (cov={cov:.3f})")
            continue
        prompts = sample_prompts_1024(p_s2)
        if prompts is None:
            skipped += 1
            continue
        in_pts, in_lbls, in_box = prompts

        t0 = time.time()
        enc_outs = enc_sess.run(None, {"pixel_values": norm_nchw(bgr, 1024)})
        dec_outs = dec_sess.run(
            None,
            {
                "input_points": in_pts,
                "input_labels": in_lbls,
                "input_boxes": in_box,
                "image_embeddings.0": enc_outs[0],
                "image_embeddings.1": enc_outs[1],
                "image_embeddings.2": enc_outs[2],
            },
        )
        iou_scores = np.asarray(dec_outs[0][0, 0], dtype=np.float32)  # [3]
        pred_masks = np.asarray(dec_outs[1][0, 0], dtype=np.float32)  # [3, Hm, Wm]
        best_k = int(np.argmax(iou_scores))
        sam_score = float(iou_scores[best_k])
        sam_640 = cv2.resize(pred_masks[best_k], (640, 640), interpolation=cv2.INTER_LINEAR) > 0.0
        s2_640 = p_s2 >= 0.5
        inter = int(np.logical_and(sam_640, s2_640).sum())
        union = int(np.logical_or(sam_640, s2_640).sum())
        agree_iou = float(inter) / float(union) if union > 0 else 0.0
        dt = time.time() - t0

        ok = agree_iou >= 0.82 and sam_score >= 0.85
        tag = "PROMOTE" if ok else "REJECT "
        print(f"  [{idx+1:02d}/{len(items)}] {tag} {it['file']} | agreeIoU={agree_iou:.3f} samScore={sam_score:.3f} cov={cov:.3f} ({dt:.1f}s)")

        if ok:
            stem = Path(it["file"]).stem
            im640 = cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_AREA)
            mk640 = (sam_640.astype(np.uint8)) * 255
            cv2.imwrite(str(GOLD_IMG_DIR / f"{stem}.jpg"), im640, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(GOLD_MSK_DIR / f"{stem}.png"), mk640)
            entry = dict(it)
            entry.update({"agree_iou": round(agree_iou, 4), "sam_score": round(sam_score, 4)})
            promoted.append(entry)
        else:
            rejected += 1

        if len(qc_rows) < 12:
            raw_t = cv2.resize(bgr, (180, 180), interpolation=cv2.INTER_AREA)
            s2_t = cv2.cvtColor(cv2.resize((s2_640.astype(np.uint8)) * 255, (180, 180), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            sam_t = cv2.cvtColor(cv2.resize((sam_640.astype(np.uint8)) * 255, (180, 180), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            ov = raw_t.copy()
            m180 = cv2.resize(sam_640.astype(np.uint8), (180, 180), interpolation=cv2.INTER_NEAREST) > 0
            ov[m180] = (0.55 * ov[m180] + 0.45 * np.array([0, 220, 90] if ok else [0, 80, 240])).astype(np.uint8)
            cv2.putText(ov, f"{'OK' if ok else 'NO'} {agree_iou:.2f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(ov, f"{'OK' if ok else 'NO'} {agree_iou:.2f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            qc_rows.append(np.hstack([raw_t, s2_t, sam_t, ov]))

    (GOLD_SAM2_DIR / "manifest.json").write_text(json.dumps(promoted, indent=2, ensure_ascii=False), encoding="utf-8")
    if qc_rows:
        # 2 columns of 4-tile strips for compact readable sheet
        half = (len(qc_rows) + 1) // 2
        left_col = np.vstack(qc_rows[:half])
        right_rows = qc_rows[half:]
        while len(right_rows) < half:
            right_rows.append(np.full_like(qc_rows[0], 24))
        right_col = np.vstack(right_rows)
        sep = np.full((left_col.shape[0], 6, 3), 60, dtype=np.uint8)
        cv2.imwrite(str(QC_OUT), np.hstack([left_col, sep, right_col]), [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"\nDONE -> total={len(items)} | promoted_gold_sam2={len(promoted)} | rejected={rejected} | skipped={skipped}")
    print(f"Saved manifest -> {GOLD_SAM2_DIR / 'manifest.json'}")
    print(f"Saved QC sheet -> {QC_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
