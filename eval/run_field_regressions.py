#!/usr/bin/env python3
"""
Local field-regression gate for DocScan AI v2.

Evaluates every device-owner-reported real photo stored under the strictly private (git-ignored)
`data_private/field_regressions/manifest.json` against the exact bundled ONNX assets under
`app/src/main/assets/models/`:
  - DocumentPresenceGate (MobileCLIP2-S0 W16 + doc_gate_prompts_v1.bin) across 0/90/180/270 deg
  - FairScan v1.2.0 FP32 ONNX + Soft-IoU + cyclic wrap-merge + curved-edge/convex-hull extractor
    for `positive_crop` cases

Outputs JSON report to `eval_out/field_regressions/latest.json` (git-ignored).
Exits 0 iff all assertions pass, 1 on any regression.
"""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
VAULT_DIR = REPO_ROOT / "data_private" / "field_regressions"
MANIFEST_PATH = VAULT_DIR / "manifest.json"
MODELS_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "models"
OUT_JSON = REPO_ROOT / "eval_out" / "field_regressions" / "latest.json"

# Exact Kotlin thresholds from DocumentPresenceGate.kt (legacy) & FrameAnalyzer.kt (dual-head)
LIVE_PASS_MARGIN = -0.015
AUTO_CAPTURE_MARGIN = 0.005
LIVE_DOC_PROB_THRESHOLD = 0.45
AUTO_DOC_PROB_THRESHOLD = 0.55

# Exact ImageNet RGB normalization from FairScanPageDetector.kt
FS_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
FS_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
CAPTURE_THRESHOLDS = (0.50, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
MIN_AREA_RATIO = 0.02


def load_prompt_bank(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    raw = path.read_bytes()
    if len(raw) < 12:
        raise ValueError(f"Prompt bank too small: {len(raw)} bytes")
    num_pos, num_neg, dim = struct.unpack_from("<iii", raw, 0)
    expected = 12 + (num_pos + num_neg) * dim * 4
    if len(raw) != expected:
        raise ValueError(f"Prompt bank size mismatch: got {len(raw)}, expected {expected}")
    vecs = np.frombuffer(raw, dtype="<f4", offset=12).reshape(num_pos + num_neg, dim).astype(np.float64)
    return vecs[:num_pos], vecs[num_pos:], dim


def doc_gate_score(
    sess: ort.InferenceSession,
    in_name: str,
    out_name: str,
    bgr: np.ndarray,
    pos_prompts: np.ndarray,
    neg_prompts: np.ndarray,
    dim: int,
) -> dict[str, Any]:
    rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)
    emb = sess.run([out_name], {in_name: inp})[0][0].astype(np.float64)
    if emb.shape[0] != dim:
        raise ValueError(f"Embedding dim mismatch: {emb.shape[0]} != {dim}")
    norm = float(np.linalg.norm(emb))
    if not math.isfinite(norm) or norm <= 1e-9:
        return {"top2_margin": -1.0, "max_margin": -1.0, "best_pos": 0.0, "best_neg": 1.0, "live_pass": False, "auto_pass": False}
    emb /= norm
    ps = np.sort(pos_prompts @ emb)
    ns = np.sort(neg_prompts @ emb)
    best_pos = float(ps[-1])
    best_neg = float(ns[-1])
    top2_pos = float(ps[-2:].mean()) if len(ps) >= 2 else best_pos
    top2_neg = float(ns[-2:].mean()) if len(ns) >= 2 else best_neg
    top2_margin = top2_pos - top2_neg
    return {
        "top2_margin": round(top2_margin, 5),
        "max_margin": round(best_pos - best_neg, 5),
        "best_pos": round(best_pos, 4),
        "best_neg": round(best_neg, 4),
        "live_pass": top2_margin >= LIVE_PASS_MARGIN,
        "auto_pass": top2_margin >= AUTO_CAPTURE_MARGIN,
    }


def _norm_angle(a: float) -> float:
    while a <= -math.pi:
        a += 2.0 * math.pi
    while a > math.pi:
        a -= 2.0 * math.pi
    return a


def _angle_diff(a: float, b: float) -> float:
    return abs(_norm_angle(a - b))


def _angle_mean(a: float, b: float) -> float:
    return math.atan2(math.sin(a) + math.sin(b), math.cos(a) + math.cos(b))


def _fit_line(pts: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    xx = sum((p[0] - cx) ** 2 for p in pts)
    xy = sum((p[0] - cx) * (p[1] - cy) for p in pts)
    yy = sum((p[1] - cy) ** 2 for p in pts)
    theta = 0.5 * math.atan2(2.0 * xy, xx - yy)
    return (cx, cy, math.cos(theta), math.sin(theta))


def _intersect_lines(l1: tuple[float, float, float, float], l2: tuple[float, float, float, float]) -> tuple[float, float] | None:
    x1, y1 = l1[0], l1[1]
    x2, y2 = x1 + l1[2], y1 + l1[3]
    x3, y3 = l2[0], l2[1]
    x4, y4 = x3 + l2[2], y3 + l2[3]
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    det12 = x1 * y2 - y1 * x2
    det34 = x3 * y4 - y3 * x4
    px = (det12 * (x3 - x4) - (x1 - x2) * det34) / denom
    py = (det12 * (y3 - y4) - (y1 - y2) * det34) / denom
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    return (px, py)


def _order_quad_cw(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    tl = min(pts, key=lambda p: p[0] + p[1])
    br = max(pts, key=lambda p: p[0] + p[1])
    tr = min(pts, key=lambda p: p[1] - p[0])
    bl = max(pts, key=lambda p: p[1] - p[0])
    ordered = [tl, tr, br, bl]
    if len({(round(p[0] * 1000.0), round(p[1] * 1000.0)) for p in ordered}) == 4:
        return ordered
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    s = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    i0 = min(range(4), key=lambda i: s[i][0] + s[i][1])
    return [s[(i0 + k) % 4] for k in range(4)]


def _is_convex_quad(pts: list[tuple[float, float]]) -> bool:
    if len(pts) != 4:
        return False
    pos = neg = 0
    for i in range(4):
        a, b, c = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if cross > 1e-6:
            pos += 1
        elif cross < -1e-6:
            neg += 1
    return pos == 4 or neg == 4


def _biggest_contour(src_u8: np.ndarray) -> np.ndarray | None:
    _, bw = cv2.threshold(src_u8, 128, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cl = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    op = cv2.morphologyEx(cl, cv2.MORPH_OPEN, k)
    bl = cv2.GaussianBlur(op, (5, 5), 0)
    ed = cv2.Canny(bl, 75, 200)
    cnts, _ = cv2.findContours(ed, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    return max(cnts, key=lambda c: abs(cv2.contourArea(c))).reshape(-1, 2).astype(np.float64)


def _find_quad_co(
    contour: list[tuple[float, float]],
    smooth_window: int = 5,
    max_angle_var_deg: float = 5.0,
    merge_angle_deg: float = 7.0,
    min_side_ratio: float = 0.03,
) -> list[tuple[float, float]] | None:
    n = len(contour)
    if n < 20:
        return None
    cos_a = np.zeros(n)
    sin_a = np.zeros(n)
    for i in range(n):
        prev = contour[(i - 1) % n]
        nxt = contour[(i + 1) % n]
        ang = math.atan2(nxt[1] - prev[1], nxt[0] - prev[0])
        cos_a[i] = math.cos(ang)
        sin_a[i] = math.sin(ang)
    angles = np.zeros(n)
    for i in range(n):
        idx = [(i + k) % n for k in range(-smooth_window, smooth_window + 1)]
        angles[i] = math.atan2(sin_a[idx].sum(), cos_a[idx].sum())

    cum = np.zeros(n + 1)
    for i in range(n):
        a, b = contour[i], contour[(i + 1) % n]
        cum[i + 1] = cum[i] + math.hypot(b[0] - a[0], b[1] - a[1])
    perim = float(cum[n])
    if perim <= 1e-6:
        return None
    min_len = perim * min_side_ratio

    def seg_len(s: int, e: int) -> float:
        return float((cum[e] - cum[s]) if e >= s else (perim - cum[s] + cum[e]))

    best_idx = max(range(n), key=lambda i: _angle_diff(float(angles[i]), float(angles[(i + 1) % n])))
    start_idx = (best_idx + 1) % n
    start = start_idx
    ref = float(angles[start_idx])
    max_var_rad = math.radians(max_angle_var_deg)
    segments: list[list[Any]] = []
    for step in range(1, n + 1):
        idx = (start_idx + step) % n
        if step < n and _angle_diff(float(angles[idx]), ref) < max_var_rad:
            ref = _angle_mean(ref, float(angles[idx]))
        else:
            ln = seg_len(start, idx)
            if ln >= min_len:
                segments.append([start, idx, ref, ln])
            start = idx
            ref = float(angles[idx])
    if not segments:
        return None

    merge_rad = math.radians(merge_angle_deg)
    if len(segments) > 4:
        merged: list[list[Any]] = []
        cur = segments[0]
        for seg in segments[1:]:
            if _angle_diff(seg[2], cur[2]) < merge_rad:
                cur = [cur[0], seg[1], _angle_mean(cur[2], seg[2]), cur[3] + seg[3]]
            else:
                merged.append(cur)
                cur = seg
        merged.append(cur)
        if len(merged) > 4 and _angle_diff(merged[0][2], merged[-1][2]) < merge_rad:
            last = merged.pop()
            first = merged[0]
            merged[0] = [last[0], first[1], _angle_mean(last[2], first[2]), last[3] + first[3]]
    else:
        merged = segments

    min_sep = math.radians(25.0)
    selected: list[list[Any]] = []
    for seg in sorted(merged, key=lambda x: -x[3]):
        if all(_angle_diff(seg[2], s[2]) >= min_sep for s in selected):
            selected.append(seg)
            if len(selected) == 4:
                break
    if len(selected) != 4:
        return None
    selected.sort(key=lambda x: x[0])

    lines = []
    for seg in selected:
        s, e = seg[0], seg[1]
        pts = [contour[i] for i in range(s, e)] if s < e else ([contour[i] for i in range(s, n)] + [contour[i] for i in range(0, e)])
        if len(pts) < 2:
            return None
        lines.append(_fit_line(pts))

    quad = []
    for i in range(4):
        p = _intersect_lines(lines[i], lines[(i + 1) % 4])
        if p is None:
            return None
        quad.append(p)
    return quad


def _convex_hull_approx_quad(contour_mask: np.ndarray) -> list[tuple[float, float]] | None:
    if len(contour_mask) < 4:
        return None
    hull = cv2.convexHull(contour_mask.astype(np.float32)).reshape(-1, 2)
    if len(hull) < 4:
        return None
    peri = cv2.arcLength(hull, True)
    if peri <= 1e-6:
        return None
    for eps in (0.02, 0.03, 0.04, 0.05, 0.07, 0.09, 0.12):
        approx = cv2.approxPolyDP(hull, eps * peri, True).reshape(-1, 2)
        if len(approx) == 4:
            return [(float(p[0]), float(p[1])) for p in approx]
    return None


def eval_fairscan_crop(
    sess: ort.InferenceSession,
    in_name: str,
    out_name: str,
    bgr: np.ndarray,
    img_size: int = 256,
) -> dict[str, Any]:
    orig_h, orig_w = bgr.shape[:2]
    mw = mh = img_size
    interp = cv2.INTER_AREA if (orig_w > mw or orig_h > mh) else cv2.INTER_LINEAR
    rgb = cv2.cvtColor(cv2.resize(bgr, (mw, mh), interpolation=interp), cv2.COLOR_BGR2RGB).astype(np.float32)
    inp = np.transpose((rgb - FS_MEAN) / FS_STD, (2, 0, 1))[None, ...].astype(np.float32)
    probs = sess.run([out_name], {in_name: inp})[0][0, 0]
    probs_c = np.where(np.isfinite(probs), np.clip(probs, 0.0, 1.0), 0.0).astype(np.float64)
    total_prob = float(probs_c.sum())

    prob_u8 = np.clip(np.round(probs_c * 255.0), 0, 255).astype(np.uint8)
    prob_smooth = cv2.GaussianBlur(prob_u8, (3, 3), 0)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sx, sy = orig_w / float(mw), orig_h / float(mh)

    best_quad: list[tuple[float, float]] | None = None
    best_score = 0.0

    for thr in CAPTURE_THRESHOLDS:
        _, bin_u8 = cv2.threshold(prob_smooth, thr * 255.0, 255, cv2.THRESH_BINARY)
        closed = cv2.morphologyEx(bin_u8, cv2.MORPH_CLOSE, k_close)
        contour = _biggest_contour(closed)
        if contour is None:
            continue
        scaled = [(float(p[0]) * sx, float(p[1]) * sy) for p in contour]
        candidates: list[list[tuple[float, float]]] = []
        q_std = _find_quad_co(scaled, max_angle_var_deg=5.0, merge_angle_deg=7.0)
        if q_std is not None:
            candidates.append([(p[0] / sx, p[1] / sy) for p in q_std])
        q_cur = _find_quad_co(scaled, max_angle_var_deg=10.0, merge_angle_deg=14.0)
        if q_cur is not None:
            candidates.append([(p[0] / sx, p[1] / sy) for p in q_cur])
        q_hull = _convex_hull_approx_quad(contour)
        if q_hull is not None:
            candidates.append(q_hull)

        for q_mask in candidates:
            if not all(math.isfinite(p[0]) and math.isfinite(p[1]) and 0.0 <= p[0] <= mw and 0.0 <= p[1] <= mh for p in q_mask):
                continue
            ordered = _order_quad_cw(q_mask)
            if not _is_convex_quad(ordered):
                continue
            poly = np.zeros((mh, mw), dtype=np.uint8)
            cv2.fillPoly(poly, [np.round(ordered).astype(np.int32)], 1)
            mask = poly > 0
            inside_cnt = int(mask.sum())
            if inside_cnt == 0 or inside_cnt / float(mw * mh) < MIN_AREA_RATIO:
                continue
            tp = float(probs_c[mask].sum())
            fp = float((1.0 - probs_c[mask]).sum())
            denom = total_prob + fp
            score = tp / denom if denom > 1e-6 else 0.0
            if score > best_score:
                best_score = score
                best_quad = ordered

    if best_quad is None:
        return {"found": False, "convex": False, "mask_iou": 0.0, "soft_iou": 0.0}

    poly = np.zeros((mh, mw), dtype=np.uint8)
    cv2.fillPoly(poly, [np.round(best_quad).astype(np.int32)], 1)
    mask = poly > 0
    fg = probs_c > 0.5
    union = int(np.logical_or(mask, fg).sum())
    mask_iou = float(np.logical_and(mask, fg).sum()) / float(union) if union > 0 else 0.0
    return {
        "found": True,
        "convex": _is_convex_quad(best_quad),
        "mask_iou": round(mask_iou, 4),
        "soft_iou": round(best_score, 4),
        "quad_norm": [[round(p[0] / mw, 3), round(p[1] / mh, 3)] for p in best_quad],
    }


def dual_head_doc_score(
    sess: ort.InferenceSession,
    in_name: str,
    probs_out: str,
    doc_out: str,
    bgr: np.ndarray,
    img_size: int = 256,
) -> dict[str, Any]:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)
    norm = (resized - FS_MEAN) / FS_STD
    inp = np.ascontiguousarray(np.transpose(norm, (2, 0, 1))[None, ...], dtype=np.float32)
    outs = sess.run([probs_out, doc_out], {in_name: inp})
    doc_prob = float(np.clip(np.asarray(outs[1]).reshape(-1)[0], 0.0, 1.0))
    return {
        "doc_prob": round(doc_prob, 5),
        "live_pass": doc_prob >= LIVE_DOC_PROB_THRESHOLD,
        "auto_pass": doc_prob >= AUTO_DOC_PROB_THRESHOLD,
    }


def main() -> int:
    if not MANIFEST_PATH.is_file():
        print(f"No private field-regression vault found at {MANIFEST_PATH} — skipping cleanly.")
        return 0

    live_path = MODELS_DIR / "live_student_256_w16.onnx"
    fs_path = MODELS_DIR / "fairscan_v1.2.0_fp32.onnx"
    s2_640 = MODELS_DIR / "stage2_convnext_small_640_w16.onnx"
    s2_512 = MODELS_DIR / "stage2_convnext_nano_512_w16.onnx"
    s2_path = s2_640 if s2_640.is_file() else s2_512
    dg_path = MODELS_DIR / "mobileclip2_s0_vision_w16.onnx"
    pb_path = MODELS_DIR / "doc_gate_prompts_v1.bin"

    use_dual_head = live_path.is_file()
    if not use_dual_head:
        for p in (fs_path, dg_path, pb_path):
            if not p.is_file():
                print(f"ERROR: Missing bundled asset: {p}", file=sys.stderr)
                return 1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s2_sess = ort.InferenceSession(str(s2_path), sess_options=opts, providers=["CPUExecutionProvider"]) if s2_path.is_file() else None
    s2_in = s2_sess.get_inputs()[0].name if s2_sess is not None else ""
    s2_out = ("probs" if any(o.name == "probs" for o in s2_sess.get_outputs()) else s2_sess.get_outputs()[0].name) if s2_sess is not None else ""
    s2_size = (
        int(s2_sess.get_inputs()[0].shape[2])
        if s2_sess is not None and len(s2_sess.get_inputs()[0].shape) == 4 and isinstance(s2_sess.get_inputs()[0].shape[2], int)
        else 512
    )

    if use_dual_head:
        fs_sess = ort.InferenceSession(str(live_path), sess_options=opts, providers=["CPUExecutionProvider"])
        fs_in = fs_sess.get_inputs()[0].name
        fs_out = "probs" if any(o.name == "probs" for o in fs_sess.get_outputs()) else fs_sess.get_outputs()[0].name
        doc_out = "doc_prob"
        dg_sess = None
        dg_in = ""
        dg_out = ""
        pos_prompts = neg_prompts = None
        dim = 0
        mode_label = f"dual-head {live_path.name} (live>={LIVE_DOC_PROB_THRESHOLD}, auto>={AUTO_DOC_PROB_THRESHOLD})"
    else:
        pos_prompts, neg_prompts, dim = load_prompt_bank(pb_path)
        fs_sess = ort.InferenceSession(str(fs_path), sess_options=opts, providers=["CPUExecutionProvider"])
        dg_sess = ort.InferenceSession(str(dg_path), sess_options=opts, providers=["CPUExecutionProvider"])
        fs_in = fs_sess.get_inputs()[0].name
        fs_out = "probs" if any(o.name == "probs" for o in fs_sess.get_outputs()) else fs_sess.get_outputs()[0].name
        doc_out = ""
        dg_in = dg_sess.get_inputs()[0].name
        dg_out = "image_embeds" if any(o.name == "image_embeds" for o in dg_sess.get_outputs()) else dg_sess.get_outputs()[0].name
        mode_label = f"legacy {fs_path.name} + {dg_path.name}"

    all_ok = True
    results: list[dict[str, Any]] = []
    print(f"=== DocScan AI v2 Field Regression Gate ({len(manifest['cases'])} cases, {mode_label}) ===")

    for case in manifest["cases"]:
        cid = case["id"]
        img_path = VAULT_DIR / case["file"]
        expect = case["expect"]
        failures: list[str] = []
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            failures.append(f"unreadable image: {img_path}")
            all_ok = False
            print(f"[FAIL] {cid}: unreadable image {img_path}")
            results.append({"id": cid, "passed": False, "failures": failures})
            continue

        rot_reports: dict[str, Any] = {}
        for deg in (0, 90, 180, 270):
            rot = bgr if deg == 0 else np.rot90(bgr, deg // 90)
            if use_dual_head:
                dg = dual_head_doc_score(fs_sess, fs_in, fs_out, doc_out, rot, img_size=256)
                score_repr = f"docProb={dg['doc_prob']:.4f}"
            else:
                dg = doc_gate_score(dg_sess, dg_in, dg_out, rot, pos_prompts, neg_prompts, dim)
                score_repr = f"top2={dg['top2_margin']:+.4f}"
            rot_reports[str(deg)] = dg
            if "doc_gate_live" in expect and dg["live_pass"] != bool(expect["doc_gate_live"]):
                failures.append(f"rot={deg} live_pass={dg['live_pass']} != expect={expect['doc_gate_live']} ({score_repr})")
            if "doc_gate_auto" in expect and dg["auto_pass"] != bool(expect["doc_gate_auto"]):
                failures.append(f"rot={deg} auto_pass={dg['auto_pass']} != expect={expect['doc_gate_auto']} ({score_repr})")

        crop_report: dict[str, Any] | None = None
        s2_crop_report: dict[str, Any] | None = None
        if case.get("kind") == "positive_crop":
            crop_report = eval_fairscan_crop(fs_sess, fs_in, fs_out, bgr, img_size=256)
            if not crop_report["found"] or not crop_report["convex"]:
                failures.append(f"invalid crop quad: {crop_report}")
            min_iou = float(expect.get("min_mask_iou", 0.0))
            if crop_report["mask_iou"] < min_iou:
                failures.append(f"mask_iou={crop_report['mask_iou']:.4f} < min={min_iou:.4f}")
            if s2_sess is not None:
                s2_crop_report = eval_fairscan_crop(s2_sess, s2_in, s2_out, bgr, img_size=s2_size)
                if not s2_crop_report["found"] or not s2_crop_report["convex"]:
                    failures.append(f"stage2 invalid crop quad: {s2_crop_report}")
                if s2_crop_report["mask_iou"] < min_iou:
                    failures.append(f"stage2 mask_iou={s2_crop_report['mask_iou']:.4f} < min={min_iou:.4f}")

        passed = len(failures) == 0
        if not passed:
            all_ok = False
        if use_dual_head:
            scores = [rot_reports[str(d)]["doc_prob"] for d in (0, 90, 180, 270)]
            score_label = f"docProb(0/90/180/270)={scores}"
        else:
            scores = [rot_reports[str(d)]["top2_margin"] for d in (0, 90, 180, 270)]
            score_label = f"top2(0/90/180/270)={scores}"
        crop_str = f" maskIoU={crop_report['mask_iou']:.4f} softIoU={crop_report['soft_iou']:.4f}" if crop_report else ""
        if s2_crop_report:
            crop_str += f" | s2_{s2_size} maskIoU={s2_crop_report['mask_iou']:.4f} softIoU={s2_crop_report['soft_iou']:.4f}"
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {cid:30s} {score_label}{crop_str}")
        for f in failures:
            print(f"       -> {f}")
        results.append({
            "id": cid,
            "kind": case.get("kind"),
            "passed": passed,
            "expect": expect,
            "rotations": rot_reports,
            "crop_0deg": crop_report,
            "stage2_crop_0deg": s2_crop_report,
            "failures": failures,
        })

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps({"all_passed": all_ok, "cases": results}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved report -> {OUT_JSON}")
    print("RESULT:", "ALL PASSED" if all_ok else "FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
