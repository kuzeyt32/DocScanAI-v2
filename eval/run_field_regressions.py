#!/usr/bin/env python3
"""
Local field-regression gate for DocScan AI v2.

Evaluates every device-owner-reported real photo stored under the strictly private (git-ignored)
`data_private/field_regressions/manifest.json` against the exact bundled ONNX assets under
`app/src/main/assets/models/`:
  - LiveStudent 256 W16 dual-head ONNX (or legacy FairScan + MobileCLIP2-S0 W16)
  - Clean-room Apache-2.0 MaskQuadExtractor (MEQ + IRLS Huber outer refit + asymmetric soft-IoU)
    for `positive_crop` cases, matching `MaskQuadExtractor.kt` / `QuadGeometry.kt` on Android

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
CAPTURE_THRESHOLDS = (0.50, 0.70, 0.80, 0.90)
MIN_AREA_RATIO = 0.02
BOUNDS_MARGIN_FRAC = 0.12
FN_PENALTY = 1.6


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
    bh, bw = bgr.shape[:2]
    interp = cv2.INTER_AREA if (bw > 256 or bh > 256) else cv2.INTER_LINEAR
    rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256), interpolation=interp), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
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


def _signed_area(pts: list[tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    s = 0.0
    n = len(pts)
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        s += a[0] * b[1] - b[0] * a[1]
    return 0.5 * s


def _polygon_area(pts: list[tuple[float, float]]) -> float:
    return abs(_signed_area(pts))


def _intersect_rays(
    p1: tuple[float, float],
    d1: tuple[float, float],
    p2: tuple[float, float],
    d2: tuple[float, float],
) -> tuple[float, float] | None:
    det = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(det) < 1e-9:
        return None
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / det
    return (p1[0] + t * d1[0], p1[1] + t * d1[1])


def _intersect_normal_lines(
    l1: tuple[float, float, float],
    l2: tuple[float, float, float],
) -> tuple[float, float] | None:
    det = l1[0] * l2[1] - l1[1] * l2[0]
    if abs(det) < 1e-9:
        return None
    x = (l1[2] * l2[1] - l2[2] * l1[1]) / det
    y = (l1[0] * l2[2] - l2[0] * l1[2]) / det
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y)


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


def _greedy_circumscribing_quad(hull_pts: list[tuple[float, float]]) -> list[tuple[float, float]] | None:
    if len(hull_pts) < 4:
        return None
    if len(hull_pts) == 4:
        return _order_quad_cw(hull_pts)
    verts = list(hull_pts)
    if _signed_area(verts) < 0.0:
        verts.reverse()

    while len(verts) > 4:
        m = len(verts)
        best_area = float("inf")
        best_idx = -1
        best_pt: tuple[float, float] | None = None
        for i in range(m):
            a = verts[(i - 1) % m]
            b = verts[i]
            c = verts[(i + 1) % m]
            d = verts[(i + 2) % m]
            d_prev = (b[0] - a[0], b[1] - a[1])
            d_next = (c[0] - d[0], c[1] - d[1])
            p_ext = _intersect_rays(a, d_prev, d, d_next)
            if p_ext is None:
                continue
            ex = c[0] - b[0]
            ey = c[1] - b[1]
            cross_out = ex * (p_ext[1] - b[1]) - ey * (p_ext[0] - b[0])
            if cross_out >= -1e-6:
                continue
            tri_area = 0.5 * abs(cross_out)
            if math.isfinite(tri_area) and tri_area < best_area:
                best_area = tri_area
                best_idx = i
                best_pt = p_ext
        if best_idx < 0 or best_pt is None:
            break
        nxt = (best_idx + 1) % len(verts)
        verts[best_idx] = best_pt
        verts.pop(nxt if nxt > best_idx else 0)
    return _order_quad_cw(verts) if len(verts) == 4 else None


def _oriented_normal_line(
    a: tuple[float, float],
    b: tuple[float, float],
    cx: float,
    cy: float,
) -> tuple[float, float, float]:
    ex = b[0] - a[0]
    ey = b[1] - a[1]
    length = max(1e-9, math.hypot(ex, ey))
    nx = -ey / length
    ny = ex / length
    d = nx * a[0] + ny * a[1]
    if nx * cx + ny * cy > d:
        nx, ny, d = -nx, -ny, -d
    return (nx, ny, d)


def _fit_huber_normal_line(
    pts: list[tuple[float, float]],
    seed: tuple[float, float, float],
    cx: float,
    cy: float,
    delta: float,
) -> tuple[float, float, float]:
    weights = [1.0] * len(pts)
    cur = seed
    for _ in range(3):
        w_sum = sum(weights)
        if w_sum <= 1e-9:
            return cur
        mx = sum(w * p[0] for w, p in zip(weights, pts)) / w_sum
        my = sum(w * p[1] for w, p in zip(weights, pts)) / w_sum
        xx = sum(w * (p[0] - mx) ** 2 for w, p in zip(weights, pts))
        xy = sum(w * (p[0] - mx) * (p[1] - my) for w, p in zip(weights, pts))
        yy = sum(w * (p[1] - my) ** 2 for w, p in zip(weights, pts))
        theta = 0.5 * math.atan2(2.0 * xy, xx - yy)
        nx = -math.sin(theta)
        ny = math.cos(theta)
        d = nx * mx + ny * my
        if nx * cx + ny * cy > d:
            nx, ny, d = -nx, -ny, -d
        cur = (nx, ny, d)
        weights = [
            1.0 if abs(cur[0] * p[0] + cur[1] * p[1] - cur[2]) <= delta else delta / abs(cur[0] * p[0] + cur[1] * p[1] - cur[2])
            for p in pts
        ]
    return cur


def _refit_quad_huber_outer(
    contour: np.ndarray,
    seed_cw: list[tuple[float, float]],
    border_w: int | None = None,
    border_h: int | None = None,
    huber_delta: float = 2.0,
    bow_trigger_ratio: float = 0.012,
) -> list[tuple[float, float]] | None:
    if len(contour) < 16 or len(seed_cw) != 4:
        return None
    ordered = _order_quad_cw(seed_cw)
    cx = sum(p[0] for p in ordered) / 4.0
    cy = sum(p[1] for p in ordered) / 4.0
    buckets: list[list[tuple[float, float]]] = [[], [], [], []]
    edge_lengths = [
        math.hypot(ordered[(i + 1) % 4][0] - ordered[i][0], ordered[(i + 1) % 4][1] - ordered[i][1])
        for i in range(4)
    ]

    for row in contour:
        px, py = float(row[0]), float(row[1])
        if border_w is not None and border_h is not None:
            if px <= 2.0 or px >= border_w - 3.0 or py <= 2.0 or py >= border_h - 3.0:
                continue
        best_edge = -1
        best_dist = float("inf")
        best_t = 0.0
        for i in range(4):
            a = ordered[i]
            b = ordered[(i + 1) % 4]
            dx = b[0] - a[0]
            dy = b[1] - a[1]
            len2 = dx * dx + dy * dy
            if len2 < 1e-6:
                continue
            t = ((px - a[0]) * dx + (py - a[1]) * dy) / len2
            tc = min(1.0, max(0.0, t))
            dist = math.hypot(px - (a[0] + tc * dx), py - (a[1] + tc * dy))
            if dist < best_dist:
                best_dist = dist
                best_edge = i
                best_t = t
        if best_edge >= 0 and 0.08 <= best_t <= 0.92:
            buckets[best_edge].append((px, py))

    lines: list[tuple[float, float, float]] = []
    for i in range(4):
        seed_line = _oriented_normal_line(ordered[i], ordered[(i + 1) % 4], cx, cy)
        pts = buckets[i]
        if len(pts) < 4:
            lines.append(seed_line)
        else:
            fitted = _fit_huber_normal_line(pts, seed_line, cx, cy, huber_delta)
            residuals = sorted(fitted[0] * p[0] + fitted[1] * p[1] - fitted[2] for p in pts)
            q96_idx = min(len(residuals) - 1, max(0, int((len(residuals) - 1) * 0.96)))
            q96 = residuals[q96_idx]
            if q96 > bow_trigger_ratio * max(1.0, edge_lengths[i]):
                lines.append((fitted[0], fitted[1], fitted[2] + q96))
            else:
                lines.append(fitted)

    corners: list[tuple[float, float]] = []
    for i in range(4):
        c = _intersect_normal_lines(lines[(i + 3) % 4], lines[i])
        if c is None:
            return None
        corners.append(c)
    return _order_quad_cw(corners) if _is_convex_quad(corners) else None


def _asymmetric_soft_iou(
    mask_bool: np.ndarray,
    probs_c: np.ndarray,
    min_area_ratio: float = MIN_AREA_RATIO,
    fn_penalty: float = FN_PENALTY,
) -> float:
    inside_cnt = int(mask_bool.sum())
    if inside_cnt == 0 or inside_cnt / float(mask_bool.size) < min_area_ratio:
        return 0.0
    tp = float(probs_c[mask_bool].sum())
    fp = float((1.0 - probs_c[mask_bool]).sum())
    fn = float(probs_c[~mask_bool].sum())
    denom = tp + fn_penalty * fn + fp
    return tp / denom if denom > 1e-6 else 0.0


def _biggest_contour(bin_u8: np.ndarray) -> np.ndarray | None:
    padded = cv2.copyMakeBorder(bin_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cnts, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    best = max(cnts, key=lambda c: abs(cv2.contourArea(c)))
    if len(best) == 0:
        return None
    return best.reshape(-1, 2).astype(np.float64) - 1.0


def _convex_hull_points(contour: np.ndarray) -> list[tuple[float, float]] | None:
    idx = cv2.convexHull(contour.astype(np.float32), returnPoints=False)
    if idx is None or len(idx) < 4:
        return None
    raw_hull = contour[idx.reshape(-1)].astype(np.float32)
    peri = cv2.arcLength(raw_hull, True)
    if peri <= 1e-6:
        return None
    simp = cv2.approxPolyDP(raw_hull, 0.004 * peri, True).reshape(-1, 2)
    pts = simp if len(simp) >= 4 else raw_hull.reshape(-1, 2)
    return [(float(p[0]), float(p[1])) for p in pts]


def _hull_approx_quad(hull: list[tuple[float, float]]) -> list[tuple[float, float]] | None:
    if len(hull) < 4:
        return None
    h2f = np.array(hull, dtype=np.float32).reshape(-1, 1, 2)
    peri = cv2.arcLength(h2f, True)
    if peri <= 1e-6:
        return None
    for eps in (0.015, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(h2f, eps * peri, True).reshape(-1, 2)
        if len(approx) == 4:
            return [(float(p[0]), float(p[1])) for p in approx]
    return None


def _clamp_near_bounds(
    pts: list[tuple[float, float]],
    mw: int,
    mh: int,
    margin_frac: float = BOUNDS_MARGIN_FRAC,
) -> list[tuple[float, float]] | None:
    mx = margin_frac * mw
    my = margin_frac * mh
    max_x = float(mw - 1)
    max_y = float(mh - 1)
    out: list[tuple[float, float]] = []
    for px, py in pts:
        if not (math.isfinite(px) and math.isfinite(py)):
            return None
        if px < -mx or px > mw + mx or py < -my or py > mh + my:
            return None
        out.append((min(max_x, max(0.0, px)), min(max_y, max(0.0, py))))
    return out


def _min_area_rect_clamped(contour: np.ndarray, mw: int, mh: int) -> list[tuple[float, float]] | None:
    if len(contour) < 3:
        return None
    rect = cv2.minAreaRect(contour.astype(np.float32))
    box = cv2.boxPoints(rect)
    max_x = float(mw - 1)
    max_y = float(mh - 1)
    return [(min(max_x, max(0.0, float(p[0]))), min(max_y, max(0.0, float(p[1])))) for p in box]


def _binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(inter) / float(union) if union > 0 else 0.0


def eval_vs_gt_mask(crop_report: dict[str, Any], gt_bool: np.ndarray) -> dict[str, float]:
    """Compare model probability mask (>0.5) and extracted quad polygon against a GT binary mask."""
    gh, gw = gt_bool.shape[:2]
    probs_c = crop_report.get("_probs_c")
    mask_gt_iou = 0.0
    if probs_c is not None:
        pred_full = cv2.resize(probs_c.astype(np.float32), (gw, gh), interpolation=cv2.INTER_LINEAR) > 0.5
        mask_gt_iou = _binary_iou(pred_full, gt_bool)
    quad_gt_iou = 0.0
    qn = crop_report.get("_quad_norm_exact") or crop_report.get("quad_norm")
    if qn and len(qn) == 4:
        poly = np.zeros((gh, gw), dtype=np.uint8)
        pts = np.round(np.array([[p[0] * gw, p[1] * gh] for p in qn])).astype(np.int32)
        cv2.fillPoly(poly, [pts], 1)
        quad_gt_iou = _binary_iou(poly > 0, gt_bool)
    return {
        "mask_gt_iou": round(mask_gt_iou, 4),
        "quad_gt_iou": round(quad_gt_iou, 4),
    }


def eval_mask_crop(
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
    probs_clean = np.where(np.isfinite(probs), probs, 0.0).astype(np.float64)
    if float(probs_clean.min()) < -0.01 or float(probs_clean.max()) > 1.01:
        probs_clean = 1.0 / (1.0 + np.exp(-np.clip(probs_clean, -30.0, 30.0)))
    probs_c = np.clip(probs_clean, 0.0, 1.0)

    prob_u8 = np.clip(np.round(probs_c * 255.0), 0, 255).astype(np.uint8)
    prob_smooth = cv2.GaussianBlur(prob_u8, (3, 3), 0)
    k_sz = 5 if mw >= 512 else 3
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    best_quad: list[tuple[float, float]] | None = None
    best_score = 0.0

    for thr in CAPTURE_THRESHOLDS:
        _, bin_u8 = cv2.threshold(prob_smooth, thr * 255.0, 255, cv2.THRESH_BINARY)
        cleaned = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, k_open)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)
        contour = _biggest_contour(cleaned)
        if contour is None:
            continue
        hull = _convex_hull_points(contour)
        if hull is None:
            continue

        candidates: list[list[tuple[float, float]]] = []
        meq = _greedy_circumscribing_quad(hull)
        if meq is not None:
            candidates.append(meq)
            refit = _refit_quad_huber_outer(contour, meq, border_w=mw, border_h=mh)
            if refit is not None:
                candidates.append(refit)
        seed = _hull_approx_quad(hull)
        if seed is not None:
            candidates.append(seed)
            refit = _refit_quad_huber_outer(contour, seed, border_w=mw, border_h=mh)
            if refit is not None:
                candidates.append(refit)

        for cand in candidates:
            clamped = _clamp_near_bounds(cand, mw, mh, BOUNDS_MARGIN_FRAC)
            if clamped is None:
                continue
            ordered = _order_quad_cw(clamped)
            if not _is_convex_quad(ordered):
                continue
            poly = np.zeros((mh, mw), dtype=np.uint8)
            cv2.fillPoly(poly, [np.round(ordered).astype(np.int32)], 1)
            score = _asymmetric_soft_iou(poly > 0, probs_c, MIN_AREA_RATIO, FN_PENALTY)
            if score > best_score:
                best_score = score
                best_quad = ordered

    if best_quad is None:
        _, bin_u8 = cv2.threshold(prob_smooth, 0.50 * 255.0, 255, cv2.THRESH_BINARY)
        cleaned = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, k_open)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)
        contour = _biggest_contour(cleaned)
        if contour is not None and len(contour) >= 3:
            best_quad = _min_area_rect_clamped(contour, mw, mh)

    if best_quad is None:
        return {"found": False, "convex": False, "mask_iou": 0.0, "soft_iou": 0.0, "_probs_c": probs_c}

    clamped_final = _clamp_near_bounds(best_quad, mw, mh, BOUNDS_MARGIN_FRAC)
    if clamped_final is None:
        return {"found": False, "convex": False, "mask_iou": 0.0, "soft_iou": 0.0, "_probs_c": probs_c}
    ordered_final = _order_quad_cw(clamped_final)
    if _polygon_area(ordered_final) < MIN_AREA_RATIO * float(mw * mh) or not _is_convex_quad(ordered_final):
        return {"found": False, "convex": False, "mask_iou": 0.0, "soft_iou": 0.0, "_probs_c": probs_c}

    poly = np.zeros((mh, mw), dtype=np.uint8)
    cv2.fillPoly(poly, [np.round(ordered_final).astype(np.int32)], 1)
    mask = poly > 0
    fg = probs_c > 0.5
    union = int(np.logical_or(mask, fg).sum())
    mask_iou = float(np.logical_and(mask, fg).sum()) / float(union) if union > 0 else 0.0
    return {
        "found": True,
        "convex": _is_convex_quad(ordered_final),
        "mask_iou": round(mask_iou, 4),
        "soft_iou": round(best_score, 4),
        "quad_norm": [[round(p[0] / mw, 3), round(p[1] / mh, 3)] for p in ordered_final],
        "_quad_norm_exact": [[(p[0] + 0.5) / mw, (p[1] + 0.5) / mh] for p in ordered_final],
        "_probs_c": probs_c,
    }


eval_fairscan_crop = eval_mask_crop


def dual_head_doc_score(
    sess: ort.InferenceSession,
    in_name: str,
    probs_out: str,
    doc_out: str,
    bgr: np.ndarray,
    img_size: int = 256,
) -> dict[str, Any]:
    bh, bw = bgr.shape[:2]
    interp = cv2.INTER_AREA if (bw > img_size or bh > img_size) else cv2.INTER_LINEAR
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=interp).astype(np.float32)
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
    s2_int8 = MODELS_DIR / "stage2_convnext_small_640_int8.onnx"
    s2_640 = MODELS_DIR / "stage2_convnext_small_640_w16.onnx"
    s2_512 = MODELS_DIR / "stage2_convnext_nano_512_w16.onnx"
    s2_path = s2_int8 if s2_int8.is_file() else (s2_640 if s2_640.is_file() else s2_512)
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
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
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
        gt_report: dict[str, Any] | None = None
        if case.get("kind") == "positive_crop":
            crop_report = eval_fairscan_crop(fs_sess, fs_in, fs_out, bgr, img_size=256)
            if not crop_report["found"] or not crop_report["convex"]:
                failures.append(f"invalid crop quad: { {k: v for k, v in crop_report.items() if k != '_probs_c'} }")
            min_iou = float(expect.get("min_mask_iou", 0.0))
            if crop_report["mask_iou"] < min_iou:
                failures.append(f"mask_iou={crop_report['mask_iou']:.4f} < min={min_iou:.4f}")
            if s2_sess is not None:
                s2_crop_report = eval_fairscan_crop(s2_sess, s2_in, s2_out, bgr, img_size=s2_size)
                if not s2_crop_report["found"] or not s2_crop_report["convex"]:
                    failures.append(f"stage2 invalid crop quad: { {k: v for k, v in s2_crop_report.items() if k != '_probs_c'} }")
                if s2_crop_report["mask_iou"] < min_iou:
                    failures.append(f"stage2 mask_iou={s2_crop_report['mask_iou']:.4f} < min={min_iou:.4f}")
            gt_rel = case.get("gt_mask")
            if gt_rel:
                gt_path = VAULT_DIR / gt_rel
                gt_u8 = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
                if gt_u8 is None:
                    failures.append(f"unreadable gt_mask: {gt_path}")
                else:
                    gt_bool = gt_u8 > 127
                    gt_report = {"live": eval_vs_gt_mask(crop_report, gt_bool)}
                    if s2_crop_report is not None:
                        gt_report["stage2"] = eval_vs_gt_mask(s2_crop_report, gt_bool)
                    min_gt = expect.get("min_gt_iou")
                    if min_gt is not None:
                        min_gt_f = float(min_gt)
                        if gt_report["live"]["mask_gt_iou"] < min_gt_f:
                            failures.append(f"live mask_gt_iou={gt_report['live']['mask_gt_iou']:.4f} < min={min_gt_f:.4f}")
                        if "stage2" in gt_report and gt_report["stage2"]["mask_gt_iou"] < min_gt_f:
                            failures.append(f"stage2 mask_gt_iou={gt_report['stage2']['mask_gt_iou']:.4f} < min={min_gt_f:.4f}")
            crop_report.pop("_probs_c", None)
            if s2_crop_report is not None:
                s2_crop_report.pop("_probs_c", None)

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
        if gt_report:
            gt_s = f" | gtIoU live={gt_report['live']['mask_gt_iou']:.4f}(q={gt_report['live']['quad_gt_iou']:.4f})"
            if "stage2" in gt_report:
                gt_s += f" s2={gt_report['stage2']['mask_gt_iou']:.4f}(q={gt_report['stage2']['quad_gt_iou']:.4f})"
            crop_str += gt_s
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
            "gt_iou_0deg": gt_report,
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
