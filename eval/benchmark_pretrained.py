#!/usr/bin/env python3
"""Benchmark ready-made pretrained document boundary models on local real corpora.

Compares:
  1. docaligner_lcnet100     (v1 baseline, Apache-2.0, 4.8 MB ONNX, 4-corner heatmap)
  2. fairscan_v12            (FairScan v1.2.0, GPLv3, 4.92 MB LiteRT TFLite, native resize)
  3. fairscan_v12_letterbox  (FairScan v1.2.0, GPLv3, aspect-preserving letterbox)
  4. deeplabv3_mbv3_docseg   (Local v1 scratch ONNX, 44.1 MB, 384x384 semantic seg)

Datasets (read-only local paths; private outputs go strictly to git-ignored eval_out/):
  - holdout42:    42 real owner photos (reports both all 42 and 37 clean excluding 5 SAM fanned-stack stems)
  - owner110:     116 real owner photos (Qwen3-VL pseudo-GT; lower-bound metric due to ~10% diag noise)
  - bookspread16: 16 manually annotated real book spreads (partial-sliver vs full-spread subsets)
  - Rotation invariance: lossless 0 / 90 / 180 / 270 deg on holdout42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

HOLDOUT42_SAM_REFEREE_ERR_STEMS = {
    "20261115_192445",
    "20261115_192352",
    "20261115_192356",
    "20261115_192455",
    "20261115_192351",
}

DEFAULT_PATHS = {
    "docaligner": Path(r"C:\Users\Kuzey\Desktop\DocScanAI\tooling\out\h4_models\m1c_detect.onnx"),
    "fairscan": Path(r"E:\DocScanAI-cache\v2_bench_models\fairscan_v1.2.0.tflite"),
    "fairscan_fp32_onnx": Path(r"E:\DocScanAI-cache\v2_bench_models\fairscan_v1.2.0_fp32.onnx"),
    "deeplab": Path(r"C:\Users\Kuzey\Desktop\DocScanAI\tooling\out\h4_scratch\deeplabv3_mbv3_docseg.onnx"),
    "holdout42_manifest": Path(r"C:\Users\Kuzey\Desktop\DocScanAI\app\src\androidTest\assets\holdout42\oracle_manifest.json"),
    "owner110_manifest": Path(r"C:\Users\Kuzey\Desktop\DocScanAI\app\src\androidTest\assets\owner110\oracle_manifest.json"),
    "bookspread16_manifest": Path(r"C:\Users\Kuzey\Desktop\DocScanAI\tooling\out\h32\gt_final.json"),
    "out_dir": Path(r"C:\Users\Kuzey\.gemini\antigravity\scratch\DocScanAI-v2\eval_out\pretrained_bench"),
}


# ---------------------------------------------------------------------------
# Geometry & Metrics Utilities
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def polygon_area(pts: np.ndarray) -> float:
    if pts is None or len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def order_quad_cw(pts: np.ndarray) -> np.ndarray:
    """Order 4 points deterministically as [TL, TR, BR, BL] (clockwise in image coords)."""
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = p.sum(axis=1)
    diff = np.diff(p, axis=1).reshape(-1)
    tl = p[np.argmin(s)]
    br = p[np.argmax(s)]
    tr = p[np.argmin(diff)]
    bl = p[np.argmax(diff)]
    ordered = np.array([tl, tr, br, bl], dtype=np.float64)
    # Fallback by polar angle if two vertices collapsed onto same index
    if len({tuple(np.round(pt, 3)) for pt in ordered}) < 4:
        c = p.mean(axis=0)
        angles = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
        p_sorted = p[np.argsort(angles)]
        tl_idx = int(np.argmin(p_sorted.sum(axis=1)))
        ordered = np.roll(p_sorted, -tl_idx, axis=0)
    return ordered


def is_valid_quad(pts: np.ndarray | None, w: int, h: int, min_area_ratio: float = 0.02) -> bool:
    if pts is None:
        return False
    p = np.asarray(pts, dtype=np.float64)
    if p.shape != (4, 2) or not np.all(np.isfinite(p)):
        return False
    area = polygon_area(p)
    if area < min_area_ratio * w * h:
        return False
    # Check convexity via consistent cross-product signs
    crosses = []
    for i in range(4):
        a = p[(i + 1) % 4] - p[i]
        b = p[(i + 2) % 4] - p[(i + 1) % 4]
        crosses.append(a[0] * b[1] - a[1] * b[0])
    pos = sum(1 for c in crosses if c > 1e-6)
    neg = sum(1 for c in crosses if c < -1e-6)
    return pos == 4 or neg == 4


def rasterize_poly(pts: np.ndarray, w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    arr = np.round(np.asarray(pts, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [arr], 1)
    return mask


def mask_iou(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    inter = int(np.count_nonzero(np.logical_and(a > 0, b > 0)))
    union = int(np.count_nonzero(np.logical_or(a > 0, b > 0)))
    return float(inter) / float(union) if union > 0 else 0.0


def quad_iou(pred_quad: np.ndarray | None, gt_quad: np.ndarray | None, w: int, h: int) -> float:
    if pred_quad is None or gt_quad is None:
        return 0.0
    pm = rasterize_poly(pred_quad, w, h)
    gm = rasterize_poly(gt_quad, w, h)
    return mask_iou(pm, gm)


def corner_error_pct_diag(pred_quad: np.ndarray | None, gt_quad: np.ndarray | None, w: int, h: int) -> float | None:
    if pred_quad is None or gt_quad is None:
        return None
    p = order_quad_cw(pred_quad)
    g = order_quad_cw(gt_quad)
    diag = max(1.0, math.hypot(w, h))
    # Try all 4 cyclic shifts to stay robust to 90/180/270 winding starts
    best = float("inf")
    for shift in range(4):
        ps = np.roll(p, shift, axis=0)
        err = float(np.mean(np.linalg.norm(ps - g, axis=1))) / diag * 100.0
        if err < best:
            best = err
    return best


def letterbox_rgb(rgb: np.ndarray, target_size: int, pad_value: int = 114) -> tuple[np.ndarray, float, int, int]:
    h, w = rgb.shape[:2]
    scale = min(target_size / w, target_size / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)
    canvas = np.full((target_size, target_size, 3), pad_value, dtype=np.uint8)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def unletterbox_probmap(prob: np.ndarray, scale: float, pad_x: int, pad_y: int, orig_w: int, orig_h: int) -> np.ndarray:
    crop_w = max(1, int(round(orig_w * scale)))
    crop_h = max(1, int(round(orig_h * scale)))
    crop = prob[pad_y:pad_y + crop_h, pad_x:pad_x + crop_w]
    if crop.size == 0:
        return cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(crop, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


def rotate_image(bgr: np.ndarray, deg: int) -> np.ndarray:
    if deg == 0:
        return bgr
    if deg == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported rotation: {deg}")


def inverse_rotate_points(pts: np.ndarray | None, deg: int, orig_w: int, orig_h: int) -> np.ndarray | None:
    """Map points predicted on a CW-rotated image back into canonical 0-deg (orig_w, orig_h) space."""
    if pts is None or deg == 0:
        return pts
    p = np.asarray(pts, dtype=np.float64)
    out = np.empty_like(p)
    if deg == 90:
        # CW 90: (x, y) -> (orig_h - 1 - y, x)  => inverse: x_orig = y_r, y_orig = orig_h - 1 - x_r
        out[:, 0] = p[:, 1]
        out[:, 1] = (orig_h - 1) - p[:, 0]
    elif deg == 180:
        out[:, 0] = (orig_w - 1) - p[:, 0]
        out[:, 1] = (orig_h - 1) - p[:, 1]
    elif deg == 270:
        # CW 270 (= CCW 90): (x, y) -> (y, orig_w - 1 - x) => inverse: x_orig = orig_w - 1 - y_r, y_orig = x_r
        out[:, 0] = (orig_w - 1) - p[:, 1]
        out[:, 1] = p[:, 0]
    else:
        raise ValueError(f"Unsupported rotation: {deg}")
    return out


# ---------------------------------------------------------------------------
# Faithful Python Port of FairScan Production Quad Extractor (GPLv3 reference)
# ---------------------------------------------------------------------------

def _normalize_angle(a: float) -> float:
    while a <= -math.pi:
        a += 2.0 * math.pi
    while a > math.pi:
        a -= 2.0 * math.pi
    return a


def _angle_diff(a: float, b: float) -> float:
    return abs(_normalize_angle(a - b))


def _angle_mean(a: float, b: float) -> float:
    return math.atan2(math.sin(a) + math.sin(b), math.cos(a) + math.cos(b))


def _compute_smoothed_angles(contour: np.ndarray, window: int = 5) -> np.ndarray:
    n = len(contour)
    p_prev = np.roll(contour, 1, axis=0)
    p_next = np.roll(contour, -1, axis=0)
    dx = p_next[:, 0] - p_prev[:, 0]
    dy = p_next[:, 1] - p_prev[:, 1]
    raw = np.arctan2(dy, dx)
    cos_a = np.cos(raw)
    sin_a = np.sin(raw)
    # Circular sliding window sum via convolution
    k = 2 * window + 1
    kernel = np.ones(k, dtype=np.float64)
    cos_pad = np.concatenate([cos_a[-window:], cos_a, cos_a[:window]])
    sin_pad = np.concatenate([sin_a[-window:], sin_a, sin_a[:window]])
    sx = np.convolve(cos_pad, kernel, mode="valid")
    sy = np.convolve(sin_pad, kernel, mode="valid")
    return np.arctan2(sy, sx)


def _find_best_start_index(angles: np.ndarray) -> int:
    next_a = np.roll(angles, -1)
    diffs = np.abs(np.arctan2(np.sin(angles - next_a), np.cos(angles - next_a)))
    return int((np.argmax(diffs) + 1) % len(angles))


def _fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cx, cy = float(points[:, 0].mean()), float(points[:, 1].mean())
    dx = points[:, 0] - cx
    dy = points[:, 1] - cy
    xx = float(np.dot(dx, dx))
    xy = float(np.dot(dx, dy))
    yy = float(np.dot(dy, dy))
    theta = 0.5 * math.atan2(2.0 * xy, xx - yy)
    return np.array([cx, cy], dtype=np.float64), np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)


def _intersect_lines(l1: tuple[np.ndarray, np.ndarray], l2: tuple[np.ndarray, np.ndarray]) -> np.ndarray | None:
    x1, y1 = l1[0]
    x2, y2 = x1 + l1[1][0], y1 + l1[1][1]
    x3, y3 = l2[0]
    x4, y4 = x3 + l2[1][0], y3 + l2[1][1]
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    det12 = x1 * y2 - y1 * x2
    det34 = x3 * y4 - y3 * x4
    px = (det12 * (x3 - x4) - (x1 - x2) * det34) / denom
    py = (det12 * (y3 - y4) - (y1 - y2) * det34) / denom
    return np.array([px, py], dtype=np.float64)


def find_quad_from_contour_orientation(
    contour: np.ndarray,
    smooth_window: int = 5,
    max_angle_var: float = math.radians(5.0),
    merge_angle: float = math.radians(7.0),
    min_side_length_ratio: float = 0.03,
) -> np.ndarray | None:
    n = len(contour)
    if n < 20:
        return None
    angles = _compute_smoothed_angles(contour, smooth_window)
    diffs = np.diff(contour, axis=0)
    perimeter = float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())
    if perimeter <= 1e-6:
        return None
    min_length = perimeter * min_side_length_ratio

    # Cumulative arc length for O(1) segment length queries
    edge_lens = np.hypot(
        np.roll(contour[:, 0], -1) - contour[:, 0],
        np.roll(contour[:, 1], -1) - contour[:, 1],
    )
    cum = np.concatenate([[0.0], np.cumsum(edge_lens)])

    def seg_len(s: int, e: int) -> float:
        if e >= s:
            return float(cum[e] - cum[s])
        return float((cum[n] - cum[s]) + cum[e])

    start_index = _find_best_start_index(angles)
    start = start_index
    ref_angle = float(angles[start_index])
    segments: list[tuple[int, int, float, float]] = []
    for steps in range(1, n + 1):
        idx = (start_index + steps) % n
        if steps < n and _angle_diff(float(angles[idx]), ref_angle) < max_angle_var:
            ref_angle = _angle_mean(ref_angle, float(angles[idx]))
        else:
            length = seg_len(start, idx)
            if length >= min_length:
                segments.append((start, idx, ref_angle, length))
            start = idx
            ref_angle = float(angles[idx])

    if not segments:
        return None

    # Merge adjacent similar segments
    if len(segments) > 4:
        merged: list[tuple[int, int, float, float]] = []
        cs, ce, ca, cl = segments[0]
        for ps, pe, pa, pl in segments[1:]:
            if _angle_diff(pa, ca) < merge_angle:
                ce = pe
                ca = _angle_mean(ca, pa)
                cl += pl
            else:
                merged.append((cs, ce, ca, cl))
                cs, ce, ca, cl = ps, pe, pa, pl
        merged.append((cs, ce, ca, cl))
        segments = merged

    # Select up to 4 dominant segments separated by >= 25 deg
    min_sep = math.radians(25.0)
    selected: list[tuple[int, int, float, float]] = []
    for seg in sorted(segments, key=lambda x: x[3], reverse=True):
        if all(_angle_diff(seg[2], s[2]) >= min_sep for s in selected):
            selected.append(seg)
            if len(selected) == 4:
                break

    if len(selected) != 4:
        return None
    selected.sort(key=lambda x: x[0])

    lines = []
    for s, e, _, _ in selected:
        pts = contour[s:e] if s < e else np.vstack([contour[s:], contour[:e]])
        if len(pts) < 2:
            return None
        lines.append(_fit_line(pts))

    corners = []
    for i in range(4):
        pt = _intersect_lines(lines[i], lines[(i + 1) % 4])
        if pt is None or not np.all(np.isfinite(pt)):
            return None
        corners.append(pt)
    return np.array(corners, dtype=np.float64)


def fairscan_min_area_rect(polygon: np.ndarray, img_w: int, img_h: int) -> np.ndarray | None:
    if len(polygon) < 3:
        return None
    pts = polygon.astype(np.float32).reshape(-1, 1, 2)
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect).astype(np.float64)
    box[:, 0] = np.clip(box[:, 0], 0.0, img_w - 1.0)
    box[:, 1] = np.clip(box[:, 1], 0.0, img_h - 1.0)
    return box


def _refine_mask(bin_u8: np.ndarray) -> np.ndarray:
    _, bw = cv2.threshold(bin_u8, 128, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k)
    return opened


def _biggest_contour(mat_u8: np.ndarray) -> np.ndarray | None:
    refined = _refine_mask(mat_u8)
    blurred = cv2.GaussianBlur(refined, (5, 5), 0.0)
    edges = cv2.Canny(blurred, 75.0, 200.0)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    best = max(contours, key=lambda c: abs(cv2.contourArea(c)))
    return best.reshape(-1, 2).astype(np.float64)


def _score_quad_against_probmap(quad_mask_space: np.ndarray, probmap: np.ndarray, min_area_ratio: float = 0.02) -> float:
    mh, mw = probmap.shape[:2]
    poly_mask = rasterize_poly(quad_mask_space, mw, mh).astype(np.float32)
    denom = float(poly_mask.sum())
    if denom <= 0.0:
        return 0.0
    area_ratio = denom / float(mh * mw)
    if area_ratio < min_area_ratio:
        return 0.0
    mean_prob = float((probmap * poly_mask).sum()) / denom
    return mean_prob * (0.7 + 0.3 * area_ratio)


def fairscan_detect_document_quad(
    probmap: np.ndarray,
    orig_w: int,
    orig_h: int,
    thresholds: tuple[float, ...] = (0.5, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95),
) -> np.ndarray | None:
    """Faithful port of FairScan's detectDocumentQuad(Mode.CAPTURE).

    Returns quad in original (orig_w, orig_h) pixel coordinates or None.
    """
    mh, mw = probmap.shape[:2]
    prob_u8 = np.clip(probmap * 255.0, 0.0, 255.0).astype(np.uint8)
    prob_smooth = cv2.GaussianBlur(prob_u8, (3, 3), 0.0)
    prob_f = probmap.astype(np.float32)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    scale_x = orig_w / float(mw)
    scale_y = orig_h / float(mh)

    best_quad: np.ndarray | None = None
    best_score = 0.0
    for thr in thresholds:
        _, bin_u8 = cv2.threshold(prob_smooth, thr * 255.0, 255, cv2.THRESH_BINARY)
        closed = cv2.morphologyEx(bin_u8, cv2.MORPH_CLOSE, k_close)
        contour = _biggest_contour(closed)
        if contour is None:
            continue
        scaled = contour.copy()
        scaled[:, 0] *= scale_x
        scaled[:, 1] *= scale_y
        q_orig = find_quad_from_contour_orientation(scaled)
        if q_orig is None:
            continue
        q_mask = q_orig.copy()
        q_mask[:, 0] /= scale_x
        q_mask[:, 1] /= scale_y
        # Keep FairScan's inside-image guard (with tiny 2px tolerance? No, exact per FairScan)
        if not (
            np.all(q_mask[:, 0] >= 0.0)
            and np.all(q_mask[:, 0] <= mw)
            and np.all(q_mask[:, 1] >= 0.0)
            and np.all(q_mask[:, 1] <= mh)
        ):
            continue
        score = _score_quad_against_probmap(q_mask, prob_f, min_area_ratio=0.02)
        if score > best_score:
            best_score = score
            best_quad = q_mask

    if best_quad is None:
        contour = _biggest_contour(prob_u8)
        if contour is not None and len(contour) >= 3:
            best_quad = fairscan_min_area_rect(contour, mw, mh)

    if best_quad is None or best_quad.shape != (4, 2):
        return None
    if not (
        np.all(best_quad[:, 0] >= 0.0)
        and np.all(best_quad[:, 0] <= mw)
        and np.all(best_quad[:, 1] >= 0.0)
        and np.all(best_quad[:, 1] <= mh)
    ):
        return None

    out = best_quad.copy()
    out[:, 0] *= scale_x
    out[:, 1] *= scale_y
    return order_quad_cw(out)


# ---------------------------------------------------------------------------
# Model Wrappers
# ---------------------------------------------------------------------------

class DocAlignerLCNet100:
    name = "docaligner_lcnet100"
    size_mb = 4.55
    license = "Apache-2.0"

    def __init__(self, path: Path) -> None:
        self.path = path
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.in_name = self.session.get_inputs()[0].name

    def predict(self, bgr: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        lb, scale, pad_x, pad_y = letterbox_rgb(rgb, 256, pad_value=114)
        inp = np.transpose(lb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        hm = self.session.run(None, {self.in_name: inp})[0][0]  # [4, 128, 128]
        corners = []
        confs = []
        for c in range(4):
            plane = hm[c]
            idx = int(np.argmax(plane))
            py, px = divmod(idx, 128)
            conf = float(plane[py, px])
            confs.append(conf)
            # 3x3 subpixel center of mass around peak
            y0, y1 = max(0, py - 1), min(128, py + 2)
            x0, x1 = max(0, px - 1), min(128, px + 2)
            patch = np.maximum(plane[y0:y1, x0:x1], 0.0)
            psum = float(patch.sum())
            if psum > 1e-8:
                ys, xs = np.mgrid[y0:y1, x0:x1]
                cx = float((patch * xs).sum() / psum)
                cy = float((patch * ys).sum() / psum)
            else:
                cx, cy = float(px), float(py)
            x256 = (cx + 0.5) * 2.0
            y256 = (cy + 0.5) * 2.0
            xo = float(np.clip((x256 - pad_x) / scale, 0.0, w - 1.0))
            yo = float(np.clip((y256 - pad_y) / scale, 0.0, h - 1.0))
            corners.append([xo, yo])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        quad = np.array(corners, dtype=np.float64)
        if min(confs) < 0.15 or not is_valid_quad(quad, w, h, 0.02):
            return None, None, dt_ms
        return order_quad_cw(quad), None, dt_ms


class FairScanTFLite:
    def __init__(self, path: Path, letterbox: bool = False) -> None:
        self.path = path
        self.letterbox = letterbox
        self.name = "fairscan_v12_letterbox" if letterbox else "fairscan_v12"
        self.size_mb = round(path.stat().st_size / (1024 * 1024), 2)
        self.license = "GPL-3.0"
        self.interp = Interpreter(model_path=str(path), num_threads=4)
        self.interp.allocate_tensors()
        self.in_det = self.interp.get_input_details()[0]
        self.out_det = self.interp.get_output_details()[0]

    def predict(self, bgr: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        if self.letterbox:
            lb, scale, pad_x, pad_y = letterbox_rgb(rgb, 256, pad_value=114)
            inp = (lb.astype(np.float32) - IMAGENET_MEAN) / IMAGENET_STD
        else:
            rz = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
            inp = (rz.astype(np.float32) - IMAGENET_MEAN) / IMAGENET_STD
            scale, pad_x, pad_y = 1.0, 0, 0

        self.interp.set_tensor(self.in_det["index"], inp[None, ...])
        self.interp.invoke()
        logits = self.interp.get_tensor(self.out_det["index"])[0, :, :, 0]
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

        if self.letterbox:
            # Un-letterbox into a mask matching original aspect (max edge 256) so quad extraction stays fast
            s_out = 256.0 / max(w, h)
            ow_m = max(16, int(round(w * s_out)))
            oh_m = max(16, int(round(h * s_out)))
            prob_for_quad = unletterbox_probmap(prob, scale, pad_x, pad_y, ow_m, oh_m)
        else:
            prob_for_quad = prob

        quad = fairscan_detect_document_quad(prob_for_quad, w, h)
        mask_full = cv2.resize(prob_for_quad, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return quad, mask_full.astype(np.uint8), dt_ms


class FairScanFP32ONNX:
    name = "fairscan_v12_fp32_onnx"
    license = "GPL-3.0"

    def __init__(self, path: Path) -> None:
        self.path = path
        self.size_mb = round(path.stat().st_size / (1024 * 1024), 2)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        self.in_name = self.session.get_inputs()[0].name
        self.out_name = self.session.get_outputs()[0].name

    def predict(self, bgr: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        rz = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
        inp = (rz.astype(np.float32) - IMAGENET_MEAN) / IMAGENET_STD
        inp = np.ascontiguousarray(np.transpose(inp, (2, 0, 1))[None, ...], dtype=np.float32)
        out = self.session.run([self.out_name], {self.in_name: inp})[0][0, 0]
        if float(out.min()) < 0.0 or float(out.max()) > 1.0:
            prob = 1.0 / (1.0 + np.exp(-np.clip(out, -40.0, 40.0)))
        else:
            prob = out.astype(np.float32, copy=False)
        quad = fairscan_detect_document_quad(prob, w, h)
        mask_full = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return quad, mask_full.astype(np.uint8), dt_ms


class DeepLabDocSegONNX:
    name = "deeplabv3_mbv3_docseg"
    license = "Local v1 scratch (unverified provenance)"

    def __init__(self, path: Path) -> None:
        self.path = path
        self.size_mb = round(path.stat().st_size / (1024 * 1024), 2)
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.in_name = self.session.get_inputs()[0].name

    def predict(self, bgr: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        rz = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_LINEAR)
        inp = (rz.astype(np.float32) - IMAGENET_MEAN) / IMAGENET_STD
        inp = np.transpose(inp, (2, 0, 1))[None, ...]
        logits = self.session.run(None, {self.in_name: inp})[0][0]  # [2, 384, 384]
        e = np.exp(logits - logits.max(axis=0, keepdims=True))
        prob_fg = (e[1] / e.sum(axis=0)).astype(np.float32)
        quad = fairscan_detect_document_quad(prob_fg, w, h)
        mask_full = cv2.resize(prob_fg, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return quad, mask_full.astype(np.uint8), dt_ms


# ---------------------------------------------------------------------------
# Dataset Loaders
# ---------------------------------------------------------------------------

def load_oracle_dataset(manifest_path: Path, filter_collapsed: bool = False) -> tuple[list[dict[str, Any]], int]:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = []
    excluded = 0
    for it in man["items"]:
        img_path = manifest_path.parent / it["image"]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            excluded += 1
            continue
        h, w = bgr.shape[:2]
        assert (w, h) == (it["width"], it["height"]), (
            f"Dimension mismatch for {img_path}: got {(w, h)}, expected {(it['width'], it['height'])}"
        )
        c = it["corners_px"]
        gt = order_quad_cw(np.array([c["tl"], c["tr"], c["br"], c["bl"]], dtype=np.float64))
        if filter_collapsed and not is_valid_quad(gt, w, h, 0.02):
            excluded += 1
            continue
        stem = Path(it["image"]).stem
        items.append({
            "id": stem,
            "path": img_path,
            "bgr": bgr,
            "w": w,
            "h": h,
            "gt_quad": gt,
            "sam_referee_err": stem in HOLDOUT42_SAM_REFEREE_ERR_STEMS,
        })
    return items, excluded


def spread_union_quad(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Convex hull -> 4-corner outer spread envelope (min-area quad covering both facing leaves)."""
    pts = np.vstack([q1, q2]).astype(np.float32)
    hull = cv2.convexHull(pts).reshape(-1, 2)
    # Approximate hull down to 4 vertices (fallback to minAreaRect if needed)
    peri = cv2.arcLength(hull.astype(np.float32).reshape(-1, 1, 2), True)
    for eps_frac in (0.01, 0.02, 0.03, 0.04, 0.06, 0.08):
        approx = cv2.approxPolyDP(hull.astype(np.float32).reshape(-1, 1, 2), eps_frac * peri, True)
        if len(approx) == 4:
            return order_quad_cw(approx.reshape(4, 2).astype(np.float64))
    rect = cv2.minAreaRect(hull.astype(np.float32).reshape(-1, 1, 2))
    return order_quad_cw(cv2.boxPoints(rect).astype(np.float64))


def load_bookspread16(manifest_path: Path) -> list[dict[str, Any]]:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = []
    for it in man["items"]:
        img_path = Path(it["local_path"])
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            print(f"WARN: missing bookspread image {img_path}")
            continue
        h, w = bgr.shape[:2]
        gt_target = np.asarray(it["gt_target_quad"], dtype=np.float64) * np.array([w, h])
        gt_target = order_quad_cw(gt_target)
        facing = None
        if it.get("facing_quad_visible") is not None:
            facing = order_quad_cw(np.asarray(it["facing_quad_visible"], dtype=np.float64) * np.array([w, h]))
        alt = None
        union_q = None
        if it.get("alt_quad_visible") is not None:
            alt = order_quad_cw(np.asarray(it["alt_quad_visible"], dtype=np.float64) * np.array([w, h]))
            union_q = spread_union_quad(gt_target, alt)
        scene = it.get("scene", "")
        is_partial = scene.startswith("real_partial_") or facing is not None
        is_full_spread = (scene == "real_spread_full") and (alt is not None)
        items.append({
            "id": f"bs_{it['pool_index']:02d}_{scene}",
            "pool_index": it["pool_index"],
            "title": it.get("title", ""),
            "scene": scene,
            "path": img_path,
            "bgr": bgr,
            "w": w,
            "h": h,
            "gt_quad": gt_target,
            "facing_quad": facing,
            "alt_quad": alt,
            "union_quad": union_q,
            "is_partial": is_partial,
            "is_full_spread": is_full_spread,
        })
    return items


# ---------------------------------------------------------------------------
# Aggregation & Contact Sheets
# ---------------------------------------------------------------------------

def summarize_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {"n": 0}
    ious = np.array([r["quad_iou"] for r in recs], dtype=np.float64)
    det_cnt = sum(1 for r in recs if r["detected"])
    errs = [r["corner_err_pct_diag"] for r in recs if r["corner_err_pct_diag"] is not None]
    lats = [r["latency_ms"] for r in recs]
    out = {
        "n": n,
        "detect_rate": round(det_cnt / n, 4),
        "median_iou": round(float(np.median(ious)), 4),
        "mean_iou": round(float(np.mean(ious)), 4),
        "pass_085": int(np.sum(ious >= 0.85)),
        "pass_085_pct": round(float(np.mean(ious >= 0.85)) * 100.0, 2),
        "pass_075": int(np.sum(ious >= 0.75)),
        "pass_075_pct": round(float(np.mean(ious >= 0.75)) * 100.0, 2),
        "median_corner_err_pct_diag": round(float(np.median(errs)), 3) if errs else None,
        "latency_ms_median": round(float(np.median(lats)), 2),
        "latency_ms_p95": round(float(np.percentile(lats, 95)), 2),
    }
    mask_ious = [r["mask_iou"] for r in recs if r["mask_iou"] is not None]
    if mask_ious:
        out["mask_median_iou"] = round(float(np.median(mask_ious)), 4)
        out["mask_mean_iou"] = round(float(np.mean(mask_ious)), 4)
    return out


def compare_vs_baseline(base_recs: list[dict[str, Any]], cand_recs: list[dict[str, Any]]) -> dict[str, Any]:
    bmap = {r["id"]: r for r in base_recs}
    improved = 0
    regressed = 0
    unchanged = 0
    deltas = []
    worst = []
    for r in cand_recs:
        br = bmap[r["id"]]
        d = r["quad_iou"] - br["quad_iou"]
        deltas.append(d)
        flip_fail = (br["quad_iou"] >= 0.85) and (r["quad_iou"] < 0.85)
        flip_pass = (br["quad_iou"] < 0.85) and (r["quad_iou"] >= 0.85)
        if flip_pass or d > 0.03:
            improved += 1
        elif flip_fail or d < -0.03:
            regressed += 1
            worst.append({
                "id": r["id"],
                "base_iou": round(br["quad_iou"], 3),
                "cand_iou": round(r["quad_iou"], 3),
                "delta": round(d, 3),
                "flip_fail": flip_fail,
            })
        else:
            unchanged += 1
    worst.sort(key=lambda x: x["delta"])
    return {
        "improved": improved,
        "unchanged": unchanged,
        "regressed": regressed,
        "median_delta": round(float(np.median(deltas)), 4) if deltas else 0.0,
        "regressions": worst,
    }


def draw_tile(
    item: dict[str, Any],
    preds: dict[str, dict[str, Any]],
    tile_w: int = 420,
    tile_h: int = 340,
    title_extra: str = "",
) -> np.ndarray:
    bgr = item["bgr"]
    h, w = bgr.shape[:2]
    pad_top = 46
    avail_h = tile_h - pad_top
    scale = min(tile_w / w, avail_h / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    ox = (tile_w - nw) // 2
    oy = pad_top + (avail_h - nh) // 2

    canvas = np.full((tile_h, tile_w, 3), 24, dtype=np.uint8)
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    def to_tile(q: np.ndarray) -> np.ndarray:
        t = q.copy()
        t[:, 0] = t[:, 0] * scale + ox
        t[:, 1] = t[:, 1] * scale + oy
        return np.round(t).astype(np.int32).reshape(-1, 1, 2)

    # GT green (or union dashed/cyan on full spread)
    cv2.polylines(canvas, [to_tile(item["gt_quad"])], True, (0, 230, 0), 2, cv2.LINE_AA)
    if item.get("union_quad") is not None:
        cv2.polylines(canvas, [to_tile(item["union_quad"])], True, (220, 255, 0), 2, cv2.LINE_AA)

    colors = {
        "docaligner_lcnet100": (0, 0, 255),        # Red
        "fairscan_v12": (255, 160, 0),             # Blue/Cyan (BGR)
        "fairscan_v12_fp32_onnx": (255, 0, 255),   # Magenta
        "deeplabv3_mbv3_docseg": (0, 140, 255),    # Orange
    }
    for mname, col in colors.items():
        rec = preds.get(mname)
        if rec and rec.get("pred_quad") is not None:
            cv2.polylines(canvas, [to_tile(np.asarray(rec["pred_quad"]))], True, col, 2, cv2.LINE_AA)

    da = preds.get("docaligner_lcnet100", {}).get("quad_iou", 0.0)
    fs = preds.get("fairscan_v12", {}).get("quad_iou", 0.0)
    fso = preds.get("fairscan_v12_fp32_onnx", {}).get("quad_iou", 0.0)
    dl = preds.get("deeplabv3_mbv3_docseg", {}).get("quad_iou", 0.0)
    tag = f"{item['id']} {title_extra}".strip()
    cv2.putText(canvas, tag[:42], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
    stats = f"DA={da:.2f} FS={fs:.2f} ONNX={fso:.2f} DL={dl:.2f}" if "fairscan_v12_fp32_onnx" in preds else f"DA={da:.2f}  FS={fs:.2f}  DL={dl:.2f}"
    cv2.putText(canvas, stats, (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 230, 255), 1, cv2.LINE_AA)
    return canvas


def build_contact_sheet(tiles: list[np.ndarray], cols: int = 4, header: str = "") -> np.ndarray:
    th, tw = tiles[0].shape[:2]
    rows = math.ceil(len(tiles) / cols)
    hdr_h = 34 if header else 0
    sheet = np.full((hdr_h + rows * th, cols * tw, 3), 16, dtype=np.uint8)
    if header:
        cv2.putText(sheet, header, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[hdr_h + r * th:hdr_h + (r + 1) * th, c * tw:(c + 1) * tw] = t
    return sheet


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def run_model_on_dataset(model: Any, items: list[dict[str, Any]], dataset_name: str, deg: int = 0) -> list[dict[str, Any]]:
    # Warm up once on first call per dataset/rotation zero
    if deg == 0 and items:
        _ = model.predict(items[0]["bgr"])
    recs = []
    for it in items:
        img = rotate_image(it["bgr"], deg)
        pred_rot, mask_rot, dt_ms = model.predict(img)
        pred_q = inverse_rotate_points(pred_rot, deg, it["w"], it["h"]) if pred_rot is not None else None
        gt_q = it["gt_quad"]
        q_iou = quad_iou(pred_q, gt_q, it["w"], it["h"]) if pred_q is not None else 0.0
        c_err = corner_error_pct_diag(pred_q, gt_q, it["w"], it["h"]) if pred_q is not None else None

        m_iou = None
        if mask_rot is not None and deg == 0:
            gm = rasterize_poly(gt_q, it["w"], it["h"])
            m_iou = round(mask_iou(mask_rot, gm), 4)

        rec: dict[str, Any] = {
            "dataset": dataset_name,
            "model": model.name,
            "rotation_deg": deg,
            "id": it["id"],
            "detected": pred_q is not None,
            "quad_iou": round(q_iou, 4),
            "mask_iou": m_iou,
            "corner_err_pct_diag": round(c_err, 3) if c_err is not None else None,
            "latency_ms": round(dt_ms, 2),
            "sam_referee_err": bool(it.get("sam_referee_err", False)),
            "pred_quad": pred_q.round(2).tolist() if pred_q is not None else None,
        }
        if dataset_name == "bookspread16":
            rec["scene"] = it["scene"]
            rec["is_partial"] = it["is_partial"]
            rec["is_full_spread"] = it["is_full_spread"]
            if it["is_full_spread"] and it["union_quad"] is not None:
                rec["union_quad_iou"] = round(quad_iou(pred_q, it["union_quad"], it["w"], it["h"]), 4) if pred_q is not None else 0.0
                rec["leaf_quad_iou"] = rec["quad_iou"]
                rec["alt_leaf_iou"] = round(quad_iou(pred_q, it["alt_quad"], it["w"], it["h"]), 4) if pred_q is not None else 0.0
        recs.append(rec)
    return recs


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark pretrained document boundary models.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PATHS["out_dir"])
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=["docaligner_lcnet100", "fairscan_v12", "fairscan_v12_letterbox", "fairscan_v12_fp32_onnx", "deeplabv3_mbv3_docseg"],
        help="Optional subset of models to benchmark.",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading datasets (IMREAD_IGNORE_ORIENTATION for oracle pixel parity)...")
    holdout42, h42_excl = load_oracle_dataset(DEFAULT_PATHS["holdout42_manifest"], filter_collapsed=False)
    owner110, o110_excl = load_oracle_dataset(DEFAULT_PATHS["owner110_manifest"], filter_collapsed=True)
    bookspread16 = load_bookspread16(DEFAULT_PATHS["bookspread16_manifest"])
    print(f"  holdout42: {len(holdout42)} loaded (37 clean excl. 5 SAM referee errors; excl={h42_excl})")
    print(f"  owner110:  {len(owner110)} valid loaded (collapsed/invalid oracle excl={o110_excl})")
    print(f"  bookspread16: {len(bookspread16)} loaded "
          f"(partial={sum(1 for x in bookspread16 if x['is_partial'])}, "
          f"full_spread={sum(1 for x in bookspread16 if x['is_full_spread'])})")

    model_factories = {
        "docaligner_lcnet100": lambda: DocAlignerLCNet100(DEFAULT_PATHS["docaligner"]),
        "fairscan_v12": lambda: FairScanTFLite(DEFAULT_PATHS["fairscan"], letterbox=False),
        "fairscan_v12_letterbox": lambda: FairScanTFLite(DEFAULT_PATHS["fairscan"], letterbox=True),
        "fairscan_v12_fp32_onnx": lambda: FairScanFP32ONNX(DEFAULT_PATHS["fairscan_fp32_onnx"]),
        "deeplabv3_mbv3_docseg": lambda: DeepLabDocSegONNX(DEFAULT_PATHS["deeplab"]),
    }
    selected = args.models or ["docaligner_lcnet100", "fairscan_v12", "fairscan_v12_fp32_onnx", "deeplabv3_mbv3_docseg"]
    models = [model_factories[name]() for name in selected]

    all_records: list[dict[str, Any]] = []
    by_ds_model: dict[str, dict[str, list[dict[str, Any]]]] = {
        "holdout42": {}, "owner110": {}, "bookspread16": {}
    }
    rot_results: dict[str, dict[str, Any]] = {}

    for m in models:
        print(f"\nRunning {m.name} ({m.size_mb} MB, {m.license})...")
        r_h42 = run_model_on_dataset(m, holdout42, "holdout42", 0)
        r_o110 = run_model_on_dataset(m, owner110, "owner110", 0)
        r_bs16 = run_model_on_dataset(m, bookspread16, "bookspread16", 0)
        by_ds_model["holdout42"][m.name] = r_h42
        by_ds_model["owner110"][m.name] = r_o110
        by_ds_model["bookspread16"][m.name] = r_bs16
        all_records.extend(r_h42 + r_o110 + r_bs16)

        h42_clean = [r for r in r_h42 if not r["sam_referee_err"]]
        print(f"  holdout42 (42): med={summarize_records(r_h42)['median_iou']:.3f} pass85={summarize_records(r_h42)['pass_085']}/42 lat={summarize_records(r_h42)['latency_ms_median']:.1f}ms")
        print(f"  holdout42 (37): med={summarize_records(h42_clean)['median_iou']:.3f} pass85={summarize_records(h42_clean)['pass_085']}/37")
        print(f"  owner110 ({len(r_o110)}): med={summarize_records(r_o110)['median_iou']:.3f} pass85={summarize_records(r_o110)['pass_085']}/{len(r_o110)}")

        # Rotation invariance on holdout42 (0/90/180/270)
        rot_map_all: dict[str, Any] = {}
        rot_map_clean: dict[str, Any] = {}
        for deg in (0, 90, 180, 270):
            rr = r_h42 if deg == 0 else run_model_on_dataset(m, holdout42, "holdout42", deg)
            if deg != 0:
                all_records.extend(rr)
            rr_clean = [r for r in rr if not r["sam_referee_err"]]
            rot_map_all[str(deg)] = summarize_records(rr)
            rot_map_clean[str(deg)] = summarize_records(rr_clean)
        p85_all = [rot_map_all[str(d)]["pass_085_pct"] for d in (0, 90, 180, 270)]
        p85_clean = [rot_map_clean[str(d)]["pass_085_pct"] for d in (0, 90, 180, 270)]
        rot_results[m.name] = {
            "all42": {
                **rot_map_all,
                "max_drop_pass85_pp": round(max(p85_all) - min(p85_all), 2),
            },
            "clean37": {
                **rot_map_clean,
                "max_drop_pass85_pp": round(max(p85_clean) - min(p85_clean), 2),
            },
        }
        print(f"  rotation 37 clean pass85%: {[rot_map_clean[str(d)]['pass_085_pct'] for d in (0, 90, 180, 270)]} drop={rot_results[m.name]['clean37']['max_drop_pass85_pp']}pp")

    # Build summary JSON
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": {
            "holdout42": "Bundled assets read with IMREAD_IGNORE_ORIENTATION. 5 SAM fanned-stack referee error stems excluded in clean37.",
            "owner110": f"Qwen3-VL pseudo-GT (~10% diag noise -> lower-bound metric). {o110_excl} collapsed/invalid oracle entries excluded.",
            "bookspread16": "Manual visual GT from h32/gt_final.json scaled to actual loaded thumbnail dimensions. Partial-sliver scored against gt_target_quad; full spreads scored against BOTH union_spread quad and single-leaf quad.",
            "fairscan_prob": "Applied sigmoid to raw logits output [1,256,256,1] before FairScan Mode.CAPTURE adaptive threshold quad extraction.",
        },
        "models": {
            m.name: {
                "path": str(m.path),
                "sha256": sha256_file(m.path),
                "bytes": m.path.stat().st_size,
                "size_mb": m.size_mb,
                "license": m.license,
            }
            for m in models
        },
        "results": {
            "holdout42_all42": {m.name: summarize_records(by_ds_model["holdout42"][m.name]) for m in models},
            "holdout42_clean37": {
                m.name: summarize_records([r for r in by_ds_model["holdout42"][m.name] if not r["sam_referee_err"]])
                for m in models
            },
            "owner110_valid": {m.name: summarize_records(by_ds_model["owner110"][m.name]) for m in models},
            "bookspread16_partial_sliver": {
                m.name: summarize_records([r for r in by_ds_model["bookspread16"][m.name] if r["is_partial"]])
                for m in models
            },
            "bookspread16_full_spread_union": {},
            "bookspread16_full_spread_single_leaf": {
                m.name: summarize_records([r for r in by_ds_model["bookspread16"][m.name] if r["is_full_spread"]])
                for m in models
            },
            "rotation_holdout42": rot_results,
        },
        "comparisons_vs_docaligner": {
            "holdout42_all42": {},
            "holdout42_clean37": {},
            "owner110_valid": {},
        },
        "comparisons_fp32_onnx_vs_tflite": {},
    }

    for m in models:
        full_recs = [r for r in by_ds_model["bookspread16"][m.name] if r["is_full_spread"]]
        if full_recs:
            u_ious = np.array([r["union_quad_iou"] for r in full_recs], dtype=np.float64)
            l_ious = np.array([max(r["leaf_quad_iou"], r["alt_leaf_iou"]) for r in full_recs], dtype=np.float64)
            summary["results"]["bookspread16_full_spread_union"][m.name] = {
                "n": len(full_recs),
                "union_median_iou": round(float(np.median(u_ious)), 4),
                "union_mean_iou": round(float(np.mean(u_ious)), 4),
                "union_pass_085": int(np.sum(u_ious >= 0.85)),
                "union_pass_075": int(np.sum(u_ious >= 0.75)),
                "best_single_leaf_median_iou": round(float(np.median(l_ious)), 4),
                "looks_like_union_count": int(np.sum(u_ious > l_ious)),
            }
        if m.name != "docaligner_lcnet100" and "docaligner_lcnet100" in by_ds_model["holdout42"]:
            summary["comparisons_vs_docaligner"]["holdout42_all42"][m.name] = compare_vs_baseline(
                by_ds_model["holdout42"]["docaligner_lcnet100"], by_ds_model["holdout42"][m.name]
            )
            summary["comparisons_vs_docaligner"]["holdout42_clean37"][m.name] = compare_vs_baseline(
                [r for r in by_ds_model["holdout42"]["docaligner_lcnet100"] if not r["sam_referee_err"]],
                [r for r in by_ds_model["holdout42"][m.name] if not r["sam_referee_err"]],
            )
            summary["comparisons_vs_docaligner"]["owner110_valid"][m.name] = compare_vs_baseline(
                by_ds_model["owner110"]["docaligner_lcnet100"], by_ds_model["owner110"][m.name]
            )

    if "fairscan_v12" in by_ds_model["holdout42"] and "fairscan_v12_fp32_onnx" in by_ds_model["holdout42"]:
        summary["comparisons_fp32_onnx_vs_tflite"] = {
            "holdout42_all42": compare_vs_baseline(
                by_ds_model["holdout42"]["fairscan_v12"], by_ds_model["holdout42"]["fairscan_v12_fp32_onnx"]
            ),
            "holdout42_clean37": compare_vs_baseline(
                [r for r in by_ds_model["holdout42"]["fairscan_v12"] if not r["sam_referee_err"]],
                [r for r in by_ds_model["holdout42"]["fairscan_v12_fp32_onnx"] if not r["sam_referee_err"]],
            ),
            "owner110_valid": compare_vs_baseline(
                by_ds_model["owner110"]["fairscan_v12"], by_ds_model["owner110"]["fairscan_v12_fp32_onnx"]
            ),
            "bookspread16_partial_sliver": compare_vs_baseline(
                [r for r in by_ds_model["bookspread16"]["fairscan_v12"] if r["is_partial"]],
                [r for r in by_ds_model["bookspread16"]["fairscan_v12_fp32_onnx"] if r["is_partial"]],
            ),
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "per_photo.jsonl").open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    # Contact Sheet 1 & 2 (generated when baseline + fairscan_v12 are present)
    if "docaligner_lcnet100" in by_ds_model["holdout42"] and "fairscan_v12" in by_ds_model["holdout42"]:
        da_h42 = {r["id"]: r for r in by_ds_model["holdout42"]["docaligner_lcnet100"]}
        fs_h42 = {r["id"]: r for r in by_ds_model["holdout42"]["fairscan_v12"]}
        fso_h42 = {r["id"]: r for r in by_ds_model["holdout42"]["fairscan_v12_fp32_onnx"]} if "fairscan_v12_fp32_onnx" in by_ds_model["holdout42"] else {}
        dl_h42 = {r["id"]: r for r in by_ds_model["holdout42"]["deeplabv3_mbv3_docseg"]} if "deeplabv3_mbv3_docseg" in by_ds_model["holdout42"] else {}

        gains_sorted = sorted(holdout42, key=lambda it: fs_h42[it["id"]]["quad_iou"] - da_h42[it["id"]]["quad_iou"], reverse=True)
        top_gains = gains_sorted[:8]
        gain_ids = {it["id"] for it in top_gains}
        worst_pool = [it for it in holdout42 if it["id"] not in gain_ids]
        worst_sorted = sorted(worst_pool, key=lambda it: (fs_h42[it["id"]]["quad_iou"], fs_h42[it["id"]]["quad_iou"] - da_h42[it["id"]]["quad_iou"]))
        top_worst = worst_sorted[:8]

        def pack_preds(iid: str, da_m: dict, fs_m: dict, fso_m: dict, dl_m: dict) -> dict[str, dict[str, Any]]:
            p = {"docaligner_lcnet100": da_m[iid], "fairscan_v12": fs_m[iid]}
            if iid in fso_m:
                p["fairscan_v12_fp32_onnx"] = fso_m[iid]
            if iid in dl_m:
                p["deeplabv3_mbv3_docseg"] = dl_m[iid]
            return p

        h42_tiles = []
        for it in top_gains:
            d = fs_h42[it["id"]]["quad_iou"] - da_h42[it["id"]]["quad_iou"]
            tag = f"GAIN {d:+.2f}" + (" [REF]" if it["sam_referee_err"] else "")
            h42_tiles.append(draw_tile(it, pack_preds(it["id"], da_h42, fs_h42, fso_h42, dl_h42), title_extra=tag))
        for it in top_worst:
            d = fs_h42[it["id"]]["quad_iou"] - da_h42[it["id"]]["quad_iou"]
            tag = f"FAIL {d:+.2f}" + (" [REF]" if it["sam_referee_err"] else "")
            h42_tiles.append(draw_tile(it, pack_preds(it["id"], da_h42, fs_h42, fso_h42, dl_h42), title_extra=tag))
        sheet_h42 = build_contact_sheet(
            h42_tiles,
            cols=4,
            header="holdout42: Top 8 Gains (rows 1-2) + 8 Worst (rows 3-4) | GT=Green DA=Red FS=Cyan ONNX=Magenta DL=Orange",
        )
        cv2.imwrite(str(out_dir / "contact_holdout42_top_gains_and_losses.jpg"), sheet_h42, [cv2.IMWRITE_JPEG_QUALITY, 90])

        da_bs = {r["id"]: r for r in by_ds_model["bookspread16"]["docaligner_lcnet100"]}
        fs_bs = {r["id"]: r for r in by_ds_model["bookspread16"]["fairscan_v12"]}
        fso_bs = {r["id"]: r for r in by_ds_model["bookspread16"]["fairscan_v12_fp32_onnx"]} if "fairscan_v12_fp32_onnx" in by_ds_model["bookspread16"] else {}
        dl_bs = {r["id"]: r for r in by_ds_model["bookspread16"]["deeplabv3_mbv3_docseg"]} if "deeplabv3_mbv3_docseg" in by_ds_model["bookspread16"] else {}
        bs_tiles = []
        for it in bookspread16:
            extra = ""
            if it["is_full_spread"]:
                u = fs_bs[it["id"]].get("union_quad_iou", 0.0)
                extra = f"[U={u:.2f}]"
            elif it["is_partial"]:
                extra = "[SLV]"
            bs_tiles.append(draw_tile(it, pack_preds(it["id"], da_bs, fs_bs, fso_bs, dl_bs), title_extra=extra))
        sheet_bs = build_contact_sheet(
            bs_tiles,
            cols=4,
            header="bookspread16 | GT=Green Union=Yellow DA=Red FS=Cyan ONNX=Magenta DL=Orange",
        )
        cv2.imwrite(str(out_dir / "contact_bookspread16.jpg"), sheet_bs, [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"\nSaved benchmark artifacts to {out_dir}")
    print("\n=== QUICK SUMMARY ===")
    for key in ("holdout42_clean37", "holdout42_all42", "owner110_valid", "bookspread16_partial_sliver"):
        print(f"\n[{key}]")
        for mname, s in summary["results"][key].items():
            print(f"  {mname:24s} n={s['n']:3d} det={s['detect_rate']*100:5.1f}% med={s['median_iou']:.3f} mean={s['mean_iou']:.3f} p85={s['pass_085']:3d} ({s['pass_085_pct']:5.1f}%) p75={s['pass_075']:3d} lat={s['latency_ms_median']:5.1f}ms")
    print("\n[bookspread16_full_spread_union]")
    for mname, s in summary["results"]["bookspread16_full_spread_union"].items():
        print(f"  {mname:24s} n={s['n']:2d} union_med={s['union_median_iou']:.3f} p85={s['union_pass_085']} leaf_med={s['best_single_leaf_median_iou']:.3f} union_like={s['looks_like_union_count']}/{s['n']}")


if __name__ == "__main__":
    main()
