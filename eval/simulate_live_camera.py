#!/usr/bin/env python3
"""
Real-life handheld camera video simulator for DocScan AI v2.

Synthesizes a 24 FPS portrait (720x960) handheld scanning video from 6 real-world scenes
(2 negatives + 4 hard positives including curved spine, white desk shadow, dark glossy cover,
and open spiral spread) and runs the exact Android v2 pipeline frame-by-frame:
  - 24x24 luma Content-MAD motion gate (MOTION_SKIP_MAD = 0.045)
  - Bundled `live_student_256_w16.onnx` (`probs` + `doc_prob`, CPU 4T)
  - Dual-head gate (`LIVE >= 0.45`, `AUTO >= 0.55`, area >= 0.02, maskScore >= 0.72)
  - Clean-room convex-hull / quad extractor + exponential corner smoother
  - Stability lock (8 consecutive auto-eligible frames, max corner drift < 12 px) -> Auto-Capture
  - On Auto-Capture: `stage2_convnext_small_640_w16.onnx` -> perspective warp -> Magic Color v2

Outputs under git-ignored `eval_out/live_sim/`:
  - `sim_viewfinder.mp4`
  - `dashboard.jpg`
  - `summary.json`
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from eval.benchmark_enhancer_v2 import enhance_v2_magic_color

LIVE_ONNX = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "live_student_256_w16.onnx"
STAGE2_ONNX = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "stage2_convnext_small_640_w16.onnx"
OUT_DIR = REPO_ROOT / "eval_out" / "live_sim"

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

# Exact Android constants from FrameAnalyzer.kt
SIG_EDGE = 24
MOTION_SKIP_MAD = 0.045
LIVE_DOC_PROB_THRESHOLD = 0.45
AUTO_DOC_PROB_THRESHOLD = 0.55
DOC_GATE_MASK_AUTO_MIN = 0.72
MIN_AREA_RATIO = 0.02
STABILITY_FRAMES = 8
STABILITY_MAX_DRIFT_PX = 12.0

VIEW_W, VIEW_H = 720, 960
FPS = 24
FRAMES_PER_SCENE = 48

SCENES = [
    ("NEG_open_wardrobe", False, REPO_ROOT / "data_private/field_regressions/negatives/20261222_open_wardrobe.jpg"),
    ("NEG_sock_on_desk", False, REPO_ROOT / "data_private/field_regressions/negatives/20261222_sock_on_desk.jpg"),
    ("POS_page57_curved", True, REPO_ROOT / "data_private/field_regressions/positives/20261222_page57_curved_spine.jpg"),
    ("POS_spread_white_desk", True, REPO_ROOT / "data_private/field_regressions/positives/20261226_spread_white_desk_shadow.jpg"),
    ("POS_dark_glossy_cover", True, Path(r"C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner\20261115_192445.jpg")),
    ("POS_spiral_spread", True, Path(r"C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner\20261024_185456.jpg")),
]


def make_session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def run_seg(sess: ort.InferenceSession, size: int, bgr: np.ndarray) -> tuple[np.ndarray, float | None, float]:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    inp = np.ascontiguousarray(np.transpose((resized - IMAGENET_MEAN) / IMAGENET_STD, (2, 0, 1))[None, ...], dtype=np.float32)
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    t0 = time.perf_counter()
    outs = sess.run(out_names, {in_name: inp})
    dt_ms = (time.perf_counter() - t0) * 1000.0
    probs = np.clip(np.asarray(outs[0][0, 0], dtype=np.float32), 0.0, 1.0)
    doc_prob = float(np.clip(np.asarray(outs[1]).reshape(-1)[0], 0.0, 1.0)) if len(outs) > 1 else None
    return probs, doc_prob, dt_ms


def frame_sig(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (SIG_EDGE, SIG_EDGE), interpolation=cv2.INTER_AREA).astype(np.float32)


def sig_mad(a: np.ndarray | None, b: np.ndarray) -> float:
    if a is None:
        return 0.0
    return float(np.mean(np.abs(a - b)) / 255.0)


def order_quad_cw(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def extract_quad_from_probs(probs: np.ndarray, orig_w: int, orig_h: int) -> tuple[np.ndarray | None, float]:
    mh, mw = probs.shape
    mask = (probs >= 0.5).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area / float(mw * mh) < MIN_AREA_RATIO:
        return None, 0.0
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps_frac in (0.02, 0.03, 0.04, 0.06, 0.08):
        approx = cv2.approxPolyDP(hull, eps_frac * peri, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        rect = cv2.minAreaRect(hull)
        quad = cv2.boxPoints(rect).astype(np.float32)
    quad = order_quad_cw(quad)
    poly_mask = np.zeros((mh, mw), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [np.round(quad).astype(np.int32)], 1)
    inside = probs[poly_mask > 0]
    mask_score = float(inside.mean()) if inside.size > 0 else 0.0
    quad[:, 0] = np.clip(quad[:, 0] * (orig_w / float(mw)), 0, orig_w - 1)
    quad[:, 1] = np.clip(quad[:, 1] * (orig_h / float(mh)), 0, orig_h - 1)
    return quad, mask_score


def warp_quad(bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = quad
    w_top = np.linalg.norm(tr - tl)
    w_bot = np.linalg.norm(br - bl)
    h_left = np.linalg.norm(bl - tl)
    h_right = np.linalg.norm(br - tr)
    out_w = max(200, int(round(max(w_top, w_bot))))
    out_h = max(200, int(round(max(h_left, h_right))))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(bgr, M, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def render_handheld_frame(src: np.ndarray, frame_idx: int, total: int) -> np.ndarray:
    """Fit source cleanly onto 720x960 canvas with realistic handheld entry pan, settle & micro-tremor."""
    h, w = src.shape[:2]
    pad_scale = 1.18
    sc = max(VIEW_W / w, VIEW_H / h) * pad_scale
    nw, nh = int(round(w * sc)), int(round(h * sc))
    canvas = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)

    t = frame_idx / max(1, total - 1)
    if frame_idx < 10:
        # Fast entry pan (triggers Content-MAD motion skip)
        p = frame_idx / 10.0
        tx = (1.0 - p) * (nw - VIEW_W) * 0.45
        ty = (1.0 - p) * (nh - VIEW_H) * 0.35
        ang = (1.0 - p) * 6.5
        zoom = 0.96 + 0.04 * p
    else:
        # Smooth handheld hold with tiny natural tremor
        tx = math.sin(frame_idx * 0.31) * 4.0
        ty = math.cos(frame_idx * 0.27) * 3.0
        ang = math.sin(frame_idx * 0.19) * 0.6
        zoom = 1.0 + math.sin(t * math.pi) * 0.015

    cx, cy = nw * 0.5 + tx, nh * 0.5 + ty
    M = cv2.getRotationMatrix2D((cx, cy), ang, zoom)
    M[0, 2] += VIEW_W * 0.5 - cx
    M[1, 2] += VIEW_H * 0.5 - cy
    frame = cv2.warpAffine(canvas, M, (VIEW_W, VIEW_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if frame_idx < 6:
        frame = cv2.GaussianBlur(frame, (5, 5), 1.4)
    return frame


def draw_hud(
    frame: np.ndarray,
    scene_name: str,
    is_pos: bool,
    mad: float,
    motion_skip: bool,
    doc_prob: float,
    mask_score: float,
    live_ok: bool,
    auto_ok: bool,
    stable_cnt: int,
    lat_ms: float,
    quad: np.ndarray | None,
    flash: bool,
) -> np.ndarray:
    out = frame.copy()
    if quad is not None:
        color = (0, 230, 120) if auto_ok else (0, 210, 255)
        overlay = out.copy()
        cv2.fillPoly(overlay, [np.round(quad).astype(np.int32)], color)
        cv2.addWeighted(overlay, 0.18, out, 0.82, 0.0, out)
        cv2.polylines(out, [np.round(quad).astype(np.int32)], True, color, 4, cv2.LINE_AA)
        for pt in quad:
            cv2.circle(out, (int(pt[0]), int(pt[1])), 8, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, (int(pt[0]), int(pt[1])), 8, color, 2, cv2.LINE_AA)

    # Top HUD bar
    hud = out.copy()
    cv2.rectangle(hud, (0, 0), (VIEW_W, 108), (16, 18, 24), -1)
    cv2.addWeighted(hud, 0.72, out, 0.28, 0.0, out)

    tag_col = (120, 230, 160) if is_pos else (110, 140, 255)
    cv2.putText(out, scene_name, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.78, tag_col, 2, cv2.LINE_AA)
    state = "MOTION SKIP" if motion_skip else ("AUTO-LOCK" if auto_ok else ("LIVE OK" if live_ok else "REJECT"))
    state_col = (0, 200, 255) if motion_skip else ((0, 240, 120) if auto_ok else ((0, 210, 255) if live_ok else (120, 120, 255)))
    cv2.putText(out, f"{state}  lock={stable_cnt}/{STABILITY_FRAMES}  {lat_ms:.1f}ms", (18, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.62, state_col, 2, cv2.LINE_AA)

    # doc_prob bar
    cv2.putText(out, f"doc={doc_prob:.3f}  mask={mask_score:.2f}  MAD={mad:.3f}", (18, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 235, 235), 1, cv2.LINE_AA)
    bar_x, bar_y, bar_w, bar_h = 460, 74, 240, 18
    cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (65, 65, 75), -1)
    fill_w = int(round(bar_w * np.clip(doc_prob, 0.0, 1.0)))
    cv2.rectangle(out, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), state_col, -1)
    thr_x = bar_x + int(round(bar_w * LIVE_DOC_PROB_THRESHOLD))
    cv2.line(out, (thr_x, bar_y - 3), (thr_x, bar_y + bar_h + 3), (255, 255, 255), 2)

    if flash:
        white = np.full_like(out, 255)
        cv2.addWeighted(white, 0.55, out, 0.45, 0.0, out)
        cv2.putText(out, "CAPTURED!", (220, VIEW_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 180, 90), 5, cv2.LINE_AA)
    return out


def fit_tile(img: np.ndarray, tw: int, th: int, title: str) -> np.ndarray:
    tile = np.full((th, tw, 3), 24, dtype=np.uint8)
    h, w = img.shape[:2]
    sc = min((tw - 16) / max(1, w), (th - 44) / max(1, h))
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = (tw - nw) // 2
    y0 = 36 + (th - 40 - nh) // 2
    tile[y0:y0 + nh, x0:x0 + nw] = resized
    cv2.putText(tile, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
    return tile


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    live_sess = make_session(LIVE_ONNX)
    s2_sess = make_session(STAGE2_ONNX) if STAGE2_ONNX.is_file() else None

    video_path = OUT_DIR / "sim_viewfinder.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (VIEW_W, VIEW_H))

    summary_scenes: list[dict[str, Any]] = []
    all_live_lats: list[float] = []
    dashboard_rows: list[np.ndarray] = []

    print("=== DocScan AI v2 Handheld Live Camera Simulator ===")
    for name, is_pos, img_path in SCENES:
        src = cv2.imread(str(img_path))
        if src is None:
            print(f"SKIP missing {img_path}")
            continue
        prev_sig = None
        smooth_quad = None
        stable_cnt = 0
        captured_at: int | None = None
        live_accepts = 0
        auto_accepts = 0
        motion_skips = 0
        drifts: list[float] = []
        scene_docs: list[float] = []
        raw_crop = None
        enh_crop = None
        capture_frame = None

        for i in range(FRAMES_PER_SCENE):
            frame = render_handheld_frame(src, i, FRAMES_PER_SCENE)
            sig = frame_sig(frame)
            mad = sig_mad(prev_sig, sig)
            prev_sig = sig
            motion_skip = mad > MOTION_SKIP_MAD

            doc_prob = 0.0
            mask_score = 0.0
            live_ok = False
            auto_ok = False
            lat_ms = 0.0
            shown_quad = None

            if motion_skip:
                motion_skips += 1
                smooth_quad = None
                stable_cnt = 0
            else:
                probs, dp, lat_ms = run_seg(live_sess, 256, frame)
                all_live_lats.append(lat_ms)
                doc_prob = dp if dp is not None else 0.0
                scene_docs.append(doc_prob)
                quad, mask_score = extract_quad_from_probs(probs, VIEW_W, VIEW_H)
                if quad is not None and doc_prob >= LIVE_DOC_PROB_THRESHOLD:
                    live_ok = True
                    live_accepts += 1
                    auto_ok = doc_prob >= AUTO_DOC_PROB_THRESHOLD and mask_score >= DOC_GATE_MASK_AUTO_MIN
                    if auto_ok:
                        auto_accepts += 1
                    if smooth_quad is None:
                        smooth_quad = quad.copy()
                        drift = 0.0
                    else:
                        drift = float(np.linalg.norm(quad - smooth_quad, axis=1).max())
                        drifts.append(drift)
                        smooth_quad = 0.65 * smooth_quad + 0.35 * quad
                    shown_quad = smooth_quad
                    if auto_ok and drift < STABILITY_MAX_DRIFT_PX and captured_at is None:
                        stable_cnt += 1
                    elif not auto_ok:
                        stable_cnt = 0
                else:
                    smooth_quad = None
                    stable_cnt = 0

            flash = False
            if captured_at is None and stable_cnt >= STABILITY_FRAMES and shown_quad is not None:
                captured_at = i
                flash = True
                capture_frame = frame.copy()
                cap_quad = shown_quad
                if s2_sess is not None:
                    p_s2, _, _ = run_seg(s2_sess, 640, frame)
                    q_s2, _ = extract_quad_from_probs(p_s2, VIEW_W, VIEW_H)
                    if q_s2 is not None:
                        cap_quad = q_s2
                raw_crop = warp_quad(frame, cap_quad)
                enh_crop, _, _ = enhance_v2_magic_color(raw_crop)

            hud = draw_hud(
                frame, name, is_pos, mad, motion_skip, doc_prob, mask_score,
                live_ok, auto_ok, stable_cnt, lat_ms, shown_quad, flash or (captured_at is not None and i - captured_at < 3),
            )
            writer.write(hud)

        med_doc = round(float(np.median(scene_docs)), 4) if scene_docs else 0.0
        max_doc = round(float(np.max(scene_docs)), 4) if scene_docs else 0.0
        med_drift = round(float(np.median(drifts)), 2) if drifts else 0.0
        row = {
            "scene": name,
            "is_positive": is_pos,
            "frames": FRAMES_PER_SCENE,
            "motion_skips": motion_skips,
            "live_accepts": live_accepts,
            "auto_accepts": auto_accepts,
            "captured_at_frame": captured_at,
            "med_doc_prob": med_doc,
            "max_doc_prob": max_doc,
            "med_corner_drift_px": med_drift,
        }
        summary_scenes.append(row)
        status = "PASS" if ((not is_pos and captured_at is None and live_accepts == 0) or (is_pos and captured_at is not None)) else "WARN"
        print(f"[{status}] {name:24s} | skips={motion_skips:2d} live={live_accepts:2d} auto={auto_accepts:2d} cap={str(captured_at):>4s} | medDoc={med_doc:.3f} maxDoc={max_doc:.3f} drift={med_drift:.1f}px")

        if is_pos:
            if raw_crop is not None and enh_crop is not None and capture_frame is not None:
                t1 = fit_tile(capture_frame, 360, 320, f"{name} (frame {captured_at})")
                t2 = fit_tile(raw_crop, 360, 320, "Stage-2 640 Warp (raw)")
                t3 = fit_tile(enh_crop, 360, 320, "Magic Color v2 (enhanced)")
                dashboard_rows.append(np.hstack([t1, t2, t3]))
            else:
                sample = render_handheld_frame(src, FRAMES_PER_SCENE - 1, FRAMES_PER_SCENE)
                t1 = fit_tile(sample, 360, 320, f"{name} (NO LOCK, medDoc={med_doc:.3f})")
                blank = np.full((320, 720, 3), 24, dtype=np.uint8)
                cv2.putText(blank, "No auto-capture lock reached", (180, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (140, 140, 220), 2, cv2.LINE_AA)
                dashboard_rows.append(np.hstack([t1, blank]))

    writer.release()
    if dashboard_rows:
        cv2.imwrite(str(OUT_DIR / "dashboard.jpg"), np.vstack(dashboard_rows), [cv2.IMWRITE_JPEG_QUALITY, 92])

    summary = {
        "live_model": LIVE_ONNX.name,
        "fps": FPS,
        "live_median_ms": round(float(np.median(all_live_lats)), 2) if all_live_lats else 0.0,
        "live_p95_ms": round(float(np.percentile(all_live_lats, 95)), 2) if all_live_lats else 0.0,
        "neg_false_captures": sum(1 for s in summary_scenes if not s["is_positive"] and s["captured_at_frame"] is not None),
        "neg_false_live_accepts": sum(s["live_accepts"] for s in summary_scenes if not s["is_positive"]),
        "pos_captured": sum(1 for s in summary_scenes if s["is_positive"] and s["captured_at_frame"] is not None),
        "pos_total": sum(1 for s in summary_scenes if s["is_positive"]),
        "scenes": summary_scenes,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nLive CPU 4T: median={summary['live_median_ms']} ms | p95={summary['live_p95_ms']} ms")
    print(f"Neg false captures={summary['neg_false_captures']} | Neg false live accepts={summary['neg_false_live_accepts']} | Pos captured={summary['pos_captured']}/{summary['pos_total']}")
    print(f"Saved -> {video_path}, {OUT_DIR / 'dashboard.jpg'}, {OUT_DIR / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
