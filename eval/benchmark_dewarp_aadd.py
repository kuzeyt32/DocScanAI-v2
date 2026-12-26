"""Head-to-head dewarp benchmark: Tight UVDoc vs Padded UVDoc vs Padded AADD (AAAI 2026 Oral, MIT).

Saves:
  - eval_out/dewarp_aadd_compare/report.json
  - eval_out/dewarp_aadd_compare/compare_grid.jpg
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
S2_MODEL = ROOT / "app/src/main/assets/models/stage2_convnext_small_640_w16.onnx"
UVDOC_MODEL = Path(r"E:\DocScanAI-cache\v2_bench_models\UVDoc_grid.onnx")
AADD_MODEL = Path(r"E:\DocScanAI-cache\v2_bench_models\aadd_full.onnx")
OUT_DIR = ROOT / "eval_out/dewarp_aadd_compare"

TEST_IMAGES = [
    ("page57_curved", ROOT / "data_private/field_regressions/positives/20261222_page57_curved_spine.jpg"),
    ("spread_white_desk", ROOT / "data_private/field_regressions/positives/20261226_spread_white_desk_shadow.jpg"),
    ("spiral_chem_185456", Path(r"C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner\20261024_185456.jpg")),
    ("spiral_chem_185454", Path(r"C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner\20261024_185454.jpg")),
    ("owner_185340", Path(r"C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner\20261024_185340.jpg")),
]

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def load_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def order_quad_cw(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    ordered = np.stack([tl, tr, br, bl], axis=0)
    if len({(round(p[0], 1), round(p[1], 1)) for p in ordered}) == 4:
        return ordered
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    ordered = pts[np.argsort(ang)]
    tl_idx = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -tl_idx, axis=0)


def greedy_meq(hull_pts: np.ndarray) -> np.ndarray | None:
    """Clean-room O(m log m) greedy minimum-area circumscribing quadrilateral."""
    v = np.asarray(hull_pts, dtype=np.float64).reshape(-1, 2)
    if len(v) < 4:
        return None
    if len(v) == 4:
        return order_quad_cw(v)
    # Ensure CCW orientation
    area = 0.5 * float(np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1]))
    if area < 0:
        v = v[::-1].copy()

    def intersect(p1, d1, p2, d2):
        det = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(det) < 1e-9:
            return None
        t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / det
        return p1 + t * d1

    verts = list(v)
    while len(verts) > 4:
        m = len(verts)
        best_area = float("inf")
        best_i = -1
        best_p = None
        for i in range(m):
            a = verts[(i - 1) % m]
            b = verts[i]
            c = verts[(i + 1) % m]
            d = verts[(i + 2) % m]
            d_prev = b - a
            d_next = c - d
            p_ext = intersect(a, d_prev, d, d_next)
            if p_ext is None:
                continue
            # Ensure intersection lies on the outward side of edge (b, c)
            e = c - b
            cross_out = e[0] * (p_ext[1] - b[1]) - e[1] * (p_ext[0] - b[0])
            if cross_out >= -1e-6:
                continue
            tri_area = 0.5 * abs(cross_out)
            if tri_area < best_area:
                best_area = tri_area
                best_i = i
                best_p = p_ext
        if best_i < 0 or best_p is None:
            break
        # Replace vertices best_i and (best_i + 1) % m with best_p
        nxt = (best_i + 1) % len(verts)
        if nxt > best_i:
            verts[best_i] = best_p
            del verts[nxt]
        else:
            verts[best_i] = best_p
            del verts[0]
    if len(verts) != 4:
        return None
    return order_quad_cw(np.stack(verts, axis=0))


def detect_quad_and_contour(sess: ort.InferenceSession, bgr: np.ndarray):
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (np.transpose(im, (2, 0, 1))[None, ...] - MEAN) / STD
    probs = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    mask = ((probs >= 0.5).astype(np.uint8)) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cnts, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise RuntimeError("No contour found")
    cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64) - 1.0
    cnt[:, 0] = cnt[:, 0] * (w / 640.0)
    cnt[:, 1] = cnt[:, 1] * (h / 640.0)
    hull = cv2.convexHull(cnt.astype(np.float32)).reshape(-1, 2)
    peri = cv2.arcLength(hull.astype(np.float32), True)
    hull_simp = cv2.approxPolyDP(hull.astype(np.float32), 0.004 * peri, True).reshape(-1, 2)
    quad = greedy_meq(hull_simp)
    if quad is None:
        rect = cv2.minAreaRect(cnt.astype(np.float32))
        quad = order_quad_cw(cv2.boxPoints(rect))
    # Clamp slightly outside corners to frame
    quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
    quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
    return quad, cnt


def estimate_page_dims(quad: np.ndarray, max_edge: int = 1600) -> tuple[int, int]:
    w_top = np.linalg.norm(quad[1] - quad[0])
    w_bot = np.linalg.norm(quad[2] - quad[3])
    h_lft = np.linalg.norm(quad[3] - quad[0])
    h_rgt = np.linalg.norm(quad[2] - quad[1])
    mw = max(w_top, w_bot, 1.0)
    mh = max(h_lft, h_rgt, 1.0)
    sc = min(1.0, max_edge / max(mw, mh))
    return max(64, int(round(mw * sc))), max(64, int(round(mh * sc)))


def measure_sagittas(cnt: np.ndarray, H: np.ndarray, page_w: int, page_h: int) -> tuple[float, float, float, float]:
    pts = np.concatenate([cnt, np.ones((len(cnt), 1), dtype=np.float64)], axis=1)
    p = pts @ H.T
    w = np.where(np.abs(p[:, 2]) < 1e-9, 1e-9, p[:, 2])
    u = (p[:, 0] / w) / max(1.0, page_w - 1)
    v = (p[:, 1] / w) / max(1.0, page_h - 1)
    return (
        float(max(0.0, -np.min(u))),
        float(max(0.0, np.max(u) - 1.0)),
        float(max(0.0, -np.min(v))),
        float(max(0.0, np.max(v) - 1.0)),
    )


def refine_grid(u_grid: np.ndarray, v_grid: np.ndarray, bounds: tuple[float, float, float, float], max_disp: float, corner_min_w: float):
    gh, gw = u_grid.shape
    u0 = np.linspace(0.0, 1.0, gw, dtype=np.float64)[None, :]
    v0 = np.linspace(0.0, 1.0, gh, dtype=np.float64)[:, None]
    du = u_grid.astype(np.float64) - u0
    dv = v_grid.astype(np.float64) - v0
    mags = np.hypot(du, dv)
    p90 = float(np.percentile(mags, 90))
    d2ux = du[1:-1, :-2] - 2.0 * du[1:-1, 1:-1] + du[1:-1, 2:]
    d2vx = dv[1:-1, :-2] - 2.0 * dv[1:-1, 1:-1] + dv[1:-1, 2:]
    d2uy = du[:-2, 1:-1] - 2.0 * du[1:-1, 1:-1] + du[2:, 1:-1]
    d2vy = dv[:-2, 1:-1] - 2.0 * dv[1:-1, 1:-1] + dv[2:, 1:-1]
    curv = float(np.mean(np.hypot(d2ux, d2vx) + np.hypot(d2uy, d2vy)))
    oob = float(np.mean((u_grid < -0.18) | (u_grid > 1.18) | (v_grid < -0.18) | (v_grid > 1.18)))

    if oob > 0.25 or curv <= 0.0018 or p90 <= 0.018:
        strength = 0.0
    else:
        cf = float(np.clip((curv - 0.0018) / (0.0065 - 0.0018), 0.0, 1.0))
        mf = float(np.clip((p90 - 0.018) / (0.070 - 0.018), 0.0, 1.0))
        strength = cf * mf

    if strength <= 0.0:
        return np.broadcast_to(u0, (gh, gw)).astype(np.float32), np.broadcast_to(v0, (gh, gw)).astype(np.float32), {
            "strength": 0.0, "curvature": round(curv, 5), "p90": round(p90, 4), "oob_frac": round(oob, 4)
        }

    m_soft = max_disp * np.tanh(mags / max_disp)
    scale = np.where(mags > 1e-9, m_soft / np.maximum(mags, 1e-9), 1.0)
    dx = du * scale
    dy = dv * scale
    cdist = np.minimum(
        np.minimum(np.hypot(u0, v0), np.hypot(1.0 - u0, v0)),
        np.minimum(np.hypot(u0, 1.0 - v0), np.hypot(1.0 - u0, 1.0 - v0)),
    )
    anchor = corner_min_w + (1.0 - corner_min_w) * np.clip(cdist / 0.10, 0.0, 1.0)
    u_min, u_max, v_min, v_max = bounds
    u_out = np.clip(u0 + strength * anchor * dx, u_min, u_max).astype(np.float32)
    v_out = np.clip(v0 + strength * anchor * dy, v_min, v_max).astype(np.float32)
    return u_out, v_out, {
        "strength": round(strength, 4), "curvature": round(curv, 5), "p90": round(p90, 4), "oob_frac": round(oob, 4)
    }


def min_jacobian(map_x: np.ndarray, map_y: np.ndarray) -> float:
    h, w = map_x.shape
    st = max(1, min(h, w) // 64)
    inv = 1.0 / (2.0 * st)
    dxx = (map_x[st:-st:st, 2*st::st] - map_x[st:-st:st, :-2*st:st]) * inv
    dxy = (map_x[2*st::st, st:-st:st] - map_x[:-2*st:st, st:-st:st]) * inv
    dyx = (map_y[st:-st:st, 2*st::st] - map_y[st:-st:st, :-2*st:st]) * inv
    dyy = (map_y[2*st::st, st:-st:st] - map_y[:-2*st:st, st:-st:st]) * inv
    mn = min(dxx.shape[0], dxy.shape[0])
    mm = min(dxx.shape[1], dxy.shape[1])
    det = dxx[:mn, :mm] * dyy[:mn, :mm] - dxy[:mn, :mm] * dyx[:mn, :mm]
    return float(np.min(det)) if det.size else float("nan")


def run_dewarp(sess: ort.InferenceSession, bgr: np.ndarray, H: np.ndarray, page_w: int, page_h: int,
               sagittas: tuple[float, float, float, float] | None):
    in_h, in_w = int(sess.get_inputs()[0].shape[2]), int(sess.get_inputs()[0].shape[3])
    is_land = page_w > page_h * 1.15
    rw, rh = (in_h, in_w) if is_land else (in_w, in_h)

    if sagittas is None:
        mL = mR = mT = mB = 0.0
        border_mode = cv2.BORDER_REPLICATE
        bounds = (0.0, 1.0, 0.0, 1.0)
        max_disp = 0.075
        corner_min_w = 0.35
    else:
        sL, sR, sT, sB = sagittas
        mL, mR, mT, mB = min(0.18, sL) + 0.05, min(0.18, sR) + 0.05, min(0.18, sT) + 0.05, min(0.18, sB) + 0.05
        border_mode = cv2.BORDER_CONSTANT
        bounds = (-sL - 0.015, 1.0 + sR + 0.015, -sT - 0.015, 1.0 + sB + 0.015)
        max_disp = 0.14
        corner_min_w = 0.15

    Sx, Sy = 1.0 + mL + mR, 1.0 + mT + mB
    A_pad = np.array([
        [(rw - 1.0) / (Sx * page_w), 0.0, mL * (rw - 1.0) / Sx],
        [0.0, (rh - 1.0) / (Sy * page_h), mT * (rh - 1.0) / Sy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    H_model = A_pad @ H
    rendered = cv2.warpPerspective(bgr, H_model, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=border_mode, borderValue=(0, 0, 0))
    inp = cv2.rotate(rendered, cv2.ROTATE_90_CLOCKWISE) if is_land else rendered
    rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.transpose(rgb, (2, 0, 1))[None, ...]

    t0 = time.perf_counter()
    grid = sess.run(None, {sess.get_inputs()[0].name: tensor})[0][0]  # (2, gh, gw)
    lat_ms = (time.perf_counter() - t0) * 1000.0

    pu_port = (grid[0] + 1.0) * 0.5
    pv_port = (grid[1] + 1.0) * 0.5
    if is_land:
        # Rotate 90 deg CCW back
        pu = np.rot90(pv_port, 1).copy()
        pv = 1.0 - np.rot90(pu_port, 1).copy()
    else:
        pu, pv = pu_port, pv_port

    u_page = Sx * pu - mL
    v_page = Sy * pv - mT
    u_ref, v_ref, stats = refine_grid(u_page, v_page, bounds=bounds, max_disp=max_disp, corner_min_w=corner_min_w)
    stats["latency_ms"] = round(lat_ms, 1)

    if stats["strength"] <= 0.0:
        out = cv2.warpPerspective(bgr, H, (page_w, page_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        stats["min_jacobian"] = 1.0
        return out, stats

    # Convert back to padded-canvas pixels and compose ONCE with H_model^-1
    x_pad_s = ((u_ref + mL) / Sx) * (rw - 1.0)
    y_pad_s = ((v_ref + mT) / Sy) * (rh - 1.0)
    x_pad = cv2.resize(x_pad_s.astype(np.float32), (page_w, page_h), interpolation=cv2.INTER_CUBIC)
    y_pad = cv2.resize(y_pad_s.astype(np.float32), (page_w, page_h), interpolation=cv2.INTER_CUBIC)

    H_inv = np.linalg.inv(H_model)
    ww = H_inv[2, 0] * x_pad + H_inv[2, 1] * y_pad + H_inv[2, 2]
    map_x = ((H_inv[0, 0] * x_pad + H_inv[0, 1] * y_pad + H_inv[0, 2]) / ww).astype(np.float32)
    map_y = ((H_inv[1, 0] * x_pad + H_inv[1, 1] * y_pad + H_inv[1, 2]) / ww).astype(np.float32)
    mj = min_jacobian(map_x, map_y)
    stats["min_jacobian"] = round(mj, 4)
    if not math.isfinite(mj) or mj <= 0.0:
        out = cv2.warpPerspective(bgr, H, (page_w, page_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        stats["folded_fallback"] = True
        return out, stats
    out = cv2.remap(bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, stats


def lap_var(bgr: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())


def fit_tile(bgr: np.ndarray, label: str, tw: int = 360, th: int = 320) -> np.ndarray:
    h, w = bgr.shape[:2]
    sc = min((tw - 10) / w, (th - 30) / h)
    rs = cv2.resize(bgr, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    tile = np.full((th, tw, 3), 24, dtype=np.uint8)
    oy = 26 + (th - 26 - rs.shape[0]) // 2
    ox = (tw - rs.shape[1]) // 2
    tile[oy:oy + rs.shape[0], ox:ox + rs.shape[1]] = rs
    cv2.putText(tile, label[:44], (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)
    return tile


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s2 = load_session(S2_MODEL, 4)
    uv = load_session(UVDOC_MODEL, 4)
    aa = load_session(AADD_MODEL, 4)

    report = []
    grid_rows = []
    for name, path in TEST_IMAGES:
        if not path.is_file():
            print(f"SKIP missing: {path}")
            continue
        bgr = cv2.imread(str(path))
        quad, cnt = detect_quad_and_contour(s2, bgr)
        pw, ph = estimate_page_dims(quad, max_edge=1600)
        dst_q = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float64)
        H = cv2.getPerspectiveTransform(quad.astype(np.float32), dst_q.astype(np.float32)).astype(np.float64)
        sags = measure_sagittas(cnt, H, pw, ph)

        homo = cv2.warpPerspective(bgr, H, (pw, ph), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        homo_sharp = lap_var(homo)

        uv_tight, st_t = run_dewarp(uv, bgr, H, pw, ph, sagittas=None)
        uv_pad, st_p = run_dewarp(uv, bgr, H, pw, ph, sagittas=sags)
        aa_pad, st_a = run_dewarp(aa, bgr, H, pw, ph, sagittas=sags)

        for st, im in ((st_t, uv_tight), (st_p, uv_pad), (st_a, aa_pad)):
            st["sharp_ratio"] = round(lap_var(im) / max(1e-6, homo_sharp), 4)

        row = {
            "name": name,
            "page_wh": [pw, ph],
            "sagittas": [round(s, 4) for s in sags],
            "uvdoc_tight": st_t,
            "uvdoc_padded": st_p,
            "aadd_padded": st_a,
        }
        report.append(row)
        print(f"[{name:18s}] sags={[round(s,3) for s in sags]}")
        print(f"  UVDoc-Tight : ms={st_t['latency_ms']:5.1f} str={st_t['strength']:.2f} sharp={st_t['sharp_ratio']:.3f} jac={st_t['min_jacobian']:.3f}")
        print(f"  UVDoc-Padded: ms={st_p['latency_ms']:5.1f} str={st_p['strength']:.2f} sharp={st_p['sharp_ratio']:.3f} jac={st_p['min_jacobian']:.3f}")
        print(f"  AADD-Padded : ms={st_a['latency_ms']:5.1f} str={st_a['strength']:.2f} sharp={st_a['sharp_ratio']:.3f} jac={st_a['min_jacobian']:.3f}")

        raw_vis = bgr.copy()
        cv2.polylines(raw_vis, [np.round(quad).astype(np.int32)], True, (0, 255, 80), max(4, raw_vis.shape[1] // 250))
        grid_rows.append(np.concatenate([
            fit_tile(raw_vis, f"{name} Raw+Quad"),
            fit_tile(homo, "Homography"),
            fit_tile(uv_tight, f"UVDoc Tight ({st_t['sharp_ratio']:.2f}x)"),
            fit_tile(uv_pad, f"UVDoc Pad ({st_p['sharp_ratio']:.2f}x)"),
            fit_tile(aa_pad, f"AADD Pad ({st_a['sharp_ratio']:.2f}x)"),
        ], axis=1))

    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if grid_rows:
        grid = np.concatenate(grid_rows, axis=0)
        cv2.imwrite(str(OUT_DIR / "compare_grid.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("Saved ->", OUT_DIR)


if __name__ == "__main__":
    main()
