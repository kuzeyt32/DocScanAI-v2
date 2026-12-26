"""Head-to-head enhancer benchmark: v1 ClassicalEnhancer.kt mirror vs v2 5-Stage CIE LAB Magic Color + Spine Guided Filter.

Saves:
  - eval_out/enhancer_v2_compare/report.json
  - eval_out/enhancer_v2_compare/compare_grid.jpg
"""
from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
S2_MODEL = ROOT / "app/src/main/assets/models/stage2_convnext_small_640_w16.onnx"
OUT_DIR = ROOT / "eval_out/enhancer_v2_compare"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def odd_k(v: int) -> int:
    v = max(3, int(v))
    return v + 1 if v % 2 == 0 else v


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(1e-6, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fast_guided_filter(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    ks = (2 * r + 1, 2 * r + 1)
    mean_I = cv2.boxFilter(I, cv2.CV_32F, ks)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ks)
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, ks)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(I * I, cv2.CV_32F, ks)
    var_I = np.maximum(0.0, mean_II - mean_I * mean_I)
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, ks)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ks)
    return mean_a * I + mean_b


def enhance_v1_classical(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact Python mirror of current ClassicalEnhancer.kt ENHANCED mode."""
    t0 = time.perf_counter()
    h, w = bgr.shape[:2]
    sc = 512.0 / max(w, h)
    sw, sh = max(16, int(round(w * sc))), max(16, int(round(h * sc)))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    kc = odd_k(min(13 if min(sw, sh) // 20 < 13 else min(sw, sh) // 20, 31))
    kb = odd_k(min(11 if min(sw, sh) // 14 < 11 else min(sw, sh) // 14, 25))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc))

    out = np.empty_like(bgr)
    for c in range(3):
        closed = cv2.morphologyEx(small[:, :, c], cv2.MORPH_CLOSE, kernel)
        bg_s = cv2.GaussianBlur(closed, (kb, kb), 0.0)
        p90 = float(np.percentile(bg_s, 90))
        floor = max(35.0, p90 * 0.38)
        bg_s = np.maximum(bg_s, floor)
        bg_f = cv2.resize(bg_s, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) + 4.0
        ch_f = bgr[:, :, c].astype(np.float32) / bg_f * 248.0
        out[:, :, c] = np.clip(ch_f, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(out, cv2.COLOR_BGR2Lab)
    L = lab[:, :, 0]
    p02 = float(np.percentile(L, 2))
    p92 = float(np.percentile(L, 92))
    lo = min(p02, 45.0)
    hi = float(np.clip(p92 - 4.0, 210.0, 244.0))
    if hi > lo + 20.0:
        span = hi - lo
        lut = np.arange(256, dtype=np.float32)
        mapped = np.where(lut <= lo, 0.0, np.where(lut >= hi, 255.0, 255.0 * np.power((lut - lo) / span, 1.08)))
        L = cv2.LUT(L, np.clip(np.round(mapped), 0, 255).astype(np.uint8))
    blur = cv2.GaussianBlur(L, (0, 0), 1.0)
    L = cv2.addWeighted(L, 1.35, blur, -0.35, 0.0)
    lab[:, :, 0] = L
    res = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)
    return res, (time.perf_counter() - t0) * 1000.0


def enhance_v2_magic_color(bgr: np.ndarray) -> tuple[np.ndarray, float, dict]:
    """5-Stage CIE LAB Magic Color + Photo-Safe Anisotropic Spine-Aware Fast Guided Filter."""
    t0 = time.perf_counter()
    h, w = bgr.shape[:2]
    lab_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    L_full = lab_full[:, :, 0] / 255.0
    a_full = lab_full[:, :, 1] - 128.0
    b_full = lab_full[:, :, 2] - 128.0

    # Stage 1: Photo-safe, spine-aware illumination map at 512px
    sc = 512.0 / max(w, h)
    sw, sh = max(32, int(round(w * sc))), max(32, int(round(h * sc)))
    lab_s = cv2.resize(lab_full, (sw, sh), interpolation=cv2.INTER_AREA)
    L_s = lab_s[:, :, 0] / 255.0
    a_s = lab_s[:, :, 1] - 128.0
    b_s = lab_s[:, :, 2] - 128.0
    C_s = np.hypot(a_s, b_s)

    d_txt = odd_k(np.clip(min(sw, sh) // 34, 9, 15))
    k_txt = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_txt, d_txt))
    L_close = cv2.morphologyEx(L_s, cv2.MORPH_CLOSE, k_txt)

    a_med = cv2.medianBlur(a_s.astype(np.float32), 5)
    b_med = cv2.medianBlur(b_s.astype(np.float32), 5)
    # Warm-neutral paper-hue check: white/cream/warm-lamp/aged paper passes; green/red/blue/vivid yellow flagged
    m_color = (a_med < -4.0) | (a_med > 12.0) | (b_med < -8.0) | (b_med > 32.0)

    mean_L = cv2.boxFilter(L_s, cv2.CV_32F, (9, 9))
    sq_L = cv2.boxFilter(L_s * L_s, cv2.CV_32F, (9, 9))
    std_L = np.sqrt(np.maximum(0.0, sq_L - mean_L * mean_L))
    p85_close = float(np.percentile(L_close, 85))
    m_dark_block = (L_close < 0.52 * p85_close) & ((std_L > 0.04) | m_color)

    # Vertical spine protection: smooth low-chroma vertical trough stays in paper mask
    col_med = np.median(L_close, axis=0, keepdims=True)
    is_spine_trough = (~m_color) & (np.abs(L_close - col_med) < 0.12)
    m_nonpaper = ((m_color | m_dark_block) & (~is_spine_trough)).astype(np.uint8)
    m_nonpaper = cv2.dilate(m_nonpaper, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m_paper = (1 - m_nonpaper).astype(np.float32)
    paper_frac = float(m_paper.mean())

    # Full-bleed dark/colored cover or photo safe mode (NO white-paper division!)
    if paper_frac < 0.28:
        out_lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
        L_c = out_lab[:, :, 0]
        p02, p98 = float(np.percentile(L_c, 2)), float(np.percentile(L_c, 98))
        if p98 > p02 + 25.0:
            lut = np.clip((np.arange(256, dtype=np.float32) - p02) / (p98 - p02) * 255.0, 0, 255).astype(np.uint8)
            L_c = cv2.LUT(L_c, lut)
        blur_c = cv2.GaussianBlur(L_c, (0, 0), 0.85)
        out_lab[:, :, 0] = cv2.addWeighted(L_c, 1.20, blur_c, -0.20, 0.0)
        out = cv2.cvtColor(out_lab, cv2.COLOR_Lab2BGR)
        return out, (time.perf_counter() - t0) * 1000.0, {"paper_frac": round(paper_frac, 3), "bypass": True}

    sig_f = max(4.0, 0.05 * min(sw, sh))
    num = cv2.GaussianBlur(L_close * m_paper, (0, 0), sig_f)
    den = cv2.GaussianBlur(m_paper, (0, 0), sig_f) + 1e-5
    B_fill = num / den
    L_clean_bg = m_paper * L_close + (1.0 - m_paper) * B_fill

    sig_x = max(2.0, 0.012 * sw)
    sig_y = max(4.0, 0.040 * sh)
    B_aniso = cv2.GaussianBlur(L_clean_bg, (0, 0), sigmaX=sig_x, sigmaY=sig_y)
    B_s = fast_guided_filter(L_clean_bg.astype(np.float32), B_aniso.astype(np.float32), r=10, eps=0.025 ** 2)
    p90_B = float(np.percentile(B_s, 90))
    B_s = np.maximum(B_s, max(0.24, 0.36 * p90_B))
    B_L = cv2.resize(B_s, (w, h), interpolation=cv2.INTER_LINEAR)

    # Stage 2: Gain-bounded shadow-ratio division
    g = np.minimum(2.8, 0.97 / (B_L + 0.015))
    L_div = np.clip(L_full * g, 0.0, 1.0)
    m_paper_full = cv2.resize(m_paper, (w, h), interpolation=cv2.INTER_LINEAR)
    w_bg = smoothstep(0.82, 0.93, L_div) * m_paper_full

    # Stage 3: Chroma-protected paper WB neutralization + selective Magic Color boost
    sig_c = max(4.0, 0.06 * min(sw, sh))
    den_c = cv2.GaussianBlur(m_paper, (0, 0), sig_c) + 1e-5
    Ba_s = np.clip(cv2.GaussianBlur(a_s * m_paper, (0, 0), sig_c) / den_c, -28.0, 28.0)
    Bb_s = np.clip(cv2.GaussianBlur(b_s * m_paper, (0, 0), sig_c) / den_c, -28.0, 28.0)
    Ba = cv2.resize(Ba_s, (w, h), interpolation=cv2.INTER_LINEAR)
    Bb = cv2.resize(Bb_s, (w, h), interpolation=cv2.INTER_LINEAR)

    d_C = np.hypot(a_full - Ba, b_full - Bb)
    w_neu = w_bg * (1.0 - smoothstep(7.0, 18.0, d_C))
    alpha_wb = 0.65 + 0.35 * w_neu
    a1 = a_full - alpha_wb * Ba
    b1 = b_full - alpha_wb * Bb
    C1 = np.hypot(a1, b1)
    beta = (1.0 - 0.85 * w_neu) * (1.0 + 0.25 * m_paper_full * smoothstep(10.0, 26.0, C1))
    a_out = np.clip(128.0 + beta * a1, 0.0, 255.0)
    b_out = np.clip(128.0 + beta * b1, 0.0, 255.0)

    # Stage 4: Photo-protected tone curve + smooth white snap
    p_lo = min(0.18, float(np.percentile(L_div, 1.5)))
    paper_vals = L_div[m_paper_full > 0.5]
    p_hi_raw = float(np.percentile(paper_vals, 88)) if paper_vals.size > 100 else float(np.percentile(L_div, 90))
    p_hi = float(np.clip(p_hi_raw - 0.025, 0.84, 0.94))
    t = np.clip((L_div - p_lo) / max(0.05, p_hi - p_lo), 0.0, 1.0)
    t_gamma = np.power(t, 1.12)
    L_doc = t_gamma * (1.0 - w_neu) + smoothstep(0.85, 0.96, t) * w_neu * (t_gamma * 0.15 + 0.85) + (1.0 - smoothstep(0.85, 0.96, t)) * w_neu * t_gamma
    m_ph = cv2.GaussianBlur(1.0 - m_paper_full, (0, 0), 4.0)
    L_tone = (1.0 - m_ph) * L_doc + m_ph * L_div

    # Stage 5: Gain-damped, edge-gated sharpening
    w_sharp = (1.0 - w_neu) * np.minimum(1.0, 1.4 / np.maximum(g, 1e-4))
    L_blur = cv2.GaussianBlur(L_tone, (0, 0), 0.85)
    L_final = np.clip(L_tone + 0.25 * w_sharp * (L_tone - L_blur), 0.0, 1.0)

    lab_out = np.stack([L_final * 255.0, a_out, b_out], axis=2).astype(np.uint8)
    out = cv2.cvtColor(lab_out, cv2.COLOR_Lab2BGR)
    return out, (time.perf_counter() - t0) * 1000.0, {"paper_frac": round(paper_frac, 3), "bypass": False}


def measure_metrics(bgr: np.ndarray) -> dict:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    L = lab[:, :, 0]
    C = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
    bg_mask = L >= np.percentile(L, 60)
    bg_std = float(np.std(L[bg_mask])) if bg_mask.any() else 0.0
    col_med = np.median(L, axis=0)
    gutter_drop = float(np.median(col_med) - np.percentile(col_med, 5))
    ink_contrast = float(np.percentile(L, 90) - np.percentile(L, 5))
    sat_p95 = float(np.percentile(C, 95))
    return {
        "bg_std": round(bg_std, 2),
        "gutter_drop": round(gutter_drop, 2),
        "ink_contrast": round(ink_contrast, 2),
        "color_sat_p95": round(sat_p95, 2),
    }


def crop_with_stage2(sess: ort.InferenceSession, bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (np.transpose(im, (2, 0, 1))[None, ...] - MEAN) / STD
    probs = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    mk = ((probs >= 0.5).astype(np.uint8)) * 255
    padded = cv2.copyMakeBorder(mk, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cnts, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return bgr
    cnt = max(cnts, key=cv2.contourArea)
    x0, y0, bw, bh = cv2.boundingRect(cnt)
    x0, y0 = max(0, int((x0 - 1) * w / 640.0)), max(0, int((y0 - 1) * h / 640.0))
    x1, y1 = min(w, int((x0 + bw) * w / 640.0)) if False else min(w, int((cv2.boundingRect(cnt)[0] - 1 + bw) * w / 640.0)), min(h, int((cv2.boundingRect(cnt)[1] - 1 + bh) * h / 640.0))
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return bgr
    ch, cw = crop.shape[:2]
    if max(ch, cw) > 1800:
        sc = 1800.0 / max(ch, cw)
        crop = cv2.resize(crop, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_AREA)
    return crop


def fit_tile(bgr: np.ndarray, label: str, tw: int = 440, th: int = 340) -> np.ndarray:
    h, w = bgr.shape[:2]
    sc = min((tw - 10) / w, (th - 30) / h)
    rs = cv2.resize(bgr, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    tile = np.full((th, tw, 3), 24, dtype=np.uint8)
    oy = 26 + (th - 26 - rs.shape[0]) // 2
    ox = (tw - rs.shape[1]) // 2
    tile[oy:oy + rs.shape[0], ox:ox + rs.shape[1]] = rs
    cv2.putText(tile, label[:52], (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)
    return tile


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s2 = ort.InferenceSession(str(S2_MODEL), providers=["CPUExecutionProvider"])
    pencils = sorted(glob.glob(r"E:\DocScanAI-cache\pencil\h22_synthetic\pencil_0[0-2].jpg"))
    cases = [
        ("page57_curved", ROOT / "data_private/field_regressions/positives/20261222_page57_curved_spine.jpg", True),
        ("spread_white_desk", ROOT / "data_private/field_regressions/positives/20261226_spread_white_desk_shadow.jpg", True),
        ("spiral_chem_185456", Path(r"C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner\20261024_185456.jpg"), True),
        ("kontak_cover_192445", Path(r"C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner\20261115_192445.jpg"), True),
    ] + [(f"pencil_{i+1}", Path(p), False) for i, p in enumerate(pencils)]

    report, rows_img = [], []
    for name, path, do_crop in cases:
        if not path.is_file():
            print(f"SKIP missing: {path}")
            continue
        raw = cv2.imread(str(path))
        crop = crop_with_stage2(s2, raw) if do_crop else raw
        if max(crop.shape[:2]) > 1800:
            sc = 1800.0 / max(crop.shape[:2])
            crop = cv2.resize(crop, (int(crop.shape[1] * sc), int(crop.shape[0] * sc)), interpolation=cv2.INTER_AREA)

        v1, ms1 = enhance_v1_classical(crop)
        v2, ms2, info2 = enhance_v2_magic_color(crop)
        m0, m1, m2 = measure_metrics(crop), measure_metrics(v1), measure_metrics(v2)
        noise_ratio = round(m2["bg_std"] / max(0.01, m1["bg_std"]), 3)
        rec = {"name": name, "orig": m0, "v1": {**m1, "ms": round(ms1, 1)}, "v2": {**m2, "ms": round(ms2, 1), **info2}, "bg_noise_ratio_v2_vs_v1": noise_ratio}
        report.append(rec)
        print(f"[{name:20s}] bypass={info2['bypass']} paper={info2['paper_frac']:.2f} | ms {ms1:5.1f}->{ms2:5.1f}")
        print(f"  bg_std: {m0['bg_std']:5.2f} -> v1={m1['bg_std']:5.2f} -> v2={m2['bg_std']:5.2f} (ratio={noise_ratio:.2f}x) | gutter: {m0['gutter_drop']:5.2f} -> v1={m1['gutter_drop']:5.2f} -> v2={m2['gutter_drop']:5.2f} | sat95: {m1['color_sat_p95']:4.1f}->{m2['color_sat_p95']:4.1f}")

        rows_img.append(np.concatenate([
            fit_tile(crop, f"{name} Original"),
            fit_tile(v1, f"v1 Classical (bg={m1['bg_std']:.1f} g={m1['gutter_drop']:.1f})"),
            fit_tile(v2, f"v2 MagicColor (bg={m2['bg_std']:.1f} g={m2['gutter_drop']:.1f})"),
        ], axis=1))

    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if rows_img:
        cv2.imwrite(str(OUT_DIR / "compare_grid.jpg"), np.concatenate(rows_img, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("Saved ->", OUT_DIR)


if __name__ == "__main__":
    main()
