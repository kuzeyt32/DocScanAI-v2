#!/usr/bin/env python3
"""
Clean CC0 copy-paste background-swap & synthetic colored-header-stripe augmentation
helper for DocScan AI v2 training pipelines.

Core functions (deterministic with a provided `np.random.Generator` / `random.Random`):
  - `warp_background_surface(bg_bgr, out_w, out_h, rng, vivid=False)`
  - `composite_on_background(img_bgr, mask_u8, bg_bgr, rng, vivid=False)`
  - `inject_colored_header_stripe(img_bgr, mask_u8, rng)`

CLI `--demo` renders a 4x4 visual QC sheet (`eval_out/augment_qc_20270101/aug_preview_16.jpg`)
using the 2 verified SAM-GT positive images and CC0 textures under
`eval_out/dataset_qc_20270101/{ambientcg,polyhaven}/`.
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent

# Vivid header / footer / rule colors (BGR) matching real color & B&W textbooks.
HEADER_COLORS_BGR = [
    (38, 42, 210),    # bright red
    (52, 32, 165),    # crimson
    (175, 118, 28),   # royal blue
    (138, 152, 28),   # teal
    (58, 155, 48),    # green
    (28, 130, 232),   # orange
    (42, 185, 224),   # ochre/yellow
    (138, 48, 128),   # purple
    (28, 28, 28),     # crisp black (B&W textbook rule)
    (65, 65, 65),     # charcoal grey
    (105, 105, 105),  # dark grey
]


def load_bgr_exif(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def warp_background_surface(
    bg_bgr: np.ndarray,
    out_w: int,
    out_h: int,
    rng: random.Random,
    vivid: bool = False,
) -> np.ndarray:
    """Tile/crop, apply subtle perspective tilt, directional lighting & color jitter."""
    bh, bw = bg_bgr.shape[:2]
    if bh < 8 or bw < 8:
        return np.full((out_h, out_w, 3), 120, dtype=np.uint8)

    # Upscale/tile so texture scale looks natural relative to a book page.
    scale_fac = rng.uniform(0.65, 1.85)
    tw = max(16, int(round(bw * scale_fac)))
    th = max(16, int(round(bh * scale_fac)))
    tiled = cv2.resize(bg_bgr, (tw, th), interpolation=cv2.INTER_AREA if scale_fac < 1.0 else cv2.INTER_LINEAR)

    # Reflect-tile if smaller than output canvas (+ perspective margin).
    margin = int(0.18 * max(out_w, out_h))
    need_w = out_w + 2 * margin
    need_h = out_h + 2 * margin
    if th < need_h or tw < need_w:
        rx = (need_w + tw - 1) // tw
        ry = (need_h + th - 1) // th
        canvas = np.tile(tiled, (ry, rx, 1))
    else:
        canvas = tiled
    ch, cw = canvas.shape[:2]
    x0 = rng.randint(0, max(0, cw - need_w))
    y0 = rng.randint(0, max(0, ch - need_h))
    crop = canvas[y0 : y0 + need_h, x0 : x0 + need_w].copy()

    # Subtle homography perspective warp simulating oblique desk/carpet surface.
    p = rng.uniform(0.02, 0.11)
    src = np.float32([[0, 0], [need_w - 1, 0], [need_w - 1, need_h - 1], [0, need_h - 1]])
    dst = np.float32([
        [rng.uniform(0, margin * p * 4), rng.uniform(0, margin * p * 4)],
        [need_w - 1 - rng.uniform(0, margin * p * 4), rng.uniform(0, margin * p * 4)],
        [need_w - 1 - rng.uniform(0, margin * p * 4), need_h - 1 - rng.uniform(0, margin * p * 4)],
        [rng.uniform(0, margin * p * 4), need_h - 1 - rng.uniform(0, margin * p * 4)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(crop, M, (need_w, need_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    out = warped[margin : margin + out_h, margin : margin + out_w].astype(np.float32)

    # HSV saturation / contrast / brightness jitter.
    hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    if vivid:
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(1.15, 1.65), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.70, 1.15), 0, 255)
    else:
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.75, 1.25), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.45, 1.12), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    if vivid:
        mean = out.mean(axis=(0, 1), keepdims=True)
        out = mean + (out - mean) * rng.uniform(1.15, 1.45)

    # Soft directional room lighting gradient.
    angle = rng.uniform(0, 2 * math.pi)
    gx = np.linspace(-1.0, 1.0, out_w, dtype=np.float32)[None, :]
    gy = np.linspace(-1.0, 1.0, out_h, dtype=np.float32)[:, None]
    grad = gx * math.cos(angle) + gy * math.sin(angle)
    amp = rng.uniform(0.08, 0.24)
    out *= np.clip(1.0 + amp * grad, 0.55, 1.30)[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_cast_shadow(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Applies a soft phone/hand diagonal shadow band across both page and background."""
    h, w = img_bgr.shape[:2]
    angle = rng.uniform(0, math.pi)
    gx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    gy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    proj = gx * math.cos(angle) + gy * math.sin(angle)
    offset = rng.uniform(-0.35, 0.35)
    softness = rng.uniform(0.14, 0.32)
    mask = 1.0 / (1.0 + np.exp(-(proj - offset) / softness))
    darkness = rng.uniform(0.62, 0.82)
    mult = 1.0 - (1.0 - darkness) * mask
    return np.clip(img_bgr.astype(np.float32) * mult[:, :, None], 0, 255).astype(np.uint8)


def composite_on_background(
    img_bgr: np.ndarray,
    mask_u8: np.ndarray,
    bg_bgr: np.ndarray,
    rng: random.Random,
    vivid: bool = False,
    add_cast_shadow: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Replaces background outside `mask_u8` with warped CC0 texture + soft contact shadow
    + feathered edge alpha. Preserves GT mask geometry (optional synchronized jitter only
    if needed by caller; here mask stays exact for crisp pixel alignment).
    """
    h, w = img_bgr.shape[:2]
    fg_bin = (mask_u8 > 127).astype(np.uint8)
    bg = warp_background_surface(bg_bgr, w, h, rng, vivid=vivid).astype(np.float32)

    # Soft offset contact shadow applied strictly outside page mask.
    dx = rng.randint(6, 22) * rng.choice((-1, 1))
    dy = rng.randint(6, 22) * rng.choice((-1, 1))
    M_sh = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted = cv2.warpAffine(fg_bin.astype(np.float32), M_sh, (w, h), borderValue=0.0)
    sigma = rng.uniform(10.0, 26.0)
    shadow = cv2.GaussianBlur(shifted, (0, 0), sigmaX=sigma, sigmaY=sigma)
    shadow_strength = rng.uniform(0.18, 0.45)
    bg *= (1.0 - shadow_strength * np.clip(shadow, 0.0, 1.0))[:, :, None]

    # Distance-based feathered edge alpha (1.5..3.0 px transition) to eliminate cutout halo.
    feather_px = rng.uniform(1.5, 3.0)
    dist_in = cv2.distanceTransform(fg_bin, cv2.DIST_L2, 3)
    alpha = np.clip(dist_in / feather_px, 0.0, 1.0).astype(np.float32)

    # Subtle ambient color bleed (match a tiny fraction of background warmth onto page).
    fg = img_bgr.astype(np.float32)
    bg_mean = bg.mean(axis=(0, 1))
    tint_strength = rng.uniform(0.0, 0.06)
    tint = (bg_mean / (bg_mean.mean() + 1e-5)) - 1.0
    fg = np.clip(fg * (1.0 + tint_strength * tint[None, None, :]), 0, 255)

    comp = fg * alpha[:, :, None] + bg * (1.0 - alpha[:, :, None])
    out = np.clip(comp, 0, 255).astype(np.uint8)

    if add_cast_shadow:
        out = _apply_cast_shadow(out, rng)
    return out, (fg_bin * 255).astype(np.uint8)


def inject_colored_header_stripe(
    img_bgr: np.ndarray,
    mask_u8: np.ndarray,
    rng: random.Random,
) -> np.ndarray:
    """
    Paints a realistic printed colored header bar or accent rule inside the top 3%..14%
    of the page mask using multiplicative/alpha blending (preserving text readability and
    leaving `mask_u8` 100% unchanged).
    """
    h, w = img_bgr.shape[:2]
    fg_bin = (mask_u8 > 127).astype(np.uint8)
    ys, xs = np.where(fg_bin > 0)
    if ys.size < 100:
        return img_bgr.copy()

    # Use mask bounding orientation to align stripe with page top edge.
    contours, _ = cv2.findContours(fg_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_bgr.copy()
    largest = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest)
    box = cv2.boxPoints(rect)  # 4 corners
    # Sort into top edge (smallest mean y pair) and bottom edge.
    idx_y = np.argsort(box[:, 1])
    top_pair = box[idx_y[:2]]
    bot_pair = box[idx_y[2:]]
    if top_pair[0, 0] > top_pair[1, 0]:
        top_pair = top_pair[::-1]
    if bot_pair[0, 0] > bot_pair[1, 0]:
        bot_pair = bot_pair[::-1]
    tl, tr = top_pair[0], top_pair[1]
    bl, br = bot_pair[0], bot_pair[1]

    # Support top header, bottom footer, or BOTH top + bottom rules/bars.
    placement = rng.choice(("top", "bottom", "both"))
    mode = rng.choice(("banner", "rule_pair", "thick_header", "thin_rule"))

    def lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
        return a * (1.0 - t) + b * t

    def add_band(stripe_mask: np.ndarray, f_start: float, f_end: float) -> None:
        p0, p1 = lerp(tl, bl, f_start), lerp(tr, br, f_start)
        p2, p3 = lerp(tr, br, f_end), lerp(tl, bl, f_end)
        cv2.fillConvexPoly(stripe_mask, np.round([p0, p1, p2, p3]).astype(np.int32), 255)

    stripe_mask = np.zeros((h, w), dtype=np.uint8)
    if placement in ("top", "both"):
        f0 = rng.uniform(0.025, 0.065)
        if mode == "thick_header":
            f1 = f0 + rng.uniform(0.055, 0.085)
        elif mode == "banner":
            f1 = f0 + rng.uniform(0.030, 0.055)
        elif mode == "thin_rule":
            f1 = f0 + rng.uniform(0.005, 0.012)
        else:
            f1 = f0 + rng.uniform(0.010, 0.020)
        add_band(stripe_mask, f0, f1)
        if mode == "rule_pair":
            f2 = f1 + rng.uniform(0.014, 0.026)
            add_band(stripe_mask, f2, f2 + rng.uniform(0.006, 0.014))

    if placement in ("bottom", "both"):
        fb1 = 1.0 - rng.uniform(0.028, 0.072)
        if mode == "thick_header":
            fb0 = fb1 - rng.uniform(0.035, 0.060)
        elif mode == "banner":
            fb0 = fb1 - rng.uniform(0.020, 0.042)
        elif mode == "thin_rule":
            fb0 = fb1 - rng.uniform(0.005, 0.012)
        else:
            fb0 = fb1 - rng.uniform(0.010, 0.018)
        add_band(stripe_mask, fb0, fb1)
        if mode == "rule_pair":
            fb2 = fb0 - rng.uniform(0.012, 0.024)
            add_band(stripe_mask, fb2 - rng.uniform(0.006, 0.012), fb2)

    # Strictly clamp stripe inside the GT page mask (erode 1px so edges stay clean).
    eroded = cv2.erode(fg_bin, np.ones((3, 3), np.uint8), iterations=1)
    active = (stripe_mask > 0) & (eroded > 0)
    if not np.any(active):
        return img_bgr.copy()

    color = np.array(rng.choice(HEADER_COLORS_BGR), dtype=np.float32)
    out = img_bgr.astype(np.float32).copy()
    alpha = rng.uniform(0.48, 0.78)
    # Multiplicative blend keeps dark printed text crisp underneath the colored bar.
    mult = out[active] * (color[None, :] / 255.0)
    out[active] = out[active] * (1.0 - alpha) + mult * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def run_demo(out_path: Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    pos_dir = REPO_ROOT / "data_private" / "field_regressions" / "positives"
    src_pairs = [
        (pos_dir / "20261231_english_spread_colored_stripe.jpg", pos_dir / "20261231_english_spread_colored_stripe_mask.png"),
        (pos_dir / "20261231_english_single_colored_stripe.jpg", pos_dir / "20261231_english_single_colored_stripe_mask.png"),
    ]
    loaded_src = []
    for ip, mp in src_pairs:
        if ip.is_file() and mp.is_file():
            im = load_bgr_exif(ip)
            mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if mk is not None:
                if mk.shape[:2] != im.shape[:2]:
                    mk = cv2.resize(mk, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
                # Downscale to 640 max edge for snappy preview sheet.
                sc = 640.0 / max(im.shape[:2])
                im = cv2.resize(im, (int(round(im.shape[1] * sc)), int(round(im.shape[0] * sc))), interpolation=cv2.INTER_AREA)
                mk = cv2.resize(mk, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
                loaded_src.append((ip.stem[-20:], im, mk))
    if not loaded_src:
        raise RuntimeError(f"No verified SAM-GT demo pairs found in {pos_dir}")

    tex_paths: list[Path] = []
    for preferred, fallback in (("ambientcg_flat", "ambientcg"), ("polyhaven_flat", "polyhaven")):
        d = REPO_ROOT / "eval_out" / "dataset_qc_20270101" / preferred
        if not d.is_dir() or not any(d.glob("*.jpg")):
            d = REPO_ROOT / "eval_out" / "dataset_qc_20270101" / fallback
        if d.is_dir():
            tex_paths.extend(sorted(d.glob("*.jpg")))
    if not tex_paths:
        raise RuntimeError("No CC0 textures found under eval_out/dataset_qc_20270101/{ambientcg_flat,polyhaven_flat}/")

    rng.shuffle(tex_paths)
    tiles = []
    tile_sz = 320
    for i in range(16):
        name, im, mk = loaded_src[i % len(loaded_src)]
        tp = tex_paths[i % len(tex_paths)]
        bg = cv2.imread(str(tp), cv2.IMREAD_COLOR)
        if bg is None:
            continue
        vivid = (i % 3 == 0)
        cast_sh = (i % 2 == 1)
        do_stripe = (i >= 4)

        aug_im, aug_mk = composite_on_background(im, mk, bg, rng, vivid=vivid, add_cast_shadow=cast_sh)
        if do_stripe:
            aug_im = inject_colored_header_stripe(aug_im, aug_mk, rng)

        # Self-checks
        assert aug_im.shape == im.shape and aug_im.dtype == np.uint8
        assert np.array_equal((aug_mk > 127), (mk > 127)), "GT mask mutated!"
        assert np.isfinite(aug_im).all()

        # Render tile with green GT contour overlay
        sc = tile_sz / float(max(aug_im.shape[:2]))
        nw, nh = max(1, int(round(aug_im.shape[1] * sc))), max(1, int(round(aug_im.shape[0] * sc)))
        canvas = np.full((tile_sz, tile_sz, 3), 24, dtype=np.uint8)
        ox, oy = (tile_sz - nw) // 2, (tile_sz - nh) // 2
        sm = cv2.resize(aug_im, (nw, nh), interpolation=cv2.INTER_AREA)
        sm_mk = cv2.resize(aug_mk, (nw, nh), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours((sm_mk > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(sm, contours, -1, (0, 235, 60), 2)
        canvas[oy : oy + nh, ox : ox + nw] = sm
        flags = ("V" if vivid else "N") + ("S" if cast_sh else "") + ("H" if do_stripe else "")
        lbl = f"{i+1:02d} [{flags}] {tp.stem[:14]}"
        cv2.putText(canvas, lbl, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, lbl, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(canvas)

    sheet = np.vstack([np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(4)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"OK: generated 16 verified augment samples -> {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="Generate 4x4 visual QC sheet using verified SAM-GT pairs + CC0 textures")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "eval_out" / "augment_qc_20270101" / "aug_preview_16.jpg")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.demo:
        run_demo(args.out, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
