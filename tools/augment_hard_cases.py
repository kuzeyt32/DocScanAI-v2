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


def prepare_scene_background(
    bg_bgr: np.ndarray,
    out_w: int,
    out_h: int,
    rng: random.Random,
    vivid: bool = False,
) -> np.ndarray:
    """
    Aspect-preserving random crop (70%-100% of source scene) for real indoor/room/rug photos.
    Never tiles the photo, preserving natural perspective and furniture scale.
    """
    bh, bw = bg_bgr.shape[:2]
    if bh < 16 or bw < 16:
        return np.full((out_h, out_w, 3), 120, dtype=np.uint8)

    target_ar = out_w / float(max(1, out_h))
    src_ar = bw / float(max(1, bh))
    if src_ar >= target_ar:
        max_h = bh
        max_w = int(round(bh * target_ar))
    else:
        max_w = bw
        max_h = int(round(bw / target_ar))
    crop_frac = rng.uniform(0.70, 1.00)
    cw = max(16, min(bw, int(round(max_w * crop_frac))))
    ch = max(16, min(bh, int(round(max_h * crop_frac))))
    x0 = rng.randint(0, max(0, bw - cw))
    y0 = rng.randint(0, max(0, bh - ch))
    crop = bg_bgr[y0 : y0 + ch, x0 : x0 + cw]
    if rng.random() < 0.5:
        crop = cv2.flip(crop, 1)
    interp = cv2.INTER_AREA if (cw > out_w or ch > out_h) else cv2.INTER_LINEAR
    out = cv2.resize(crop, (out_w, out_h), interpolation=interp)

    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    if vivid:
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(1.10, 1.45), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.68, 1.15), 0, 255)
    else:
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.78, 1.22), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.55, 1.14), 0, 255)
    out_f = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    angle = rng.uniform(0, 2 * math.pi)
    gx = np.linspace(-1.0, 1.0, out_w, dtype=np.float32)[None, :]
    gy = np.linspace(-1.0, 1.0, out_h, dtype=np.float32)[:, None]
    grad = gx * math.cos(angle) + gy * math.sin(angle)
    amp = rng.uniform(0.06, 0.22)
    out_f *= np.clip(1.0 + amp * grad, 0.58, 1.26)[:, :, None]
    return np.clip(out_f, 0, 255).astype(np.uint8)


def _scale_and_place_foreground(
    img_bgr: np.ndarray,
    mask_u8: np.ndarray,
    rng: random.Random,
    scale_range: tuple[float, float],
    aspect_jitter: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Crops tightly around mask, applies subtle 3D projective tilt (+-5% corners) and random
    rotation (-18..18 deg), optional aspect-ratio squeeze (narrow receipts), scales so max
    side equals clamp(s, 0.18, 0.96) * max(h, w), and places at a random valid offset.
    """
    h, w = img_bgr.shape[:2]
    fg_bin = (mask_u8 > 127).astype(np.uint8)
    ys, xs = np.where(fg_bin > 0)
    if ys.size < 100:
        return img_bgr, fg_bin

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_im = img_bgr[y0:y1, x0:x1]
    crop_mk = fg_bin[y0:y1, x0:x1]

    # Small random rotation around tight crop center.
    ang = rng.uniform(-18.0, 18.0)
    ch, cw = crop_mk.shape[:2]
    M = cv2.getRotationMatrix2D((cw * 0.5, ch * 0.5), ang, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
    nw = max(8, int(math.ceil(ch * sin_a + cw * cos_a)))
    nh = max(8, int(math.ceil(ch * cos_a + cw * sin_a)))
    M[0, 2] += (nw * 0.5) - cw * 0.5
    M[1, 2] += (nh * 0.5) - ch * 0.5
    rot_im = cv2.warpAffine(crop_im, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    rot_mk = cv2.warpAffine(crop_mk, M, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=0)

    # Subtle 3D projective perspective tilt (+-5% corner displacement) applied identically to RGB & mask.
    if rng.random() < 0.70 and min(nw, nh) >= 24:
        px = 0.05 * nw
        py = 0.05 * nh
        pad_x = int(math.ceil(px)) + 2
        pad_y = int(math.ceil(py)) + 2
        pw, ph = nw + 2 * pad_x, nh + 2 * pad_y
        src = np.float32([[0, 0], [nw - 1, 0], [nw - 1, nh - 1], [0, nh - 1]])
        dst = np.float32([
            [pad_x + rng.uniform(-px, px), pad_y + rng.uniform(-py, py)],
            [pad_x + nw - 1 + rng.uniform(-px, px), pad_y + rng.uniform(-py, py)],
            [pad_x + nw - 1 + rng.uniform(-px, px), pad_y + nh - 1 + rng.uniform(-py, py)],
            [pad_x + rng.uniform(-px, px), pad_y + nh - 1 + rng.uniform(-py, py)],
        ])
        Hp = cv2.getPerspectiveTransform(src, dst)
        rot_im = cv2.warpPerspective(rot_im, Hp, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rot_mk = cv2.warpPerspective(rot_mk, Hp, (pw, ph), flags=cv2.INTER_NEAREST, borderValue=0)

    # Re-tighten after rotation + perspective tilt.
    rys, rxs = np.where(rot_mk > 0)
    if rys.size < 64:
        return img_bgr, fg_bin
    rot_im = rot_im[int(rys.min()) : int(rys.max()) + 1, int(rxs.min()) : int(rxs.max()) + 1]
    rot_mk = rot_mk[int(rys.min()) : int(rys.max()) + 1, int(rxs.min()) : int(rxs.max()) + 1]
    rh, rw = rot_mk.shape[:2]

    s = max(0.18, min(0.96, rng.uniform(scale_range[0], scale_range[1])))
    target_max = s * float(max(h, w))
    fit_sc = min(target_max / float(max(rh, rw)), 0.96 * w / float(rw), 0.96 * h / float(rh))
    tw = max(12, int(round(rw * fit_sc)))
    th = max(12, int(round(rh * fit_sc)))
    if aspect_jitter > 0.0 and rng.random() < 0.55:
        squeeze = rng.uniform(max(0.42, 1.0 - aspect_jitter), 1.0)
        if rw <= rh:
            tw = max(12, int(round(tw * squeeze)))
        else:
            th = max(12, int(round(th * squeeze)))
    interp = cv2.INTER_AREA if fit_sc < 1.0 else cv2.INTER_LINEAR
    sc_im = cv2.resize(rot_im, (tw, th), interpolation=interp)
    sc_mk = (cv2.resize(rot_mk, (tw, th), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)

    # Random placement keeping >= 92% of the document inside frame.
    pad_x = int(0.04 * tw)
    pad_y = int(0.04 * th)
    ox = rng.randint(-pad_x, max(-pad_x, w - tw + pad_x))
    oy = rng.randint(-pad_y, max(-pad_y, h - th + pad_y))

    canvas_im = np.zeros_like(img_bgr)
    canvas_mk = np.zeros((h, w), dtype=np.uint8)
    dx0, dy0 = max(0, ox), max(0, oy)
    dx1, dy1 = min(w, ox + tw), min(h, oy + th)
    if dx1 <= dx0 or dy1 <= dy0:
        return img_bgr, fg_bin
    sx0, sy0 = dx0 - ox, dy0 - oy
    sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
    canvas_im[dy0:dy1, dx0:dx1] = sc_im[sy0:sy1, sx0:sx1]
    canvas_mk[dy0:dy1, dx0:dx1] = sc_mk[sy0:sy1, sx0:sx1]
    return canvas_im, canvas_mk


def _harmonize_to_background(
    fg_bgr_f: np.ndarray,
    bg_bgr_f: np.ndarray,
    fg_bin: np.ndarray,
    rng: random.Random,
) -> np.ndarray:
    """
    Softly harmonizes foreground Lab color temperature (a, b) and exposure (L) toward
    the local background region under the page so pasted pages match ambient room light.
    """
    ys, xs = np.where(fg_bin > 0)
    if ys.size < 64:
        return fg_bgr_f
    bg_u8 = np.clip(bg_bgr_f, 0, 255).astype(np.uint8)
    fg_u8 = np.clip(fg_bgr_f, 0, 255).astype(np.uint8)
    bg_lab = cv2.cvtColor(bg_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    fg_lab = cv2.cvtColor(fg_u8, cv2.COLOR_BGR2LAB).astype(np.float32)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bg_patch = bg_lab[y0:y1, x0:x1]
    bg_l_m = float(bg_patch[:, :, 0].mean())
    bg_a_m = float(bg_patch[:, :, 1].mean())
    bg_b_m = float(bg_patch[:, :, 2].mean())

    fg_sel = fg_lab[fg_bin > 0]
    fg_l_m = float(fg_sel[:, 0].mean())
    fg_a_m = float(fg_sel[:, 1].mean())
    fg_b_m = float(fg_sel[:, 2].mean())

    w_l = rng.uniform(0.08, 0.18)
    w_ab = rng.uniform(0.18, 0.35)
    fg_lab[:, :, 0] = np.clip(fg_lab[:, :, 0] + w_l * (bg_l_m - fg_l_m), 0, 255)
    fg_lab[:, :, 1] = np.clip(fg_lab[:, :, 1] + w_ab * (bg_a_m - fg_a_m), 0, 255)
    fg_lab[:, :, 2] = np.clip(fg_lab[:, :, 2] + w_ab * (bg_b_m - fg_b_m), 0, 255)
    return cv2.cvtColor(fg_lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)


def _apply_unified_camera_pipeline(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """
    Applies shared optical blur, ISO Gaussian sensor noise, and JPEG re-encoding across the
    ENTIRE composited image so foreground and background share identical frequency/noise cues.
    """
    out = img_bgr
    if rng.random() < 0.55:
        sigma = rng.uniform(0.25, 0.85)
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma, sigmaY=sigma)
    if rng.random() < 0.65:
        std = rng.uniform(1.5, 5.5)
        np_rng = np.random.default_rng(rng.getrandbits(64))
        noise = np_rng.normal(0.0, std, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.60:
        q = rng.randint(62, 92)
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec
    return out


def make_white_desk_distractor_negative(
    desk_bgr: np.ndarray,
    obj_tex_bgr: np.ndarray,
    rng: random.Random,
) -> np.ndarray:
    """
    Synthesizes an irregular crumpled non-document object (sock/cloth/cable/shadow blob)
    on a bright white desk to crush false positives like `20261222_sock_on_desk`.
    Returns image BGR (caller uses an all-zero negative mask).
    """
    h, w = desk_bgr.shape[:2]
    bg = desk_bgr.astype(np.float32).copy()
    obj_tex = warp_background_surface(obj_tex_bgr, w, h, rng, vivid=False).astype(np.float32)

    # Generate organic multi-lobed irregular polygon blob (explicitly non-rectangular).
    cx = rng.uniform(0.25, 0.75) * w
    cy = rng.uniform(0.25, 0.75) * h
    rx = rng.uniform(0.08, 0.24) * w
    ry = rng.uniform(0.06, 0.20) * h
    n_pts = rng.randint(14, 24)
    ang0 = rng.uniform(0, 2 * math.pi)
    ph1 = rng.uniform(0, 2 * math.pi)
    ph2 = rng.uniform(0, 2 * math.pi)
    pts = []
    for k in range(n_pts):
        th = ang0 + 2 * math.pi * k / n_pts
        wobble = 1.0 + 0.26 * math.sin(2 * th + ph1) + 0.16 * math.cos(3 * th + ph2) + rng.uniform(-0.12, 0.12)
        px = cx + math.cos(th) * rx * wobble
        py = cy + math.sin(th) * ry * wobble
        pts.append([int(round(px)), int(round(py))])
    poly = np.array(pts, dtype=np.int32)
    blob_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(blob_u8, [poly], 1)

    # Soft offset contact shadow on desk.
    dx = rng.randint(6, 18) * rng.choice((-1, 1))
    dy = rng.randint(6, 18) * rng.choice((-1, 1))
    M_sh = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted = cv2.warpAffine(blob_u8.astype(np.float32), M_sh, (w, h), borderValue=0.0)
    shadow = cv2.GaussianBlur(shifted, (0, 0), sigmaX=rng.uniform(8.0, 20.0))
    bg *= (1.0 - rng.uniform(0.22, 0.45) * np.clip(shadow, 0.0, 1.0))[:, :, None]

    # Soft crumpled shading across the blob texture.
    gx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    gy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    freq = rng.uniform(4.0, 9.0)
    folds = 0.85 + 0.22 * np.sin(freq * (gx * math.cos(ang0) + gy * math.sin(ang0)) + ph1)
    obj_tex = np.clip(obj_tex * folds[:, :, None], 0, 255)

    # Soft feathered edge for natural cloth/object contour.
    alpha = cv2.GaussianBlur(blob_u8.astype(np.float32), (0, 0), sigmaX=rng.uniform(1.5, 3.2))
    out = np.clip(obj_tex * alpha[:, :, None] + bg * (1.0 - alpha[:, :, None]), 0, 255).astype(np.uint8)
    return _apply_unified_camera_pipeline(out, rng)


def composite_on_background(
    img_bgr: np.ndarray,
    mask_u8: np.ndarray,
    bg_bgr: np.ndarray,
    rng: random.Random,
    vivid: bool = False,
    add_cast_shadow: bool = False,
    is_scene_bg: bool = False,
    scale_range: tuple[float, float] = (1.0, 1.0),
    unified_camera: bool = True,
    aspect_jitter: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Replaces background outside `mask_u8` with either a warped CC0 texture (`is_scene_bg=False`)
    or a natural aspect-preserving crop of a real room/carpet scene (`is_scene_bg=True`), with
    optional random foreground scaling/3D tilt (`scale_range`), aspect squeeze (`aspect_jitter`),
    1px halo erosion, Lab color harmonization, soft contact shadow, feathered edge alpha, and
    shared camera sensor pipeline.
    """
    h, w = img_bgr.shape[:2]
    if scale_range[0] < 0.98:
        fg_src, fg_bin = _scale_and_place_foreground(
            img_bgr, mask_u8, rng, scale_range, aspect_jitter=aspect_jitter
        )
    else:
        fg_src = img_bgr
        fg_bin = (mask_u8 > 127).astype(np.uint8)

    if is_scene_bg:
        bg = prepare_scene_background(bg_bgr, w, h, rng, vivid=vivid).astype(np.float32)
    else:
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

    # Erode 1px before distance-transform feathering to strip bright white-desk cutout halos.
    fg_eroded = cv2.erode(fg_bin, np.ones((3, 3), np.uint8), iterations=1)
    feather_px = rng.uniform(1.5, 3.0)
    dist_in = cv2.distanceTransform(fg_eroded, cv2.DIST_L2, 3)
    alpha = np.clip(dist_in / feather_px, 0.0, 1.0).astype(np.float32)

    # Lab color-temperature & exposure harmonization to background room lighting.
    fg = _harmonize_to_background(fg_src.astype(np.float32), bg, fg_bin, rng)

    comp = fg * alpha[:, :, None] + bg * (1.0 - alpha[:, :, None])
    out = np.clip(comp, 0, 255).astype(np.uint8)

    if add_cast_shadow:
        out = _apply_cast_shadow(out, rng)
    if unified_camera and rng.random() < 0.65:
        out = _apply_unified_camera_pipeline(out, rng)
    gt_out = fg_eroded if int(fg_eroded.sum()) >= 64 else fg_bin
    return out, (gt_out * 255).astype(np.uint8)


def _ordered_page_rect_corners(fg_bin: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Returns `(tl, tr, br, bl)` float32 corners of the largest contour's minAreaRect."""
    contours, _ = cv2.findContours(fg_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    box = cv2.boxPoints(cv2.minAreaRect(largest))
    idx_y = np.argsort(box[:, 1])
    top_pair = box[idx_y[:2]]
    bot_pair = box[idx_y[2:]]
    if top_pair[0, 0] > top_pair[1, 0]:
        top_pair = top_pair[::-1]
    if bot_pair[0, 0] > bot_pair[1, 0]:
        bot_pair = bot_pair[::-1]
    return top_pair[0], top_pair[1], bot_pair[1], bot_pair[0]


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

    corners = _ordered_page_rect_corners(fg_bin)
    if corners is None:
        return img_bgr.copy()
    tl, tr, br, bl = corners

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


def inject_photo_page_content(
    img_bgr: np.ndarray,
    mask_u8: np.ndarray,
    photo_bgr: np.ndarray,
    rng: random.Random,
) -> np.ndarray:
    """
    Replaces interior of a positive page mask with a natural perspective-warped crop of
    `photo_bgr` while preserving paper curvature shading, cast shadows, and outer edges.
    Teaches the detector that photo-heavy art books (e.g. zebra spread) and full-bleed
    landscape prints are still documents (`mask_u8` is left 100% untouched).
    """
    h, w = img_bgr.shape[:2]
    fg_bin = (mask_u8 > 127).astype(np.uint8)
    ys, xs = np.where(fg_bin > 0)
    if ys.size < 160 or photo_bgr is None or photo_bgr.shape[0] < 16 or photo_bgr.shape[1] < 16:
        return img_bgr.copy()

    corners = _ordered_page_rect_corners(fg_bin)
    if corners is None:
        return img_bgr.copy()
    tl, tr, br, bl = corners

    def bilerp(u: float, v: float) -> np.ndarray:
        top = tl * (1.0 - u) + tr * u
        bot = bl * (1.0 - u) + br * u
        return top * (1.0 - v) + bot * v

    mode = "framed_photo" if rng.random() < 0.65 else "full_bleed_art"
    if mode == "framed_photo":
        u0 = rng.uniform(0.05, 0.14)
        u1 = rng.uniform(0.86, 0.95)
        layout = rng.choice(("full", "top", "bottom"))
        if layout == "full":
            v0, v1 = rng.uniform(0.06, 0.14), rng.uniform(0.86, 0.94)
        elif layout == "top":
            v0, v1 = rng.uniform(0.05, 0.10), rng.uniform(0.50, 0.62)
        else:
            v0, v1 = rng.uniform(0.38, 0.50), rng.uniform(0.90, 0.95)
    else:
        u0, u1, v0, v1 = 0.0, 1.0, 0.0, 1.0

    dst_quad = np.float32([bilerp(u0, v0), bilerp(u1, v0), bilerp(u1, v1), bilerp(u0, v1)])
    dst_w = max(16.0, float(max(np.linalg.norm(dst_quad[1] - dst_quad[0]), np.linalg.norm(dst_quad[2] - dst_quad[3]))))
    dst_h = max(16.0, float(max(np.linalg.norm(dst_quad[3] - dst_quad[0]), np.linalg.norm(dst_quad[2] - dst_quad[1]))))
    target_ar = dst_w / dst_h

    ph, pw = photo_bgr.shape[:2]
    src_ar = pw / float(max(1, ph))
    if src_ar >= target_ar:
        max_ch = ph
        max_cw = max(12, int(round(ph * target_ar)))
    else:
        max_cw = pw
        max_ch = max(12, int(round(pw / target_ar)))
    frac = rng.uniform(0.68, 1.0)
    cw = max(12, min(pw, int(round(max_cw * frac))))
    ch = max(12, min(ph, int(round(max_ch * frac))))
    x0 = rng.randint(0, max(0, pw - cw))
    y0 = rng.randint(0, max(0, ph - ch))
    crop = photo_bgr[y0 : y0 + ch, x0 : x0 + cw]
    if rng.random() < 0.5:
        crop = cv2.flip(crop, 1)

    src_quad = np.float32([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]])
    H = cv2.getPerspectiveTransform(src_quad, dst_quad)
    warped = cv2.warpPerspective(crop, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    if mode == "full_bleed_art":
        tint = rng.uniform(0.55, 1.0)
        warped *= tint

    # Preserve authentic page curvature lighting / cast shadows from original page luma.
    orig_f = img_bgr.astype(np.float32)
    orig_luma = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    med_luma = float(np.median(orig_luma[fg_bin > 0]))
    luma_ratio = np.clip(orig_luma / (med_luma + 1e-3), 0.55, 1.25)
    shad_w = rng.uniform(0.25, 0.50)
    warped = np.clip(warped * ((1.0 - shad_w) + shad_w * luma_ratio)[:, :, None], 0, 255)

    paste_poly = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(paste_poly, np.round(dst_quad).astype(np.int32), 1)
    eroded = cv2.erode(fg_bin, np.ones((3, 3), np.uint8), iterations=1)
    region = ((paste_poly > 0) & (eroded > 0)).astype(np.float32)
    if float(region.sum()) < 32.0:
        return img_bgr.copy()

    # 1px feathered inner edge strictly clipped inside the eroded mask.
    alpha = cv2.GaussianBlur(region, (0, 0), sigmaX=0.8) * eroded.astype(np.float32)
    out = orig_f * (1.0 - alpha[:, :, None]) + warped * alpha[:, :, None]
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


def run_demo_v221(out_path: Path, seed: int = 42) -> None:
    import json

    rng = random.Random(seed)
    ext = Path(r"E:\DocScanAI-cache\clean_v22_audit\extracted\clean_v22")
    deny_path = REPO_ROOT / "tools" / "v22_denylist.json"
    deny = json.loads(deny_path.read_text(encoding="utf-8")).get("exclude_files", {}) if deny_path.is_file() else {}

    def pick_pairs(bucket: str) -> list[tuple[Path, Path]]:
        im_d = ext / bucket / "images"
        mk_d = ext / bucket / "masks"
        skip = set(deny.get(bucket, []))
        return [
            (ip, mk_d / f"{ip.stem}.png")
            for ip in sorted(im_d.glob("*.jpg"))
            if ip.name not in skip and (mk_d / f"{ip.stem}.png").is_file()
        ]

    def pick_bgs(bucket: str) -> list[Path]:
        d = ext / bucket / "images" if (ext / bucket / "images").is_dir() else (ext / bucket)
        skip = set(deny.get(bucket, []))
        return [p for p in sorted(d.glob("*.jpg")) if p.name not in skip]

    fg_pool = pick_pairs("owner_real") + pick_pairs("school_notebooks_RU")
    rug_bgs = pick_bgs("abo_rooms")
    room_bgs = pick_bgs("indoor_rooms")
    cc0_bgs = pick_bgs("cc0_textures_flat")
    assert fg_pool and rug_bgs and room_bgs and cc0_bgs, "Missing extracted clean_v22 demo pools!"

    rng.shuffle(fg_pool)
    rng.shuffle(rug_bgs)
    rng.shuffle(room_bgs)
    rng.shuffle(cc0_bgs)

    scale_buckets = [(0.38, 0.58), (0.58, 0.78), (0.78, 0.96)]
    tiles = []
    tile_sz = 320
    for i in range(16):
        ip, mp = fg_pool[i % len(fg_pool)]
        im = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None:
            continue
        sc = 640.0 / max(im.shape[:2])
        im = cv2.resize(im, (int(round(im.shape[1] * sc)), int(round(im.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        mk = cv2.resize(mk, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)

        if i < 6:
            bg_p, is_scene, tag = rug_bgs[i % len(rug_bgs)], True, "RUG"
        elif i < 12:
            bg_p, is_scene, tag = room_bgs[i % len(room_bgs)], True, "ROOM"
        else:
            bg_p, is_scene, tag = cc0_bgs[i % len(cc0_bgs)], False, "CC0"
        bg = cv2.imread(str(bg_p), cv2.IMREAD_COLOR)
        if bg is None:
            continue
        sr = scale_buckets[i % len(scale_buckets)]
        aug_im, aug_mk = composite_on_background(
            im, mk, bg, rng,
            vivid=(not is_scene and i % 2 == 0) or (is_scene and i % 3 == 0),
            add_cast_shadow=(i % 2 == 1),
            is_scene_bg=is_scene,
            scale_range=sr,
        )
        assert aug_im.shape == im.shape and aug_im.dtype == np.uint8 and np.isfinite(aug_im).all()
        area_pct = 100.0 * float((aug_mk > 127).mean())

        sc2 = tile_sz / float(max(aug_im.shape[:2]))
        nw, nh = max(1, int(round(aug_im.shape[1] * sc2))), max(1, int(round(aug_im.shape[0] * sc2)))
        canvas = np.full((tile_sz, tile_sz, 3), 24, dtype=np.uint8)
        ox, oy = (tile_sz - nw) // 2, (tile_sz - nh) // 2
        sm = cv2.resize(aug_im, (nw, nh), interpolation=cv2.INTER_AREA)
        sm_mk = cv2.resize(aug_mk, (nw, nh), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours((sm_mk > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(sm, contours, -1, (0, 235, 60), 2)
        canvas[oy : oy + nh, ox : ox + nw] = sm
        lbl = f"{i+1:02d} {tag} a={area_pct:.0f}% {bg_p.stem[:10]}"
        cv2.putText(canvas, lbl, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, lbl, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(canvas)

    sheet = np.vstack([np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(4)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"OK: generated 16 v2.2.1 anti-shortcut augment samples -> {out_path}")


def run_demo_v222(out_path: Path, seed: int = 42) -> None:
    import json

    rng = random.Random(seed)
    np.random.seed(seed)
    ext = Path(r"E:\DocScanAI-cache\clean_v22_audit\extracted")
    deny_path = REPO_ROOT / "tools" / "v22_denylist.json"
    deny = json.loads(deny_path.read_text(encoding="utf-8")).get("exclude_files", {}) if deny_path.is_file() else {}

    def pick_pairs(rel: str, deny_key: str) -> list[tuple[str, Path, Path]]:
        im_d = ext / rel / "images"
        mk_d = ext / rel / "masks"
        skip = set(deny.get(deny_key, []))
        return [
            (deny_key, ip, mk_d / f"{ip.stem}.png")
            for ip in sorted(im_d.glob("*.jpg"))
            if ip.name not in skip and (mk_d / f"{ip.stem}.png").is_file()
        ]

    def pick_bgs(rel: str, deny_key: str) -> list[Path]:
        d = ext / rel / "images" if (ext / rel / "images").is_dir() else (ext / rel)
        skip = set(deny.get(deny_key, []))
        return [p for p in sorted(d.glob("*.jpg")) if p.name not in skip]

    uv_pool = pick_pairs("clean_v22/uvdoc_ccby", "uvdoc_ccby")
    own_pool = pick_pairs("clean_v22/owner_real", "owner_real")
    sn_pool = pick_pairs("clean_v22/school_notebooks_RU", "school_notebooks_RU")
    rug_bgs = pick_bgs("clean_v22/abo_rooms", "abo_rooms")
    room_bgs = pick_bgs("clean_v22/indoor_rooms", "indoor_rooms")
    cc0_bgs = pick_bgs("clean_v22/cc0_textures_flat", "cc0_textures_flat")
    desk_negs = pick_bgs("commercial_data_640/synth_white_desk_neg", "commercial_data_640/synth_white_desk_neg")
    rng.shuffle(uv_pool)
    rng.shuffle(own_pool)
    rng.shuffle(sn_pool)
    rng.shuffle(rug_bgs)
    rng.shuffle(room_bgs)
    rng.shuffle(cc0_bgs)
    rng.shuffle(desk_negs)

    pos_sources = uv_pool[:6] + own_pool[:3] + sn_pool[:3]
    tiles = []
    tile_sz = 320
    for i in range(16):
        if i < 12:
            src_tag, ip, mp = pos_sources[i % len(pos_sources)]
            im = cv2.imread(str(ip), cv2.IMREAD_COLOR)
            mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            sc = 640.0 / max(im.shape[:2])
            im = cv2.resize(im, (int(round(im.shape[1] * sc)), int(round(im.shape[0] * sc))), interpolation=cv2.INTER_AREA)
            mk = cv2.resize(mk, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
            if i % 3 == 0:
                bg_p, is_sc, btag = rug_bgs[i % len(rug_bgs)], True, "RUG"
            elif i % 3 == 1:
                bg_p, is_sc, btag = room_bgs[i % len(room_bgs)], True, "ROOM"
            else:
                bg_p, is_sc, btag = cc0_bgs[i % len(cc0_bgs)], False, "CC0"
            bg = cv2.imread(str(bg_p), cv2.IMREAD_COLOR)
            aug_im, aug_mk = composite_on_background(
                im, mk, bg, rng,
                vivid=(not is_sc and i % 2 == 0),
                add_cast_shadow=(i % 2 == 1),
                is_scene_bg=is_sc,
                scale_range=(0.40, 0.94),
                unified_camera=True,
            )
            lbl = f"{i+1:02d} {src_tag[:4].upper()}->{btag} a={100*(aug_mk>127).mean():.0f}%"
        else:
            desk = cv2.imread(str(desk_negs[i % len(desk_negs)]), cv2.IMREAD_COLOR)
            tex = cv2.imread(str(cc0_bgs[(i * 7) % len(cc0_bgs)]), cv2.IMREAD_COLOR)
            aug_im = make_white_desk_distractor_negative(desk, tex, rng)
            aug_mk = np.zeros(aug_im.shape[:2], dtype=np.uint8)
            lbl = f"{i+1:02d} NEG_DESK_BLOB"

        sc2 = tile_sz / float(max(aug_im.shape[:2]))
        nw, nh = max(1, int(round(aug_im.shape[1] * sc2))), max(1, int(round(aug_im.shape[0] * sc2)))
        canvas = np.full((tile_sz, tile_sz, 3), 24, dtype=np.uint8)
        ox, oy = (tile_sz - nw) // 2, (tile_sz - nh) // 2
        sm = cv2.resize(aug_im, (nw, nh), interpolation=cv2.INTER_AREA)
        if np.any(aug_mk > 127):
            sm_mk = cv2.resize(aug_mk, (nw, nh), interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours((sm_mk > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(sm, contours, -1, (0, 235, 60), 2)
        canvas[oy : oy + nh, ox : ox + nw] = sm
        cv2.putText(canvas, lbl, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, lbl, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(canvas)

    sheet = np.vstack([np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(4)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"OK: generated 16 v2.2.2 realism+neg samples -> {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="Generate 4x4 visual QC sheet using verified SAM-GT pairs + CC0 textures")
    ap.add_argument("--demo-v221", action="store_true", help="Generate 4x4 visual QC sheet with real RUG/ROOM/CC0 backgrounds + varied scales")
    ap.add_argument("--demo-v222", action="store_true", help="Generate 4x4 anti-cutout-cheat + white-desk distractor negative preview")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.demo_v222:
        out_p = args.out or (REPO_ROOT / "eval_out" / "augment_qc_v222" / "v222_realism_preview_16.jpg")
        run_demo_v222(out_p, seed=args.seed)
    elif args.demo_v221:
        out_p = args.out or (REPO_ROOT / "eval_out" / "augment_qc_v221" / "v221_aug_preview_16.jpg")
        run_demo_v221(out_p, seed=args.seed)
    elif args.demo:
        out_p = args.out or (REPO_ROOT / "eval_out" / "augment_qc_20270101" / "aug_preview_16.jpg")
        run_demo(out_p, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
