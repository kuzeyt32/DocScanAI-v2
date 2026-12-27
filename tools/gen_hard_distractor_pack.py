#!/usr/bin/env python3
"""
Apache-2.0 procedural Hard-Distractor Co-Occurrence Dataset Generator for DocScan AI v2.

Produces 640x640 RGB JPEG + binary PNG masks under git-ignored `data_private/distractor_pack_640/`:
  - `synth_doc_plus_distractors/` (default 1500): 1-2 real-looking documents (mask=255) alongside
    1-2 rectangular non-document distractors (laptop/monitor screens, tablets, phones, keyboards,
    calculators, rectangular pencil cases / mouse pads — strictly mask=0 even when overlapping!).
  - `synth_tech_neg/` (default 1000): 1-3 rectangular distractors ONLY on desk (mask=0 everywhere).

Also writes:
  - `eval_out/distractor_pack_qc.jpg` (4x4 visual QC contact sheet)
  - `data_private/distractor_pack_640.tar` (tar root `distractor_pack_640/`)

100% commercial-safe (zero external assets).
"""
from __future__ import annotations

import argparse
import math
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO_ROOT / "data_private" / "distractor_pack_640"
TAR_OUT = REPO_ROOT / "data_private" / "distractor_pack_640.tar"
QC_OUT = REPO_ROOT / "eval_out" / "distractor_pack_qc.jpg"
IMG_SIZE = 640


def make_desk_bg(rng: np.random.Generator, size: int = IMG_SIZE) -> np.ndarray:
    kind = rng.choice(["white_ikea", "white_edge_floor", "wood", "grey_matte", "dark_mat"], p=[0.35, 0.20, 0.20, 0.15, 0.10])
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xx - size * 0.5) / (size * 0.5)
    ny = (yy - size * 0.5) / (size * 0.5)
    vign = 1.0 - 0.10 * (nx * nx + ny * ny)

    if kind in ("white_ikea", "white_edge_floor"):
        base = rng.uniform(222, 246, size=3).astype(np.float32)
        bg = np.ones((size, size, 3), dtype=np.float32) * base
        bg *= vign[:, :, None]
        if kind == "white_edge_floor":
            # Dark floor strip along bottom or side edge (fixes 20261024_190154 gap)
            floor_col = rng.uniform(28, 72, size=3).astype(np.float32)
            band = int(rng.integers(int(size * 0.10), int(size * 0.24)))
            side = rng.choice(["bottom", "top", "left", "right"])
            if side == "bottom":
                bg[size - band:, :] = floor_col
            elif side == "top":
                bg[:band, :] = floor_col
            elif side == "left":
                bg[:, :band] = floor_col
            else:
                bg[:, size - band:] = floor_col
    elif kind == "wood":
        base = np.array([rng.uniform(75, 118), rng.uniform(115, 165), rng.uniform(155, 205)], dtype=np.float32)  # BGR warm wood
        grain = (np.sin(yy * rng.uniform(0.08, 0.16) + np.sin(xx * 0.015) * 3.0) * 10.0).astype(np.float32)
        bg = np.clip(base[None, None, :] + grain[:, :, None] * 0.9, 0, 255)
        bg *= vign[:, :, None]
    elif kind == "grey_matte":
        g = float(rng.uniform(135, 195))
        bg = np.ones((size, size, 3), dtype=np.float32) * np.array([g, g + rng.uniform(-4, 4), g + rng.uniform(-4, 4)])
        bg *= vign[:, :, None]
    else:
        g = float(rng.uniform(36, 72))
        bg = np.ones((size, size, 3), dtype=np.float32) * np.array([g, g + 2, g + 4])
        bg *= vign[:, :, None]

    noise = rng.normal(0.0, 2.2, size=(size, size, 3)).astype(np.float32)
    return np.clip(bg + noise, 0, 255).astype(np.uint8)


def make_document_patch(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    kind = rng.choice(["ruled", "textbook", "spread", "receipt", "dark_cover"], p=[0.26, 0.28, 0.20, 0.12, 0.14])
    if kind == "dark_cover":
        pal = np.array([
            [98, 54, 32],   # BGR navy
            [42, 34, 110],  # BGR burgundy
            [56, 88, 42],   # BGR forest green
            [62, 54, 48],   # BGR charcoal
            [108, 58, 84],  # BGR plum
        ], dtype=np.float32)
        col = pal[rng.integers(len(pal))] * rng.uniform(0.75, 1.15)
        img = np.clip(np.ones((h, w, 3), dtype=np.float32) * col, 0, 255).astype(np.uint8)
        # Inner title box + faux title bars
        mx, my = max(12, w // 7), max(12, h // 6)
        cv2.rectangle(img, (mx, my), (w - mx, my + h // 3), (240, 240, 236), -1)
        cv2.rectangle(img, (mx + 10, my + 12), (w - mx - 10, my + 24), (45, 45, 50), -1)
        cv2.rectangle(img, (mx + 10, my + 34), (w - mx - 30, my + 42), (80, 80, 86), -1)
        # Glossy diagonal glare
        gx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        gy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        glare = np.clip(gx * 0.7 + gy * 0.5 - 0.55, 0.0, 1.0) ** 2.2 * float(rng.uniform(35, 85))
        return np.clip(img.astype(np.float32) + glare[:, :, None], 0, 255).astype(np.uint8)

    # Light paper base
    paper = np.array([rng.uniform(226, 248), rng.uniform(234, 251), rng.uniform(238, 253)], dtype=np.float32)
    img = np.clip(np.ones((h, w, 3), dtype=np.float32) * paper, 0, 255).astype(np.uint8)
    ink = (int(rng.integers(32, 72)), int(rng.integers(32, 72)), int(rng.integers(32, 72)))

    if kind == "ruled":
        step = max(10, h // 22)
        for y in range(step * 2, h - step, step):
            cv2.line(img, (10, y), (w - 10, y), (208, 198, 185), 1)
            if rng.random() < 0.8:
                x2 = int(rng.integers(max(24, w // 3), max(25, w - 14)))
                cv2.line(img, (26, y - 3), (x2, y - 3), ink, max(1, int(rng.integers(1, 3))))
        cv2.line(img, (22, 0), (22, h), (150, 150, 220), 1)
    elif kind == "spread":
        mid = w // 2
        # Subtle spine gutter shadow
        for dx in range(-18, 19):
            x = mid + dx
            if 0 <= x < w:
                f = 1.0 - 0.24 * math.exp(-(dx * dx) / 72.0)
                img[:, x] = np.clip(img[:, x].astype(np.float32) * f, 0, 255).astype(np.uint8)
        for side_x0, side_x1 in ((12, mid - 12), (mid + 12, w - 12)):
            step = max(8, h // 26)
            for y in range(18, h - 16, step):
                if rng.random() < 0.82 and side_x1 > side_x0 + 16:
                    x2 = int(rng.integers(side_x0 + 12, side_x1))
                    cv2.line(img, (side_x0, y), (x2, y), ink, max(1, int(rng.integers(1, 3))))
    elif kind == "receipt":
        step = max(9, h // 20)
        cv2.rectangle(img, (14, 12), (w - 14, 24), ink, -1)
        for y in range(38, h - 16, step):
            x2 = int(rng.integers(w // 3, max(w // 3 + 1, w - 24)))
            cv2.line(img, (12, y), (x2, y), ink, 1)
            cv2.line(img, (w - 28, y), (w - 12, y), ink, 1)
    else:  # printed textbook
        step = max(8, h // 28)
        cols = 2 if w >= 180 and rng.random() < 0.55 else 1
        col_w = (w - 28 - (cols - 1) * 14) // cols
        for c_i in range(cols):
            x0 = 14 + c_i * (col_w + 14)
            x1 = x0 + col_w
            if c_i == 0 and rng.random() < 0.7:
                cv2.rectangle(img, (x0, 14), (x1, 26), (int(rng.integers(45, 95)), 55, 50), -1)
            for y in range(36, h - 14, step):
                if rng.random() < 0.85 and x1 > x0 + 14:
                    x2 = int(rng.integers(x0 + 10, x1))
                    cv2.line(img, (x0, y), (x2, y), ink, max(1, int(rng.integers(1, 3))))
    return img


def make_distractor_patch(rng: np.random.Generator, kind: str, w: int, h: int) -> np.ndarray:
    """Realistic rectangular non-document distractors (screens, tablets, keyboards, calculators)."""
    if kind in ("laptop", "monitor"):
        bezel = int(rng.integers(6, 12))
        shell_g = int(rng.integers(24, 52))
        img = np.full((h, w, 3), shell_g, dtype=np.uint8)
        scr_h = int(h * 0.72) if kind == "laptop" else (h - 2 * bezel)
        x0, y0, x1, y1 = bezel, bezel, max(bezel + 8, w - bezel), max(bezel + 8, scr_h)
        dark_ui = bool(rng.random() < 0.55)
        scr_bg = (36, 34, 32) if dark_ui else (246, 245, 242)
        ui_fg = (195, 198, 205) if dark_ui else (58, 62, 70)
        bar_bg = (52, 48, 46) if dark_ui else (228, 230, 235)
        img[y0:y1, x0:x1] = scr_bg
        # Top tab bar + sidebar + content blocks
        top_h = max(12, (y1 - y0) // 10)
        cv2.rectangle(img, (x0, y0), (x1, y0 + top_h), bar_bg, -1)
        for ti in range(3):
            tx = x0 + 8 + ti * max(28, (x1 - x0) // 5)
            cv2.rectangle(img, (tx, y0 + 3), (min(x1 - 4, tx + 32), y0 + top_h - 3), (95, 130, 205) if ti == 0 else ui_fg, -1)
        sb_w = max(16, (x1 - x0) // 5)
        cv2.rectangle(img, (x0, y0 + top_h), (x0 + sb_w, y1), bar_bg, -1)
        for ly in range(y0 + top_h + 10, y1 - 14, max(8, (y1 - y0) // 14)):
            lx1 = min(x1 - 8, int(rng.integers(x0 + sb_w + 18, max(x0 + sb_w + 20, x1 - 10))))
            col = (int(rng.integers(85, 210)), int(rng.integers(120, 205)), int(rng.integers(90, 215))) if (dark_ui and rng.random() < 0.35) else ui_fg
            cv2.line(img, (x0 + sb_w + 10, ly), (lx1, ly), col, 2)
        # Taskbar
        cv2.rectangle(img, (x0, y1 - max(8, top_h // 2)), (x1, y1), (22, 22, 26), -1)
        # Subtle screen reflection streak
        gx = np.linspace(0, 1, x1 - x0, dtype=np.float32)[None, :]
        gy = np.linspace(0, 1, y1 - y0, dtype=np.float32)[:, None]
        sheen = np.exp(-((gx * 0.8 + gy * 0.6 - 0.5) ** 2) / 0.04) * float(rng.uniform(18, 42))
        img[y0:y1, x0:x1] = np.clip(img[y0:y1, x0:x1].astype(np.float32) + sheen[:, :, None], 0, 255).astype(np.uint8)
        if kind == "laptop":
            deck_col = int(rng.integers(135, 185)) if rng.random() < 0.4 else int(rng.integers(42, 68))
            img[y1:, :] = deck_col
            kx0, kx1 = 10, w - 10
            ky0, ky1 = y1 + 6, max(y1 + 10, h - 18)
            rows, cols = 4, 10
            kw = max(3, (kx1 - kx0) // cols - 2)
            kh = max(3, (ky1 - ky0) // rows - 2)
            for r in range(rows):
                for c in range(cols):
                    px = kx0 + c * (kw + 2)
                    py = ky0 + r * (kh + 2)
                    cv2.rectangle(img, (px, py), (min(kx1, px + kw), min(ky1, py + kh)), (28, 30, 34), -1)
        return img

    if kind in ("tablet", "phone"):
        bezel = 7 if kind == "tablet" else 5
        img = np.full((h, w, 3), int(rng.integers(18, 38)), dtype=np.uint8)
        x0, y0, x1, y1 = bezel, bezel, max(bezel + 6, w - bezel), max(bezel + 6, h - bezel)
        if rng.random() < 0.5:
            # Colorful app grid / dark home screen
            img[y0:y1, x0:x1] = (46, 36, 32)
            cell = max(12, min(x1 - x0, y1 - y0) // 5)
            for gy in range(y0 + 14, y1 - cell, cell + 8):
                for gx in range(x0 + 10, x1 - cell, cell + 8):
                    col = (int(rng.integers(70, 235)), int(rng.integers(70, 235)), int(rng.integers(70, 235)))
                    cv2.rectangle(img, (gx, gy), (gx + cell - 2, gy + cell - 2), col, -1)
        else:
            # White messaging / web page UI (very hard rectangular distractor!)
            img[y0:y1, x0:x1] = (244, 244, 248)
            cv2.rectangle(img, (x0, y0), (x1, y0 + 14), (210, 212, 220), -1)
            for by in range(y0 + 24, y1 - 14, 18):
                bx1 = int(rng.integers(x0 + 20, max(x0 + 22, x1 - 10)))
                bcol = (225, 195, 150) if (by // 18) % 2 == 0 else (218, 222, 226)
                cv2.rectangle(img, (x0 + 8, by), (bx1, min(y1 - 4, by + 11)), bcol, -1)
        return img

    if kind == "keyboard":
        img = np.full((h, w, 3), int(rng.integers(38, 66)), dtype=np.uint8)
        rows, cols = 5, 13
        kw = max(3, (w - 14) // cols - 2)
        kh = max(3, (h - 14) // rows - 2)
        for r in range(rows):
            for c in range(cols):
                px = 7 + c * (kw + 2)
                py = 7 + r * (kh + 2)
                kcol = int(rng.integers(68, 92))
                cv2.rectangle(img, (px, py), (min(w - 5, px + kw), min(h - 5, py + kh)), (kcol, kcol, kcol + 2), -1)
        return img

    if kind == "calculator":
        img = np.full((h, w, 3), int(rng.integers(44, 72)), dtype=np.uint8)
        cv2.rectangle(img, (10, 10), (w - 10, max(22, h // 4)), (135, 165, 148), -1)
        rows, cols = 5, 4
        bw = max(4, (w - 20) // cols - 4)
        bh = max(4, (h - h // 4 - 22) // rows - 4)
        for r in range(rows):
            for c in range(cols):
                px = 10 + c * (bw + 4)
                py = h // 4 + 14 + r * (bh + 4)
                cv2.rectangle(img, (px, py), (min(w - 8, px + bw), min(h - 6, py + bh)), (185, 185, 190) if r == 0 else (85, 88, 94), -1)
        return img

    # Pencil case / stitched rectangular desk mat
    col = (int(rng.integers(45, 120)), int(rng.integers(55, 115)), int(rng.integers(45, 125)))
    img = np.full((h, w, 3), col, dtype=np.uint8)
    cv2.rectangle(img, (6, 6), (w - 6, h - 6), (min(255, col[0] + 28), min(255, col[1] + 28), min(255, col[2] + 28)), 2)
    cv2.line(img, (6, h // 2), (w - 6, h // 2), (210, 200, 185), 2)
    return img


def composite_rotated_patch(
    canvas: np.ndarray,
    mask: np.ndarray,
    patch: np.ndarray,
    cx: float,
    cy: float,
    angle_deg: float,
    persp: float,
    rng: np.random.Generator,
    is_doc: bool,
) -> tuple[np.ndarray, np.ndarray]:
    ph, pw = patch.shape[:2]
    src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], dtype=np.float32)
    jit = rng.uniform(-persp, persp, size=(4, 2)).astype(np.float32) * min(pw, ph)
    dst_local = src + jit
    # Center + rotate
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
    dst = ((dst_local - np.array([pw * 0.5, ph * 0.5], dtype=np.float32)) @ rot.T) + np.array([cx, cy], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)

    warped = cv2.warpPerspective(patch, M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    pmask_src = np.full((ph, pw), 255, dtype=np.uint8)
    pmask = cv2.warpPerspective(pmask_src, M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Soft contact shadow beneath object
    sh = cv2.GaussianBlur(pmask, (19, 19), 6.0).astype(np.float32) / 255.0
    sh_shift = np.zeros_like(sh)
    dx, dy = int(rng.integers(3, 8)), int(rng.integers(4, 10))
    sh_shift[dy:, dx:] = sh[:IMG_SIZE - dy, :IMG_SIZE - dx]
    alpha_sh = (sh_shift * float(rng.uniform(0.16, 0.30)))[:, :, None]
    out = canvas.astype(np.float32) * (1.0 - alpha_sh)

    fg_m = (pmask > 127)
    out[fg_m] = warped[fg_m].astype(np.float32)

    out_mask = mask.copy()
    if is_doc:
        out_mask[fg_m] = 255
    else:
        # Distractor strictly zeroed out even if overlapping a document edge!
        out_mask[fg_m] = 0
    return np.clip(out, 0, 255).astype(np.uint8), out_mask


def generate_one(idx: int, is_pos: bool, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    canvas = make_desk_bg(rng, IMG_SIZE)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

    if is_pos:
        # Primary document (usually centered/slightly offset)
        n_docs = 2 if rng.random() < 0.28 else 1
        for di in range(n_docs):
            if di == 0:
                dw = int(rng.integers(240, 390))
                dh = int(rng.integers(260, 440))
                cx = float(rng.uniform(210, 430))
                cy = float(rng.uniform(230, 430))
            else:
                dw = int(rng.integers(140, 230))
                dh = int(rng.integers(170, 260))
                cx = float(rng.uniform(90, 550))
                cy = float(rng.uniform(90, 550))
            doc = make_document_patch(rng, dw, dh)
            canvas, mask = composite_rotated_patch(canvas, mask, doc, cx, cy, float(rng.uniform(-16, 16)), 0.06, rng, is_doc=True)

        # 1-2 adjacent rectangular non-document distractors (strictly mask=0!)
        n_dist = int(rng.choice([1, 2], p=[0.55, 0.45]))
        dist_kinds = ["laptop", "monitor", "tablet", "phone", "keyboard", "calculator", "pencil_case"]
        for _ in range(n_dist):
            dk = str(rng.choice(dist_kinds, p=[0.24, 0.14, 0.18, 0.14, 0.10, 0.08, 0.12]))
            if dk in ("laptop", "monitor"):
                w, h = int(rng.integers(180, 290)), int(rng.integers(135, 220))
            elif dk == "keyboard":
                w, h = int(rng.integers(200, 310)), int(rng.integers(75, 115))
            elif dk == "tablet":
                w, h = int(rng.integers(120, 195)), int(rng.integers(160, 240))
            elif dk == "phone":
                w, h = int(rng.integers(68, 105)), int(rng.integers(125, 190))
            elif dk == "calculator":
                w, h = int(rng.integers(75, 115)), int(rng.integers(120, 175))
            else:
                w, h = int(rng.integers(150, 240)), int(rng.integers(62, 96))
            # Place mostly along edges/corners around document
            side = rng.choice(["top", "left", "right", "bottom"])
            if side == "top":
                cx, cy = float(rng.uniform(110, 530)), float(rng.uniform(50, 145))
            elif side == "bottom":
                cx, cy = float(rng.uniform(110, 530)), float(rng.uniform(500, 595))
            elif side == "left":
                cx, cy = float(rng.uniform(45, 145)), float(rng.uniform(120, 520))
            else:
                cx, cy = float(rng.uniform(495, 595)), float(rng.uniform(120, 520))
            dp = make_distractor_patch(rng, dk, w, h)
            canvas, mask = composite_rotated_patch(canvas, mask, dp, cx, cy, float(rng.uniform(-22, 22)), 0.05, rng, is_doc=False)
    else:
        # Standalone rectangular tech negatives ONLY (mask=0 everywhere!)
        n_dist = int(rng.choice([1, 2, 3], p=[0.45, 0.40, 0.15]))
        dist_kinds = ["laptop", "monitor", "tablet", "phone", "keyboard", "calculator", "pencil_case"]
        for _ in range(n_dist):
            dk = str(rng.choice(dist_kinds, p=[0.28, 0.18, 0.18, 0.12, 0.10, 0.06, 0.08]))
            if dk in ("laptop", "monitor"):
                w, h = int(rng.integers(240, 420)), int(rng.integers(180, 310))
            elif dk == "keyboard":
                w, h = int(rng.integers(250, 420)), int(rng.integers(90, 140))
            elif dk == "tablet":
                w, h = int(rng.integers(170, 290)), int(rng.integers(220, 350))
            elif dk == "phone":
                w, h = int(rng.integers(95, 155)), int(rng.integers(185, 295))
            elif dk == "calculator":
                w, h = int(rng.integers(100, 165)), int(rng.integers(165, 250))
            else:
                w, h = int(rng.integers(180, 310)), int(rng.integers(80, 130))
            cx = float(rng.uniform(130, 510))
            cy = float(rng.uniform(130, 510))
            dp = make_distractor_patch(rng, dk, w, h)
            canvas, mask = composite_rotated_patch(canvas, mask, dp, cx, cy, float(rng.uniform(-25, 25)), 0.07, rng, is_doc=False)

    # Mild white-balance / lighting jitter
    wb = rng.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
    canvas = np.clip(canvas.astype(np.float32) * wb, 0, 255).astype(np.uint8)
    return canvas, mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", type=int, default=1500)
    ap.add_argument("--neg", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    pos_im = OUT_ROOT / "synth_doc_plus_distractors" / "images"
    pos_mk = OUT_ROOT / "synth_doc_plus_distractors" / "masks"
    neg_im = OUT_ROOT / "synth_tech_neg" / "images"
    neg_mk = OUT_ROOT / "synth_tech_neg" / "masks"
    for d in (pos_im, pos_mk, neg_im, neg_mk, QC_OUT.parent):
        d.mkdir(parents=True, exist_ok=True)

    def _run_bucket(name: str, count: int, is_pos: bool, im_d: Path, mk_d: Path) -> list[tuple[np.ndarray, np.ndarray]]:
        qc_samples = []

        def _worker(i: int):
            im, mk = generate_one(i, is_pos=is_pos, seed=args.seed * 10000 + (0 if is_pos else 5000) + i)
            if not is_pos:
                assert int(mk.sum()) == 0, f"Negative leak in {name}_{i}"
            else:
                frac = float((mk > 127).mean())
                if not (0.03 <= frac <= 0.92):
                    # Retry deterministically if random placement clipped out
                    im, mk = generate_one(i, is_pos=True, seed=args.seed * 99991 + i)
            q = 78 + (i % 18)
            cv2.imwrite(str(im_d / f"{name}_{i:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, q])
            cv2.imwrite(str(mk_d / f"{name}_{i:05d}.png"), mk)
            return (im, mk) if i < 4 else None

        with ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(_worker, range(count)):
                if res is not None:
                    qc_samples.append(res)
        return qc_samples

    print(f"Generating synth_doc_plus_distractors={args.pos}, synth_tech_neg={args.neg} ...")
    pos_qc = _run_bucket("docdist", args.pos, True, pos_im, pos_mk)
    neg_qc = _run_bucket("techneg", args.neg, False, neg_im, neg_mk)

    # Build 4x4 QC contact sheet (raw | green mask overlay)
    rows = []
    for samples, label in ((pos_qc[:4], "POS+DIST"), (neg_qc[:4], "TECH_NEG")):
        row_tiles = []
        for im, mk in samples:
            small = cv2.resize(im, (180, 180), interpolation=cv2.INTER_AREA)
            ov = small.copy()
            m180 = cv2.resize(mk, (180, 180), interpolation=cv2.INTER_NEAREST) > 127
            ov[m180] = (0.55 * ov[m180] + 0.45 * np.array([0, 225, 95])).astype(np.uint8)
            cv2.putText(ov, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(ov, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            row_tiles.append(np.hstack([small, ov]))
        # 2 pairs per row
        rows.append(np.hstack(row_tiles[:2]))
        rows.append(np.hstack(row_tiles[2:4]))
    cv2.imwrite(str(QC_OUT), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])

    # Pack into single tar (root: distractor_pack_640/)
    with tarfile.open(TAR_OUT, "w") as tf:
        tf.add(OUT_ROOT, arcname="distractor_pack_640")

    print(f"DONE -> pos={args.pos}, neg={args.neg}")
    print(f"QC sheet -> {QC_OUT}")
    print(f"Tar pack -> {TAR_OUT} ({TAR_OUT.stat().st_size / (1024 * 1024):.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
