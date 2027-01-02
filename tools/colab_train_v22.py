#!/usr/bin/env python3
"""
Clean v2.2.2 Colab A100/L4 Trainer (Apache-2.0, 100% pure-XNNPACK ONNX export).

Major v2.2.2 upgrades:
  1. Adds `uvdoc_ccby` (2,565 unique-geometry CC-BY-4.0 ETH Zurich 3D crumpled/curved colored
     magazines, posters, books, flyers, receipts) & trims `school_notebooks_RU` to 450 x 1
     (eliminates white-lined-notebook dominance that blinded v2.2.1 on colored covers!).
  2. Anti-cutout-cheat realism pipeline (`tools/augment_hard_cases.py`):
     - 3D perspective tilt (+-5%), 1px halo erosion, Lab color-temp/exposure harmonization,
       shared post-composite blur/ISO/JPEG noise, and white-desk organic non-doc distractor blobs
       (crushing `20261222_sock_on_desk` false positives!).
  3. TRUE software speedups (removes CPU Albumentations bottleneck completely!):
     - Preloads `train_scene_bgs` as compressed JPEG bytes in RAM (~100 MB, zero disk seeks).
     - Uses `cv2.IMREAD_REDUCED_COLOR_2` fast libjpeg DCT decode when `img_size <= 256`.
     - Vectorized GPU batch augmentation (`gpu_batch_augment`: rot90, hflip, vflip,
       `F.affine_grid`/`grid_sample`, brightness/contrast/gamma/channel-gain jitter, directional
       shadow band, ImageNet normalize directly on CUDA!).
  4. Positives-only Dice + negative top-15% hard-pixel OHEM BCE + ModelEMA(0.996) +
     per-epoch Drive `--resume` + `KeyboardInterrupt` GPU safety + `dynamo=False` ONNX export.

Supports:
  --target live256     -> MobileNetV4-Small + LiteBNFPN(64, 32) dual-head (probs + doc_prob)
  --target stage2_512  -> MobileNetV4-Medium/Large + LiteBNFPN(128, 48) single-head (probs 512x512)
  --target both        -> trains both sequentially
  --dry-run            -> builds dataset, checks zero leakage, runs 2 train steps, exits 0
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# Prevent OpenCV/OpenCL thread-pool mutex deadlocks across Linux DataLoader fork()!
cv2.setNumThreads(0)
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import augment_hard_cases as aug_hc  # noqa: E402
import fetch_cord_v2_roi as cord_fetch  # noqa: E402
import fetch_uvdoc_from_manifest as uvdoc_fetch  # noqa: E402

DRIVE_ROOT = Path("/content/drive/MyDrive/DocScanAI-v2-private")
DEFAULT_WORK_DIR = Path("/content/train_v22_work")
OUT_DIR = DRIVE_ROOT / "clean_v22" / "models"
DENYLIST_PATH = REPO_ROOT / "tools" / "v22_denylist.json"
UVDOC_MANIFEST_PATH = REPO_ROOT / "tools" / "uvdoc_ccby_clean_manifest.json"
TEACHER_CKPT = DRIVE_ROOT / "checkpoints" / "stage2_convnext_small_640" / "best.pt"

MEAN_RGB = (0.485, 0.456, 0.406)
STD_RGB = (0.229, 0.224, 0.225)
BANNED_XNNPACK_OPS = {"LayerNormalization", "InstanceNormalization", "Erf", "Shape", "Slice"}
SCENE_BG_TAGS = {"indoor", "abo", "coco"}

# Swap probabilities per positive bucket tag (balances native camera edges vs room/rug diversity)
BUCKET_SWAP_PROB = {
    "uvdoc": 0.30,    # 70% native UVDoc 3D lighting/shadows, 30% placed on real room/rug scenes
    "owner": 0.55,    # 45% native owner camera, 55% room/rug/CC0 swap
    "snru": 0.65,     # mostly swapped off plain white desk
    "sd15": 0.50,     # diversify the 3-4 office tables
    "receipt": 0.55,  # synthetic receipt/PDF placed on real room/rug scenes (narrow/small scales)
    "cord": 0.45,     # real CC-BY-4.0 CORD-v2 receipts (55% native table/hand, 45% room/rug swap)
    "spiral": 0.25,   # synthetic spiral sliver placed on real room/rug scenes
}


def load_denylist() -> tuple[set[str], dict[str, set[str]]]:
    if not DENYLIST_PATH.is_file():
        print(f"  [warn] denylist not found at {DENYLIST_PATH}; proceeding without extra excludes")
        return set(), {}
    raw = json.loads(DENYLIST_PATH.read_text(encoding="utf-8"))
    excluded_buckets = {str(b).strip().lower() for b in raw.get("excluded_buckets", [])}
    exclude_files = {str(k): {str(f) for f in v} for k, v in raw.get("exclude_files", {}).items()}
    print(f"Loaded denylist v{raw.get('version', '?')}: {len(excluded_buckets)} excluded buckets, {sum(len(v) for v in exclude_files.values())} excluded files")
    return excluded_buckets, exclude_files


def extract_if_present(tar_path: Path, marker_dir: Path, work_dir: Path) -> bool:
    if marker_dir.is_dir() and any(marker_dir.rglob("*.jpg")):
        return True
    if not tar_path.is_file():
        print(f"  [skip] missing tar: {tar_path}")
        return False
    marker_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Extracting {tar_path.name} ({tar_path.stat().st_size / (1024*1024):.1f} MB)...")
    subprocess.run(["tar", "-xf", str(tar_path), "-C", str(work_dir)], check=True)
    return True


def is_clean_cc0_texture(img_path: Path) -> bool:
    """Rejects textures with black padding on ANY of the 4 outer edges."""
    im = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if im is None or im.shape[0] < 64 or im.shape[1] < 64:
        return False
    b = 8
    edges = (im[:b, :, :], im[-b:, :, :], im[:, :b, :], im[:, -b:, :])
    return all(float(e.mean()) >= 12.0 for e in edges)


def collect_pairs_and_textures(
    work_dir: Path,
    skip_extract: bool = False,
) -> tuple[dict[str, list[tuple[Path, Path | None, float, int, bool, str]]], list[np.ndarray]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    if not skip_extract:
        extract_if_present(DRIVE_ROOT / "clean_v22" / "clean_v22_local_owner_and_cc0.tar", work_dir / "clean_v22" / "owner_real", work_dir)
        extract_if_present(DRIVE_ROOT / "clean_v22" / "clean_v22_public_640.tar", work_dir / "clean_v22" / "school_notebooks_RU", work_dir)
        uv_dir = work_dir / "clean_v22" / "uvdoc_ccby"
        uv_tar = DRIVE_ROOT / "clean_v22" / "clean_v22_uvdoc_ccby_640.tar"
        if not extract_if_present(uv_tar, uv_dir, work_dir) and UVDOC_MANIFEST_PATH.is_file():
            uvdoc_fetch.fetch_uvdoc_clean(
                out_dir=uv_dir,
                manifest_path=UVDOC_MANIFEST_PATH,
                cache_tar_path=uv_tar if DRIVE_ROOT.is_dir() else None,
                workers=16,
            )
        cord_dir = work_dir / "clean_v22" / "cord_v2_ccby"
        cord_tar = DRIVE_ROOT / "clean_v22" / "clean_v22_cord_v2_640.tar"
        if not extract_if_present(cord_tar, cord_dir, work_dir):
            try:
                cord_fetch.fetch_cord_v2_roi(
                    out_dir=cord_dir,
                    cache_tar_path=cord_tar if DRIVE_ROOT.is_dir() else None,
                    max_side=640,
                    mode="parquet",
                )
            except Exception as exc:
                print(f"  [warn] CORD-v2 harvest skipped ({exc})")
        extract_if_present(DRIVE_ROOT / "clean_v22" / "clean_v22_abo_hard_neg_640.tar", work_dir / "clean_v22" / "abo_hard_neg_ccby", work_dir)
        extract_if_present(DRIVE_ROOT / "commercial_data_640.tar", work_dir / "commercial_data_640", work_dir)

    excluded_buckets, exclude_files = load_denylist()

    # 1. Flat CC0 textures (denylist + strict 4-edge check, preloaded into RAM <= 640px)
    tex_dir = work_dir / "clean_v22" / "cc0_textures_flat"
    tex_deny = exclude_files.get("cc0_textures_flat", set())
    cc0_textures_ram: list[np.ndarray] = []
    if tex_dir.is_dir():
        for p in sorted(tex_dir.glob("*.jpg")):
            if p.name in tex_deny or not is_clean_cc0_texture(p):
                continue
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is None:
                continue
            if max(im.shape[:2]) > 640:
                sc = 640.0 / max(im.shape[:2])
                im = cv2.resize(im, (int(round(im.shape[1] * sc)), int(round(im.shape[0] * sc))), interpolation=cv2.INTER_AREA)
            cc0_textures_ram.append(im)
    print(f"Clean CC0 flat textures preloaded into RAM: {len(cc0_textures_ram)}")

    # Bucket tuple: (image_path, mask_path_or_none, is_doc, repeat, is_real, tag)
    buckets: dict[str, list[tuple[Path, Path | None, float, int, bool, str]]] = {}

    def add_pos_folder(
        folder: Path,
        deny_key: str,
        label: str,
        tag: str,
        repeat: int = 1,
        is_real: bool = True,
        max_items: int = 0,
    ) -> int:
        im_dir, mk_dir = folder / "images", folder / "masks"
        if not im_dir.is_dir() or not mk_dir.is_dir():
            return 0
        skip = exclude_files.get(deny_key, set())
        items: list[tuple[Path, Path | None, float, int, bool, str]] = []
        skipped_n = 0
        for ip in sorted(im_dir.glob("*.jpg")):
            if ip.name in skip:
                skipped_n += 1
                continue
            mp = mk_dir / f"{ip.stem}.png"
            if mp.is_file():
                items.append((ip, mp, 1.0, repeat, is_real, tag))
        if max_items > 0 and len(items) > max_items:
            items = random.Random(42).sample(items, max_items)
            items.sort(key=lambda t: t[0])
        if items:
            buckets[label] = items
        print(f"  [+] {label:40s}: {len(items):5d} unique (deny={skipped_n:4d}, x{repeat:2d}, tag={tag})")
        return len(items)

    def add_neg_folder(
        folder: Path,
        deny_key: str,
        label: str,
        tag: str,
        repeat: int = 1,
        is_real: bool = True,
        max_items: int = 0,
    ) -> int:
        im_dir = folder / "images" if (folder / "images").is_dir() else folder
        if not im_dir.is_dir():
            return 0
        skip = exclude_files.get(deny_key, set())
        items: list[tuple[Path, Path | None, float, int, bool, str]] = []
        skipped_n = 0
        for ip in sorted(im_dir.glob("*.jpg")):
            if ip.name in skip:
                skipped_n += 1
                continue
            items.append((ip, None, 0.0, repeat, is_real, tag))
        if max_items > 0 and len(items) > max_items:
            items = random.Random(42).sample(items, max_items)
            items.sort(key=lambda t: t[0])
        if items:
            buckets[label] = items
        print(f"  [-] {label:40s}: {len(items):5d} unique (deny={skipped_n:4d}, x{repeat:2d}, tag={tag})")
        return len(items)

    # Core v2.2.3 diverse real positives (UVDoc colored covers + CORD-v2 real receipts + owner + trimmed notebooks)
    add_pos_folder(work_dir / "clean_v22" / "uvdoc_ccby", "uvdoc_ccby", "uvdoc_ccby (CC-BY-4.0)", tag="uvdoc", repeat=2, is_real=True)
    add_pos_folder(work_dir / "clean_v22" / "cord_v2_ccby", "cord_v2_ccby", "cord_v2_ccby (CC-BY-4.0)", tag="cord", repeat=4, is_real=True)
    add_pos_folder(work_dir / "clean_v22" / "owner_real", "owner_real", "owner_real (v2.2)", tag="owner", repeat=14, is_real=True)
    add_pos_folder(work_dir / "clean_v22" / "school_notebooks_RU", "school_notebooks_RU", "school_notebooks_RU (MIT)", tag="snru", repeat=1, is_real=True, max_items=450)

    # Core REAL indoor negatives (also preloaded as JPEG bytes in RAM for anti-shortcut backgrounds!)
    add_neg_folder(work_dir / "clean_v22" / "indoor_rooms", "indoor_rooms", "indoor_rooms (MIT)", tag="indoor", repeat=1, is_real=True, max_items=1500)
    add_neg_folder(work_dir / "clean_v22" / "abo_rooms", "abo_rooms", "abo_rooms_rugs (CC-BY-4.0)", tag="abo", repeat=5, is_real=True)
    # Real white-studio / everyday object hard negatives (DO NOT add "abo_obj" to SCENE_BG_TAGS!)
    add_neg_folder(work_dir / "clean_v22" / "abo_hard_neg_ccby", "abo_hard_neg_ccby", "abo_hard_neg_ccby (CC-BY-4.0)", tag="abo_obj", repeat=2, is_real=True)

    comm_specs = {
        "sd15": ("pos", 750, 1, True, "sd15"),
        "synth_flat_receipt": ("pos", 450, 1, False, "receipt"),
        "synth_spiral_sliver": ("pos", 500, 1, False, "spiral"),
        "coco_neg": ("neg", 0, 1, True, "coco"),
        "synth_white_desk_neg": ("neg", 350, 1, False, "desk_neg"),
    }
    comm_root = work_dir / "commercial_data_640"
    if comm_root.is_dir():
        for sub in sorted(p for p in comm_root.iterdir() if p.is_dir()):
            rel_key = f"commercial_data_640/{sub.name}"
            if rel_key.lower() in excluded_buckets or sub.name.lower() in excluded_buckets:
                print(f"  [skip] {rel_key} (excluded by denylist)")
                continue
            spec = comm_specs.get(sub.name)
            if spec is None:
                print(f"  [skip] {rel_key} (not in v2.2.2 curated recipe)")
                continue
            kind, cap, rep, is_real, tag = spec
            if kind == "pos":
                add_pos_folder(sub, rel_key, rel_key, tag=tag, repeat=rep, is_real=is_real, max_items=cap)
            else:
                add_neg_folder(sub, rel_key, rel_key, tag=tag, repeat=rep, is_real=is_real, max_items=cap)

    return buckets, cc0_textures_ram


def stratified_unique_split(
    buckets: dict[str, list[tuple[Path, Path | None, float, int, bool, str]]],
    val_frac: float = 0.05,
    seed: int = 42,
) -> tuple[
    list[tuple[Path, Path | None, float, bool, str]],
    list[tuple[Path, Path | None, float, bool, str]],
    list[Path],
]:
    rng = random.Random(seed)
    train_pairs: list[tuple[Path, Path | None, float, bool, str]] = []
    val_pairs: list[tuple[Path, Path | None, float, bool, str]] = []
    train_scene_bg_set: set[Path] = set()

    for key in sorted(buckets.keys()):
        items = list(buckets[key])
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_frac))) if len(items) >= 20 else 0
        for ip, mp, is_doc, _rep, is_real, tag in items[:n_val]:
            val_pairs.append((ip, mp, is_doc, is_real, tag))
        for ip, mp, is_doc, rep, is_real, tag in items[n_val:]:
            for _ in range(rep):
                train_pairs.append((ip, mp, is_doc, is_real, tag))
            if tag in SCENE_BG_TAGS and mp is None:
                train_scene_bg_set.add(ip)

    rng.shuffle(train_pairs)
    rng.shuffle(val_pairs)
    train_scene_bgs = sorted(train_scene_bg_set)

    train_set = {p[0] for p in train_pairs}
    val_set = {p[0] for p in val_pairs}
    assert train_set.isdisjoint(val_set), f"Train/val leakage: {len(train_set & val_set)} overlaps!"
    assert train_scene_bg_set.isdisjoint(val_set), f"Scene-bg/val leakage: {len(train_scene_bg_set & val_set)} overlaps!"
    return train_pairs, val_pairs, train_scene_bgs


def preload_scene_jpegs_ram(paths: list[Path]) -> list[bytes]:
    blobs: list[bytes] = []
    total_b = 0
    for p in paths:
        try:
            b = p.read_bytes()
            blobs.append(b)
            total_b += len(b)
        except OSError:
            continue
    print(f"Preloaded {len(blobs)} train scene backgrounds as compressed JPEG bytes in RAM ({total_b / (1024*1024):.1f} MB)")
    return blobs


def _dataloader_worker_init(_worker_id: int) -> None:
    """Prevents OpenCV thread oversubscription (8 workers x 12 threads) on Linux/Colab."""
    cv2.setNumThreads(1)
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass


def gpu_batch_augment(x, y_m, is_train: bool):
    """
    Zero-sync vectorized GPU-side batch augmentation + ImageNet normalization.
    Accepts `x` as uint8 `[0..255]` or float32 `[0, 1]` (`[B, 3, H, W]` RGB) and
    `y_m` as uint8/float32 `{0, 1}` (`[B, 1, H, W]`). Zero `.item()` / `.any()` CUDA syncs!
    """
    import torch
    import torch.nn.functional as F

    if x.dtype == torch.uint8:
        x = x.float().mul_(1.0 / 255.0)
    elif x.dtype != torch.float32:
        x = x.float()
    if y_m.dtype != torch.float32:
        y_m = y_m.float()

    device = x.device
    B, _C, H, W = x.shape

    if is_train:
        # 1. Branchless per-sample horizontal/vertical flips + CPU-coin-flip batch rot90 (zero CUDA sync!)
        fl_h = torch.rand(B, 1, 1, 1, device=device) < 0.5
        x = torch.where(fl_h, torch.flip(x, dims=[3]), x)
        y_m = torch.where(fl_h, torch.flip(y_m, dims=[3]), y_m)

        fl_v = torch.rand(B, 1, 1, 1, device=device) < 0.25
        x = torch.where(fl_v, torch.flip(x, dims=[2]), x)
        y_m = torch.where(fl_v, torch.flip(y_m, dims=[2]), y_m)

        if random.random() < 0.50:
            k = random.randint(1, 3)
            x = torch.rot90(x, k=k, dims=[2, 3])
            y_m = torch.rot90(y_m, k=k, dims=[2, 3])

        # 2. Branchless vectorized mild affine (scale 0.85..1.06, translate +-4%, rotate +-12 deg)
        do_aff = torch.rand(B, device=device) < 0.45
        angles = (torch.rand(B, device=device) * 2.0 - 1.0) * (12.0 * math.pi / 180.0)
        scales = torch.empty(B, device=device).uniform_(0.85, 1.06)
        tx = torch.empty(B, device=device).uniform_(-0.08, 0.08)
        ty = torch.empty(B, device=device).uniform_(-0.08, 0.08)
        cos_a = torch.cos(angles) / scales
        sin_a = torch.sin(angles) / scales
        theta = torch.zeros(B, 2, 3, device=device, dtype=x.dtype)
        theta[:, 0, 0] = torch.where(do_aff, cos_a, torch.ones_like(cos_a))
        theta[:, 0, 1] = torch.where(do_aff, -sin_a, torch.zeros_like(sin_a))
        theta[:, 1, 0] = torch.where(do_aff, sin_a, torch.zeros_like(sin_a))
        theta[:, 1, 1] = torch.where(do_aff, cos_a, torch.ones_like(cos_a))
        theta[:, 0, 2] = torch.where(do_aff, tx, torch.zeros_like(tx))
        theta[:, 1, 2] = torch.where(do_aff, ty, torch.zeros_like(ty))
        grid = F.affine_grid(theta, size=x.size(), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        y_m = F.grid_sample(y_m, grid, mode="nearest", padding_mode="reflection", align_corners=False)

        # 3. Vectorized brightness, contrast, per-channel color gain & gamma jitter
        br = torch.empty(B, 1, 1, 1, device=device).uniform_(-0.18, 0.18)
        co = torch.empty(B, 1, 1, 1, device=device).uniform_(0.78, 1.24)
        cg = torch.empty(B, 3, 1, 1, device=device).uniform_(0.90, 1.10)
        mean_x = x.mean(dim=(2, 3), keepdim=True)
        x = (x - mean_x) * co + mean_x + br
        x = x * cg
        x = x.clamp(0.0, 1.0)
        if random.random() < 0.35:
            gamma = torch.empty(B, 1, 1, 1, device=device).uniform_(0.80, 1.25)
            x = x.clamp(1e-5, 1.0).pow(gamma)

        # 4. Branchless vectorized soft directional room shadow band (p=0.35)
        do_sh = torch.rand(B, 1, 1, device=device) < 0.35
        ang = torch.empty(B, 1, 1, device=device).uniform_(0.0, math.pi)
        gy = torch.linspace(-1.0, 1.0, H, device=device).view(1, H, 1)
        gx = torch.linspace(-1.0, 1.0, W, device=device).view(1, 1, W)
        proj = gx * torch.cos(ang) + gy * torch.sin(ang)
        off = torch.empty(B, 1, 1, device=device).uniform_(-0.35, 0.35)
        soft = torch.empty(B, 1, 1, device=device).uniform_(0.14, 0.30)
        dark = torch.empty(B, 1, 1, device=device).uniform_(0.62, 0.85)
        band = torch.sigmoid((proj - off) / soft)
        mult = torch.where(do_sh, 1.0 - (1.0 - dark) * band, torch.ones_like(band))
        x = (x * mult.unsqueeze(1)).clamp(0.0, 1.0)

    mean = torch.tensor(MEAN_RGB, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(STD_RGB, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std, y_m


def build_student_model(encoder_name: str, dual_head: bool, fpn_ch: int, s2_ch: int):
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ConvBNReLU(nn.Sequential):
        def __init__(self, in_c: int, out_c: int, k: int = 1, g: int = 1):
            super().__init__(
                nn.Conv2d(in_c, out_c, kernel_size=k, padding=k // 2, groups=g, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

    class DWPWBNReLU(nn.Sequential):
        def __init__(self, c: int):
            super().__init__(ConvBNReLU(c, c, k=3, g=c), ConvBNReLU(c, c, k=1, g=1))

    class PureXnnpackFPNStudent(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = timm.create_model(encoder_name, pretrained=True, features_only=True)
            chs = self.encoder.feature_info.channels()
            assert len(chs) == 5, f"Expected 5 feature stages, got {chs} for {encoder_name}"
            c1, c2, c3, c4, c5 = chs
            self.lat5 = ConvBNReLU(c5, fpn_ch, k=1)
            self.lat4 = ConvBNReLU(c4, fpn_ch, k=1)
            self.lat3 = ConvBNReLU(c3, fpn_ch, k=1)
            self.lat2 = ConvBNReLU(c2, fpn_ch, k=1)
            self.smooth2 = DWPWBNReLU(fpn_ch)
            self.proj2to1 = ConvBNReLU(fpn_ch, s2_ch, k=1)
            self.lat1 = ConvBNReLU(c1, s2_ch, k=1)
            self.smooth1 = DWPWBNReLU(s2_ch)
            self.seg_head = nn.Conv2d(s2_ch, 1, kernel_size=1)
            self.dual_head = dual_head
            if dual_head:
                self.doc_head = nn.Sequential(
                    nn.Linear(c5, 128),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.15),
                    nn.Linear(128, 1),
                )

        def forward(self, x):
            f1, f2, f3, f4, f5 = self.encoder(x)
            p5 = self.lat5(f5)
            p4 = self.lat4(f4) + F.interpolate(p5, scale_factor=2.0, mode="bilinear", align_corners=False)
            p3 = self.lat3(f3) + F.interpolate(p4, scale_factor=2.0, mode="bilinear", align_corners=False)
            p2 = self.smooth2(self.lat2(f2) + F.interpolate(p3, scale_factor=2.0, mode="bilinear", align_corners=False))
            p1 = self.smooth1(self.lat1(f1) + F.interpolate(self.proj2to1(p2), scale_factor=2.0, mode="bilinear", align_corners=False))
            mask_logits = F.interpolate(self.seg_head(p1), scale_factor=2.0, mode="bilinear", align_corners=False)
            if self.dual_head:
                gap = f5.mean(dim=(2, 3))
                doc_logits = self.doc_head(gap)
                return mask_logits, doc_logits
            return mask_logits

    return PureXnnpackFPNStudent()


class ModelEMA:
    def __init__(self, model, decay: float = 0.996):
        import torch

        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.updates = 0
        self._torch = torch

    def update(self, model) -> None:
        with self._torch.no_grad():
            self.updates += 1
            d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
            msd = model.state_dict()
            for k, v in self.ema.state_dict().items():
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
                else:
                    v.copy_(msd[k])


def compute_selection_score(
    mean_iou: float,
    p10_iou: float,
    miss50_rate: float,
    neg_fp: float,
    dual_head: bool = False,
    doc_fpr: float = 0.0,
    doc_fnr: float = 0.0,
) -> float:
    """Tail-protected checkpoint selection score penalizing bimodal 0.0000 misses."""
    return (
        mean_iou
        + 0.10 * p10_iou
        - 0.35 * miss50_rate
        - 2.0 * neg_fp
        - (0.15 * (doc_fpr + doc_fnr) if dual_head else 0.0)
    )


def compute_kd_loss(student_logits, teacher_probs):
    """Clean-room soft-label binary cross-entropy distillation loss (handles spatial resize)."""
    import torch.nn.functional as F

    tp = teacher_probs.float()
    sl = student_logits.float()
    if tp.shape[-2:] != sl.shape[-2:]:
        tp = F.interpolate(tp, size=sl.shape[-2:], mode="area")
    return F.binary_cross_entropy_with_logits(sl, tp.clamp(0.0, 1.0))


def compute_seg_loss(
    m_log,
    y_m,
    y_d,
    bce_none,
    neg_ohem_frac: float = 0.15,
    boundary_weight: float = 1.5,
    neg_weight: float = 1.0,
):
    """
    Branchless, zero-sync positives-only Dice + boundary-aware BCE plus negative top-15% hard-pixel
    OHEM BCE. Adds zero mobile inference overhead; morphological 5px boundary band is extracted on
    GPU via `F.max_pool2d` inside `torch.no_grad()`.
    """
    import torch
    import torch.nn.functional as F

    lm = m_log.float()
    ym = y_m.float()
    pos_f = (y_d.squeeze(1) > 0.5).float()
    neg_f = 1.0 - pos_f

    bce_map = bce_none(lm, ym)
    if boundary_weight > 0.0:
        with torch.no_grad():
            dil = F.max_pool2d(ym, kernel_size=5, stride=1, padding=2)
            ero = 1.0 - F.max_pool2d(1.0 - ym, kernel_size=5, stride=1, padding=2)
            edge_band = ((dil - ero) > 0.5).float()
            w_map = 1.0 + boundary_weight * edge_band
        bce_pos_mean = (bce_map * w_map).flatten(1).sum(dim=1) / w_map.flatten(1).sum(dim=1).clamp(min=1.0)
    else:
        bce_pos_mean = bce_map.flatten(1).mean(dim=1)

    bce_flat = bce_map.flatten(1)
    bce_mean = bce_flat.mean(dim=1)

    p = torch.sigmoid(lm)
    inter = (p * ym).sum(dim=(1, 2, 3))
    union = p.sum(dim=(1, 2, 3)) + ym.sum(dim=(1, 2, 3))
    dice_per_sample = 1.0 - (2.0 * inter + 1.0) / (union + 1.0)
    pos_loss = bce_pos_mean + dice_per_sample

    k = max(1, int(round(bce_flat.size(1) * neg_ohem_frac)))
    hard_bce = bce_flat.topk(k, dim=1).values.mean(dim=1)
    neg_loss = 0.5 * bce_mean + 0.5 * hard_bce

    return (pos_f * pos_loss + (neg_weight * neg_f) * neg_loss).mean()


def export_w16_with_xnnpack_audit(model, img_size: int, dual_head: bool, out_w16: Path) -> dict:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import onnxruntime as ort
    import torch
    import torch.nn as nn

    class WrapProb(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            out = self.net(x)
            if dual_head:
                return torch.sigmoid(out[0]), torch.sigmoid(out[1])
            return torch.sigmoid(out)

    cpu_net = WrapProb(model.cpu().float().eval()).eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    out_w16.parent.mkdir(parents=True, exist_ok=True)
    fp32_tmp = out_w16.parent / f".{out_w16.stem}_fp32_tmp.onnx"
    out_names = ["probs", "doc_prob"] if dual_head else ["probs"]
    try:
        torch.onnx.export(
            cpu_net, dummy, str(fp32_tmp),
            input_names=["input"], output_names=out_names,
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            cpu_net, dummy, str(fp32_tmp),
            input_names=["input"], output_names=out_names,
            opset_version=17, do_constant_folding=True,
        )

    m = onnx.load(str(fp32_tmp))
    ops = Counter(n.op_type for n in m.graph.node)
    banned_found = BANNED_XNNPACK_OPS.intersection(ops.keys())
    assert not banned_found, f"XNNPACK-breaking ops found: {banned_found}"
    print(f"  XNNPACK op-purity PASS (zero banned ops): {dict(sorted(ops.items()))}")

    new_inits, cast_nodes = [], []
    converted = 0
    for init in m.graph.initializer:
        if init.data_type == TensorProto.FLOAT and len(init.dims) >= 2:
            arr = numpy_helper.to_array(init)
            if arr.size >= 256:
                f16_arr = arr.astype(np.float16)
                if not np.isfinite(f16_arr).all():
                    continue
                f16_name = init.name + "__f16"
                new_inits.append(numpy_helper.from_array(f16_arr, name=f16_name))
                cast_nodes.append(helper.make_node("Cast", inputs=[f16_name], outputs=[init.name], to=TensorProto.FLOAT))
                converted += 1
    if cast_nodes:
        keep = {c.output[0] for c in cast_nodes}
        kept_inits = [i for i in m.graph.initializer if i.name not in keep]
        del m.graph.initializer[:]
        m.graph.initializer.extend(kept_inits + new_inits)
        nodes = list(m.graph.node)
        del m.graph.node[:]
        m.graph.node.extend(cast_nodes + nodes)
    onnx.checker.check_model(m)
    out_w16.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out_w16), save_as_external_data=False)
    try:
        fp32_tmp.unlink(missing_ok=True)
    except OSError:
        pass

    with torch.no_grad():
        pt_raw = cpu_net(dummy)
        pt_list = [t.numpy() for t in (pt_raw if dual_head else (pt_raw,))]
    sess = ort.InferenceSession(str(out_w16), providers=["CPUExecutionProvider"])
    outs = sess.run(out_names, {"input": dummy.numpy()})
    max_diffs = {}
    for n, pt_o, ort_o in zip(out_names, pt_list, outs):
        assert np.isfinite(ort_o).all(), f"Non-finite ORT output for {n}!"
        diff = float(np.max(np.abs(pt_o - ort_o)))
        max_diffs[n] = round(diff, 6)
        assert diff < 1e-2, f"PyTorch vs ORT W16 parity failed for {n}: max_diff={diff:.6f}"
    shapes = {n: list(o.shape) for n, o in zip(out_names, outs)}
    return {
        "w16_mb": round(out_w16.stat().st_size / (1024 * 1024), 2),
        "converted_weights": converted,
        "op_histogram": dict(sorted(ops.items())),
        "output_shapes": shapes,
        "pt_ort_max_diff": max_diffs,
    }


def make_dataset(
    pairs: list[tuple[Path, Path | None, float, bool, str]],
    img_size: int,
    is_train: bool,
    cc0_textures_ram: list[np.ndarray],
    scene_jpegs_ram: list[bytes],
    stripe_prob: float,
    photo_page_prob: float = 0.08,
):
    import torch
    from torch.utils.data import Dataset

    class CleanV222Dataset(Dataset):
        def __init__(self):
            self.pairs = pairs
            self.is_train = is_train

        def __len__(self):
            return len(self.pairs)

        def _decode_scene_bg(self, rng: random.Random) -> np.ndarray | None:
            if not scene_jpegs_ram:
                return None
            blob = rng.choice(scene_jpegs_ram)
            arr = np.frombuffer(blob, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)

        def __getitem__(self, idx):
            rng = random.Random() if self.is_train else random.Random(idx)
            ip, mp, is_doc, is_real, tag = self.pairs[idx]

            swap_p = BUCKET_SWAP_PROB.get(tag, 0.30) if (self.is_train and mp is not None) else 0.0
            will_swap = (mp is not None) and self.is_train and (rng.random() < swap_p)
            will_desk_blob = (mp is None) and self.is_train and (tag == "desk_neg") and cc0_textures_ram and (rng.random() < 0.55)

            # Decode full 640px frame to match Android RgbTensorPrep.kt resize parity & avoid double-aliasing masks.
            bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
            if bgr is None:
                return (
                    torch.zeros((3, img_size, img_size), dtype=torch.uint8),
                    torch.zeros((1, img_size, img_size), dtype=torch.uint8),
                    torch.tensor([0.0], dtype=torch.float32),
                )

            h, w = bgr.shape[:2]
            if mp is not None:
                m_raw = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if m_raw is None:
                    msk = np.zeros((h, w), dtype=np.uint8)
                    is_doc = 0.0
                else:
                    if will_swap and m_raw.shape[:2] != (h, w):
                        m_raw = cv2.resize(m_raw, (w, h), interpolation=cv2.INTER_NEAREST)
                    msk = (m_raw > 127).astype(np.uint8) * 255

                if will_swap and m_raw is not None:
                    if tag in ("uvdoc", "receipt", "spiral", "cord"):
                        bg = self._decode_scene_bg(rng)
                        if bg is not None:
                            if tag in ("receipt", "cord"):
                                sc_rng = (0.20, 0.92) if rng.random() < 0.85 else (1.0, 1.0)
                                ar_jit = 0.30 if tag == "receipt" else 0.20
                            else:
                                sc_rng = (0.26, 0.98) if rng.random() < 0.75 else (1.0, 1.0)
                                ar_jit = 0.15 if tag == "spiral" else 0.0
                            bgr, msk = aug_hc.composite_on_background(
                                bgr, msk, bg, rng,
                                vivid=(rng.random() < 0.25),
                                add_cast_shadow=(rng.random() < 0.35),
                                is_scene_bg=True,
                                scale_range=sc_rng,
                                unified_camera=True,
                                aspect_jitter=ar_jit,
                            )
                    else:
                        use_scene = bool(scene_jpegs_ram) and (rng.random() < 0.58 or not cc0_textures_ram)
                        if use_scene:
                            bg = self._decode_scene_bg(rng)
                            if bg is not None:
                                bgr, msk = aug_hc.composite_on_background(
                                    bgr, msk, bg, rng,
                                    vivid=(rng.random() < 0.30),
                                    add_cast_shadow=(rng.random() < 0.35),
                                    is_scene_bg=True,
                                    scale_range=(0.28, 0.98) if rng.random() < 0.70 else (1.0, 1.0),
                                    unified_camera=True,
                                )
                        elif cc0_textures_ram:
                            bg = rng.choice(cc0_textures_ram)
                            bgr, msk = aug_hc.composite_on_background(
                                bgr, msk, bg, rng,
                                vivid=(rng.random() < 0.50),
                                add_cast_shadow=(rng.random() < 0.35),
                                is_scene_bg=False,
                                scale_range=(0.32, 0.98) if rng.random() < 0.55 else (1.0, 1.0),
                                unified_camera=True,
                            )

                if self.is_train and m_raw is not None:
                    if scene_jpegs_ram and photo_page_prob > 0.0 and rng.random() < photo_page_prob:
                        photo_bg = self._decode_scene_bg(rng)
                        if photo_bg is not None:
                            bgr = aug_hc.inject_photo_page_content(bgr, msk, photo_bg, rng)
                    elif rng.random() < stripe_prob:
                        bgr = aug_hc.inject_colored_header_stripe(bgr, msk, rng)
            else:
                if will_desk_blob:
                    bgr = aug_hc.make_white_desk_distractor_negative(bgr, rng.choice(cc0_textures_ram), rng)
                msk = np.zeros((bgr.shape[0], bgr.shape[1]), dtype=np.uint8)

            interp = cv2.INTER_AREA if (bgr.shape[1] > img_size or bgr.shape[0] > img_size) else cv2.INTER_LINEAR
            rgb = cv2.cvtColor(cv2.resize(bgr, (img_size, img_size), interpolation=interp), cv2.COLOR_BGR2RGB)
            msk_u8 = (cv2.resize(msk, (img_size, img_size), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
            x_t = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
            y_t = torch.from_numpy(msk_u8).unsqueeze(0)
            return x_t, y_t, torch.tensor([is_doc], dtype=torch.float32)

    return CleanV222Dataset()


def train_one(
    target_name: str,
    encoder_name: str,
    img_size: int,
    dual_head: bool,
    fpn_ch: int,
    s2_ch: int,
    train_pairs: list[tuple[Path, Path | None, float, bool, str]],
    val_pairs: list[tuple[Path, Path | None, float, bool, str]],
    cc0_textures_ram: list[np.ndarray],
    scene_jpegs_ram: list[bytes],
    args: argparse.Namespace,
    teacher_ckpt_override: Path | None = None,
) -> Path | None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    use_cuda = torch.cuda.is_available() and not args.dry_run
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if use_cuda else 0.0

    if args.dry_run:
        batch_size = 8
        num_workers = 0
    else:
        if args.batch_size > 0:
            batch_size = args.batch_size
        elif vram_gb >= 35:
            batch_size = 128 if img_size == 256 else 48
        elif vram_gb >= 20:
            batch_size = 96 if img_size == 256 else 32
        else:
            batch_size = 32 if img_size == 256 else 16
        num_workers = min(8, os.cpu_count() or 4)

    run_tag = str(getattr(args, "run_tag", "v224")).strip() or "v224"
    neg_ohem_frac = float(getattr(args, "neg_ohem_frac", 0.10))
    req_neg_w = float(getattr(args, "neg_weight", -1.0))
    neg_weight = req_neg_w if req_neg_w >= 0.0 else (0.85 if dual_head else 0.65)
    print(
        f"\n==================== TRAIN {run_tag} {target_name} ({encoder_name}, {img_size}px, "
        f"bs={batch_size}, nw={num_workers}, ep={args.epochs}, negW={neg_weight:.2f}, ohem={neg_ohem_frac:.2f}, dev={device}) ===================="
    )

    train_ds = make_dataset(train_pairs, img_size, True, cc0_textures_ram, scene_jpegs_ram, args.stripe_prob, getattr(args, "photo_page_prob", 0.08))
    val_ds = make_dataset(val_pairs, img_size, False, [], [], 0.0, 0.0)

    train_loader_kw = {
        "batch_size": batch_size,
        "shuffle": True,
        "drop_last": True,
        "num_workers": num_workers,
        "pin_memory": use_cuda,
        "persistent_workers": (num_workers > 0),
    }
    if num_workers > 0:
        train_loader_kw["worker_init_fn"] = _dataloader_worker_init
        train_loader_kw["prefetch_factor"] = 4
    train_loader = DataLoader(train_ds, **train_loader_kw)

    val_workers = min(4, num_workers)
    val_loader_kw = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": val_workers,
        "pin_memory": use_cuda,
        "persistent_workers": (val_workers > 0),
    }
    if val_workers > 0:
        val_loader_kw["worker_init_fn"] = _dataloader_worker_init
        val_loader_kw["prefetch_factor"] = 2
    val_loader = DataLoader(val_ds, **val_loader_kw)

    model = build_student_model(encoder_name, dual_head, fpn_ch, s2_ch).to(device)
    if use_cuda:
        model = model.to(memory_format=torch.channels_last)
    ema = ModelEMA(model, decay=0.996)
    train_net = model
    if use_cuda and getattr(args, "compile", False) and hasattr(torch, "compile"):
        print(f"  Enabling torch.compile(mode='default') for {target_name}...")
        train_net = torch.compile(model, mode="default")

    try:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, fused=use_cuda)
    except TypeError:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16))
    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    pos_tr = sum(1 for _, _, d, _, _ in train_pairs if d > 0.5)
    neg_tr = max(1, len(train_pairs) - pos_tr)
    doc_pos_w = torch.tensor([neg_tr / max(1, pos_tr)], device=device, dtype=torch.float32)
    bce_doc = nn.BCEWithLogitsLoss(pos_weight=doc_pos_w)
    boundary_w = float(getattr(args, "boundary_weight", 1.5))
    kd_weight = float(getattr(args, "kd_weight", 0.25)) if dual_head else 0.0
    teacher_ckpt = teacher_ckpt_override or getattr(args, "teacher_ckpt", None)
    teacher_net = None
    teacher_img_size = 512
    teacher_used = None
    if dual_head and kd_weight > 0.0 and teacher_ckpt is not None:
        t_path = Path(teacher_ckpt)
        if t_path.is_file():
            t_ck = torch.load(t_path, map_location="cpu", weights_only=False)
            t_enc = t_ck.get("encoder_name", getattr(args, "stage2_encoder", "mobilenetv4_conv_medium.e500_r256_in1k"))
            teacher_img_size = int(t_ck.get("img_size", 512))
            teacher_net = build_student_model(t_enc, False, 128, 48).to(device)
            teacher_net.load_state_dict(t_ck["model"])
            teacher_net.eval()
            for p in teacher_net.parameters():
                p.requires_grad_(False)
            if use_cuda:
                teacher_net = teacher_net.to(memory_format=torch.channels_last)
            teacher_used = str(t_path)
            print(f"  [KD] Enabled clean-room teacher={t_path.name} ({t_enc}, {teacher_img_size}px, kd_weight={kd_weight:.2f})")
        elif args.dry_run:
            print(f"  [KD] Skipping missing teacher in dry-run: {t_path}")
        else:
            print(f"  [KD] Warning: teacher checkpoint not found ({t_path}); training without KD")

    if args.dry_run:
        model.train()
        it = iter(train_loader)
        for step in range(1, 3):
            x, y_m, y_d = next(it)
            x, y_m = gpu_batch_augment(x, y_m, is_train=True)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            m_log = out[0] if dual_head else out
            loss = compute_seg_loss(
                m_log, y_m, y_d, bce_none,
                neg_ohem_frac=neg_ohem_frac,
                boundary_weight=boundary_w,
                neg_weight=neg_weight,
            )
            if dual_head:
                loss = loss + 0.35 * bce_doc(out[1], y_d)
            assert torch.isfinite(loss), f"Non-finite loss at dry-run step {step}: {loss}"
            loss.backward()
            opt.step()
            ema.update(model)
            pos_n = int((y_d > 0.5).sum().item())
            print(f"  [DRY-RUN] step {step}/2 | loss={loss.item():.4f} | batch_pos={pos_n}/{x.size(0)} | x={tuple(x.shape)} m_log={tuple(m_log.shape)}")
        if getattr(args, "verify_export", False):
            import tempfile

            with tempfile.TemporaryDirectory() as td:
                tmp_w16 = Path(td) / f"{target_name}_dryrun_w16.onnx"
                info = export_w16_with_xnnpack_audit(ema.ema, img_size, dual_head, tmp_w16)
                print(f"  [DRY-RUN EXPORT PASS] {target_name}: {info['w16_mb']} MB, shapes={info['output_shapes']}")
        return None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    last_ckpt = OUT_DIR / f"{target_name}_{run_tag}_last.pt"
    best_ckpt = OUT_DIR / f"{target_name}_{run_tag}_best.pt"
    out_w16 = OUT_DIR / f"{target_name}_{run_tag}_w16.onnx"
    out_metrics = OUT_DIR / f"{target_name}_{run_tag}_metrics.json"

    def _atomic_torch_save(payload: dict, path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    start_epoch = 1
    best_score = -1e9
    if args.resume and last_ckpt.is_file():
        ck_l = torch.load(last_ckpt, map_location=device, weights_only=False)
        ckpt_enc = ck_l.get("encoder_name")
        if ckpt_enc and ckpt_enc != encoder_name:
            raise RuntimeError(f"Resume encoder mismatch: ckpt={ckpt_enc} vs requested={encoder_name}")
        model.load_state_dict(ck_l["model"])
        ema.ema.load_state_dict(ck_l["ema"])
        ema.updates = int(ck_l.get("ema_updates", 0))
        opt.load_state_dict(ck_l["opt"])
        sched.load_state_dict(ck_l["sched"])
        sched.T_max = args.epochs
        if "scaler" in ck_l and ck_l["scaler"]:
            scaler.load_state_dict(ck_l["scaler"])
        start_epoch = int(ck_l["epoch"]) + 1
        best_score = float(ck_l.get("best_score", -1e9))
        print(f"  Resumed {target_name} from epoch {start_epoch - 1} (best_score={best_score:.4f})")

    def eval_net(net) -> tuple[float, float, float, float, float, float]:
        net.eval()
        pos_ious: list[float] = []
        neg_fp_sum = torch.zeros((), device=device, dtype=torch.float64)
        neg_cnt = torch.zeros((), device=device, dtype=torch.long)
        doc_fp_t = torch.zeros((), device=device, dtype=torch.long)
        doc_fn_t = torch.zeros((), device=device, dtype=torch.long)
        with torch.no_grad():
            for x, y_m, y_d in val_loader:
                x = x.to(device, non_blocking=True)
                y_m = y_m.to(device, non_blocking=True)
                y_d = y_d.to(device, non_blocking=True)
                x, y_m = gpu_batch_augment(x, y_m, is_train=False)
                if use_cuda:
                    x = x.to(memory_format=torch.channels_last)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                    out = net(x)
                    m_log = out[0] if dual_head else out
                pred = torch.sigmoid(m_log.float()) >= 0.5
                tgt = y_m >= 0.5
                is_pos = y_d.squeeze(1) > 0.5
                is_neg = ~is_pos

                inter = (pred & tgt).sum(dim=(1, 2, 3)).double()
                union = (pred | tgt).sum(dim=(1, 2, 3)).double()
                ious = torch.where(union > 0, inter / union.clamp(min=1.0), torch.zeros_like(inter))
                if bool(is_pos.any().item()):
                    pos_ious.extend(ious[is_pos].cpu().tolist())

                neg_fp = pred.float().mean(dim=(1, 2, 3)).double()
                neg_fp_sum += torch.where(is_neg, neg_fp, torch.zeros_like(neg_fp)).sum()
                neg_cnt += is_neg.sum()

                if dual_head:
                    d_prob = torch.sigmoid(out[1].float()).squeeze(1)
                    # Match exact Android FrameAnalyzer.kt dual-head gates (live >= 0.45, auto >= 0.55).
                    doc_fn_t += (is_pos & (d_prob < 0.55)).sum()
                    doc_fp_t += (is_neg & (d_prob >= 0.45)).sum()

        pn = len(pos_ious)
        nn_ = int(neg_cnt.item())
        mean_iou = float(np.mean(pos_ious)) if pn > 0 else 0.0
        p10_iou = float(np.percentile(pos_ious, 10)) if pn > 0 else 0.0
        miss50_rate = float(sum(1 for v in pos_ious if v < 0.50) / pn) if pn > 0 else 0.0
        mean_neg = float(neg_fp_sum.item() / nn_) if nn_ > 0 else 0.0
        doc_fpr = (int(doc_fp_t.item()) / nn_) if (dual_head and nn_ > 0) else 0.0
        doc_fnr = (int(doc_fn_t.item()) / pn) if (dual_head and pn > 0) else 0.0
        return mean_iou, p10_iou, miss50_rate, mean_neg, doc_fpr, doc_fnr

    for ep in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_net.train()
        loss_sum_t = torch.zeros((), device=device, dtype=torch.float64)
        for x, y_m, y_d in train_loader:
            x = x.to(device, non_blocking=True)
            y_m = y_m.to(device, non_blocking=True)
            y_d = y_d.to(device, non_blocking=True)
            x, y_m = gpu_batch_augment(x, y_m, is_train=True)
            if use_cuda:
                x = x.to(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                out = train_net(x)
                m_log = out[0] if dual_head else out
                loss = compute_seg_loss(
                    m_log, y_m, y_d, bce_none,
                    neg_ohem_frac=neg_ohem_frac,
                    boundary_weight=boundary_w,
                    neg_weight=neg_weight,
                )
                if dual_head:
                    loss = loss + 0.35 * bce_doc(out[1].float(), y_d.float())
                    if teacher_net is not None and kd_weight > 0.0:
                        with torch.no_grad():
                            tx = x
                            if x.shape[-2:] != (teacher_img_size, teacher_img_size):
                                tx = F.interpolate(x, size=(teacher_img_size, teacher_img_size), mode="bilinear", align_corners=False)
                            if use_cuda:
                                tx = tx.to(memory_format=torch.channels_last)
                            t_prob = torch.sigmoid(teacher_net(tx).float())
                        loss = loss + kd_weight * compute_kd_loss(m_log, t_prob)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            prev_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= prev_scale:
                ema.update(model)
            loss_sum_t += loss.detach().double()
        sched.step()
        loss_sum = float(loss_sum_t.item())

        r_iou, r_p10, r_miss, r_neg, r_fpr, r_fnr = eval_net(model)
        e_iou, e_p10, e_miss, e_neg, e_fpr, e_fnr = eval_net(ema.ema)
        r_score = compute_selection_score(r_iou, r_p10, r_miss, r_neg, dual_head, r_fpr, r_fnr)
        e_score = compute_selection_score(e_iou, e_p10, e_miss, e_neg, dual_head, e_fpr, e_fnr)
        use_ema = e_score >= r_score
        mean_iou, p10_iou, miss50_rate, mean_neg, doc_fpr, doc_fnr, score = (
            (e_iou, e_p10, e_miss, e_neg, e_fpr, e_fnr, e_score)
            if use_ema
            else (r_iou, r_p10, r_miss, r_neg, r_fpr, r_fnr, r_score)
        )
        tag = "ema" if use_ema else "raw"
        doc_str = f" | docFPR={doc_fpr:.4f} docFNR={doc_fnr:.4f}" if dual_head else ""
        print(
            f"  Ep {ep:02d}/{args.epochs} [{tag}] | loss={loss_sum/max(1,len(train_loader)):.4f} | "
            f"valIoU={mean_iou:.4f} p10={p10_iou:.4f} miss50={miss50_rate:.4f} | negFP={mean_neg:.4f}{doc_str} | {time.time()-t0:.1f}s"
        )

        if score > best_score:
            best_score = score
            chosen = ema.ema.state_dict() if use_ema else model.state_dict()
            _atomic_torch_save(
                {
                    "encoder_name": encoder_name,
                    "img_size": img_size,
                    "model": chosen,
                    "used": tag,
                    "val_iou": mean_iou,
                    "p10_iou": p10_iou,
                    "miss50_rate": miss50_rate,
                    "neg_fp": mean_neg,
                    "doc_fpr": doc_fpr,
                    "doc_fnr": doc_fnr,
                    "epoch": ep,
                    "best_score": best_score,
                },
                best_ckpt,
            )
            print(f"    -> New best saved ({best_score:.4f}, {tag})")

        _atomic_torch_save(
            {"encoder_name": encoder_name, "epoch": ep, "model": model.state_dict(), "ema": ema.ema.state_dict(), "ema_updates": ema.updates, "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(), "best_score": best_score},
            last_ckpt,
        )

    if not best_ckpt.is_file():
        raise RuntimeError(f"No valid best checkpoint produced at {best_ckpt} (all epochs invalid/NaN?)")
    ck = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model_cpu = build_student_model(encoder_name, dual_head, fpn_ch, s2_ch)
    model_cpu.load_state_dict(ck["model"])
    export_info = export_w16_with_xnnpack_audit(model_cpu, img_size, dual_head, out_w16)
    metrics = {
        "version": run_tag,
        "target": target_name,
        "encoder": encoder_name,
        "img_size": img_size,
        "neg_weight": neg_weight,
        "neg_ohem_frac": neg_ohem_frac,
        "best_epoch": ck["epoch"],
        "best_used": ck.get("used", "raw"),
        "val_iou": round(ck["val_iou"], 4),
        "p10_iou": round(ck.get("p10_iou", 0.0), 4),
        "miss50_rate": round(ck.get("miss50_rate", 0.0), 4),
        "neg_fp": round(ck["neg_fp"], 5),
        "export": export_info,
    }
    if dual_head:
        metrics["doc_fpr"] = round(ck.get("doc_fpr", 0.0), 5)
        metrics["doc_fnr"] = round(ck.get("doc_fnr", 0.0), 5)
        metrics["kd_weight"] = kd_weight
        metrics["teacher_used"] = teacher_used
    out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"  DONE {target_name}: bestIoU={metrics['val_iou']} p10={metrics['p10_iou']} "
        f"miss50={metrics['miss50_rate']} negFP={metrics['neg_fp']} -> {out_w16} ({export_info['w16_mb']} MB)"
    )
    return best_ckpt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["live256", "stage2_512", "both"], default="both")
    ap.add_argument("--stage2-encoder", default="mobilenetv4_conv_medium.e500_r256_in1k")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--stripe-prob", type=float, default=0.08)
    ap.add_argument("--photo-page-prob", type=float, default=0.08, help="Illustrated/photo-on-page augmentation prob on positives")
    ap.add_argument("--boundary-weight", type=float, default=1.5, help="GPU 5px morphological boundary BCE boost (0 disables)")
    ap.add_argument("--neg-weight", type=float, default=-1.0, help="Negative seg loss weight (-1 = auto: 0.85 live256 / 0.65 stage2_512)")
    ap.add_argument("--neg-ohem-frac", type=float, default=0.10, help="Top hard-pixel fraction for negative OHEM BCE")
    ap.add_argument("--run-tag", default="v224", help="Checkpoint/ONNX version suffix on Drive (prevents overwriting v223)")
    ap.add_argument("--kd-weight", type=float, default=0.25, help="Clean-room Stage-2->live256 KD BCE weight (0 disables)")
    ap.add_argument("--teacher-ckpt", type=Path, default=None, help="Optional Stage-2 .pt teacher checkpoint for live256 KD")
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--compile", action="store_true", default=False, help="Enable torch.compile on CUDA for faster A100/L4 epochs")
    ap.add_argument("--dry-run", action="store_true", default=False)
    ap.add_argument("--verify-export", action="store_true", default=False, help="Also verify w16 ONNX + XNNPACK op purity during --dry-run")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    interrupted = False
    try:
        buckets, cc0_textures_ram = collect_pairs_and_textures(args.work_dir, skip_extract=args.dry_run)
        train_pairs, val_pairs, train_scene_bgs = stratified_unique_split(buckets, val_frac=0.05, seed=args.seed)
        pos_n = sum(1 for _, _, d, _, _ in train_pairs if d > 0.5)
        neg_n = len(train_pairs) - pos_n
        real_pos_n = sum(1 for _, _, d, is_r, _ in train_pairs if d > 0.5 and is_r)
        uv_pos_n = sum(1 for _, _, d, _, tag in train_pairs if d > 0.5 and tag == "uvdoc")
        print(
            f"Leak-free v2.2.2 split -> train={len(train_pairs)} (pos={pos_n}, neg={neg_n}, "
            f"neg_ratio={neg_n/max(1,len(train_pairs)):.3f}, real_pos_share={real_pos_n/max(1,pos_n):.3f}, "
            f"uvdoc_share={uv_pos_n/max(1,pos_n):.3f}), val={len(val_pairs)} (unique only)"
        )
        scene_jpegs_ram = preload_scene_jpegs_ram(train_scene_bgs)

        if args.dry_run:
            if args.target in ("stage2_512", "both"):
                train_one("stage2_512_mnv4", args.stage2_encoder, 512, False, 128, 48, train_pairs, val_pairs, cc0_textures_ram, scene_jpegs_ram, args)
            if args.target in ("live256", "both"):
                train_one("live_student_256", "mobilenetv4_conv_small.e3600_r256_in1k", 256, True, 64, 32, train_pairs, val_pairs, cc0_textures_ram, scene_jpegs_ram, args)
            print("DRY-RUN COMPLETE: OK!")
            return 0

        # Train Stage-2 first when --target both so live_student_256 can self-distill from it automatically.
        stage2_best: Path | None = None
        if args.target in ("stage2_512", "both"):
            stage2_best = train_one("stage2_512_mnv4", args.stage2_encoder, 512, False, 128, 48, train_pairs, val_pairs, cc0_textures_ram, scene_jpegs_ram, args)
        if args.target in ("live256", "both"):
            auto_teacher = args.teacher_ckpt or (stage2_best if (args.target == "both" and args.kd_weight > 0.0) else None)
            train_one(
                "live_student_256", "mobilenetv4_conv_small.e3600_r256_in1k", 256, True, 64, 32,
                train_pairs, val_pairs, cc0_textures_ram, scene_jpegs_ram, args,
                teacher_ckpt_override=auto_teacher,
            )
    except KeyboardInterrupt:
        interrupted = True
        print("\nManual interrupt (KeyboardInterrupt) — keeping Colab GPU alive!")
        return 130
    finally:
        if (not args.dry_run) and (not interrupted) and os.environ.get("COLAB_AUTO_UNASSIGN", "1") == "1":
            try:
                from google.colab import runtime

                print("Auto-unassigning Colab GPU in 15s to protect CU...")
                time.sleep(15)
                runtime.unassign()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
