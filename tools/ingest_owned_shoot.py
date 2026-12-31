#!/usr/bin/env python3
"""
Ingest, clean, deduplicate, cap per-group dominance, and build a person/session-grouped
sealed split for DocScan AI v2's owned real-photo shoot (`docs/08_OWNED_DATA_COLLECTION_PROTOCOL.md`).

Usage:
  python tools/ingest_owned_shoot.py \
      --src data_private/owned_shoot_v2 \
      --dst data_private/owned_shoot_clean \
      --max-edge 2048 --blur-min 35.0 --dhash-max-dist 4 --max-per-group 0 --test-frac 0.35

Folder convention under --src:
  <group>_pos/   (e.g. kisi1_pos/, kisi2_pos/, vault_white_desk_pos/)
  <group>_neg/   (e.g. kisi1_neg/, kisi2_neg/)
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
    HAS_HEIF = True
except Exception:
    HAS_HEIF = False

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}


def compute_dhash(img_rgb: np.ndarray, hash_size: int = 8) -> int:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for idx, val in enumerate(diff.flatten()):
        if val:
            bits |= 1 << idx
    return bits


def hamming_dist(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def laplacian_variance(img_rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    long_edge = max(gray.shape[:2])
    if long_edge > 1024:
        scale = 1024.0 / float(long_edge)
        gray = cv2.resize(gray, (int(gray.shape[1] * scale), int(gray.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def classify_bucket(folder_name: str) -> tuple[str, str]:
    low = folder_name.lower()
    if low.endswith("_neg"):
        return low[:-4], "neg"
    if low.endswith("_pos"):
        return low[:-4], "pos"
    return low, "pos"


def load_upright_rgb(path: Path, max_edge: int) -> np.ndarray | None:
    if path.suffix.lower() in {".heic", ".heif"} and not HAS_HEIF:
        print(f"  [WARN] Skipping HEIC without pillow-heif installed: {path}")
        return None
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if max(im.size) > max_edge:
                im.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            return np.array(im, dtype=np.uint8)
    except Exception as exc:
        print(f"  [WARN] Unreadable image {path}: {exc}")
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean & split owned multi-person DocScan AI v2 photos.")
    ap.add_argument("--src", type=Path, default=Path("data_private/owned_shoot_v2"))
    ap.add_argument("--dst", type=Path, default=Path("data_private/owned_shoot_clean"))
    ap.add_argument("--max-edge", type=int, default=2048)
    ap.add_argument("--blur-min", type=float, default=35.0)
    ap.add_argument("--dhash-max-dist", type=int, default=4)
    ap.add_argument("--max-per-group", type=int, default=0, help="0 = unlimited; e.g. 250 caps single-desk vault dominance")
    ap.add_argument("--test-frac", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.src.is_dir():
        print(f"Source directory not found: {args.src}")
        return 1

    args.dst.mkdir(parents=True, exist_ok=True)
    blur_dir = args.dst / "_quarantine_blur"
    dup_dir = args.dst / "_quarantine_dup"
    blur_dir.mkdir(parents=True, exist_ok=True)
    dup_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    stats = defaultdict(int)
    records: list[dict] = []
    group_pos_counts: dict[str, int] = defaultdict(int)

    for folder in sorted(p for p in args.src.iterdir() if p.is_dir() and not p.name.startswith("_")):
        group, label = classify_bucket(folder.name)
        out_folder = args.dst / folder.name
        out_folder.mkdir(parents=True, exist_ok=True)

        candidates = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not candidates:
            continue

        seen_hashes: list[int] = []
        folder_kept: list[tuple[Path, np.ndarray, float]] = []

        for img_path in candidates:
            rgb = load_upright_rgb(img_path, args.max_edge)
            if rgb is None:
                stats["unreadable"] += 1
                continue

            blur = laplacian_variance(rgb)
            if blur < args.blur_min:
                q_path = blur_dir / f"{folder.name}__{img_path.stem}.jpg"
                cv2.imwrite(str(q_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                stats["quarantined_blur"] += 1
                continue

            dh = compute_dhash(rgb)
            if any(hamming_dist(dh, old) <= args.dhash_max_dist for old in seen_hashes):
                q_path = dup_dir / f"{folder.name}__{img_path.stem}.jpg"
                cv2.imwrite(str(q_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                stats["quarantined_dup"] += 1
                continue

            seen_hashes.append(dh)
            folder_kept.append((img_path, rgb, blur))

        # Optional per-group cap prevents single-desk TrainingVault bursts from polarizing the model.
        if args.max_per_group > 0 and len(folder_kept) > args.max_per_group:
            rng.shuffle(folder_kept)
            dropped = len(folder_kept) - args.max_per_group
            stats["capped_per_group"] += dropped
            folder_kept = folder_kept[: args.max_per_group]

        for idx, (orig_path, rgb, blur) in enumerate(folder_kept):
            out_name = f"{folder.name}_{idx:05d}.jpg"
            out_path = out_folder / out_name
            # Re-encode pure RGB JPEG -> strips ALL EXIF/GPS/device PII metadata.
            cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            records.append(
                {
                    "file": f"{folder.name}/{out_name}",
                    "group": group,
                    "label": label,
                    "orig_name": orig_path.name,
                    "width": int(rgb.shape[1]),
                    "height": int(rgb.shape[0]),
                    "blur_var": round(blur, 2),
                }
            )
            stats[f"kept_{label}"] += 1
            if label == "pos":
                group_pos_counts[group] += 1

    # Group-stratified sealed test split (never mixes same person/group across train & sealed_test when >=2 groups).
    groups = sorted({r["group"] for r in records})
    rng.shuffle(groups)
    n_test_groups = max(1, int(round(len(groups) * args.test_frac))) if len(groups) >= 2 else 0
    sealed_groups = set(groups[:n_test_groups])
    for r in records:
        r["split"] = "sealed_test" if r["group"] in sealed_groups else "train"

    manifest = {
        "stats": dict(stats),
        "heif_enabled": HAS_HEIF,
        "sealed_groups": sorted(sealed_groups),
        "train_groups": sorted(set(groups) - sealed_groups),
        "group_pos_counts": dict(group_pos_counts),
        "items": records,
    }
    (args.dst / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    split_summary = {
        "note": "Do NOT inspect or tune hyperparameters on sealed_test before final Phase 4 evaluation.",
        "sealed_test": [r["file"] for r in records if r["split"] == "sealed_test"],
        "train": [r["file"] for r in records if r["split"] == "train"],
    }
    (args.dst / "split_v1.json").write_text(json.dumps(split_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== OWNED SHOOT INGEST SUMMARY ===")
    print(f"  kept_pos          : {stats['kept_pos']}")
    print(f"  kept_neg          : {stats['kept_neg']}")
    print(f"  quarantined_blur  : {stats['quarantined_blur']}")
    print(f"  quarantined_dup   : {stats['quarantined_dup']}")
    print(f"  capped_per_group  : {stats['capped_per_group']}")
    print(f"  train items       : {len(split_summary['train'])} (groups={manifest['train_groups']})")
    print(f"  sealed_test items : {len(split_summary['sealed_test'])} (groups={manifest['sealed_groups']})")

    total_pos = max(1, sum(group_pos_counts.values()))
    for g, cnt in sorted(group_pos_counts.items()):
        frac = cnt / total_pos
        if len(group_pos_counts) >= 2 and frac > 0.35:
            print(
                f"  [DOMAIN POLARIZATION WARNING] group '{g}' is {frac * 100:.1f}% of all positives "
                f"({cnt}/{total_pos}). Consider --max-per-group or lower repeat weight!"
            )
    print(f"Saved manifest -> {args.dst / 'manifest.json'}")
    print(f"Saved split    -> {args.dst / 'split_v1.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
