#!/usr/bin/env python3
"""
Mandatory visual QC contact-sheet builder (`docs/08` §6.4).
Samples N random images per bucket from either an extracted directory OR a .tar archive
and renders 5x4 contact sheets (with green mask overlays & area fractions when masks exist).

Usage:
  python tools/qc_contact_sheet.py --src data_private/real_commercial_640.tar --out eval_out/qc_sheets --samples 20
  python tools/qc_contact_sheet.py --src data_private/owned_shoot_clean --out eval_out/qc_owned --samples 20
"""
from __future__ import annotations

import argparse
import random
import tarfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def make_sheet(
    pairs: list[tuple[str, np.ndarray, np.ndarray | None]],
    out_path: Path,
    tile: int = 220,
    cols: int = 4,
) -> None:
    tiles = []
    for label, im, mk in pairs:
        im_r = cv2.resize(im, (tile, tile), interpolation=cv2.INTER_AREA)
        ov = im_r.copy()
        af = 0.0
        if mk is not None:
            mk_r = cv2.resize(mk, (tile, tile), interpolation=cv2.INTER_NEAREST) > 127
            af = float(mk_r.mean())
            ov[mk_r] = (0.58 * ov[mk_r] + 0.42 * np.array([0, 230, 90])).astype(np.uint8)
            txt = f"{label[:16]} ({af:.2f})"
            pair_img = np.hstack([im_r, ov])
        else:
            txt = label[:20]
            pair_img = im_r
        cv2.putText(pair_img, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(pair_img, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(pair_img)

    w_tile = tiles[0].shape[1]
    rows_n = (len(tiles) + cols - 1) // cols
    while len(tiles) < rows_n * cols:
        tiles.append(np.full((tile, w_tile, 3), 24, dtype=np.uint8))
    rows = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows_n)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def audit_tar(tar_path: Path, out_dir: Path, samples: int, seed: int) -> None:
    rng = random.Random(seed)
    jpgs: dict[tuple[str, str], tarfile.TarInfo] = {}
    pngs: dict[tuple[str, str], tarfile.TarInfo] = {}
    buckets: dict[str, list[tuple[str, str]]] = defaultdict(list)

    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            parts = m.name.replace("\\", "/").split("/")
            if len(parts) < 4:
                continue
            bucket, kind, fname = parts[1], parts[2], parts[3]
            stem = Path(fname).stem
            if kind == "images" and Path(fname).suffix.lower() in {".jpg", ".jpeg"}:
                key = (bucket, stem)
                jpgs[key] = m
                buckets[bucket].append(key)
            elif kind == "masks" and fname.lower().endswith(".png"):
                pngs[(bucket, stem)] = m

        for bucket, keys in sorted(buckets.items()):
            pick = rng.sample(sorted(keys), min(samples, len(keys)))
            rendered = []
            for k in pick:
                im = cv2.imdecode(np.frombuffer(tf.extractfile(jpgs[k]).read(), np.uint8), cv2.IMREAD_COLOR)
                if im is None:
                    continue
                mk = None
                if k in pngs:
                    mk = cv2.imdecode(np.frombuffer(tf.extractfile(pngs[k]).read(), np.uint8), cv2.IMREAD_GRAYSCALE)
                rendered.append((k[1], im, mk))
            if rendered:
                out_p = out_dir / f"{bucket}.jpg"
                make_sheet(rendered, out_p)
                print(f"  [{bucket:24s}] n={len(keys):5d} -> {out_p} ({len(rendered)} tiles)")


def audit_dir(src_dir: Path, out_dir: Path, samples: int, seed: int) -> None:
    rng = random.Random(seed)
    for folder in sorted(p for p in src_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
        im_dir = folder / "images"
        mk_dir = folder / "masks"
        if im_dir.is_dir():
            imgs = sorted(p for p in im_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        else:
            imgs = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not imgs:
            continue
        pick = rng.sample(imgs, min(samples, len(imgs)))
        rendered = []
        for ip in pick:
            im = cv2.imread(str(ip), cv2.IMREAD_COLOR)
            if im is None:
                continue
            mk = None
            if mk_dir.is_dir():
                mp = mk_dir / f"{ip.stem}.png"
                if mp.is_file():
                    mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            rendered.append((ip.stem, im, mk))
        if rendered:
            out_p = out_dir / f"{folder.name}.jpg"
            make_sheet(rendered, out_p)
            print(f"  [{folder.name:24s}] n={len(imgs):5d} -> {out_p} ({len(rendered)} tiles)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build random visual QC contact sheets per bucket.")
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("eval_out/qc_sheets"))
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    if args.src.is_file() and args.src.suffix.lower() == ".tar":
        audit_tar(args.src, args.out, args.samples, args.seed)
    elif args.src.is_dir():
        audit_dir(args.src, args.out, args.samples, args.seed)
    else:
        print(f"ERROR: --src must be an existing directory or .tar file: {args.src}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
