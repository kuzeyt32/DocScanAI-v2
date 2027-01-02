#!/usr/bin/env python3
"""
Reproducible, zero-FairScan harvester for human-annotated `roi` receipt quads from
`naver-clova-ix/cord-v2` (CC-BY-4.0).

Strictly keeps ONLY receipts with an explicit human-annotated 4-corner `roi` polygon
covering `10%..96%` of frame area (zero blind SAM, zero full-frame box shortcuts).
Supports:
  - `--mode parquet` (default, used on Colab where `pyarrow` is installed): harvests
    all splits (`train`, `validation`, `test` -> ~330 unique real CC-BY-4.0 receipts).
  - `--mode api` (zero extra deps): harvests `validation` + `test` (~66 receipts) for
    fast local verification.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import tarfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

DATASET_ID = "naver-clova-ix/cord-v2"
HEADERS = {"User-Agent": "DocScanAI-v2-CordHarvester/1.0"}


def _fetch_json(url: str, timeout: int = 45) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_bytes(url: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_roi_quad(
    gt_raw: str | dict,
    actual_w: int,
    actual_h: int,
    min_area_frac: float = 0.10,
    max_area_frac: float = 0.96,
) -> tuple[np.ndarray, float] | tuple[None, str]:
    """
    Validates CORD-v2 `ground_truth['roi']` and scales it into `(actual_w, actual_h)` coords.
    Returns `(pts_4x2_float32, area_frac)` or `(None, reason)`.
    """
    try:
        gt = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
    except Exception:
        return None, "bad_json"
    if not isinstance(gt, dict):
        return None, "bad_json"
    roi = gt.get("roi") or {}
    req_keys = ("x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4")
    if not all(k in roi for k in req_keys):
        return None, "empty_roi"

    sz = (gt.get("meta") or {}).get("image_size") or {}
    iw = float(sz.get("width") or actual_w)
    ih = float(sz.get("height") or actual_h)
    if iw < 16 or ih < 16 or actual_w < 16 or actual_h < 16:
        return None, "bad_size"

    pts = np.array(
        [
            [float(roi["x1"]), float(roi["y1"])],
            [float(roi["x2"]), float(roi["y2"])],
            [float(roi["x3"]), float(roi["y3"])],
            [float(roi["x4"]), float(roi["y4"])],
        ],
        dtype=np.float32,
    )
    if not np.isfinite(pts).all():
        return None, "non_finite"

    # Reject wildly out-of-frame coordinates while permitting minor +-3% annotation overhang.
    if (
        pts[:, 0].min() < -0.04 * iw
        or pts[:, 0].max() > 1.04 * iw
        or pts[:, 1].min() < -0.04 * ih
        or pts[:, 1].max() > 1.04 * ih
    ):
        return None, "oob_roi"

    pts[:, 0] = np.clip(pts[:, 0] * (actual_w / iw), 0, actual_w - 1)
    pts[:, 1] = np.clip(pts[:, 1] * (actual_h / ih), 0, actual_h - 1)

    if not cv2.isContourConvex(np.round(pts).astype(np.int32)):
        # Order clockwise around centroid and re-check convexity.
        c = pts.mean(axis=0)
        ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        pts = pts[np.argsort(ang)]
        if not cv2.isContourConvex(np.round(pts).astype(np.int32)):
            return None, "non_convex"

    edges = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)]
    if min(edges) < 24.0:
        return None, "tiny_edge"

    area_frac = float(abs(cv2.contourArea(pts))) / float(actual_w * actual_h)
    if area_frac > max_area_frac:
        return None, "full_like"
    if area_frac < min_area_frac:
        return None, "too_small"
    return pts, area_frac


def _resize_and_save(
    bgr: np.ndarray,
    pts: np.ndarray,
    max_side: int,
    img_path: Path,
    mask_path: Path,
) -> tuple[int, int]:
    h, w = bgr.shape[:2]
    if max(h, w) > max_side:
        sc = float(max_side) / float(max(h, w))
        nw = max(16, int(round(w * sc)))
        nh = max(16, int(round(h * sc)))
        bgr_s = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        pts_s = pts.copy()
        pts_s[:, 0] *= nw / float(w)
        pts_s[:, 1] *= nh / float(h)
    else:
        nw, nh = w, h
        bgr_s = bgr
        pts_s = pts

    mask = np.zeros((nh, nw), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(pts_s).astype(np.int32), 255)
    cv2.imwrite(str(img_path), bgr_s, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    cv2.imwrite(str(mask_path), mask)
    return nw, nh


def _decode_pil_bytes_bgr(blob: bytes) -> np.ndarray | None:
    try:
        with Image.open(io.BytesIO(blob)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def fetch_cord_v2_roi(
    out_dir: Path,
    cache_tar_path: Path | None = None,
    max_side: int = 640,
    mode: str = "parquet",
    min_area_frac: float = 0.10,
    max_area_frac: float = 0.96,
) -> dict:
    im_dir = out_dir / "images"
    mk_dir = out_dir / "masks"
    im_dir.mkdir(parents=True, exist_ok=True)
    mk_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {"total": 0, "kept": 0}
    area_fracs: list[float] = []
    aspects: list[float] = []

    def handle_sample(blob: bytes, gt_raw: str | dict) -> None:
        counts["total"] += 1
        bgr = _decode_pil_bytes_bgr(blob)
        if bgr is None:
            counts["bad_decode"] = counts.get("bad_decode", 0) + 1
            return
        h, w = bgr.shape[:2]
        pts, info = parse_roi_quad(gt_raw, w, h, min_area_frac=min_area_frac, max_area_frac=max_area_frac)
        if pts is None:
            counts[str(info)] = counts.get(str(info), 0) + 1
            return
        idx = counts["kept"]
        img_p = im_dir / f"cord_{idx:05d}.jpg"
        mk_p = mk_dir / f"cord_{idx:05d}.png"
        nw, nh = _resize_and_save(bgr, pts, max_side, img_p, mk_p)
        counts["kept"] += 1
        area_fracs.append(float(info))
        aspects.append(round(nw / float(max(1, nh)), 3))

    if mode == "parquet":
        import pyarrow.parquet as pq

        meta = _fetch_json(f"https://datasets-server.huggingface.co/parquet?dataset={DATASET_ID}")
        files = meta.get("parquet_files", [])
        if not files:
            raise RuntimeError(f"No parquet files returned for {DATASET_ID}")
        tmp_dir = out_dir / "_tmp_parquet"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            for f in files:
                sp = f["split"]
                fn = f["filename"]
                url = f["url"]
                dst = tmp_dir / f"{sp}_{fn}"
                print(f"  [CORD-v2] Downloading {sp}/{fn} ({f['size']/1e6:.1f} MB)...")
                dst.write_bytes(_fetch_bytes(url, timeout=180))
                table = pq.read_table(dst, columns=["image", "ground_truth"])
                for i in range(table.num_rows):
                    im_cell = table.column("image")[i].as_py()
                    gt_cell = table.column("ground_truth")[i].as_py()
                    blob = im_cell.get("bytes") if isinstance(im_cell, dict) else None
                    if blob:
                        handle_sample(blob, gt_cell)
                dst.unlink(missing_ok=True)
        finally:
            try:
                tmp_dir.rmdir()
            except OSError:
                pass
    elif mode == "api":
        for sp in ("validation", "test"):
            for off in (0, 50):
                url = (
                    f"https://datasets-server.huggingface.co/rows?"
                    f"dataset={DATASET_ID}&config=default&split={sp}&offset={off}&length=50"
                )
                rows = _fetch_json(url).get("rows", [])
                for item in rows:
                    row = item.get("row", {})
                    src = (row.get("image") or {}).get("src")
                    gt_raw = row.get("ground_truth", "")
                    if src:
                        handle_sample(_fetch_bytes(src), gt_raw)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    summary = {
        "dataset": DATASET_ID,
        "license": "CC-BY-4.0",
        "mode": mode,
        "counts": counts,
        "area_frac_min": round(float(min(area_fracs)), 3) if area_fracs else 0.0,
        "area_frac_med": round(float(np.median(area_fracs)), 3) if area_fracs else 0.0,
        "area_frac_max": round(float(max(area_fracs)), 3) if area_fracs else 0.0,
        "aspect_med": round(float(np.median(aspects)), 3) if aspects else 0.0,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"  [CORD-v2] Done: kept={counts['kept']}/{counts['total']} "
        f"(empty={counts.get('empty_roi',0)}, full={counts.get('full_like',0)}), "
        f"area med={summary['area_frac_med']} range=[{summary['area_frac_min']}, {summary['area_frac_max']}]"
    )

    if cache_tar_path is not None and counts["kept"] >= 200:
        cache_tar_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_tar = cache_tar_path.with_suffix(".tar.tmp")
        rel_root = Path("clean_v22") / out_dir.name
        with tarfile.open(tmp_tar, "w") as tf:
            for p in sorted(out_dir.rglob("*")):
                if p.is_file():
                    tf.add(p, arcname=str(rel_root / p.relative_to(out_dir)).replace("\\", "/"))
        os.replace(tmp_tar, cache_tar_path)
        print(f"  [CORD-v2] Cached tar -> {cache_tar_path} ({cache_tar_path.stat().st_size / (1024*1024):.1f} MB)")

    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-tar", type=Path, default=None)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--mode", choices=["parquet", "api"], default="parquet")
    args = ap.parse_args()
    fetch_cord_v2_roi(args.out_dir, cache_tar_path=args.cache_tar, max_side=args.max_side, mode=args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
