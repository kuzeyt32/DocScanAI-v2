#!/usr/bin/env python3
"""
Zero-Colab-CU visual QC harvester for 5 commercially-usable datasets.
Downloads 40 random samples per source (seed=42) into git-ignored
`eval_out/dataset_qc_20270101/<source>/` and renders one 8x5 contact sheet
(`sheet_<source>_40.jpg`) per source for mandatory `read_file` visual inspection.

Upgrades over v1:
  - `school_notebooks_RU`: HTTP Range-backed `RemoteHttpFile` + `zipfile` extracts
    40 random photos straight from HuggingFace `images.zip` without downloading 2.88 GB.
  - `polyhaven`: fetches flat seamless `Diffuse` 1K albedo JPEG maps (NOT 3D spheres).
  - `ambientcg`: fetches flat seamless `*_Color.jpg` maps from `1K-JPG.zip` (NOT 3D spheres).
  - `abo_negatives`: room/surface furniture only (NO SHOES/SHIRT/etc.) + rejects
    white-studio e-commerce cutouts via border-ring white fraction check.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import random
import re
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

OUT_ROOT = Path(__file__).resolve().parent.parent / "eval_out" / "dataset_qc_20270101"
UA = "DocScanAI-v2-QC/1.0"
SAMPLES_PER_SOURCE = 40
SEED = 42

ABO_ALLOWED_TYPES = {
    "RUG", "CARPET", "SOFA", "BED", "DESK", "TABLE",
    "COFFEE_TABLE", "NIGHTSTAND", "LAMP", "CHAIR", "BLANKET", "PILLOW",
}
ABO_BLOCK_RE = re.compile(
    r"\b(book|books|notebook|paper|journal|diary|magazine|planner|calendar|binder|folder|document|stationery|poster|card|cards|envelop\w*|novel|textbook)\b",
    re.IGNORECASE,
)


def http_get_bytes(url: str, timeout: int = 20, headers: dict[str, str] | None = None) -> bytes:
    hdrs = {"User-Agent": UA}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def http_get_json(url: str, timeout: int = 20) -> Any:
    return json.loads(http_get_bytes(url, timeout=timeout).decode("utf-8"))


class RemoteHttpFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP Range requests with 64 KB block cache."""

    BLOCK = 65536

    def __init__(self, url: str, timeout: int = 25) -> None:
        super().__init__()
        self.timeout = timeout
        self._pos = 0
        self._cache: dict[int, bytes] = {}
        self._cache_order: list[int] = []
        self._max_blocks = 64  # ~4 MB RAM cap

        # Resolve final redirect URL once & obtain total Content-Length via 1-byte Range GET.
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            self.url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            if "/" in cr:
                self.size = int(cr.rsplit("/", 1)[1])
            elif resp.headers.get("Content-Length"):
                self.size = int(resp.headers["Content-Length"])
            else:
                raise RuntimeError(f"Server did not provide Content-Length/Content-Range for {url}")
            if resp.status not in (200, 206):
                raise RuntimeError(f"Unexpected HTTP {resp.status} for Range probe on {url}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = max(0, offset)
        elif whence == io.SEEK_CUR:
            self._pos = max(0, self._pos + offset)
        elif whence == io.SEEK_END:
            self._pos = max(0, self.size + offset)
        else:
            raise ValueError(f"Invalid whence: {whence}")
        return self._pos

    def _fetch_range(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()

    def _get_block(self, blk_idx: int) -> bytes:
        if blk_idx in self._cache:
            return self._cache[blk_idx]
        start = blk_idx * self.BLOCK
        end = min(self.size - 1, start + self.BLOCK - 1)
        data = self._fetch_range(start, end)
        self._cache[blk_idx] = data
        self._cache_order.append(blk_idx)
        while len(self._cache_order) > self._max_blocks:
            old = self._cache_order.pop(0)
            self._cache.pop(old, None)
        return data

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self.size:
            return b""
        if size is None or size < 0:
            end = self.size - 1
            data = self._fetch_range(self._pos, end)
            self._pos += len(data)
            return data
        remaining = min(size, self.size - self._pos)
        if remaining <= 0:
            return b""
        # For large sequential reads (actual zip entry payload), fetch in one Range request.
        if remaining > self.BLOCK * 2:
            data = self._fetch_range(self._pos, self._pos + remaining - 1)
            self._pos += len(data)
            return data
        chunks = []
        while remaining > 0 and self._pos < self.size:
            blk_idx = self._pos // self.BLOCK
            blk_off = self._pos % self.BLOCK
            blk = self._get_block(blk_idx)
            take = min(remaining, len(blk) - blk_off)
            if take <= 0:
                break
            chunks.append(blk[blk_off : blk_off + take])
            self._pos += take
            remaining -= take
        return b"".join(chunks)


def save_jpg_from_bytes(raw: bytes, out_path: Path, max_edge: int = 512) -> bool:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if w < 32 or h < 32:
                return False
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                im = im.resize(
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    Image.Resampling.LANCZOS,
                )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            im.save(out_path, format="JPEG", quality=88)
            return True
    except Exception:
        return False


def is_white_studio_cutout(raw: bytes, border_px: int = 6, max_white_frac: float = 0.40) -> bool:
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return True
    h, w = bgr.shape[:2]
    b = min(border_px, max(1, h // 10), max(1, w // 10))
    ring_mask = np.zeros((h, w), dtype=bool)
    ring_mask[:b, :] = True
    ring_mask[-b:, :] = True
    ring_mask[:, :b] = True
    ring_mask[:, -b:] = True
    ring = bgr[ring_mask]
    white_frac = float((ring.min(axis=1) >= 242).mean())
    return white_frac >= max_white_frac


def make_8x5_sheet(items: list[tuple[str, Path]], out_path: Path, tile: int = 240, cols: int = 8, rows: int = 5) -> None:
    tiles = []
    for label, p in items[: cols * rows]:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            continue
        im_r = cv2.resize(im, (tile, tile), interpolation=cv2.INTER_AREA)
        txt = label[:22]
        cv2.putText(im_r, txt, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im_r, txt, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im_r)
    if not tiles:
        return
    total = cols * rows
    while len(tiles) < total:
        tiles.append(np.full((tile, tile, 3), 24, dtype=np.uint8))
    grid_rows = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(grid_rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def fetch_school_notebooks_ru(target_n: int = SAMPLES_PER_SOURCE) -> tuple[list[tuple[str, Path]], Path]:
    out_dir = OUT_ROOT / "school_notebooks_RU"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    zip_url = "https://huggingface.co/datasets/ai-forever/school_notebooks_RU/resolve/main/images.zip"
    rf = RemoteHttpFile(zip_url, timeout=30)
    print(f"  [school_notebooks_RU] remote zip size = {rf.size / (1024*1024):.1f} MB")
    saved: list[tuple[str, Path]] = []
    with zipfile.ZipFile(rf, "r") as zf:
        entries = [
            info for info in zf.infolist()
            if not info.is_dir()
            and "__MACOSX" not in info.filename
            and Path(info.filename).suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        print(f"  [school_notebooks_RU] image entries in zip: {len(entries)}")
        rng.shuffle(entries)
        for info in entries:
            if len(saved) >= target_n:
                break
            try:
                raw = zf.read(info)
                idx = len(saved)
                stem = Path(info.filename).stem
                dst = out_dir / f"{idx:02d}_{stem}.jpg"
                if save_jpg_from_bytes(raw, dst):
                    saved.append((f"{idx:02d}:{stem[:16]}", dst))
            except Exception as e:
                print(f"  [school_notebooks_RU] skip {info.filename}: {e}")
    return saved, OUT_ROOT / "sheet_school_notebooks_RU_40.jpg"


def fetch_polyhaven_flat(target_n: int = SAMPLES_PER_SOURCE) -> tuple[list[tuple[str, Path]], Path]:
    out_dir = OUT_ROOT / "polyhaven_flat"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    data = http_get_json("https://api.polyhaven.com/assets?t=textures", timeout=20)
    good_cats = {"wood", "fabric", "floor", "carpet", "plaster", "concrete", "tiles", "leather", "marble", "indoor", "planks", "brick"}
    bad_cats = {"paper", "nature", "terrain", "rock", "snow", "bark", "ground", "mud", "sand", "outdoor", "foliage", "roof"}
    bad_words = ("paper", "book", "bark", "leaf", "moss", "mud", "sand", "snow", "rock", "cliff", "soil", "forest", "grass")

    candidates: list[str] = []
    for aid, meta in data.items():
        cats = {str(c).lower() for c in meta.get("categories", [])}
        tags = {str(t).lower() for t in meta.get("tags", [])}
        blob = f"{aid.lower()} {' '.join(cats)} {' '.join(tags)}"
        if cats & bad_cats or any(b in blob for b in bad_words):
            continue
        if cats & good_cats or any(g in blob for g in ("wood", "fabric", "carpet", "rug", "tile", "marble", "floor", "leather", "plaster", "concrete")):
            candidates.append(aid)

    rng.shuffle(candidates)
    print(f"  [polyhaven_flat] indoor texture candidates: {len(candidates)}")
    saved: list[tuple[str, Path]] = []
    for aid in candidates:
        if len(saved) >= target_n:
            break
        try:
            files = http_get_json(f"https://api.polyhaven.com/files/{aid}", timeout=15)
            diff_1k = files.get("Diffuse", {}).get("1k", {})
            url = (diff_1k.get("jpg") or {}).get("url") or (diff_1k.get("png") or {}).get("url")
            if not url:
                continue
            raw = http_get_bytes(url, timeout=20)
            dst = out_dir / f"{len(saved):02d}_{aid}.jpg"
            if save_jpg_from_bytes(raw, dst):
                saved.append((aid, dst))
        except Exception:
            continue
    return saved, OUT_ROOT / "sheet_polyhaven_flat_40.jpg"


def fetch_ambientcg_flat(target_n: int = SAMPLES_PER_SOURCE) -> tuple[list[tuple[str, Path]], Path]:
    out_dir = OUT_ROOT / "ambientcg_flat"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    good_kw = ("wood", "planks", "fabric", "carpet", "rug", "leather", "tile", "marble", "plaster", "concrete", "plastic", "laminate", "painted", "floor", "parq", "linoleum", "terrazzo")
    bad_kw = ("paper", "cardboard", "book", "leaf", "leaves", "bark", "foliage", "grass", "moss", "snow", "mud", "sand", "lava", "ice", "meat", "food", "rock", "cliff", "ground", "soil")

    candidates: list[str] = []
    for offset in (0, 250, 500, 750, 1000):
        try:
            url = f"https://ambientcg.com/api/v2/full_json?type=Material&limit=250&offset={offset}"
            data = http_get_json(url, timeout=20)
        except Exception as e:
            print(f"  [ambientcg_flat] API offset={offset} err: {e}")
            break
        assets = data.get("foundAssets", [])
        if not assets:
            break
        for a in assets:
            aid = str(a.get("assetId", ""))
            low = aid.lower()
            tags = " ".join(str(t).lower() for t in a.get("tags", []))
            blob = f"{low} {tags}"
            if any(b in blob for b in bad_kw):
                continue
            if not any(g in blob for g in good_kw):
                continue
            candidates.append(aid)

    rng.shuffle(candidates)
    print(f"  [ambientcg_flat] indoor material candidates: {len(candidates)}")
    saved: list[tuple[str, Path]] = []
    for aid in candidates:
        if len(saved) >= target_n:
            break
        zip_url = f"https://ambientcg.com/get?file={urllib.parse.quote(aid)}_1K-JPG.zip"
        try:
            try:
                rf = RemoteHttpFile(zip_url, timeout=20)
                zf_ctx = zipfile.ZipFile(rf, "r")
            except Exception:
                zbytes = http_get_bytes(zip_url, timeout=25)
                zf_ctx = zipfile.ZipFile(io.BytesIO(zbytes), "r")
            with zf_ctx as zf:
                color_entry = next(
                    (n for n in zf.namelist() if n.lower().endswith("_color.jpg") or n.lower().endswith("_color.png")),
                    None,
                )
                if not color_entry:
                    continue
                raw = zf.read(color_entry)
                dst = out_dir / f"{len(saved):02d}_{aid}.jpg"
                if save_jpg_from_bytes(raw, dst):
                    saved.append((aid, dst))
        except Exception:
            continue
    return saved, OUT_ROOT / "sheet_ambientcg_flat_40.jpg"


def fetch_abo_rooms(target_n: int = SAMPLES_PER_SOURCE) -> tuple[list[tuple[str, Path]], Path]:
    out_dir = OUT_ROOT / "abo_rooms"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT_ROOT / "_meta"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    img_csv_gz = cache_dir / "images.csv.gz"
    if not img_csv_gz.is_file():
        print("  [abo_rooms] downloading images.csv.gz...")
        img_csv_gz.write_bytes(http_get_bytes("https://amazon-berkeley-objects.s3.amazonaws.com/images/metadata/images.csv.gz", timeout=35))

    list_gz = cache_dir / "listings_0.json.gz"
    if not list_gz.is_file():
        print("  [abo_rooms] downloading listings_0.json.gz...")
        list_gz.write_bytes(http_get_bytes("https://amazon-berkeley-objects.s3.amazonaws.com/listings/metadata/listings_0.json.gz", timeout=35))

    img_map: dict[str, str] = {}
    with gzip.open(img_csv_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            iid = row.get("image_id", "")
            p = row.get("path", "")
            if iid and p:
                img_map[iid] = p

    candidates: list[tuple[str, str, str]] = []
    with gzip.open(list_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            pts = [str(p.get("value", "")).upper() for p in obj.get("product_type", []) if isinstance(p, dict)]
            ptype = next((p for p in pts if p in ABO_ALLOWED_TYPES), None)
            if not ptype:
                continue
            mid = obj.get("main_image_id")
            if not mid or mid not in img_map:
                continue
            text_parts = pts[:]
            for k in ("item_name", "bullet_point"):
                for v in obj.get(k, []) or []:
                    if isinstance(v, dict) and v.get("value"):
                        text_parts.append(str(v["value"]))
            if ABO_BLOCK_RE.search(" ".join(text_parts)):
                continue
            candidates.append((ptype, mid, img_map[mid]))

    rng.shuffle(candidates)
    print(f"  [abo_rooms] furniture candidates (no SHOES/apparel): {len(candidates)}")
    saved: list[tuple[str, Path]] = []
    rejected_white = 0
    for ptype, mid, rel_path in candidates:
        if len(saved) >= target_n:
            break
        url = f"https://amazon-berkeley-objects.s3.amazonaws.com/images/small/{rel_path}"
        try:
            raw = http_get_bytes(url, timeout=15)
            if is_white_studio_cutout(raw):
                rejected_white += 1
                continue
            dst = out_dir / f"{len(saved):02d}_{ptype}_{mid}.jpg"
            if save_jpg_from_bytes(raw, dst):
                saved.append((f"{ptype[:10]}_{len(saved):02d}", dst))
        except Exception:
            continue
    print(f"  [abo_rooms] kept={len(saved)}, rejected_white_studio={rejected_white}")
    return saved, OUT_ROOT / "sheet_abo_rooms_40.jpg"


def fetch_indoor_rooms(target_n: int = SAMPLES_PER_SOURCE) -> tuple[list[tuple[str, Path]], Path]:
    out_dir = OUT_ROOT / "indoor_rooms"
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = urllib.parse.quote("xyfang/indoor_rooms", safe="")
    info = http_get_json(f"https://datasets-server.huggingface.co/size?dataset={enc}&config=default")
    total_rows = 2138
    for sp in info.get("size", {}).get("splits", []):
        if sp.get("split") == "train":
            total_rows = int(sp.get("num_rows", total_rows))
            break
    rng = random.Random(SEED)
    offsets = sorted(rng.sample(range(0, max(1, total_rows - 1)), min(target_n, total_rows)))
    saved: list[tuple[str, Path]] = []
    for off in offsets:
        url = f"https://datasets-server.huggingface.co/rows?dataset={enc}&config=default&split=train&offset={off}&length=1"
        try:
            data = http_get_json(url, timeout=20)
            row = data["rows"][0]["row"]
            src_url = (row.get("image") or {}).get("src")
            if not src_url:
                continue
            raw = http_get_bytes(src_url, timeout=15)
            dst = out_dir / f"{len(saved):02d}_r{off}.jpg"
            if save_jpg_from_bytes(raw, dst):
                saved.append((f"{len(saved):02d}:r{off}", dst))
        except Exception:
            continue
    return saved, OUT_ROOT / "sheet_indoor_rooms_40.jpg"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--only",
        nargs="+",
        choices=["school_notebooks_RU", "polyhaven", "ambientcg", "abo_negatives", "indoor_rooms"],
        default=["school_notebooks_RU", "polyhaven", "ambientcg", "abo_negatives", "indoor_rooms"],
    )
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    dispatch = {
        "school_notebooks_RU": fetch_school_notebooks_ru,
        "polyhaven": fetch_polyhaven_flat,
        "ambientcg": fetch_ambientcg_flat,
        "abo_negatives": fetch_abo_rooms,
        "indoor_rooms": fetch_indoor_rooms,
    }
    summary: dict[str, Any] = {}
    for name in args.only:
        print(f"\n=== Fetching {name} ({SAMPLES_PER_SOURCE} samples) ===")
        t0 = time.perf_counter()
        try:
            items, sheet = dispatch[name]()
            make_8x5_sheet(items, sheet)
            dt = time.perf_counter() - t0
            summary[name] = {"ok": True, "count": len(items), "sheet": str(sheet), "elapsed_s": round(dt, 1)}
            print(f"  DONE {name}: {len(items)} tiles -> {sheet} ({dt:.1f}s)")
        except Exception as e:
            dt = time.perf_counter() - t0
            summary[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "elapsed_s": round(dt, 1)}
            print(f"  FAIL {name}: {type(e).__name__}: {e} ({dt:.1f}s)")

    (OUT_ROOT / "summary_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved QC summary -> {OUT_ROOT / 'summary_v2.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
