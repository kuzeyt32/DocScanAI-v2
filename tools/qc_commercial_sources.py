#!/usr/bin/env python3
"""
Zero-Colab-CU visual QC harvester for 5 commercially-usable datasets.
Downloads 40 random samples per source (seed=42) into git-ignored
`eval_out/dataset_qc_20270101/<source>/` and renders one 8x5 contact sheet
(`sheet_<source>_40.jpg`) per source for mandatory `read_file` visual inspection.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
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
    "DESK", "TABLE", "CHAIR", "SOFA", "BED", "RUG", "CARPET",
    "LAPTOP", "MONITOR", "KEYBOARD", "MOUSE", "LAMP", "PILLOW",
    "BLANKET", "SHIRT", "SHOES", "BACKPACK", "BASKET",
    "COFFEE_TABLE", "NIGHTSTAND",
}
ABO_BLOCK_RE = re.compile(
    r"\b(book|books|notebook|paper|journal|diary|magazine|planner|calendar|binder|folder|document|stationery|poster|card|cards|envelop\w*|novel|textbook)\b",
    re.IGNORECASE,
)


def http_get_bytes(url: str, timeout: int = 18) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def http_get_json(url: str, timeout: int = 20) -> Any:
    return json.loads(http_get_bytes(url, timeout=timeout).decode("utf-8"))


def save_jpg_from_bytes(raw: bytes, out_path: Path, max_edge: int = 512) -> bool:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if w < 32 or h < 32:
                return False
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            im.save(out_path, format="JPEG", quality=88)
            return True
    except Exception:
        return False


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


def fetch_hf_dataset_viewer(dataset_id: str, source_name: str, target_n: int = SAMPLES_PER_SOURCE) -> list[tuple[str, Path]]:
    out_dir = OUT_ROOT / source_name
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = urllib.parse.quote(dataset_id, safe="")
    splits_data = http_get_json(f"https://datasets-server.huggingface.co/splits?dataset={enc}")
    splits = splits_data.get("splits", [])
    if not splits:
        raise RuntimeError(f"No splits returned for {dataset_id}")
    chosen = next((s for s in splits if s.get("split") == "train"), splits[0])
    cfg = chosen["config"]
    spl = chosen["split"]
    info = http_get_json(
        f"https://datasets-server.huggingface.co/size?dataset={enc}&config={urllib.parse.quote(cfg, safe='')}"
    )
    total_rows = 1500
    for sp in info.get("size", {}).get("splits", []):
        if sp.get("config") == cfg and sp.get("split") == spl:
            total_rows = int(sp.get("num_rows", total_rows))
            break
    print(f"  [{source_name}] config={cfg} split={spl} total_rows={total_rows}")

    offsets = [0]
    if total_rows > 40:
        step = max(10, (total_rows - 10) // 4)
        offsets = [0, step, step * 2, min(total_rows - 10, step * 3)]
    else:
        offsets = [0]

    saved: list[tuple[str, Path]] = []
    seen_urls: set[str] = set()
    for off in offsets:
        length = min(15, max(1, total_rows - off))
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={enc}&config={urllib.parse.quote(cfg, safe='')}&split={urllib.parse.quote(spl, safe='')}"
            f"&offset={off}&length={length}"
        )
        try:
            data = http_get_json(url, timeout=25)
        except Exception as e:
            print(f"  [{source_name}] offset={off} rows err: {e}")
            continue
        for row_wrap in data.get("rows", []):
            if len(saved) >= target_n:
                break
            row = row_wrap.get("row", {})
            img_obj = row.get("image") or row.get("img")
            if img_obj is None:
                # Find first dict with src URL
                for v in row.values():
                    if isinstance(v, dict) and str(v.get("src", "")).startswith("http"):
                        img_obj = v
                        break
            if not isinstance(img_obj, dict) or not img_obj.get("src"):
                continue
            src_url = img_obj["src"]
            if src_url in seen_urls:
                continue
            seen_urls.add(src_url)
            idx = len(saved)
            dst = out_dir / f"{source_name}_{idx:02d}.jpg"
            try:
                raw = http_get_bytes(src_url, timeout=15)
                if save_jpg_from_bytes(raw, dst):
                    saved.append((f"{idx:02d}:r{row_wrap.get('row_idx', off)}", dst))
            except Exception as e:
                print(f"  [{source_name}] img err: {e}")
        time.sleep(0.25)
        if len(saved) >= target_n:
            break
    return saved


def fetch_ambientcg(target_n: int = SAMPLES_PER_SOURCE) -> list[tuple[str, Path]]:
    out_dir = OUT_ROOT / "ambientcg"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    good_kw = ("wood", "planks", "fabric", "carpet", "rug", "leather", "tile", "marble", "plaster", "concrete", "plastic", "laminate", "painted", "floor", "parq", "linoleum", "terrazzo")
    bad_kw = ("paper", "cardboard", "book", "leaf", "leaves", "bark", "foliage", "grass", "moss", "snow", "mud", "sand", "lava", "ice", "meat", "food", "rock", "cliff", "ground", "soil")

    candidates: list[tuple[str, str]] = []
    for offset in (0, 250, 500, 750, 1000):
        try:
            url = f"https://ambientcg.com/api/v2/full_json?type=Material&limit=250&offset={offset}"
            data = http_get_json(url, timeout=20)
        except Exception as e:
            print(f"  [ambientcg] API offset={offset} err: {e}")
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
            prev = a.get("previewImage", {}) or {}
            thumb = prev.get("512-JPG-FFFFFF") or prev.get("256-JPG-FFFFFF") or prev.get("512-PNG") or prev.get("256-PNG")
            if not thumb and prev:
                thumb = next((v for v in prev.values() if isinstance(v, str) and v.startswith("http")), None)
            if thumb:
                candidates.append((aid, thumb))

    rng.shuffle(candidates)
    print(f"  [ambientcg] indoor texture candidates: {len(candidates)}")
    saved: list[tuple[str, Path]] = []
    for aid, thumb_url in candidates:
        if len(saved) >= target_n:
            break
        dst = out_dir / f"{len(saved):02d}_{aid}.jpg"
        try:
            raw = http_get_bytes(thumb_url, timeout=15)
            if save_jpg_from_bytes(raw, dst):
                saved.append((aid, dst))
        except Exception:
            continue
    return saved


def fetch_polyhaven(target_n: int = SAMPLES_PER_SOURCE) -> list[tuple[str, Path]]:
    out_dir = OUT_ROOT / "polyhaven"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    data = http_get_json("https://api.polyhaven.com/assets?t=textures", timeout=20)
    good_cats = {"wood", "fabric", "floor", "carpet", "plaster", "concrete", "tiles", "leather", "marble", "indoor", "planks", "brick"}
    bad_cats = {"paper", "nature", "terrain", "rock", "snow", "bark", "ground", "mud", "sand", "outdoor", "foliage", "roof"}
    bad_words = ("paper", "book", "bark", "leaf", "moss", "mud", "sand", "snow", "rock", "cliff", "soil", "forest", "grass", "bark")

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
    print(f"  [polyhaven] indoor texture candidates: {len(candidates)}")
    saved: list[tuple[str, Path]] = []
    for aid in candidates:
        if len(saved) >= target_n:
            break
        dst = out_dir / f"{len(saved):02d}_{aid}.jpg"
        for url in (
            f"https://cdn.polyhaven.com/asset_img/thumbs/{aid}.png?height=384",
            f"https://cdn.polyhaven.com/asset_img/primary/{aid}.png?height=384",
        ):
            try:
                raw = http_get_bytes(url, timeout=15)
                if save_jpg_from_bytes(raw, dst):
                    saved.append((aid, dst))
                    break
            except Exception:
                continue
    return saved


def fetch_abo_negatives(target_n: int = SAMPLES_PER_SOURCE) -> list[tuple[str, Path]]:
    out_dir = OUT_ROOT / "abo_negatives"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT_ROOT / "_meta"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    img_csv_gz = cache_dir / "images.csv.gz"
    if not img_csv_gz.is_file():
        print("  [abo_negatives] downloading images.csv.gz...")
        img_csv_gz.write_bytes(http_get_bytes("https://amazon-berkeley-objects.s3.amazonaws.com/images/metadata/images.csv.gz", timeout=35))

    list_gz = cache_dir / "listings_0.json.gz"
    if not list_gz.is_file():
        print("  [abo_negatives] downloading listings_0.json.gz...")
        list_gz.write_bytes(http_get_bytes("https://amazon-berkeley-objects.s3.amazonaws.com/listings/metadata/listings_0.json.gz", timeout=35))

    img_map: dict[str, str] = {}
    with gzip.open(img_csv_gz, "rt", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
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
            blob = " ".join(text_parts)
            if ABO_BLOCK_RE.search(blob):
                continue
            candidates.append((ptype, mid, img_map[mid]))

    rng.shuffle(candidates)
    print(f"  [abo_negatives] strict filtered candidates: {len(candidates)}")
    saved: list[tuple[str, Path]] = []
    for ptype, mid, rel_path in candidates:
        if len(saved) >= target_n:
            break
        dst = out_dir / f"{len(saved):02d}_{ptype}_{mid}.jpg"
        url = f"https://amazon-berkeley-objects.s3.amazonaws.com/images/small/{rel_path}"
        try:
            raw = http_get_bytes(url, timeout=15)
            if save_jpg_from_bytes(raw, dst):
                saved.append((f"{ptype[:10]}_{len(saved):02d}", dst))
        except Exception:
            continue
    return saved


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    tasks = [
        ("school_notebooks_RU", lambda: fetch_hf_dataset_viewer("ai-forever/school_notebooks_RU", "school_notebooks_RU")),
        ("ambientcg", fetch_ambientcg),
        ("polyhaven", fetch_polyhaven),
        ("abo_negatives", fetch_abo_negatives),
        ("indoor_rooms", lambda: fetch_hf_dataset_viewer("xyfang/indoor_rooms", "indoor_rooms")),
    ]
    for name, fn in tasks:
        print(f"\n=== Fetching {name} ({SAMPLES_PER_SOURCE} samples) ===")
        t0 = time.perf_counter()
        try:
            items = fn()
            sheet = OUT_ROOT / f"sheet_{name}_40.jpg"
            make_8x5_sheet(items, sheet)
            dt = time.perf_counter() - t0
            summary[name] = {"ok": True, "count": len(items), "sheet": str(sheet), "elapsed_s": round(dt, 1)}
            print(f"  DONE {name}: {len(items)} tiles -> {sheet} ({dt:.1f}s)")
        except Exception as e:
            dt = time.perf_counter() - t0
            summary[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "elapsed_s": round(dt, 1)}
            print(f"  FAIL {name}: {type(e).__name__}: {e} ({dt:.1f}s)")

    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved QC summary -> {OUT_ROOT / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
