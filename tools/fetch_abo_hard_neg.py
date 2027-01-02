#!/usr/bin/env python3
"""
Harvests strictly non-document everyday object photos from Amazon Berkeley Objects (ABO, CC-BY-4.0)
via public HTTPS S3 endpoints to crush studio/white-desk false positives like `20261222_sock_on_desk`.

Cleanliness invariants:
  1. Uses `main_image_id` ONLY (never `other_image_id`, avoiding Amazon text infographics/charts).
  2. Strict `product_type` allowlist of unmistakable non-document physical objects (soft cloth,
     bedding, footwear, bags, hats, headphones, cups, lamps, tools, furniture, accessories).
  3. Strict `item_name` + `product_type` denylist regex rejecting anything book/paper/poster/art/
     frame/card/label/box/packaging/screen/folio/wallet-case-like.
  4. Requires source `min(h, w) >= 400` and `0.5 <= w/h <= 2.0`, resized to max side `<= 640px`.

Zero login, zero 3.25 GB archive download (streams only tiny metadata + selected JPEGs).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import io
import json
import random
import re
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ABO_BASE = "https://amazon-berkeley-objects.s3.amazonaws.com"
IMAGES_CSV_URL = f"{ABO_BASE}/images/metadata/images.csv.gz"
LISTING_SHARD_URL = f"{ABO_BASE}/listings/metadata/listings_{{shard}}.json.gz"

# Strictly unmistakable non-document everyday object product types observed in ABO.
ALLOWED_PRODUCT_TYPES = {
    # Soft cloth / apparel / bedding (direct sock/cloth-on-desk hard negatives)
    "SOCKS", "HAT", "SCARF", "GLOVES", "TOWEL", "BATH_TOWEL", "SHIRT", "SWEATER",
    "PANTS", "SHORTS", "APPAREL", "PILLOW", "BLANKET", "THROW_BLANKET", "CUSHION",
    "BEDDING_SET", "FLAT_SHEET", "HOME_BED_AND_BATH", "FURNITURE_COVER",
    # Footwear, bags & accessories
    "SHOES", "BOOT", "SANDAL", "HANDBAG", "BACKPACK", "WALLET", "BELT",
    "SUNGLASSES", "WATCH", "UMBRELLA", "SUITCASE", "LUGGAGE",
    # Desk clutter & electronics (no screens/monitors)
    "HEADPHONES", "SPEAKER", "SPEAKERS", "COMPUTER_INPUT_DEVICE", "KEYBOARDS",
    "MOUSE", "CABLE", "REMOTE_CONTROL", "CELLULAR_PHONE_CASE", "LAMP", "CLOCK",
    "HAIRBRUSH", "SCISSORS", "CHARGING_ADAPTER", "ELECTRONIC_ADAPTER",
    "LIGHT_BULB", "LIGHT_FIXTURE",
    # Household / kitchen / decor objects
    "DRINKING_CUP", "MUG", "BOTTLE", "BOWL", "PLATE", "CUTLERY", "FLATWARE",
    "JAR", "SAUTE_FRY_PAN", "VASE", "PLANTER", "TOY", "PLUSH_TOY",
    "RECREATION_BALL", "TOOLS", "HARDWARE_HANDLE",
}

# Soft/cloth/desk-object types we prioritize slightly when filling quota.
PRIORITY_TYPES = {
    "SOCKS", "HAT", "SCARF", "GLOVES", "TOWEL", "BATH_TOWEL", "PILLOW", "BLANKET",
    "THROW_BLANKET", "CUSHION", "FLAT_SHEET", "HOME_BED_AND_BATH", "FURNITURE_COVER",
    "SHOES", "BOOT", "SANDAL", "HANDBAG", "BACKPACK", "WALLET", "UMBRELLA",
    "HEADPHONES", "SPEAKERS", "SPEAKER", "MOUSE", "KEYBOARDS", "CABLE",
    "CHARGING_ADAPTER", "ELECTRONIC_ADAPTER", "DRINKING_CUP", "MUG", "BOTTLE",
    "LAMP", "CLOCK", "PLANTER", "SAUTE_FRY_PAN", "JAR", "FLATWARE", "HARDWARE_HANDLE",
    "RECREATION_BALL", "TOOLS", "CELLULAR_PHONE_CASE",
}

DENY_PRODUCT_TYPE_RE = re.compile(
    r"(BOOK|NOTEBOOK|PAPER|POSTER|WALL_ART|ART|CANVAS|FRAME|PRINT|PAINTING|SIGN|"
    r"CARD|CALENDAR|ENVELOPE|FOLDER|BINDER|MAGAZINE|STICKER|LABEL|DECAL|MANUAL|"
    r"CHART|MAP|WHITEBOARD|BLACKBOARD|BOARD|TABLET|LAPTOP|MONITOR|SCREEN|"
    r"TELEVISION|TV|OFFICE_PRODUCT|STORAGE_BOX|WRITING_INSTRUMENT|SWATCH|RUG)",
    re.IGNORECASE,
)

DENY_ITEM_NAME_RE = re.compile(
    r"\b("
    r"book|books|notebook|notebooks|journal|diary|paper|papers|poster|posters|"
    r"wall\s*art|art\s*print|canvas|frame|frames|framed|painting|sign|signs|"
    r"card|cards|greeting|postcard|calendar|envelope|envelopes|folder|folders|"
    r"binder|magazine|sticker|stickers|label|labels|decal|decals|manual|chart|"
    r"map|maps|whiteboard|blackboard|board|tablet|ipad|laptop|monitor|screen|"
    r"television|tv|box|boxes|carton|packaging|gift\s*box|recipe|"
    r"folio|flip|booklet|notepad|planner|sketchbook|storybook|comic|sheet\s*music|"
    r"poster|placard|certificate|diploma|banner|flyer|brochure|menu|document|"
    r"rug|rugs|carpet|curtain|wallpaper|tapestry|mat|bathmat|doormat|bed\s*skirt|"
    r"pillow\s*cover|pillowcase|duvet\s*cover|quilt\s*cover|fitted\s*sheet|sheet\s*set|"
    r"renewed|refurbished"
    r")\b|"
    r"pack\s+of|set\s+of|count\s*\)",
    re.IGNORECASE,
)

DENY_PHONE_CASE_EXTRA_RE = re.compile(
    r"\b(folio|flip|book|wallet|card\s*slot|card\s*holder|leather\s*wallet|kickstand\s*wallet)\b",
    re.IGNORECASE,
)


def _extract_item_names(obj: dict) -> list[str]:
    names: list[str] = []
    for entry in obj.get("item_name") or []:
        if isinstance(entry, dict) and entry.get("value"):
            names.append(str(entry["value"]))
    return names


def _extract_primary_type(obj: dict) -> str:
    pts = obj.get("product_type") or []
    for entry in pts:
        if isinstance(entry, dict) and entry.get("value"):
            return str(entry["value"]).strip().upper()
    return ""


def is_clean_abo_listing(obj: dict) -> tuple[bool, str]:
    """
    Returns `(accepted, reason_or_product_type)` for a single ABO listing JSON dict.
    Exposed for deterministic unit testing.
    """
    main_img = obj.get("main_image_id")
    if not main_img or not isinstance(main_img, str):
        return False, "missing_main_image"

    ptype = _extract_primary_type(obj)
    if not ptype:
        return False, "missing_product_type"
    if DENY_PRODUCT_TYPE_RE.search(ptype):
        return False, f"deny_type:{ptype}"
    if ptype not in ALLOWED_PRODUCT_TYPES:
        return False, f"not_allowed_type:{ptype}"

    names = _extract_item_names(obj)
    # Require at least one English or readable item_name so we can audit text safely.
    if not names:
        return False, "missing_item_name"
    joined = " | ".join(names)
    if DENY_ITEM_NAME_RE.search(joined):
        return False, "deny_item_name"
    if ptype == "CELLULAR_PHONE_CASE" and DENY_PHONE_CASE_EXTRA_RE.search(joined):
        return False, "deny_phone_folio"

    # Also reject flat rectangular bath/bed sheets/towels if title mentions plain white flat set
    if ptype in ("FLAT_SHEET", "HOME_BED_AND_BATH") and re.search(
        r"\b(flat\s*sheet|washcloth\s*pack|towel\s*set|linen\s*set|curtain|shower\s*curtain)\b",
        joined,
        re.IGNORECASE,
    ):
        return False, "deny_flat_rect_linen"

    return True, ptype


def _http_get_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "DocScanAI-v2-DatasetAuditor/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def load_images_index() -> dict[str, tuple[int, int, str]]:
    print(f"Downloading ABO image metadata: {IMAGES_CSV_URL}")
    raw = gzip.decompress(_http_get_bytes(IMAGES_CSV_URL, timeout=60)).decode("utf-8", errors="replace")
    idx: dict[str, tuple[int, int, str]] = {}
    reader = csv.DictReader(io.StringIO(raw))
    for row in reader:
        iid = row["image_id"].strip()
        h = int(row["height"])
        w = int(row["width"])
        p = row["path"].strip()
        idx[iid] = (h, w, p)
    print(f"  Loaded {len(idx):,} ABO image metadata entries")
    return idx


def collect_candidates(
    img_idx: dict[str, tuple[int, int, str]],
    shards: list[str],
    max_per_type: int,
    seed: int,
) -> dict[str, list[tuple[str, str, str]]]:
    rng = random.Random(seed)
    by_type: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    seen_ids: set[str] = set()
    rejected = Counter()

    for sh in shards:
        url = LISTING_SHARD_URL.format(shard=sh)
        print(f"  Reading listing shard {sh}: {url}")
        raw = gzip.decompress(_http_get_bytes(url, timeout=60)).decode("utf-8", errors="replace")
        for line in raw.splitlines():
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            ok, info = is_clean_abo_listing(obj)
            if not ok:
                rejected[info.split(":")[0]] += 1
                continue
            iid = str(obj["main_image_id"])
            if iid in seen_ids:
                continue
            meta = img_idx.get(iid)
            if meta is None:
                rejected["no_img_meta"] += 1
                continue
            h, w, rel_path = meta
            if min(h, w) < 400:
                rejected["too_small"] += 1
                continue
            ar = w / float(max(1, h))
            if ar < 0.5 or ar > 2.0:
                rejected["bad_aspect"] += 1
                continue
            seen_ids.add(iid)
            by_type[info].append((info, iid, rel_path))

    print(f"  Clean candidate pool across {len(by_type)} types: {sum(len(v) for v in by_type.values()):,} items")
    print(f"  Rejection summary: {dict(rejected.most_common(10))}")
    for pt in list(by_type.keys()):
        rng.shuffle(by_type[pt])
        by_type[pt] = by_type[pt][: max_per_type * 2]  # keep spare buffer for any HTTP failures
    return by_type


def select_balanced(
    by_type: dict[str, list[tuple[str, str, str]]],
    target_total: int,
    max_per_type: int,
) -> list[tuple[str, str, str]]:
    selected: list[tuple[str, str, str]] = []
    # Prioritize soft cloth / desk clutter categories first, then fill with remaining clean types.
    ordered_types = sorted(
        by_type.keys(),
        key=lambda t: (0 if t in PRIORITY_TYPES else 1, -len(by_type[t]), t),
    )
    # Round-robin pass up to max_per_type to guarantee diversity.
    for round_i in range(max_per_type):
        for pt in ordered_types:
            if len(selected) >= target_total:
                return selected
            lst = by_type[pt]
            if round_i < len(lst):
                selected.append(lst[round_i])
    return selected


def is_clean_abo_image(im: np.ndarray) -> tuple[bool, str]:
    """Rejects blank/logo-only placeholders and Amazon Renewed teal bottom banners."""
    if im is None or im.ndim != 3 or min(im.shape[:2]) < 16:
        return False, "invalid_image"
    white_frac = float(((im[:, :, 0] > 245) & (im[:, :, 1] > 245) & (im[:, :, 2] > 245)).mean())
    if white_frac > 0.94:
        return False, "too_blank_placeholder"
    h = im.shape[0]
    bot = im[int(h * 0.80) :]
    teal_frac = float(((bot[:, :, 0] > 90) & (bot[:, :, 1] > 100) & (bot[:, :, 2] < 55)).mean())
    if teal_frac > 0.12:
        return False, "renewed_teal_banner"
    return True, "ok"


def _download_one(item: tuple[str, str, str], out_img_dir: Path, max_side: int) -> tuple[bool, str, str, str]:
    ptype, iid, rel_path = item
    slug = re.sub(r"[^a-z0-9]+", "_", ptype.lower()).strip("_")
    out_path = out_img_dir / f"abo_{slug}_{iid}.jpg"
    if out_path.is_file() and out_path.stat().st_size > 1024:
        return True, ptype, iid, out_path.name

    for prefix in ("images/original/", "images/small/"):
        url = f"{ABO_BASE}/{prefix}{rel_path}"
        try:
            blob = _http_get_bytes(url, timeout=25)
            arr = np.frombuffer(blob, dtype=np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if im is None or min(im.shape[:2]) < 200:
                continue
            ok_img, _ = is_clean_abo_image(im)
            if not ok_img:
                return False, ptype, iid, ""
            h, w = im.shape[:2]
            if max(h, w) > max_side:
                sc = max_side / float(max(h, w))
                im = cv2.resize(im, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
            ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                continue
            out_path.write_bytes(enc.tobytes())
            return True, ptype, iid, out_path.name
        except Exception:
            continue
    return False, ptype, iid, ""


def pack_tar(root_parent: Path, rel_folder: str, tar_path: Path) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    target_dir = root_parent / rel_folder
    with tarfile.open(tar_path, "w") as tf:
        for p in sorted(target_dir.rglob("*")):
            if p.is_file():
                arc = p.relative_to(root_parent).as_posix()
                tf.add(p, arcname=arc)
    print(f"Packed tar -> {tar_path} ({tar_path.stat().st_size / (1024*1024):.2f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True, help="Target dir e.g. .../extracted/clean_v22/abo_hard_neg_ccby")
    ap.add_argument("--target", type=int, default=700)
    ap.add_argument("--max-per-type", type=int, default=40)
    ap.add_argument("--shards", default="01234567", help="ABO listing shard chars (0..f)")
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache-tar", type=Path, default=None, help="Optional .tar path archiving clean_v22/abo_hard_neg_ccby/")
    args = ap.parse_args()

    out_img_dir = args.out_dir / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    img_idx = load_images_index()
    by_type = collect_candidates(img_idx, list(args.shards), args.max_per_type, args.seed)
    chosen = select_balanced(by_type, args.target, args.max_per_type)
    print(f"Downloading {len(chosen)} balanced ABO hard-negative candidates (workers={args.workers})...")

    saved_counts = Counter()
    saved_items: list[dict[str, str]] = []
    fail_n = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_download_one, it, out_img_dir, args.max_side) for it in chosen]
        for fut in cf.as_completed(futs):
            ok, ptype, iid, fname = fut.result()
            if ok:
                saved_counts[ptype] += 1
                saved_items.append({"file": fname, "product_type": ptype, "image_id": iid})
            else:
                fail_n += 1

    saved_items.sort(key=lambda x: x["file"])
    manifest = {
        "dataset": "amazon-berkeley-objects",
        "license": "CC-BY-4.0",
        "source": ABO_BASE,
        "shards": list(args.shards),
        "total_saved": len(saved_items),
        "total_failed": fail_n,
        "counts_by_product_type": dict(saved_counts.most_common()),
        "items": saved_items,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(saved_items)} ABO hard-negative images (failed={fail_n}) -> {out_img_dir}")
    print(f"Top categories saved: {dict(saved_counts.most_common(25))}")

    if args.cache_tar is not None:
        # Expect out_dir = <root_parent>/clean_v22/abo_hard_neg_ccby
        root_parent = args.out_dir.parent.parent
        rel_folder = args.out_dir.relative_to(root_parent).as_posix()
        pack_tar(root_parent, rel_folder, args.cache_tar)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
