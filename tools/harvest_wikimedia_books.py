"""Harvest strictly commercial-safe (CC0 / CC-BY / Public Domain) unlabeled real book/notebook
photos from Wikimedia Commons API and pre-label them on silent CPU using Stage-2 ConvNeXt-Small 640.

Outputs strictly under git-ignored `data_private/wikimedia_cc_books/`:
  - raw/           downloaded images (<= 1600 px)
  - gold/images/   high-confidence auto-labeled 640x640 images
  - gold/masks/    high-confidence auto-labeled 640x640 masks
  - licenses.json  verified attribution + exact license URL for every file
  - review_queue.json ambiguous frames (low rot180 consistency or high uncertainty)
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
S2_MODEL = ROOT / "app/src/main/assets/models/stage2_convnext_small_640_w16.onnx"
OUT_DIR = ROOT / "data_private/wikimedia_cc_books"
API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "DocScanAI-v2-Harvester/1.0 (https://github.com/kuzeyt32/DocScanAI-v2; educational)"

CATEGORIES = [
    "Category:Open_books",
    "Category:Notebooks",
    "Category:Spiral_notebooks",
    "Category:Textbooks",
    "Category:Handwritten_notes",
    "Category:Book_pages",
    "Category:Printed_documents",
    "Category:Receipts",
    "Category:Books_on_tables",
    "Category:Pages_of_books",
    "Category:Diaries",
    "Category:Manuscripts",
    "Category:Worksheets",
    "Category:Exam_papers",
    "Category:Paper_documents",
]

NON_DOC_TITLE_TOKENS = (
    "laptop", "computer", "monitor", "screen", "tablet", "ipad", "iphone",
    "smartphone", "television", "display", "keyboard", "screenshot",
    "macbook", "thinkpad", "chromebook",
)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def is_commercial_clean(license_short: str, license_url: str) -> bool:
    """Strictly allow CC0, CC BY (no SA/NC/ND), and Public Domain only."""
    txt = f"{license_short} {license_url}".lower()
    # Hard reject copyleft / non-commercial / no-derivatives / GFDL / GPL
    for bad in ("by-sa", "-sa", "sa ", "sharealike", "noncommercial", "-nc", "nc-", "noderiv", "-nd", "gfdl", "gpl"):
        if bad in txt:
            return False
    for good in ("cc0", "public domain", "pd-old", "pd-self", "pd-us", "pd-mark", "cc-by-4", "cc by 4", "cc-by-3", "cc by 3", "cc-by-2", "cc by 2"):
        if good in txt:
            return True
    return False


def api_get(params: dict) -> dict:
    url = API_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def run_mask(sess: ort.InferenceSession, rgb: np.ndarray) -> np.ndarray:
    im = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (np.transpose(im, (2, 0, 1))[None, ...] - MEAN) / STD
    return sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()

    raw_dir = OUT_DIR / "raw"
    gold_im_dir = OUT_DIR / "gold/images"
    gold_mk_dir = OUT_DIR / "gold/masks"
    for d in (raw_dir, gold_im_dir, gold_mk_dir):
        d.mkdir(parents=True, exist_ok=True)

    candidates = []
    seen_titles = set()
    rejected_lic = 0
    for cat in CATEGORIES:
        if len(candidates) >= args.limit * 2:
            break
        try:
            data = api_get({
                "action": "query",
                "format": "json",
                "generator": "categorymembers",
                "gcmtitle": cat,
                "gcmtype": "file",
                "gcmlimit": 50,
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": 1280,
            })
        except Exception as exc:
            print(f"API warn on {cat}: {exc}")
            continue
        pages = (data.get("query") or {}).get("pages") or {}
        for _, pg in pages.items():
            title = pg.get("title", "")
            if title in seen_titles:
                continue
            seen_titles.add(title)
            title_low = title.lower()
            if any(tok in title_low for tok in NON_DOC_TITLE_TOKENS):
                continue
            ii = (pg.get("imageinfo") or [{}])[0]
            mime = ii.get("mime", "")
            if mime not in ("image/jpeg", "image/png"):
                continue
            w, h = ii.get("width", 0), ii.get("height", 0)
            if min(w, h) < 400:
                continue
            ext = ii.get("extmetadata") or {}
            lic_short = re.sub("<.*?>", "", str((ext.get("LicenseShortName") or {}).get("value", ""))).strip()
            lic_url = str((ext.get("LicenseUrl") or {}).get("value", "")).strip()
            if not is_commercial_clean(lic_short, lic_url):
                rejected_lic += 1
                continue
            dl_url = ii.get("thumburl") or ii.get("url")
            if not dl_url:
                continue
            candidates.append({
                "title": title,
                "category": cat,
                "url": dl_url,
                "license": lic_short,
                "license_url": lic_url,
                "artist": re.sub("<.*?>", "", str((ext.get("Artist") or {}).get("value", "")))[:120].strip(),
            })
        time.sleep(0.3)

    candidates = candidates[: args.limit]
    print(f"License-clean candidates: {len(candidates)} (rejected_non_commercial_or_sa={rejected_lic})")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(S2_MODEL), sess_options=so, providers=["CPUExecutionProvider"])

    licenses = []
    review_queue = []
    gold_cnt = 0
    non_doc_cnt = 0
    harvested = 0

    for idx, item in enumerate(candidates):
        stem = f"wm_{idx:04d}"
        raw_path = raw_dir / f"{stem}.jpg"
        if not raw_path.is_file():
            try:
                req = urllib.request.Request(item["url"], headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=20) as r:
                    blob = r.read()
                bgr = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                if max(bgr.shape[:2]) > 1600:
                    sc = 1600.0 / max(bgr.shape[:2])
                    bgr = cv2.resize(bgr, (int(bgr.shape[1] * sc), int(bgr.shape[0] * sc)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(raw_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                time.sleep(0.15)
            except Exception as exc:
                print(f"  dl skip {item['title'][:36]}: {exc}")
                continue
        else:
            bgr = cv2.imread(str(raw_path))
            if bgr is None:
                continue

        harvested += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        p0 = run_mask(sess, rgb)
        p180 = np.rot90(run_mask(sess, np.rot90(rgb, 2)), 2)
        m0, m180 = p0 >= 0.5, p180 >= 0.5
        r180 = iou(m0, m180)
        cov = float(m0.mean())
        uncert = float(((p0 > 0.15) & (p0 < 0.85)).mean())

        rec = {**item, "file": raw_path.name, "rot180_iou": round(r180, 4), "cov": round(cov, 4), "uncert": round(uncert, 4)}
        licenses.append(rec)

        if cov < 0.05:
            non_doc_cnt += 1
        elif r180 >= 0.96 and 0.08 <= cov <= 0.94 and uncert < 0.045:
            im640 = cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_AREA)
            mk640 = (m0.astype(np.uint8)) * 255
            cv2.imwrite(str(gold_im_dir / f"{stem}.jpg"), im640, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(gold_mk_dir / f"{stem}.png"), mk640)
            gold_cnt += 1
        else:
            review_queue.append(rec)

    (OUT_DIR / "licenses.json").write_text(json.dumps(licenses, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "review_queue.json").write_text(json.dumps(review_queue, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE -> harvested={harvested} | rejected_lic={rejected_lic} | gold_auto={gold_cnt} | review_queue={len(review_queue)} | non_doc_skipped={non_doc_cnt}")


if __name__ == "__main__":
    main()
