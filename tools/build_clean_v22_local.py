#!/usr/bin/env python3
"""
Zero-Colab-CU local builder for the `clean_v22` dataset (100% commercial-clean:
CC0-1.0 flat PBR textures + owner-owned captures).

Outputs (strictly git-ignored):
  - data_private/clean_v22/cc0_textures_flat/*.jpg (+ manifest.json)
  - data_private/clean_v22/owner_real/accepted/{images,masks}/ (+ metadata.json)
  - data_private/clean_v22/owner_real/needs_review/{images,masks}/ (+ metadata.json)
  - data_private/clean_v22/clean_v22_local_owner_and_cc0.tar
  - eval_out/clean_v22_qc/cc0_textures_partXX.jpg (10x5 = 50 tiles)
  - eval_out/clean_v22_qc/owner_accepted_partXX.jpg (8x5 = 40 tiles)
  - eval_out/clean_v22_qc/owner_needs_review.jpg (8x5 = 40 tiles)

Strict sealed test hygiene:
  Every image matching `data_private/field_regressions/manifest.json` by filename,
  stem, OR exact MD5 hash is strictly excluded from `owner_real`.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import random
import sys
import tarfile
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "eval"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import qc_commercial_sources as qc  # noqa: E402
import run_field_regressions as rfr  # noqa: E402

OUT_ROOT = REPO_ROOT / "data_private" / "clean_v22"
TEX_DIR = OUT_ROOT / "cc0_textures_flat"
OWNER_ACC = OUT_ROOT / "owner_real" / "accepted"
OWNER_REV = OUT_ROOT / "owner_real" / "needs_review"
QC_DIR = REPO_ROOT / "eval_out" / "clean_v22_qc"
TAR_OUT = OUT_ROOT / "clean_v22_local_owner_and_cc0.tar"

STAGE2_ONNX = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "stage2_convnext_small_640_w16.onnx"
SAM_DIR = Path(r"E:\DocScanAI-cache\sam")
MANIFEST_FR = REPO_ROOT / "data_private" / "field_regressions" / "manifest.json"
CORPUS_OWNER = Path(r"C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner")

IMG_SIZE = 640
TEX_MAX_EDGE = 768
POLY_LIMIT = 250
AMBCG_LIMIT = 250
SEED = 42

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def md5_of_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bgr_exif(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def save_resized_jpg(raw_bytes: bytes, out_path: Path, max_edge: int = TEX_MAX_EDGE, quality: int = 90) -> bool:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if w < 64 or h < 64:
                return False
            if max(w, h) > max_edge:
                sc = max_edge / float(max(w, h))
                im = im.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.Resampling.LANCZOS)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            im.save(out_path, format="JPEG", quality=quality)
            return True
    except Exception:
        return False


def render_sheets(
    items: list[tuple[str, Path, Path | None]],
    out_prefix: Path,
    cols: int,
    rows: int,
    tile: int = 220,
) -> list[Path]:
    per_sheet = cols * rows
    paths: list[Path] = []
    if not items:
        return paths
    for s_idx in range(0, len(items), per_sheet):
        chunk = items[s_idx : s_idx + per_sheet]
        tiles = []
        for label, im_p, mk_p in chunk:
            im = cv2.imread(str(im_p), cv2.IMREAD_COLOR)
            if im is None:
                continue
            h, w = im.shape[:2]
            sc = tile / float(max(w, h))
            nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
            canvas = np.full((tile, tile, 3), 24, dtype=np.uint8)
            ox, oy = (tile - nw) // 2, (tile - nh) // 2
            sm = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
            if mk_p is not None and mk_p.is_file():
                mk = cv2.imread(str(mk_p), cv2.IMREAD_GRAYSCALE)
                if mk is not None:
                    mk_r = cv2.resize(mk, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127
                    ov = sm.copy()
                    ov[mk_r] = (0.62 * ov[mk_r] + 0.38 * np.array([0, 230, 80])).astype(np.uint8)
                    contours, _ = cv2.findContours(mk_r.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(ov, contours, -1, (0, 240, 60), 2)
                    sm = ov
            canvas[oy : oy + nh, ox : ox + nw] = sm
            txt = label[:24]
            cv2.putText(canvas, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(canvas)
        while len(tiles) < per_sheet:
            tiles.append(np.full((tile, tile, 3), 24, dtype=np.uint8))
        grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
        part_no = s_idx // per_sheet + 1
        out_p = out_prefix.parent / f"{out_prefix.name}_part{part_no:02d}.jpg" if len(items) > per_sheet else out_prefix.parent / f"{out_prefix.name}.jpg"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
        paths.append(out_p)
    return paths


def fetch_cc0_textures() -> tuple[list[dict[str, Any]], list[Path]]:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    manifest_entries: list[dict[str, Any]] = []

    # Poly Haven candidates
    ph_data = qc.http_get_json("https://api.polyhaven.com/assets?t=textures", timeout=25)
    ph_good = {"wood", "fabric", "floor", "carpet", "plaster", "concrete", "tiles", "leather", "marble", "indoor", "planks", "brick"}
    ph_bad_cats = {"paper", "nature", "terrain", "rock", "snow", "bark", "ground", "mud", "sand", "outdoor", "foliage", "roof"}
    ph_bad_words = ("paper", "book", "bark", "leaf", "moss", "mud", "sand", "snow", "rock", "cliff", "soil", "forest", "grass", "tree_end")
    ph_ids = []
    for aid, meta in ph_data.items():
        cats = {str(c).lower() for c in meta.get("categories", [])}
        tags = {str(t).lower() for t in meta.get("tags", [])}
        blob = f"{aid.lower()} {' '.join(cats)} {' '.join(tags)}"
        if cats & ph_bad_cats or any(b in blob for b in ph_bad_words):
            continue
        if cats & ph_good or any(g in blob for g in ("wood", "fabric", "carpet", "rug", "tile", "marble", "floor", "leather", "plaster", "concrete")):
            ph_ids.append(aid)
    rng.shuffle(ph_ids)
    ph_ids = ph_ids[:POLY_LIMIT]
    print(f"=== Bucket 1A: Poly Haven flat Diffuse 1K ({len(ph_ids)} candidates) ===")

    def dl_ph(aid: str) -> dict[str, Any] | None:
        dst = TEX_DIR / f"ph_{aid}.jpg"
        if dst.is_file() and dst.stat().st_size > 1000:
            return {"file": dst.name, "source": "polyhaven", "asset_id": aid, "license": "CC0-1.0"}
        try:
            files = qc.http_get_json(f"https://api.polyhaven.com/files/{aid}", timeout=15)
            d1k = files.get("Diffuse", {}).get("1k", {})
            url = (d1k.get("jpg") or {}).get("url") or (d1k.get("png") or {}).get("url")
            if not url:
                return None
            raw = qc.http_get_bytes(url, timeout=20)
            if save_resized_jpg(raw, dst):
                return {"file": dst.name, "source": "polyhaven", "asset_id": aid, "license": "CC0-1.0"}
        except Exception:
            return None
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(dl_ph, ph_ids):
            if res:
                manifest_entries.append(res)
    print(f"  Poly Haven saved: {sum(1 for e in manifest_entries if e['source'] == 'polyhaven')}")

    # ambientCG candidates
    acg_good = ("wood", "planks", "fabric", "carpet", "rug", "leather", "tile", "marble", "plaster", "concrete", "plastic", "laminate", "painted", "floor", "parq", "linoleum", "terrazzo")
    acg_bad = ("paper", "cardboard", "book", "treeend", "leaf", "leaves", "bark", "foliage", "grass", "moss", "snow", "mud", "sand", "lava", "ice", "meat", "food", "rock", "cliff", "ground", "soil")
    acg_ids = []
    for offset in (0, 250, 500, 750, 1000):
        try:
            d = qc.http_get_json(f"https://ambientcg.com/api/v2/full_json?type=Material&limit=250&offset={offset}", timeout=20)
        except Exception:
            break
        assets = d.get("foundAssets", [])
        if not assets:
            break
        for a in assets:
            aid = str(a.get("assetId", ""))
            tags = " ".join(str(t).lower() for t in a.get("tags", []))
            blob = f"{aid.lower()} {tags}"
            if any(b in blob for b in acg_bad):
                continue
            if any(g in blob for g in acg_good):
                acg_ids.append(aid)
    rng.shuffle(acg_ids)
    acg_ids = acg_ids[:AMBCG_LIMIT]
    print(f"=== Bucket 1B: ambientCG flat *_Color.jpg ({len(acg_ids)} candidates) ===")

    def dl_acg(aid: str) -> dict[str, Any] | None:
        dst = TEX_DIR / f"acg_{aid}.jpg"
        if dst.is_file() and dst.stat().st_size > 1000:
            return {"file": dst.name, "source": "ambientcg", "asset_id": aid, "license": "CC0-1.0"}
        zip_url = f"https://ambientcg.com/get?file={urllib.parse.quote(aid)}_1K-JPG.zip"
        try:
            try:
                rf = qc.RemoteHttpFile(zip_url, timeout=20)
                zf_ctx = zipfile.ZipFile(rf, "r")
            except Exception:
                zb = qc.http_get_bytes(zip_url, timeout=25)
                zf_ctx = zipfile.ZipFile(io.BytesIO(zb), "r")
            with zf_ctx as zf:
                entry = next((n for n in zf.namelist() if n.lower().endswith("_color.jpg") or n.lower().endswith("_color.png")), None)
                if not entry:
                    return None
                if save_resized_jpg(zf.read(entry), dst):
                    return {"file": dst.name, "source": "ambientcg", "asset_id": aid, "license": "CC0-1.0"}
        except Exception:
            return None
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(dl_acg, acg_ids):
            if res:
                manifest_entries.append(res)
    print(f"  ambientCG saved: {sum(1 for e in manifest_entries if e['source'] == 'ambientcg')}")

    (TEX_DIR / "manifest.json").write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")
    # Render 10x5 QC albums (first & shuffled all)
    sheet_items = [(e["file"][:-4], TEX_DIR / e["file"], None) for e in manifest_entries]
    sheets = render_sheets(sheet_items, QC_DIR / "cc0_textures", cols=10, rows=5, tile=192)
    print(f"  Total CC0 flat textures: {len(manifest_entries)} -> {len(sheets)} QC sheet(s)")
    return manifest_entries, sheets


class LocalSam21:
    """Lazy wrapper over local SAM 2.1 Hiera-Large ONNX."""

    def __init__(self) -> None:
        self.enc: ort.InferenceSession | None = None
        self.dec: ort.InferenceSession | None = None

    def _ensure(self) -> None:
        if self.enc is not None:
            return
        print("  Loading local SAM 2.1 ONNX (once)...")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self.enc = ort.InferenceSession(str(SAM_DIR / "vision_encoder.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(SAM_DIR / "prompt_encoder_mask_decoder.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

    def segment_with_quad_or_box(self, bgr: np.ndarray, quad_norm: list[list[float]] | None) -> np.ndarray | None:
        self._ensure()
        assert self.enc is not None and self.dec is not None
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(bgr, (1024, 1024), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose((rgb - IMAGENET_MEAN) / IMAGENET_STD, (2, 0, 1))[None, ...].astype(np.float32)
        emb0, emb1, emb2 = self.enc.run(None, {"pixel_values": inp})

        if quad_norm and len(quad_norm) == 4:
            pts_n = np.array(quad_norm, dtype=np.float32)
            x0, y0 = float(pts_n[:, 0].min()), float(pts_n[:, 1].min())
            x1, y1 = float(pts_n[:, 0].max()), float(pts_n[:, 1].max())
            cx, cy = float(pts_n[:, 0].mean()), float(pts_n[:, 1].mean())
            pos_pts = np.array([
                [cx * 1024.0, cy * 1024.0],
                [((pts_n[0, 0] + pts_n[2, 0]) * 0.5) * 1024.0, ((pts_n[0, 1] + pts_n[2, 1]) * 0.5) * 1024.0],
                [(cx * 0.6 + pts_n[0, 0] * 0.4) * 1024.0, (cy * 0.6 + pts_n[0, 1] * 0.4) * 1024.0],
            ], dtype=np.float32)
        else:
            x0, y0, x1, y1 = 0.05, 0.05, 0.95, 0.95
            pos_pts = np.array([[512.0, 512.0], [384.0, 512.0], [640.0, 512.0]], dtype=np.float32)

        pad = 0.06
        neg_pts = np.array([
            [max(0.0, x0 - pad) * 1024.0, max(0.0, y0 - pad) * 1024.0],
            [min(1.0, x1 + pad) * 1024.0, max(0.0, y0 - pad) * 1024.0],
            [min(1.0, x1 + pad) * 1024.0, min(1.0, y1 + pad) * 1024.0],
            [max(0.0, x0 - pad) * 1024.0, min(1.0, y1 + pad) * 1024.0],
        ], dtype=np.float32)

        input_points = np.concatenate([pos_pts, neg_pts], axis=0)[None, None, :, :].astype(np.float32)
        input_labels = np.array([[[1, 1, 1, 0, 0, 0, 0]]], dtype=np.int64)
        input_boxes = np.array([[[x0 * 1024.0, y0 * 1024.0, x1 * 1024.0, y1 * 1024.0]]], dtype=np.float32)

        iou_scores, pred_masks, _ = self.dec.run(
            None,
            {
                "input_points": input_points,
                "input_labels": input_labels,
                "input_boxes": input_boxes,
                "image_embeddings.0": emb0,
                "image_embeddings.1": emb1,
                "image_embeddings.2": emb2,
            },
        )
        best_idx = int(np.argmax(iou_scores[0, 0]))
        logits = pred_masks[0, 0, best_idx]
        mask_full = cv2.resize((logits > 0.0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        return mask_full > 0


def binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(inter) / float(union) if union > 0 else 0.0


def build_owner_real() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    for d in (OWNER_ACC / "images", OWNER_ACC / "masks", OWNER_REV / "images", OWNER_REV / "masks"):
        d.mkdir(parents=True, exist_ok=True)

    # Strict sealed test exclusion (filename/stem + MD5).
    manifest_fr = json.loads(MANIFEST_FR.read_text(encoding="utf-8"))
    excl_names: set[str] = set()
    excl_md5: set[str] = set()
    for c in manifest_fr["cases"]:
        fp = MANIFEST_FR.parent / c["file"]
        excl_names.add(fp.name.lower())
        excl_names.add(fp.stem.lower())
        if fp.is_file():
            excl_md5.add(md5_of_file(fp))

    sources = [
        ("corpus_owner", CORPUS_OWNER),
        ("vault_clean_1231", REPO_ROOT / "data_private" / "vault_curated" / "20261231" / "kept_clean_today"),
        ("vault_p1_1231", REPO_ROOT / "data_private" / "vault_curated" / "20261231" / "priority1_colored_stripe_failures"),
        ("vault_spiral_0101", REPO_ROOT / "data_private" / "vault_inbox" / "pull_20270101_spiral"),
        ("vault_diverse_0101", REPO_ROOT / "data_private" / "vault_inbox" / "pull_20270101_diverse"),
        ("vault_bw_0101", REPO_ROOT / "data_private" / "vault_inbox" / "pull_20270101_bw_infobox"),
    ]

    seen_md5: set[str] = set()
    items: list[tuple[str, Path, dict[str, Any] | None, str]] = []
    skipped_sealed = 0
    skipped_dup = 0
    for tag, folder in sources:
        if not folder.is_dir():
            continue
        for jp in sorted(folder.iterdir()):
            if not jp.is_file() or jp.suffix.lower() not in {".jpg", ".jpeg"}:
                continue
            if jp.name.lower() in excl_names or jp.stem.lower() in excl_names:
                skipped_sealed += 1
                continue
            h = md5_of_file(jp)
            if h in excl_md5:
                skipped_sealed += 1
                continue
            if h in seen_md5:
                skipped_dup += 1
                continue
            seen_md5.add(h)
            meta_p = jp.with_suffix(".json")
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else None
            items.append((tag, jp, meta, h))

    print(f"\n=== Bucket 2: Owner real captures (unique={len(items)}, skipped_sealed={skipped_sealed}, skipped_dup={skipped_dup}) ===")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    s2_sess = ort.InferenceSession(str(STAGE2_ONNX), sess_options=opts, providers=["CPUExecutionProvider"])
    s2_in = s2_sess.get_inputs()[0].name
    s2_out = s2_sess.get_outputs()[0].name
    sam = LocalSam21()

    accepted: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    acc_tiles: list[tuple[str, Path, Path | None]] = []
    rev_tiles: list[tuple[str, Path, Path | None]] = []

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for i, (tag, jp, meta, h_md5) in enumerate(items, 1):
        bgr_full = load_bgr_exif(jp)
        fh, fw = bgr_full.shape[:2]
        sc = IMG_SIZE / float(max(fh, fw))
        nw, nh = max(1, int(round(fw * sc))), max(1, int(round(fh * sc)))
        bgr_640 = cv2.resize(bgr_full, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)

        rep = rfr.eval_mask_crop(s2_sess, s2_in, s2_out, bgr_640, img_size=IMG_SIZE)
        probs = rep.get("_probs_c")
        if probs is None:
            s2_bin = np.zeros((nh, nw), dtype=bool)
            mask_score = 0.0
        else:
            p_res = cv2.resize(probs.astype(np.float32), (nw, nh), interpolation=cv2.INTER_LINEAR)
            s2_bin = (p_res >= 0.5).astype(np.uint8)
            s2_bin = cv2.morphologyEx(s2_bin, cv2.MORPH_CLOSE, k_close) > 0
            mask_score = float(rep.get("mask_iou", 0.0))
        area = float(s2_bin.mean())
        manually_corr = bool(meta and meta.get("manually_corrected"))

        final_mask = s2_bin
        reason = "s2_high_conf"
        status = "accepted"
        cons_iou: float | None = None

        need_sam = manually_corr or mask_score < 0.96 or area < 0.08 or area > 0.96
        if need_sam:
            try:
                q_prompt = meta.get("final_quad_norm") if (manually_corr and meta) else rep.get("quad_norm")
                sam_bin = sam.segment_with_quad_or_box(bgr_640, q_prompt)
                if sam_bin is None:
                    status, reason = "needs_review", "sam_none"
                elif manually_corr and meta and meta.get("final_quad_norm"):
                    poly = np.zeros((nh, nw), dtype=np.uint8)
                    pts = np.round([[p[0] * nw, p[1] * nh] for p in meta["final_quad_norm"]]).astype(np.int32)
                    cv2.fillPoly(poly, [pts], 1)
                    cons_iou = binary_iou(poly > 0, sam_bin)
                    if cons_iou >= 0.90:
                        final_mask = sam_bin
                        reason = f"manual_sam_ok({cons_iou:.3f})"
                    else:
                        final_mask = sam_bin
                        status = "needs_review"
                        reason = f"manual_sam_diff({cons_iou:.3f})"
                else:
                    cons_iou = binary_iou(s2_bin, sam_bin)
                    if cons_iou >= 0.94 and 0.05 <= float(sam_bin.mean()) <= 0.97:
                        final_mask = sam_bin
                        reason = f"s2_sam_ok({cons_iou:.3f})"
                    else:
                        final_mask = sam_bin
                        status = "needs_review"
                        reason = f"s2_sam_diff({cons_iou:.3f})"
            except Exception as e:
                status = "needs_review"
                reason = f"sam_err:{type(e).__name__}"

        stem = f"{tag}_{jp.stem[:16]}_{h_md5[:6]}"
        out_dir = OWNER_ACC if status == "accepted" else OWNER_REV
        im_out = out_dir / "images" / f"{stem}.jpg"
        mk_out = out_dir / "masks" / f"{stem}.png"
        cv2.imwrite(str(im_out), bgr_640, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(mk_out), (final_mask.astype(np.uint8) * 255))

        rec = {
            "stem": stem,
            "source": tag,
            "md5": h_md5,
            "size": [nw, nh],
            "s2_mask_score": round(mask_score, 4),
            "area": round(float(final_mask.mean()), 4),
            "manually_corrected": manually_corr,
            "consensus_iou": round(cons_iou, 4) if cons_iou is not None else None,
            "reason": reason,
        }
        lbl = f"{stem[:10]} s={mask_score:.2f}" + (f" c={cons_iou:.2f}" if cons_iou is not None else "")
        if status == "accepted":
            accepted.append(rec)
            acc_tiles.append((lbl, im_out, mk_out))
        else:
            review.append(rec)
            rev_tiles.append((lbl, im_out, mk_out))

        if i % 25 == 0 or i == len(items):
            print(f"  [{i:3d}/{len(items)}] accepted={len(accepted)} review={len(review)}")

    (OWNER_ACC / "metadata.json").write_text(json.dumps(accepted, indent=2), encoding="utf-8")
    (OWNER_REV / "metadata.json").write_text(json.dumps(review, indent=2), encoding="utf-8")
    render_sheets(acc_tiles, QC_DIR / "owner_accepted", cols=8, rows=5, tile=220)
    render_sheets(rev_tiles, QC_DIR / "owner_needs_review", cols=8, rows=5, tile=220)
    print(f"  DONE owner_real: accepted={len(accepted)}, needs_review={len(review)}")
    return accepted, review


def pack_tar() -> None:
    print(f"\n=== Packing {TAR_OUT} ===")
    count = 0
    with tarfile.open(TAR_OUT, "w") as tf:
        for p in sorted(TEX_DIR.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=f"clean_v22/cc0_textures_flat/{p.name}")
                count += 1
        for sub in ("images", "masks"):
            for p in sorted((OWNER_ACC / sub).glob("*")):
                if p.is_file():
                    tf.add(p, arcname=f"clean_v22/owner_real/{sub}/{p.name}")
                    count += 1
        meta_p = OWNER_ACC / "metadata.json"
        if meta_p.is_file():
            tf.add(meta_p, arcname="clean_v22/owner_real/metadata.json")
            count += 1
    print(f"  DONE tar: {count} files -> {TAR_OUT.stat().st_size / (1024*1024):.2f} MB")


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    QC_DIR.mkdir(parents=True, exist_ok=True)
    tex_entries, _ = fetch_cc0_textures()
    acc, rev = build_owner_real()
    pack_tar()
    summary = {
        "cc0_textures_flat": len(tex_entries),
        "owner_accepted": len(acc),
        "owner_needs_review": len(rev),
        "tar_path": str(TAR_OUT),
        "tar_mb": round(TAR_OUT.stat().st_size / (1024 * 1024), 2),
    }
    (OUT_ROOT / "local_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSUMMARY: {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
