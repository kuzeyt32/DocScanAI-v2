#!/usr/bin/env python3
"""
Google Colab A100/L4 GPU builder for the PUBLIC half of `clean_v22`
(100% commercially-clean: MIT + CC-BY-4.0).

Builds & saves to Google Drive `/content/drive/MyDrive/DocScanAI-v2-private/clean_v22/`:
  - clean_v22_public_640.tar
      - school_notebooks_RU/{images,masks}  (MIT, SAM 2.1 + Stage-2 dual consensus IoU >= 0.94)
      - indoor_rooms/images                 (MIT, Qwen2.5-VL-7B zero-book/paper veto)
      - abo_rooms/images                    (CC-BY-4.0, no SHOES, white-cutout rejected + VLM veto)
  - qc_school_notebooks_RU_40.jpg
  - qc_indoor_rooms_40.jpg
  - qc_abo_rooms_40.jpg
  - Auto-unassigns Colab runtime at completion to protect CU.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
import random
import re
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

WORK = Path("/content/clean_v22_work")
DRIVE_OUT = Path("/content/drive/MyDrive/DocScanAI-v2-private/clean_v22")
STAGE2_ONNX_DRIVE = Path("/content/drive/MyDrive/DocScanAI-v2-private/models/stage2_convnext_small_640_w16.onnx")
IMG_SIZE = 640
SEED = 42

ABO_ALLOWED_TYPES = {
    "RUG", "CARPET", "SOFA", "BED", "DESK", "TABLE",
    "COFFEE_TABLE", "NIGHTSTAND", "LAMP", "CHAIR", "BLANKET", "PILLOW",
}
ABO_BLOCK_RE = re.compile(
    r"\b(book|books|notebook|paper|journal|diary|magazine|planner|calendar|binder|folder|document|stationery|poster|card|cards|envelop\w*|novel|textbook)\b",
    re.IGNORECASE,
)


def is_white_studio_cutout(bgr: np.ndarray, border_px: int = 6, max_white_frac: float = 0.40) -> bool:
    h, w = bgr.shape[:2]
    b = min(border_px, max(1, h // 10), max(1, w // 10))
    ring = np.zeros((h, w), dtype=bool)
    ring[:b, :] = True
    ring[-b:, :] = True
    ring[:, :b] = True
    ring[:, -b:] = True
    return float((bgr[ring].min(axis=1) >= 242).mean()) >= max_white_frac


def make_sheet(items: list[tuple[str, Path, Path | None]], out_path: Path, cols: int = 8, rows: int = 5, tile: int = 220) -> None:
    tiles = []
    for label, ip, mp in items[: cols * rows]:
        im = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if im is None:
            continue
        im_r = cv2.resize(im, (tile, tile), interpolation=cv2.INTER_AREA)
        if mp is not None and mp.is_file():
            mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if mk is not None:
                m = cv2.resize(mk, (tile, tile), interpolation=cv2.INTER_NEAREST) > 127
                im_r[m] = (0.62 * im_r[m] + 0.38 * np.array([0, 230, 80])).astype(np.uint8)
        cv2.putText(im_r, label[:20], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im_r, label[:20], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im_r)
    if not tiles:
        return
    while len(tiles) < cols * rows:
        tiles.append(np.full((tile, tile, 3), 24, dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def build_school_notebooks_consensus(out_dir: Path) -> list[tuple[str, Path, Path | None]]:
    """Downloads school_notebooks_RU (MIT) & keeps only Stage-2 + SAM 2.1 IoU >= 0.94."""
    import torch
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from transformers import Sam2Processor, Sam2Model

    im_dir = out_dir / "images"
    mk_dir = out_dir / "masks"
    im_dir.mkdir(parents=True, exist_ok=True)
    mk_dir.mkdir(parents=True, exist_ok=True)

    zip_path = hf_hub_download(
        repo_id="ai-forever/school_notebooks_RU",
        filename="images.zip",
        repo_type="dataset",
        local_dir=str(WORK / "sn_raw"),
    )
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    s2 = ort.InferenceSession(str(STAGE2_ONNX_DRIVE), providers=providers)
    s2_in = s2.get_inputs()[0].name
    s2_out = s2.get_outputs()[0].name
    fs_mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    fs_std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-large")
    sam = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large", torch_dtype=torch.bfloat16).to(device).eval()

    kept = 0
    total = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(
            n for n in zf.namelist()
            if not n.endswith("/") and "__MACOSX" not in n and Path(n).suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        print(f"[school_notebooks_RU] Total raw images: {len(names)}")
        for n in names:
            total += 1
            try:
                with Image.open(io.BytesIO(zf.read(n))) as pil_im:
                    pil_im = ImageOps.exif_transpose(pil_im).convert("RGB")
                rgb = np.asarray(pil_im)
                h, w = rgb.shape[:2]
                sc = IMG_SIZE / float(max(h, w))
                nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
                rgb_640 = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)

                # Stage-2 prediction
                r_sq = cv2.resize(rgb_640, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
                inp = np.transpose((r_sq - fs_mean) / fs_std, (2, 0, 1))[None, ...].astype(np.float32)
                prob = s2.run([s2_out], {s2_in: inp})[0][0, 0]
                s2_bin = cv2.resize((prob >= 0.5).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
                area = float(s2_bin.mean())
                if area < 0.12 or area > 0.94:
                    continue

                ys, xs = np.where(s2_bin)
                box = [[float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]]
                inputs = proc(images=Image.fromarray(rgb_640), input_boxes=[box], return_tensors="pt").to(device)
                with torch.inference_mode():
                    outs = sam(**inputs)
                masks = proc.post_process_masks(outs.pred_masks.cpu(), inputs["original_sizes"])[0]
                best = int(torch.argmax(outs.iou_scores[0, 0]).item())
                sam_bin = masks[0, best].numpy() > 0.0

                inter = int(np.logical_and(s2_bin, sam_bin).sum())
                union = int(np.logical_or(s2_bin, sam_bin).sum())
                iou = float(inter) / float(union) if union > 0 else 0.0
                if iou < 0.94:
                    continue

                stem = f"snru_{kept:04d}"
                ip = im_dir / f"{stem}.jpg"
                mp = mk_dir / f"{stem}.png"
                cv2.imwrite(str(ip), cv2.cvtColor(rgb_640, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
                cv2.imwrite(str(mp), sam_bin.astype(np.uint8) * 255)
                kept += 1
            except Exception:
                continue
            if total % 200 == 0:
                print(f"  [school_notebooks_RU] {total}/{len(names)} -> kept={kept}")
    print(f"[school_notebooks_RU] DONE kept={kept}/{total}")
    rng = random.Random(SEED)
    all_imgs = sorted(im_dir.glob("*.jpg"))
    pick = rng.sample(all_imgs, min(40, len(all_imgs)))
    return [(p.stem, p, mk_dir / f"{p.stem}.png") for p in pick]


def run_vlm_negative_veto(raw_paths: list[Path], out_dir: Path, label: str, target_keep: int = 2000) -> list[tuple[str, Path, Path | None]]:
    """Fast batched Qwen2.5-VL-7B-Instruct BF16 single-token veto (NO book/paper/badge)."""
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    out_dir.mkdir(parents=True, exist_ok=True)
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    proc = AutoProcessor.from_pretrained(model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()

    prompt = (
        "Does this image show ANY book, open book, notebook, paper sheet, document, magazine, "
        "receipt, handwritten page, OR a promotional badge/watermark like 'Quality Verified'? "
        "Answer strictly YES or NO."
    )
    kept = 0
    for idx, p in enumerate(raw_paths):
        if kept >= target_keep:
            break
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((512, 512))
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[txt], images=[im], return_tensors="pt").to(model.device)
            with torch.inference_mode():
                gen = model.generate(**inputs, max_new_tokens=3, do_sample=False)
            ans = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip().upper()
            if ans.startswith("NO"):
                bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
                dst = out_dir / f"{label}_{kept:04d}.jpg"
                cv2.imwrite(str(dst), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                kept += 1
        except Exception:
            continue
        if (idx + 1) % 200 == 0:
            print(f"  [{label}] checked {idx+1}/{len(raw_paths)} -> clean_kept={kept}")
    print(f"[{label}] VLM veto DONE clean_kept={kept}")
    rng = random.Random(SEED)
    all_imgs = sorted(out_dir.glob("*.jpg"))
    pick = rng.sample(all_imgs, min(40, len(all_imgs)))
    return [(p.stem, p, None) for p in pick]


def main() -> int:
    DRIVE_OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    try:
        # 1. school_notebooks_RU (MIT) dual consensus
        sn_items = build_school_notebooks_consensus(WORK / "school_notebooks_RU")
        make_sheet(sn_items, DRIVE_OUT / "qc_school_notebooks_RU_40.jpg")

        # 2. xyfang/indoor_rooms (MIT)
        from datasets import load_dataset
        ds = load_dataset("xyfang/indoor_rooms", split="train")
        ir_raw = WORK / "indoor_raw"
        ir_raw.mkdir(parents=True, exist_ok=True)
        ir_paths = []
        for i, row in enumerate(ds):
            p = ir_raw / f"ir_{i:04d}.jpg"
            row["image"].convert("RGB").save(p, quality=88)
            ir_paths.append(p)
        ir_items = run_vlm_negative_veto(ir_paths, WORK / "indoor_rooms" / "images", "ir", target_keep=2100)
        make_sheet(ir_items, DRIVE_OUT / "qc_indoor_rooms_40.jpg")

        # 3. ABO room/rug negatives (CC-BY-4.0)
        abo_raw = WORK / "abo_raw"
        abo_raw.mkdir(parents=True, exist_ok=True)
        img_csv = WORK / "images.csv.gz"
        list_gz = WORK / "listings_0.json.gz"
        urllib.request.urlretrieve("https://amazon-berkeley-objects.s3.amazonaws.com/images/metadata/images.csv.gz", img_csv)
        urllib.request.urlretrieve("https://amazon-berkeley-objects.s3.amazonaws.com/listings/metadata/listings_0.json.gz", list_gz)
        img_map = {}
        with gzip.open(img_csv, "rt", encoding="utf-8", errors="ignore") as f:
            for r in csv.DictReader(f):
                if r.get("image_id") and r.get("path"):
                    img_map[r["image_id"]] = r["path"]
        cands = []
        with gzip.open(list_gz, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                obj = json.loads(line)
                pts = [str(p.get("value", "")).upper() for p in obj.get("product_type", []) if isinstance(p, dict)]
                ptype = next((p for p in pts if p in ABO_ALLOWED_TYPES), None)
                mid = obj.get("main_image_id")
                if not ptype or not mid or mid not in img_map:
                    continue
                blob = " ".join(pts + [str(v.get("value", "")) for k in ("item_name", "bullet_point") for v in (obj.get(k) or []) if isinstance(v, dict)])
                if ABO_BLOCK_RE.search(blob):
                    continue
                cands.append((ptype, img_map[mid]))
        random.Random(SEED).shuffle(cands)
        abo_paths = []
        for i, (ptype, rel) in enumerate(cands[:1200]):
            try:
                raw = urllib.request.urlopen(f"https://amazon-berkeley-objects.s3.amazonaws.com/images/small/{rel}", timeout=15).read()
                bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None or is_white_studio_cutout(bgr):
                    continue
                p = abo_raw / f"abo_{i:04d}_{ptype}.jpg"
                cv2.imwrite(str(p), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                abo_paths.append(p)
            except Exception:
                continue
        abo_items = run_vlm_negative_veto(abo_paths, WORK / "abo_rooms" / "images", "abo", target_keep=1000)
        make_sheet(abo_items, DRIVE_OUT / "qc_abo_rooms_40.jpg")

        # 4. Pack public tar
        tar_path = DRIVE_OUT / "clean_v22_public_640.tar"
        with tarfile.open(tar_path, "w") as tf:
            for bucket in ("school_notebooks_RU", "indoor_rooms", "abo_rooms"):
                bdir = WORK / bucket
                for p in sorted(bdir.rglob("*")):
                    if p.is_file():
                        tf.add(p, arcname=f"clean_v22/{bucket}/{p.relative_to(bdir).as_posix()}")
        print(f"DONE! Saved -> {tar_path} ({tar_path.stat().st_size / (1024*1024):.1f} MB)")
    finally:
        if os.environ.get("COLAB_AUTO_UNASSIGN", "1") == "1":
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
