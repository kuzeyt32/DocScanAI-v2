#!/usr/bin/env python3
"""
MobileCLIP2-S0 Semantic Realism & Product-Fit Decision Audit for DocScan AI v2.2.

Uses the locally cached Apple MobileCLIP2-S0 vision + text ONNX encoders under
`E:\\DocScanAI-cache\\v2_bench_models\\mobileclip2_s0\\` (zero downloads, 4 CPU workers)
to measure:
  - photorealism (`REAL_PHOTO` vs `FAKE_GRAPHIC`)
  - similarity to clean `owner_real` centroid (`owner_sim`)
  - document product-fit (`TARGET_DOC` vs `FAKE_GRAPHIC`)
  - indoor negative relevance (`INDOOR_NEG` vs `IRRELEVANT_OUTDOOR`)
  - hidden document leakage (`HIDDEN_DOC` vs `INDOOR_NEG`)
  - strict 4-edge / full-row / full-column black-padding border check on `cc0_textures_flat`

Saves `eval_out/audit_v22_realism/realism_summary.json` and 5 contact sheets under
`eval_out/audit_v22_realism/`.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import random
import re
import statistics
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACTED_ROOT = Path(r"E:\DocScanAI-cache\clean_v22_audit\extracted")
CLIP_DIR = Path(r"E:\DocScanAI-cache\v2_bench_models\mobileclip2_s0")
VISION_ONNX = CLIP_DIR / "vision_model.onnx"
TEXT_ONNX = CLIP_DIR / "text_model_quantized.onnx"
TOKENIZER_JSON = CLIP_DIR / "tokenizer.json"
OUT_DIR = REPO_ROOT / "eval_out" / "audit_v22_realism"

NUM_WORKERS = 4
THREADS_PER_WORKER = 2
SEED = 42

OWNER_BACK_COVER_EXCLUDE = {
    "corpus_owner_20261024_190143_93dd7b.jpg",
    "corpus_owner_20261115_192445_d55b6b.jpg",
}

# 17 confirmed COCO hidden-doc leaks from Stage-2 640px audit (plus prior visual catches).
PRIOR_COCO_LEAKS = {
    "coco_00079.jpg", "coco_00457.jpg", "coco_00499.jpg", "coco_00523.jpg",
    "coco_00676.jpg", "coco_00691.jpg", "coco_00717.jpg", "coco_00729.jpg",
    "coco_01056.jpg", "coco_01144.jpg", "coco_01162.jpg", "coco_01417.jpg",
    "coco_01455.jpg", "coco_01631.jpg", "coco_01839.jpg", "coco_01929.jpg",
    "coco_02041.jpg",
}

PROMPT_GROUPS: dict[str, list[str]] = {
    "REAL_PHOTO": [
        "a real smartphone camera photo of a physical book, paper, or notebook on a desk",
        "a candid natural-light photograph of an indoor room, bed, couch, table, or floor",
        "a real-world handheld photo with shadows, lens grain, and household surfaces",
        "a realistic photograph of a desk, rug, carpet, wood floor, or fabric surface",
    ],
    "FAKE_GRAPHIC": [
        "a flat computer-generated 2D graphic or vector illustration mockup",
        "solid colored rectangles drawn on a plain background like clipart",
        "an artificial digital UI diagram or fake document template",
        "an e-commerce white-background studio cutout with a quality verified badge",
    ],
    "TARGET_DOC": [
        "a real photo of an open book, textbook, or workbook pages on a desk",
        "a real photo of a handwritten spiral notebook page",
        "a real photo of a printed worksheet, exam paper, or A4 document",
        "a real photo of a paper receipt, letter, or folded document on a table",
    ],
    "INDOOR_NEG": [
        "a real indoor photo of a desk, table, bed, couch, chair, or countertop without paper",
        "a real indoor photo of a bedroom, living room, kitchen, bathroom, or hallway",
        "a real indoor photo of a laptop, keyboard, monitor, fabric, blanket, or clothes",
        "a real photo of a carpet, patterned rug, wooden floor, tile floor, or wall",
    ],
    "IRRELEVANT_OUTDOOR": [
        "an outdoor photo of wild animals like giraffes, birds, elephants, horses, or zebras",
        "an outdoor photo of an airplane, train, boat, ship, or highway traffic",
        "an outdoor photo of a beach, ocean, ski slope, sports stadium, or baseball field",
        "a street traffic sign, stop sign, or vintage black and white photo with white borders",
    ],
    "HIDDEN_DOC": [
        "a photo showing a book, open notebook, textbook, or paper sheet",
        "a photo showing a newspaper, magazine, flyer, brochure, or printed poster",
        "a photo showing sticky notes, receipts, letters, or handwritten paper",
        "a photo showing a printed menu, cardboard box text, or paper label",
    ],
}

SYNTH_BUCKETS = [
    "synth_flat_receipt",
    "synth_white_on_white",
    "synth_spiral_sliver",
    "synth_white_desk_pos",
    "synth_dark_cover",
    "synth_white_desk_neg",
]

# Worker-local globals (Windows spawn safe)
_SESS: ort.InferenceSession | None = None
_IN_NAME: str = ""
_OUT_NAME: str = ""
_IN_SIZE: int = 256


def _init_clip_worker(vision_onnx_str: str, threads: int) -> None:
    global _SESS, _IN_NAME, _OUT_NAME, _IN_SIZE
    cv2.setNumThreads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _SESS = ort.InferenceSession(vision_onnx_str, sess_options=opts, providers=["CPUExecutionProvider"])
    in_info = _SESS.get_inputs()[0]
    _IN_NAME = in_info.name
    _OUT_NAME = _SESS.get_outputs()[0].name
    shp = in_info.shape
    _IN_SIZE = int(shp[2]) if len(shp) == 4 and isinstance(shp[2], int) else 256


def _embed_image_worker(task: tuple[str, str]) -> tuple[str, str, np.ndarray | None]:
    bucket, path_str = task
    assert _SESS is not None
    bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if bgr is None:
        return bucket, path_str, None
    rgb = cv2.cvtColor(cv2.resize(bgr, (_IN_SIZE, _IN_SIZE), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.float32)
    emb = _SESS.run([_OUT_NAME], {_IN_NAME: inp})[0][0].astype(np.float32)
    norm = float(np.linalg.norm(emb))
    if not np.isfinite(norm) or norm <= 1e-9:
        return bucket, path_str, None
    return bucket, path_str, (emb / norm)


def encode_prompt_groups() -> dict[str, np.ndarray]:
    tok_data = json.loads(TOKENIZER_JSON.read_text(encoding="utf-8"))
    vocab = tok_data["model"]["vocab"]
    merges = [tuple(m.split()) if isinstance(m, str) else tuple(m) for m in tok_data["model"]["merges"]]
    bpe_ranks = {pair: i for i, pair in enumerate(merges)}
    sot = int(vocab.get("<|startoftext|>", 49406))
    eot = int(vocab.get("<|endoftext|>", 49407))

    def bpe_word(word: str) -> list[int]:
        sym = tuple(word[:-1]) + (word[-1] + "</w>",)
        while len(sym) > 1:
            pairs = [(sym[i], sym[i + 1]) for i in range(len(sym) - 1)]
            bigram = min(pairs, key=lambda p: bpe_ranks.get(p, 10**9))
            if bigram not in bpe_ranks:
                break
            nxt: list[str] = []
            i = 0
            while i < len(sym):
                if i < len(sym) - 1 and (sym[i], sym[i + 1]) == bigram:
                    nxt.append(sym[i] + sym[i + 1])
                    i += 2
                else:
                    nxt.append(sym[i])
                    i += 1
            sym = tuple(nxt)
        return [int(vocab[t]) for t in sym if t in vocab]

    def encode_text(text: str) -> np.ndarray:
        tokens = [sot]
        for w in re.findall(r"[a-z0-9]+|[^\s\w]", text.lower()):
            tokens.extend(bpe_word(w))
        tokens = tokens[:76] + [eot]
        tokens += [0] * (77 - len(tokens))
        return np.array([tokens], dtype=np.int64)

    sess = ort.InferenceSession(str(TEXT_ONNX), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out: dict[str, np.ndarray] = {}
    for gname, prompts in PROMPT_GROUPS.items():
        vecs = []
        for pr in prompts:
            e = sess.run(None, {in_name: encode_text(pr)})[0][0].astype(np.float32)
            n = float(np.linalg.norm(e))
            vecs.append(e / max(n, 1e-9))
        out[gname] = np.stack(vecs, axis=0)
    return out


def top2_mean(sims: np.ndarray) -> float:
    s = np.sort(sims)
    return float(s[-2:].mean()) if s.size >= 2 else float(s[-1])


def check_cc0_borders(tex_dir: Path) -> list[dict[str, Any]]:
    bad = []
    for p in sorted(tex_dir.glob("*.jpg")):
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None or im.shape[0] < 64 or im.shape[1] < 64:
            bad.append({"file": p.name, "path": str(p), "reason": "unreadable", "min_edge": -1.0, "min_line": -1.0})
            continue
        gray = im.mean(axis=2)
        h, w = gray.shape
        b8 = min(8, max(1, h // 10), max(1, w // 10))
        b16 = min(16, max(1, h // 8), max(1, w // 8))
        edge_means = [
            float(gray[:b8, :].mean()),
            float(gray[-b8:, :].mean()),
            float(gray[:, :b8].mean()),
            float(gray[:, -b8:].mean()),
            float(gray[:b16, :].mean()),
            float(gray[-b16:, :].mean()),
            float(gray[:, :b16].mean()),
            float(gray[:, -b16:].mean()),
        ]
        min_edge = min(edge_means)
        min_row = float(gray.mean(axis=1).min())
        min_col = float(gray.mean(axis=0).min())
        min_line = min(min_row, min_col)
        if min_edge < 12.0 or min_line < 12.0:
            bad.append({
                "file": p.name,
                "path": str(p),
                "reason": "edge" if min_edge < 12.0 else "row_or_col",
                "min_edge": round(min_edge, 1),
                "min_line": round(min_line, 1),
            })
    return bad


def render_sheet(items: list[dict[str, Any]], out_path: Path, cols: int = 8, rows: int = 6, tile: int = 240) -> None:
    if not items:
        return
    if rows <= 0:
        rows = max(1, (len(items) + cols - 1) // cols)
    tiles = []
    for rec in items[: cols * rows]:
        ip = Path(rec["path"])
        bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if bgr is None:
            canvas = np.full((tile, tile, 3), 40, dtype=np.uint8)
        else:
            h, w = bgr.shape[:2]
            sc = tile / float(max(w, h))
            nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
            canvas = np.full((tile, tile, 3), 24, dtype=np.uint8)
            ox, oy = (tile - nw) // 2, (tile - nh) // 2
            canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        lbl = rec.get("label", ip.stem[:20])
        cv2.putText(canvas, lbl[:34], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, lbl[:34], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(canvas)
    while len(tiles) < cols * rows:
        tiles.append(np.full((tile, tile, 3), 24, dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def list_images(folder: Path) -> list[Path]:
    d = folder / "images" if (folder / "images").is_dir() else folder
    return sorted(d.glob("*.jpg")) if d.is_dir() else []


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    print("=== MobileCLIP2-S0 Semantic Realism & Product-Fit Audit ===")
    prompt_embs = encode_prompt_groups()
    print(f"Encoded {sum(len(v) for v in PROMPT_GROUPS.values())} prompts across {len(PROMPT_GROUPS)} groups.")

    # Strict 4-edge + full-row/col check on cc0_textures_flat
    cc0_dir = EXTRACTED_ROOT / "clean_v22" / "cc0_textures_flat"
    cc0_bad = check_cc0_borders(cc0_dir)
    print(f"[CC0] Strict 4-edge/row/col black-padding hits ({len(cc0_bad)}): {[x['file'] for x in cc0_bad]}")
    for x in cc0_bad:
        x["label"] = f"{x['file'][:16]} e={x['min_edge']} l={x['min_line']}"
    render_sheet(cc0_bad, OUT_DIR / "cc0_textures_bad_border_all.jpg", cols=8, rows=0)

    # Assemble tasks
    tasks: list[tuple[str, str]] = []
    real_specs = [
        ("owner_real", EXTRACTED_ROOT / "clean_v22" / "owner_real"),
        ("school_notebooks_RU", EXTRACTED_ROOT / "clean_v22" / "school_notebooks_RU"),
        ("sd15", EXTRACTED_ROOT / "commercial_data_640" / "sd15"),
        ("indoor_rooms", EXTRACTED_ROOT / "clean_v22" / "indoor_rooms"),
        ("abo_rooms", EXTRACTED_ROOT / "clean_v22" / "abo_rooms"),
        ("coco_neg", EXTRACTED_ROOT / "commercial_data_640" / "coco_neg"),
        ("cc0_textures_flat", cc0_dir),
    ]
    for bname, folder in real_specs:
        for p in list_images(folder):
            tasks.append((bname, str(p)))

    for sb in SYNTH_BUCKETS:
        imgs = list_images(EXTRACTED_ROOT / "commercial_data_640" / sb)
        chosen = rng.sample(imgs, min(500, len(imgs)))
        for p in sorted(chosen):
            tasks.append((sb, str(p)))

    print(f"Embedding {len(tasks)} images with {VISION_ONNX.name} ({NUM_WORKERS}w x {THREADS_PER_WORKER}t)...")
    te = time.time()
    by_bucket: dict[str, list[tuple[str, np.ndarray]]] = {}
    with cf.ProcessPoolExecutor(max_workers=NUM_WORKERS, initializer=_init_clip_worker, initargs=(str(VISION_ONNX), THREADS_PER_WORKER)) as ex:
        for i, (bname, path_str, emb) in enumerate(ex.map(_embed_image_worker, tasks, chunksize=32), start=1):
            if emb is not None:
                by_bucket.setdefault(bname, []).append((path_str, emb))
            if i % 1500 == 0 or i == len(tasks):
                dt = time.time() - te
                eta = (dt / i) * (len(tasks) - i)
                print(f"  Progress: {i:5d}/{len(tasks)} ({dt:.1f}s elapsed, ETA {eta:.1f}s)")

    # Build L2-normalized centroid of the 178 clean owner_real photos
    owner_clean_embs = [emb for p, emb in by_bucket.get("owner_real", []) if Path(p).name not in OWNER_BACK_COVER_EXCLUDE]
    owner_centroid = np.mean(np.stack(owner_clean_embs, axis=0), axis=0)
    owner_centroid = owner_centroid / max(float(np.linalg.norm(owner_centroid)), 1e-9)
    print(f"Computed owner_real centroid from {len(owner_clean_embs)} clean owner photos.")

    # Score every image
    scored_by_bucket: dict[str, list[dict[str, Any]]] = {}
    print("\n=== BUCKET REALISM & DOMAIN-FIT LEADERBOARD ===")
    print(f"  {'Bucket':24s} {'n':>5s} | {'real_m':>7s} {'p10':>7s} | {'ownSim':>7s} | {'docFit':>7s} | {'ind_m':>7s} {'%>0':>6s} | {'hid>2%':>6s}")
    leaderboard: dict[str, Any] = {}
    for bname in [x[0] for x in real_specs] + SYNTH_BUCKETS:
        recs = []
        for path_str, emb in by_bucket.get(bname, []):
            s_real = top2_mean(prompt_embs["REAL_PHOTO"] @ emb)
            s_fake = top2_mean(prompt_embs["FAKE_GRAPHIC"] @ emb)
            s_doc = top2_mean(prompt_embs["TARGET_DOC"] @ emb)
            s_ind = top2_mean(prompt_embs["INDOOR_NEG"] @ emb)
            s_out = top2_mean(prompt_embs["IRRELEVANT_OUTDOOR"] @ emb)
            s_hid = top2_mean(prompt_embs["HIDDEN_DOC"] @ emb)
            recs.append({
                "file": Path(path_str).name,
                "path": path_str,
                "realism_margin": round(s_real - s_fake, 5),
                "owner_sim": round(float(np.dot(emb, owner_centroid)), 5),
                "doc_fit": round(s_doc - s_fake, 5),
                "indoor_margin": round(s_ind - s_out, 5),
                "hidden_doc_margin": round(s_hid - s_ind, 5),
            })
        scored_by_bucket[bname] = recs
        if not recs:
            continue
        rm = [r["realism_margin"] for r in recs]
        osim = [r["owner_sim"] for r in recs]
        dfit = [r["doc_fit"] for r in recs]
        im = [r["indoor_margin"] for r in recs]
        hm = [r["hidden_doc_margin"] for r in recs]
        ind_pos_pct = 100.0 * sum(1 for v in im if v > 0.0) / len(im)
        hid_gt2_pct = 100.0 * sum(1 for v in hm if v > 0.02) / len(hm)
        print(
            f"  {bname:24s} {len(recs):5d} | {statistics.mean(rm):+7.4f} {float(np.percentile(rm,10)):+7.4f} | "
            f"{statistics.mean(osim):+7.4f} | {statistics.mean(dfit):+7.4f} | "
            f"{statistics.mean(im):+7.4f} {ind_pos_pct:5.1f}% | {hid_gt2_pct:5.1f}%"
        )
        leaderboard[bname] = {
            "n": len(recs),
            "realism_mean": round(statistics.mean(rm), 4),
            "realism_p10": round(float(np.percentile(rm, 10)), 4),
            "owner_sim_mean": round(statistics.mean(osim), 4),
            "doc_fit_mean": round(statistics.mean(dfit), 4),
            "indoor_margin_mean": round(statistics.mean(im), 4),
            "indoor_pct_gt_0": round(ind_pos_pct, 1),
            "hidden_doc_pct_gt_002": round(hid_gt2_pct, 1),
        }

    # Filter coco_neg: indoor + realistic + low hidden-doc + not in Stage-2 confirmed leaks
    coco_keep = []
    coco_drop = []
    for r in scored_by_bucket.get("coco_neg", []):
        ok = (
            r["indoor_margin"] > 0.0
            and r["realism_margin"] > 0.0
            and r["hidden_doc_margin"] < 0.01
            and r["file"] not in PRIOR_COCO_LEAKS
        )
        if ok:
            coco_keep.append(r)
        else:
            coco_drop.append(r)
    print(f"\n[COCO_NEG INDOOR FILTER] KEPT={len(coco_keep)} | DROPPED={len(coco_drop)} (total={len(coco_keep)+len(coco_drop)})")

    # Render contact sheets
    for r in coco_keep:
        r["label"] = f"{r['file'][:11]} r={r['realism_margin']:+.2f} i={r['indoor_margin']:+.2f}"
    for r in coco_drop:
        r["label"] = f"{r['file'][:11]} i={r['indoor_margin']:+.2f} h={r['hidden_doc_margin']:+.2f}"
    render_sheet(rng.sample(coco_keep, min(48, len(coco_keep))), OUT_DIR / "coco_neg_kept_indoor_random_48.jpg")
    render_sheet(rng.sample(coco_drop, min(48, len(coco_drop))), OUT_DIR / "coco_neg_dropped_irrelevant_48.jpg")

    ir_worst = sorted(
        scored_by_bucket.get("indoor_rooms", []),
        key=lambda r: min(r["realism_margin"], -r["hidden_doc_margin"]),
    )[:48]
    for r in ir_worst:
        r["label"] = f"{r['file'][:11]} r={r['realism_margin']:+.2f} h={r['hidden_doc_margin']:+.2f}"
    render_sheet(ir_worst, OUT_DIR / "indoor_rooms_worst_realism_48.jpg")

    sn_worst = sorted(
        scored_by_bucket.get("school_notebooks_RU", []),
        key=lambda r: r["realism_margin"] + r["doc_fit"],
    )[:48]
    for r in sn_worst:
        r["label"] = f"{r['file'][:11]} r={r['realism_margin']:+.2f} d={r['doc_fit']:+.2f}"
    render_sheet(sn_worst, OUT_DIR / "school_notebooks_RU_worst_fit_48.jpg")

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "leaderboard": leaderboard,
        "cc0_bad_border_files": sorted(x["file"] for x in cc0_bad),
        "coco_neg_keep_count": len(coco_keep),
        "coco_neg_drop_count": len(coco_drop),
        "coco_neg_keep_files": sorted(r["file"] for r in coco_keep),
        "coco_neg_drop_files": sorted(r["file"] for r in coco_drop),
        "indoor_rooms_worst_48": [{k: r[k] for k in ("file", "realism_margin", "owner_sim", "hidden_doc_margin")} for r in ir_worst],
        "school_notebooks_RU_worst_48": [{k: r[k] for k in ("file", "realism_margin", "owner_sim", "doc_fit")} for r in sn_worst],
    }
    out_json = OUT_DIR / "realism_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sheets = sorted(p.name for p in OUT_DIR.glob("*.jpg"))
    print(f"\nDONE in {summary['elapsed_sec']}s -> {out_json}")
    print(f"Generated {len(sheets)} contact sheets:")
    for s in sheets:
        print(f"  - {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
