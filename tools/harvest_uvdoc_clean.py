#!/usr/bin/env python3
"""
Fast HTTP-Range Harvester + 1,348-Image QC Mosaic Generator for ETH Zurich UVDoc_final.zip
(CC-BY-4.0, https://igl.ethz.ch/projects/uvdoc/UVDoc_final.zip).

Verified MATLAB 7.3 HDF5 mask orientation:
  `arr = np.squeeze(np.array(hf["seg"])).T` -> mean IoU 0.966 vs live_student_256_w16!

Saves strictly outside git under:
  E:\\DocScanAI-cache\\clean_v22_audit\\extracted\\clean_v22\\uvdoc_ccby\\{images,masks,metadata.json}
Renders 10x10 (100-tile) mosaics under:
  eval_out/uvdoc_qc/mosaics/
"""
from __future__ import annotations

import concurrent.futures as cf
import io
import json
import random
import statistics
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import qc_uvdoc_remote as q  # noqa: E402

UVDOC_URL = "https://igl.ethz.ch/projects/uvdoc/UVDoc_final.zip"
EXT_ROOT = Path(r"E:\DocScanAI-cache\clean_v22_audit\extracted")
OUT_DATA = EXT_ROOT / "clean_v22" / "uvdoc_ccby"
OUT_MOSAICS = REPO_ROOT / "eval_out" / "uvdoc_qc" / "mosaics"
LIVE_MODEL = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "live_student_256_w16.onnx"
REALISM_JSON = REPO_ROOT / "eval_out" / "audit_v22_realism" / "realism_summary.json"
DENYLIST_JSON = REPO_ROOT / "tools" / "v22_denylist.json"

TARGET_PAIRS = 3000
DL_WORKERS = 8
MAX_SIDE = 640
SEED = 42

FS_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
FS_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

# Worker globals for ORT scoring
_SESS: ort.InferenceSession | None = None
_IN_N = ""
_OUT_N = ""


def _http_range(url: str, start: int, end_inclusive: int, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "DocScanAI-v2-Harvester/1.0", "Range": f"bytes={start}-{end_inclusive}"},
            )
            with urllib.request.urlopen(req, timeout=35) as resp:
                return resp.read()
        except Exception as e:
            last_err = e
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Range fetch failed ({start}-{end_inclusive}): {last_err}")


def _read_zip_member_bytes(url: str, info: zipfile.ZipInfo) -> bytes:
    # Local file header is 30 bytes + filename_len + extra_len before compressed payload.
    hdr_end = info.header_offset + 30 + info.compress_size + 512
    buf = _http_range(url, info.header_offset, hdr_end)
    if len(buf) < 30 or buf[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Bad local ZIP header for {info.filename}")
    fn_len, ex_len = struct.unpack_from("<HH", buf, 26)
    data_start = 30 + fn_len + ex_len
    need = data_start + info.compress_size
    if len(buf) < need:
        buf += _http_range(url, info.header_offset + len(buf), info.header_offset + need - 1)
    comp = buf[data_start:need]
    if info.compress_type == zipfile.ZIP_STORED:
        return comp
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(comp, -15)
    raise RuntimeError(f"Unsupported compression type {info.compress_type} for {info.filename}")


def read_all_metadata_fast(url: str, meta_infos: list[zipfile.ZipInfo]) -> list[dict[str, Any]]:
    """Reads contiguous metadata_sample/*.json entries in large <= 4 MB Range chunks."""
    ordered = sorted(meta_infos, key=lambda z: z.header_offset)
    chunks: list[tuple[int, int, list[zipfile.ZipInfo]]] = []
    cur_start = cur_end = -1
    cur_list: list[zipfile.ZipInfo] = []
    max_chunk = 4 << 20
    max_gap = 64 << 10
    for zi in ordered:
        est_end = zi.header_offset + 30 + len(zi.filename.encode("utf-8")) + 128 + zi.compress_size + 1024
        if cur_list and (zi.header_offset - cur_end <= max_gap) and (est_end - cur_start <= max_chunk):
            cur_end = max(cur_end, est_end)
            cur_list.append(zi)
        else:
            if cur_list:
                chunks.append((cur_start, cur_end, cur_list))
            cur_start, cur_end, cur_list = zi.header_offset, est_end, [zi]
    if cur_list:
        chunks.append((cur_start, cur_end, cur_list))

    print(f"Fetching {len(ordered)} metadata JSONs in {len(chunks)} large HTTP Range chunks...")
    metas: list[dict[str, Any]] = []
    for c_start, c_end, zlist in chunks:
        blob = _http_range(url, c_start, c_end)
        for zi in zlist:
            rel = zi.header_offset - c_start
            if rel < 0 or rel + 30 > len(blob):
                continue
            fn_len, ex_len = struct.unpack_from("<HH", blob, rel + 26)
            ds = rel + 30 + fn_len + ex_len
            de = ds + zi.compress_size
            if de > len(blob):
                raw = _read_zip_member_bytes(url, zi)
            else:
                comp = blob[ds:de]
                raw = comp if zi.compress_type == zipfile.ZIP_STORED else zlib.decompress(comp, -15)
            try:
                obj = json.loads(raw.decode("utf-8"))
                metas.append(obj)
            except Exception:
                continue
    return metas


def is_clean_border_uv(bgr: np.ndarray) -> bool:
    h, w = bgr.shape[:2]
    b8 = min(8, max(1, h // 10), max(1, w // 10))
    if (
        float(bgr[:b8, :, :].mean()) < 12.0
        or float(bgr[-b8:, :, :].mean()) < 12.0
        or float(bgr[:, :b8, :].mean()) < 12.0
        or float(bgr[:, -b8:, :].mean()) < 12.0
    ):
        return False
    b6 = min(6, max(1, h // 10), max(1, w // 10))
    ring = np.zeros((h, w), dtype=bool)
    ring[:b6, :] = True
    ring[-b6:, :] = True
    ring[:, :b6] = True
    ring[:, -b6:] = True
    if float((bgr[ring].min(axis=1) >= 242).mean()) >= 0.75:
        return False
    return True


def _download_pair_worker(task: tuple[int, dict[str, Any], zipfile.ZipInfo, zipfile.ZipInfo]) -> dict[str, Any]:
    idx, meta, img_zi, seg_zi = task
    im_out = OUT_DATA / "images" / f"uv_{idx:05d}.jpg"
    mk_out = OUT_DATA / "masks" / f"uv_{idx:05d}.png"
    if im_out.is_file() and mk_out.is_file():
        mk = cv2.imread(str(mk_out), cv2.IMREAD_GRAYSCALE)
        area = float((mk > 127).mean()) if mk is not None else 0.0
        return {"ok": True, "skip_exist": True, "file": im_out.name, "area": round(area, 4), **meta}

    try:
        img_bytes = _read_zip_member_bytes(UVDOC_URL, img_zi)
        bgr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or min(bgr.shape[:2]) < 128 or not is_clean_border_uv(bgr):
            return {"ok": False, "reason": "bad_img_or_border"}

        seg_bytes = _read_zip_member_bytes(UVDOC_URL, seg_zi)
        with h5py.File(io.BytesIO(seg_bytes), "r") as hf:
            arr = np.squeeze(np.array(hf["seg"])).T
        h, w = bgr.shape[:2]
        m_bin = (cv2.resize((arr > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        area = float(m_bin.mean())
        if area < 0.05 or area > 0.97:
            return {"ok": False, "reason": f"area_{area:.2f}"}
        n_lab, _lbl, stats, _ = cv2.connectedComponentsWithStats(m_bin, connectivity=8)
        big_cc = sum(1 for c in range(1, n_lab) if stats[c, cv2.CC_STAT_AREA] / float(h * w) > 0.01)
        if big_cc != 1:
            return {"ok": False, "reason": f"cc_{big_cc}"}

        sc = MAX_SIDE / float(max(h, w))
        nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        bgr_s = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        mk_s = (cv2.resize(m_bin, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255
        cv2.imwrite(str(im_out), bgr_s, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(mk_out), mk_s)
        return {"ok": True, "file": im_out.name, "area": round(area, 4), **meta}
    except Exception as e:
        return {"ok": False, "reason": f"err_{type(e).__name__}"}


def _init_ort_worker(model_str: str) -> None:
    global _SESS, _IN_N, _OUT_N
    cv2.setNumThreads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _SESS = ort.InferenceSession(model_str, sess_options=opts, providers=["CPUExecutionProvider"])
    _IN_N = _SESS.get_inputs()[0].name
    _OUT_N = _SESS.get_outputs()[0].name


def _score_uv_worker(item: tuple[str, str]) -> tuple[str, float]:
    ip_s, mp_s = item
    assert _SESS is not None
    bgr = cv2.imread(ip_s, cv2.IMREAD_COLOR)
    mk = cv2.imread(mp_s, cv2.IMREAD_GRAYSCALE)
    if bgr is None or mk is None:
        return Path(ip_s).name, -1.0
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32)
    inp = np.ascontiguousarray(np.transpose((rgb - FS_MEAN) / FS_STD, (2, 0, 1))[None, ...], dtype=np.float32)
    p = _SESS.run([_OUT_N], {_IN_N: inp})[0][0, 0]
    pred = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5
    gt = mk > 127
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    return Path(ip_s).name, round(float(inter / union) if union > 0 else 0.0, 4)


def render_mosaic(items: list[tuple[str, Path, Path | None]], out_path: Path, cols: int = 10, rows: int = 10, tile: int = 160) -> None:
    tiles = []
    for label, ip, mp in items[: cols * rows]:
        bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if bgr is None:
            tiles.append(np.full((tile, tile, 3), 30, dtype=np.uint8))
            continue
        h, w = bgr.shape[:2]
        ov = bgr.copy()
        if mp is not None and mp.is_file():
            mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if mk is not None:
                if mk.shape[:2] != (h, w):
                    mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST)
                mb = mk > 127
                ov[mb] = (0.72 * ov[mb] + 0.28 * np.array([0, 230, 80])).astype(np.uint8)
                cnts, _ = cv2.findContours(mb.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(ov, cnts, -1, (0, 255, 255), 2)
        sc = tile / float(max(w, h))
        nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        canvas = np.full((tile, tile, 3), 24, dtype=np.uint8)
        ox, oy = (tile - nw) // 2, (tile - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(ov, (nw, nh), interpolation=cv2.INTER_AREA)
        if label:
            cv2.putText(canvas, label[:22], (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, label[:22], (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(canvas)
    while len(tiles) < cols * rows:
        tiles.append(np.full((tile, tile, 3), 24, dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 86])


def main() -> int:
    t0 = time.time()
    rng = random.Random(SEED)
    (OUT_DATA / "images").mkdir(parents=True, exist_ok=True)
    (OUT_DATA / "masks").mkdir(parents=True, exist_ok=True)
    OUT_MOSAICS.mkdir(parents=True, exist_ok=True)

    print("=== UVDoc_final.zip (CC-BY-4.0) HTTP-Range Clean Harvester ===")
    rf = q.RemoteHttpFile(UVDOC_URL, chunk_size=2 << 20)
    with zipfile.ZipFile(rf, "r") as zf:
        info_map = {zi.filename: zi for zi in zf.infolist() if not zi.filename.startswith("__MACOSX") and not zi.filename.endswith("/")}
    meta_infos = [zi for n, zi in info_map.items() if n.startswith("UVDoc_final/metadata_sample/") and n.endswith(".json")]
    print(f"Found {len(meta_infos)} metadata_sample JSONs.")

    all_metas = read_all_metadata_fast(UVDOC_URL, meta_infos)
    rng.shuffle(all_metas)
    seen_geom: set[str] = set()
    chosen: list[tuple[int, dict[str, Any], zipfile.ZipInfo, zipfile.ZipInfo]] = []
    tex_prefixes = Counter()
    for m in all_metas:
        gname = m.get("geom_name", "")
        sid = m.get("sample_id", "")
        if not gname or not sid or gname in seen_geom:
            continue
        img_k = f"UVDoc_final/img/{sid}.png"
        seg_k = f"UVDoc_final/seg/{gname}.mat"
        if img_k not in info_map or seg_k not in info_map:
            continue
        seen_geom.add(gname)
        chosen.append((len(chosen), m, info_map[img_k], info_map[seg_k]))
        tname = str(m.get("texture_name", "unknown"))
        pref = tname.split("/")[0] if "/" in tname else "root_doc"
        tex_prefixes[pref] += 1
        if len(chosen) >= TARGET_PAIRS + 200:  # small buffer for border/area rejects
            break

    print(f"Selected {len(chosen)} unique-geometry candidates (top texture prefixes): {tex_prefixes.most_common(25)}")
    td = time.time()
    kept_meta: list[dict[str, Any]] = []
    rejects = Counter()
    with cf.ThreadPoolExecutor(max_workers=DL_WORKERS) as ex:
        for i, res in enumerate(ex.map(_download_pair_worker, chosen), start=1):
            if res.get("ok"):
                kept_meta.append({k: v for k, v in res.items() if k not in ("ok", "skip_exist")})
            else:
                rejects[res.get("reason", "unknown")] += 1
            if i % 250 == 0 or i == len(chosen):
                dt = time.time() - td
                print(f"  Download progress: {i:4d}/{len(chosen)} | kept={len(kept_meta)} | rej={dict(rejects.most_common(4))} | {dt:.1f}s")

    kept_meta.sort(key=lambda r: r["file"])
    (OUT_DATA / "metadata.json").write_text(json.dumps(kept_meta, indent=2), encoding="utf-8")
    print(f"Harvested {len(kept_meta)} clean unique-geometry UVDoc pairs -> {OUT_DATA}")

    # Score 100% of harvested UVDoc pairs with live_student_256_w16
    score_tasks = [(str(OUT_DATA / "images" / r["file"]), str(OUT_DATA / "masks" / f"{Path(r['file']).stem}.png")) for r in kept_meta]
    print(f"\nScoring {len(score_tasks)} UVDoc pairs with {LIVE_MODEL.name}...")
    iou_map: dict[str, float] = {}
    with cf.ProcessPoolExecutor(max_workers=4, initializer=_init_ort_worker, initargs=(str(LIVE_MODEL),)) as ex:
        for fn, sc in ex.map(_score_uv_worker, score_tasks, chunksize=32):
            iou_map[fn] = sc
    ious = [v for v in iou_map.values() if v >= 0]
    print(f"  UVDoc v21_iou: n={len(ious)} mean={statistics.mean(ious):.4f} med={statistics.median(ious):.4f} p10={float(np.percentile(ious,10)):.4f} <0.70={sum(1 for v in ious if v < 0.70)}")

    # Render 5 x 100-tile UVDoc mosaics (500 random photos) + worst-48
    uv_items = [(f"{r['file'][3:8]} i={iou_map.get(r['file'],0):.2f}", OUT_DATA / "images" / r["file"], OUT_DATA / "masks" / f"{Path(r['file']).stem}.png") for r in kept_meta]
    uv_rand = rng.sample(uv_items, min(500, len(uv_items)))
    for mi in range(5):
        chunk = uv_rand[mi * 100 : (mi + 1) * 100]
        if chunk:
            render_mosaic(chunk, OUT_MOSAICS / f"uvdoc_mosaic_{mi+1}.jpg", cols=10, rows=10, tile=160)

    worst48 = sorted(kept_meta, key=lambda r: iou_map.get(r["file"], 1.0))[:48]
    w_items = [(f"{r['file'][:8]} i={iou_map.get(r['file'],0):.2f} a={r['area']:.2f}", OUT_DATA / "images" / r["file"], OUT_DATA / "masks" / f"{Path(r['file']).stem}.png") for r in worst48]
    render_mosaic(w_items, OUT_MOSAICS / "uvdoc_worst_48.jpg", cols=8, rows=6, tile=240)

    # Render 2 x 100-tile (200 random) mosaics for each other kept clean source -> 1,348 total photos!
    deny = json.loads(DENYLIST_JSON.read_text(encoding="utf-8")).get("exclude_files", {}) if DENYLIST_JSON.is_file() else {}
    coco_keep = set(json.loads(REALISM_JSON.read_text(encoding="utf-8")).get("coco_neg_keep_files", [])) if REALISM_JSON.is_file() else set()

    def build_src_mosaics(tag: str, folder: Path, has_mask: bool, allow_set: set[str] | None = None, deny_key: str = "") -> None:
        im_d = folder / "images" if (folder / "images").is_dir() else folder
        mk_d = folder / "masks"
        skip = set(deny.get(deny_key, []))
        imgs = [p for p in sorted(im_d.glob("*.jpg")) if p.name not in skip and (allow_set is None or p.name in allow_set)]
        pick = rng.sample(imgs, min(200, len(imgs)))
        items = [("", p, (mk_d / f"{p.stem}.png") if has_mask else None) for p in pick]
        for mi in range(2):
            chunk = items[mi * 100 : (mi + 1) * 100]
            if chunk:
                render_mosaic(chunk, OUT_MOSAICS / f"{tag}_mosaic_{mi+1}.jpg", cols=10, rows=10, tile=160)

    build_src_mosaics("coco_neg_kept", EXT_ROOT / "commercial_data_640" / "coco_neg", False, allow_set=coco_keep, deny_key="commercial_data_640/coco_neg")
    build_src_mosaics("indoor_rooms", EXT_ROOT / "clean_v22" / "indoor_rooms", False, deny_key="indoor_rooms")
    build_src_mosaics("sd15", EXT_ROOT / "commercial_data_640" / "sd15", True, deny_key="commercial_data_640/sd15")
    build_src_mosaics("synth_flat_receipt", EXT_ROOT / "commercial_data_640" / "synth_flat_receipt", True, deny_key="commercial_data_640/synth_flat_receipt")

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "kept_count": len(kept_meta),
        "rejects": dict(rejects),
        "top_texture_prefixes": tex_prefixes.most_common(25),
        "v21_iou_mean": round(statistics.mean(ious), 4) if ious else 0.0,
        "v21_iou_median": round(statistics.median(ious), 4) if ious else 0.0,
        "v21_iou_p10": round(float(np.percentile(ious, 10)), 4) if ious else 0.0,
        "v21_iou_lt_070": sum(1 for v in ious if v < 0.70),
        "worst_48": [{"file": r["file"], "iou": iou_map.get(r["file"]), "texture": r.get("texture_name"), "area": r["area"]} for r in worst48],
    }
    out_json = REPO_ROOT / "eval_out" / "uvdoc_qc" / "uvdoc_harvest_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    mosaics = sorted(p.name for p in OUT_MOSAICS.glob("*.jpg"))
    print(f"\nDONE in {summary['elapsed_sec']}s -> {out_json}")
    print(f"Generated {len(mosaics)} mosaics under {OUT_MOSAICS}:")
    for mn in mosaics:
        print(f"  - {mn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
