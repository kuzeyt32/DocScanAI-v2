#!/usr/bin/env python3
"""
Zero-CU HTTP-Range Visual + MobileCLIP2-S0 QC for ETH Zurich UVDoc_final.zip & UVDoc_benchmark.zip
(CC-BY-4.0, https://igl.ethz.ch/projects/uvdoc/).

Reads the ZIP central directory and ONLY 40 random samples per archive via HTTP Range requests
(no full 29.5 GB download!), renders 40-tile contact sheets under `eval_out/uvdoc_qc/`, and scores
photorealism / owner_sim / docFit / indoor_margin using the local MobileCLIP2-S0 encoders.
"""
from __future__ import annotations

import io
import json
import random
import statistics
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import audit_v22_realism_clip as clip_aud  # noqa: E402

OUT_DIR = REPO_ROOT / "eval_out" / "uvdoc_qc"
SEED = 42

try:
    from scipy.io import loadmat  # type: ignore
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


class RemoteHttpFile(io.RawIOBase):
    def __init__(self, url: str, chunk_size: int = 1 << 20):
        self.url = url
        self.chunk_size = chunk_size
        self.pos = 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "DocScanAI-v2-QC/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            self.size = int(resp.headers["Content-Length"])
        self._cache_start = -1
        self._cache = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.size, self.pos + n)
        if self._cache_start >= 0 and self._cache_start <= self.pos and end <= self._cache_start + len(self._cache):
            s = self.pos - self._cache_start
            out = self._cache[s : s + (end - self.pos)]
            self.pos = end
            return out
        # Fetch at least chunk_size for small seeks (e.g. central directory parsing)
        fetch_start = self.pos
        fetch_end = min(self.size, max(end, self.pos + min(self.chunk_size, self.size - self.pos)))
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": "DocScanAI-v2-QC/1.0", "Range": f"bytes={fetch_start}-{fetch_end - 1}"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        self._cache_start = fetch_start
        self._cache = data
        out = data[: end - fetch_start]
        self.pos = fetch_start + len(out)
        return out


def render_grid(items: list[tuple[str, np.ndarray, np.ndarray | None]], out_path: Path, cols: int = 8, rows: int = 5, tile: int = 240) -> None:
    tiles = []
    for label, bgr, msk in items[: cols * rows]:
        h, w = bgr.shape[:2]
        ov = bgr.copy()
        if msk is not None:
            if msk.shape[:2] != (h, w):
                msk = cv2.resize(msk, (w, h), interpolation=cv2.INTER_NEAREST)
            mb = msk > 127
            ov[mb] = (0.68 * ov[mb] + 0.32 * np.array([0, 230, 80])).astype(np.uint8)
            cnts, _ = cv2.findContours(mb.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov, cnts, -1, (0, 255, 255), 2)
        sc = tile / float(max(w, h))
        nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        canvas = np.full((tile, tile, 3), 24, dtype=np.uint8)
        ox, oy = (tile - nw) // 2, (tile - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(ov, (nw, nh), interpolation=cv2.INTER_AREA)
        cv2.putText(canvas, label[:28], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, label[:28], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(canvas)
    while len(tiles) < cols * rows:
        tiles.append(np.full((tile, tile, 3), 24, dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def score_images_clip(tag: str, imgs: list[np.ndarray], prompt_embs: dict[str, np.ndarray], owner_centroid: np.ndarray, sess: ort.InferenceSession, in_name: str, out_name: str) -> dict:
    rm, osim, dfit, im, hm = [], [], [], [], []
    for bgr in imgs:
        rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.float32)
        emb = sess.run([out_name], {in_name: inp})[0][0].astype(np.float32)
        emb /= max(float(np.linalg.norm(emb)), 1e-9)
        s_real = clip_aud.top2_mean(prompt_embs["REAL_PHOTO"] @ emb)
        s_fake = clip_aud.top2_mean(prompt_embs["FAKE_GRAPHIC"] @ emb)
        s_doc = clip_aud.top2_mean(prompt_embs["TARGET_DOC"] @ emb)
        s_ind = clip_aud.top2_mean(prompt_embs["INDOOR_NEG"] @ emb)
        s_out = clip_aud.top2_mean(prompt_embs["IRRELEVANT_OUTDOOR"] @ emb)
        s_hid = clip_aud.top2_mean(prompt_embs["HIDDEN_DOC"] @ emb)
        rm.append(s_real - s_fake)
        osim.append(float(np.dot(emb, owner_centroid)))
        dfit.append(s_doc - s_fake)
        im.append(s_ind - s_out)
        hm.append(s_hid - s_ind)
    stats = {
        "n": len(imgs),
        "real_m": round(statistics.mean(rm), 4),
        "real_p10": round(float(np.percentile(rm, 10)), 4),
        "ownSim": round(statistics.mean(osim), 4),
        "docFit": round(statistics.mean(dfit), 4),
        "ind_m": round(statistics.mean(im), 4),
        "ind_pct_gt_0": round(100.0 * sum(1 for v in im if v > 0) / max(1, len(im)), 1),
        "hid_pct_gt_002": round(100.0 * sum(1 for v in hm if v > 0.02) / max(1, len(hm)), 1),
    }
    print(
        f"  {tag:20s} n={stats['n']:2d} | real_m={stats['real_m']:+.4f} (p10={stats['real_p10']:+.4f}) | "
        f"ownSim={stats['ownSim']:.4f} | docFit={stats['docFit']:+.4f} | "
        f"ind_m={stats['ind_m']:+.4f} ({stats['ind_pct_gt_0']:.1f}%) | hid>2%={stats['hid_pct_gt_002']:.1f}%"
    )
    return stats


def probe_zip(tag: str, url: str, rng: random.Random, n_samples: int = 40) -> tuple[list[np.ndarray], dict]:
    t0 = time.time()
    print(f"\n=== Probing {tag}: {url} ===")
    rf = RemoteHttpFile(url, chunk_size=2 << 20)
    print(f"  Remote size: {rf.size / (1024**3):.2f} GB")
    with zipfile.ZipFile(rf, "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        folders = Counter("/".join(n.split("/")[:2]) for n in names)
        exts = Counter(Path(n).suffix.lower() for n in names)
        print(f"  Total files: {len(names)} | exts={dict(exts)}")
        print(f"  Top folders: {dict(list(folders.most_common(12)))}")
        img_names = sorted(n for n in names if "/img/" in n.lower() and Path(n).suffix.lower() in {".png", ".jpg", ".jpeg"})
        if not img_names:
            img_names = sorted(n for n in names if Path(n).suffix.lower() in {".png", ".jpg", ".jpeg"})
        print(f"  Candidate images: {len(img_names)} | sample={img_names[:3]}")
        name_set = set(names)
        chosen = rng.sample(img_names, min(n_samples, len(img_names)))
        save_d = OUT_DIR / tag
        save_d.mkdir(parents=True, exist_ok=True)
        grid_items = []
        raw_imgs = []
        masks_found = 0
        for i, n in enumerate(chosen):
            raw = zf.read(n)
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            msk = None
            # Try .mat mask under /seg/ or .png mask under /seg/ /mask/
            stem_rel = n.rsplit(".", 1)[0]
            cand_mat = stem_rel.replace("/img/", "/seg/") + ".mat"
            cand_png = stem_rel.replace("/img/", "/seg/") + ".png"
            if HAS_SCIPY and cand_mat in name_set:
                try:
                    mat = loadmat(io.BytesIO(zf.read(cand_mat)))
                    sk = next((k for k in mat.keys() if not k.startswith("__")), None)
                    if sk is not None:
                        msk = (np.squeeze(mat[sk]) > 0.5).astype(np.uint8) * 255
                        masks_found += 1
                except Exception:
                    msk = None
            elif cand_png in name_set:
                mb = cv2.imdecode(np.frombuffer(zf.read(cand_png), np.uint8), cv2.IMREAD_GRAYSCALE)
                if mb is not None:
                    msk = (mb > 127).astype(np.uint8) * 255
                    masks_found += 1
            elif cand_mat in name_set and i == 0:
                print(f"  [note] .mat mask exists ({cand_mat}) but scipy={HAS_SCIPY}")

            sc = 640.0 / max(bgr.shape[:2])
            bgr_s = cv2.resize(bgr, (int(round(bgr.shape[1] * sc)), int(round(bgr.shape[0] * sc))), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(save_d / f"{tag}_{i:02d}.jpg"), bgr_s, [cv2.IMWRITE_JPEG_QUALITY, 90])
            raw_imgs.append(bgr_s)
            area_s = f" a={100*(msk>127).mean():.0f}%" if msk is not None else ""
            grid_items.append((f"{Path(n).stem[:18]}{area_s}", bgr_s, msk))

    sheet_p = OUT_DIR / f"uvdoc_{tag}_random_40.jpg"
    render_grid(grid_items, sheet_p)
    print(f"  Fetched {len(raw_imgs)} samples (masks={masks_found}) in {time.time()-t0:.1f}s -> {sheet_p}")
    return raw_imgs, {"total_files": len(names), "img_count": len(img_names), "masks_found": masks_found, "sheet": str(sheet_p)}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"HAS_SCIPY={HAS_SCIPY}")
    rng = random.Random(SEED)

    final_imgs, final_meta = probe_zip("final", "https://igl.ethz.ch/projects/uvdoc/UVDoc_final.zip", rng, n_samples=40)
    bench_imgs, bench_meta = probe_zip("benchmark", "https://igl.ethz.ch/projects/uvdoc/UVDoc_benchmark.zip", rng, n_samples=40)

    print("\n=== MobileCLIP2-S0 Realism & Domain-Fit Check (vs owner_real centroid) ===")
    prompt_embs = clip_aud.encode_prompt_groups()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(clip_aud.VISION_ONNX), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    owner_dir = Path(r"E:\DocScanAI-cache\clean_v22_audit\extracted\clean_v22\owner_real\images")
    owner_embs = []
    for p in sorted(owner_dir.glob("*.jpg")):
        if p.name in clip_aud.OWNER_BACK_COVER_EXCLUDE:
            continue
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            continue
        rgb = cv2.cvtColor(cv2.resize(im, (256, 256), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        e = sess.run([out_name], {in_name: np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.float32)})[0][0].astype(np.float32)
        owner_embs.append(e / max(float(np.linalg.norm(e)), 1e-9))
    owner_centroid = np.mean(np.stack(owner_embs, axis=0), axis=0)
    owner_centroid /= max(float(np.linalg.norm(owner_centroid)), 1e-9)

    s_final = score_images_clip("UVDoc_final", final_imgs, prompt_embs, owner_centroid, sess, in_name, out_name)
    s_bench = score_images_clip("UVDoc_benchmark", bench_imgs, prompt_embs, owner_centroid, sess, in_name, out_name)
    print("  [REF] owner_real     n=180 | real_m=+0.0533 | ownSim=0.8602 | docFit=+0.1056")
    print("  [REF] school_nb_RU  n=1696 | real_m=+0.0166 | ownSim=0.7490 | docFit=+0.0899")

    summary = {"final_meta": final_meta, "bench_meta": bench_meta, "final_clip": s_final, "bench_clip": s_bench}
    (OUT_DIR / "uvdoc_qc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_DIR / 'uvdoc_qc_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
