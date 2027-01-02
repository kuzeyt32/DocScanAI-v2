#!/usr/bin/env python3
"""
Zero-upload HTTP-Range fetcher for the 2,565 verified clean ETH Zurich UVDoc (CC-BY-4.0) pairs
listed in `tools/uvdoc_ccby_clean_manifest.json`.

Bypasses home upload bandwidth and Drive API quotas completely: Colab fetches the exact verified
pairs directly from ETH Zurich over HTTP Range (~25-45s on Colab's datacenter link) and optionally
caches `clean_v22_uvdoc_ccby_640.tar` to Google Drive for instant 2-second extraction on future runs.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import os
import struct
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "tools" / "uvdoc_ccby_clean_manifest.json"
USER_AGENT = "DocScanAI-v2-UVDocFetcher/1.0"


class RemoteHttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests (for remote ZIP central directory)."""

    def __init__(self, url: str, chunk_size: int = 2 << 20):
        self.url = url
        self.chunk_size = chunk_size
        self.pos = 0
        self._cache: dict[int, bytes] = {}
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.size = int(resp.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = max(0, offset)
        elif whence == io.SEEK_CUR:
            self.pos = max(0, self.pos + offset)
        elif whence == io.SEEK_END:
            self.pos = max(0, self.size + offset)
        return self.pos

    def tell(self) -> int:
        return self.pos

    def _get_chunk(self, cid: int) -> bytes:
        if cid in self._cache:
            return self._cache[cid]
        start = cid * self.chunk_size
        end = min(self.size - 1, start + self.chunk_size - 1)
        data = _http_range(self.url, start, end)
        if len(self._cache) >= 16:
            self._cache.pop(next(iter(self._cache)))
        self._cache[cid] = data
        return data

    def readinto(self, b: bytearray | memoryview) -> int:
        if self.pos >= self.size:
            return 0
        want = min(len(b), self.size - self.pos)
        out = bytearray()
        cur = self.pos
        while len(out) < want:
            cid = cur // self.chunk_size
            off = cur % self.chunk_size
            chunk = self._get_chunk(cid)
            take = min(want - len(out), len(chunk) - off)
            if take <= 0:
                break
            out.extend(chunk[off : off + take])
            cur += take
        n = len(out)
        b[:n] = out
        self.pos += n
        return n


def _http_range(url: str, start: int, end_inclusive: int, retries: int = 4) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end_inclusive}"},
            )
            with urllib.request.urlopen(req, timeout=35) as resp:
                if resp.status != 206:
                    raise RuntimeError(f"Expected HTTP 206 Partial Content, got {resp.status}")
                return resp.read()
        except Exception as e:
            last_err = e
            time.sleep(0.75 * (attempt + 1))
    raise RuntimeError(f"Range fetch failed ({start}-{end_inclusive}): {last_err}")


def _read_zip_member_bytes(url: str, info: zipfile.ZipInfo) -> bytes:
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
    if len(comp) != info.compress_size:
        raise RuntimeError(f"Truncated ZIP payload for {info.filename}: got {len(comp)} != {info.compress_size}")
    if info.compress_type == zipfile.ZIP_STORED:
        data = comp
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(comp, -15)
    else:
        raise RuntimeError(f"Unsupported compression type {info.compress_type} for {info.filename}")
    if (zlib.crc32(data) & 0xFFFFFFFF) != (info.CRC & 0xFFFFFFFF):
        raise RuntimeError(f"ZIP CRC-32 mismatch for {info.filename}")
    return data


def ensure_h5py():
    try:
        import h5py

        return h5py
    except ImportError:
        print("Installing h5py for MATLAB 7.3 HDF5 UVDoc masks...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "h5py"], check=True)
        import h5py

        return h5py


def fetch_uvdoc_clean(
    out_dir: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    cache_tar_path: Path | None = None,
    workers: int = 16,
    limit: int = 0,
) -> int:
    """
    Fetches verified clean UVDoc pairs into `out_dir/{images,masks}` and optionally
    saves a reusable tar archive (rooted at `clean_v22/uvdoc_ccby/`) to `cache_tar_path`.
    """
    h5py = ensure_h5py()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    url = str(manifest["source_url"])
    max_side = int(manifest.get("max_side", 640))
    items: list[list[str]] = list(manifest["items"])
    if limit > 0:
        items = items[:limit]

    im_dir = out_dir / "images"
    mk_dir = out_dir / "masks"
    im_dir.mkdir(parents=True, exist_ok=True)
    mk_dir.mkdir(parents=True, exist_ok=True)

    def _is_ready(it: list[str]) -> bool:
        ip = im_dir / it[0]
        mp = mk_dir / f"{Path(it[0]).stem}.png"
        return ip.is_file() and mp.is_file() and ip.stat().st_size > 0 and mp.stat().st_size > 0

    missing = [it for it in items if not _is_ready(it)]
    if not missing:
        print(f"  UVDoc clean set already complete at {out_dir} ({len(items)} pairs)")
    else:
        t0 = time.time()
        print(f"  Fetching {len(missing)}/{len(items)} verified UVDoc (CC-BY-4.0) pairs via HTTP Range ({workers} threads)...")
        rf = RemoteHttpFile(url, chunk_size=2 << 20)
        with zipfile.ZipFile(rf, "r") as zf:
            info_map = {zi.filename: zi for zi in zf.infolist() if not zi.filename.endswith("/")}

        tasks: list[tuple[str, zipfile.ZipInfo, zipfile.ZipInfo]] = []
        for fn, sid, gname in missing:
            ik = f"UVDoc_final/img/{sid}.png"
            sk = f"UVDoc_final/seg/{gname}.mat"
            if ik in info_map and sk in info_map:
                tasks.append((fn, info_map[ik], info_map[sk]))

        h5_lock = threading.Lock()

        def _worker(task: tuple[str, zipfile.ZipInfo, zipfile.ZipInfo]) -> bool:
            fn, img_zi, seg_zi = task
            im_out = im_dir / fn
            mk_out = mk_dir / f"{Path(fn).stem}.png"
            im_tmp = im_out.with_name(im_out.name + ".tmp.jpg")
            mk_tmp = mk_out.with_name(mk_out.name + ".tmp.png")
            try:
                img_bytes = _read_zip_member_bytes(url, img_zi)
                bgr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    return False
                seg_bytes = _read_zip_member_bytes(url, seg_zi)
                with h5_lock:
                    with h5py.File(io.BytesIO(seg_bytes), "r") as hf:
                        # Verified MATLAB 7.3 HDF5 column-major transpose!
                        arr = np.squeeze(np.array(hf["seg"])).T
                h, w = bgr.shape[:2]
                m_bin = (cv2.resize((arr > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
                sc = max_side / float(max(h, w))
                nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
                bgr_s = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
                mk_s = (cv2.resize(m_bin, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255
                ok1 = bool(cv2.imwrite(str(im_tmp), bgr_s, [cv2.IMWRITE_JPEG_QUALITY, 90]))
                ok2 = bool(cv2.imwrite(str(mk_tmp), mk_s))
                if not (ok1 and ok2 and im_tmp.stat().st_size > 0 and mk_tmp.stat().st_size > 0):
                    im_tmp.unlink(missing_ok=True)
                    mk_tmp.unlink(missing_ok=True)
                    return False
                os.replace(im_tmp, im_out)
                os.replace(mk_tmp, mk_out)
                return True
            except Exception:
                im_tmp.unlink(missing_ok=True)
                mk_tmp.unlink(missing_ok=True)
                return False

        ok_n = 0
        fail_n = 0
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, ok in enumerate(ex.map(_worker, tasks), start=1):
                if ok:
                    ok_n += 1
                else:
                    fail_n += 1
                if i % 300 == 0 or i == len(tasks):
                    print(f"    UVDoc fetch: {i:4d}/{len(tasks)} | ok={ok_n} fail={fail_n} | {time.time() - t0:.1f}s")

    total_ready = sum(1 for it in items if _is_ready(it))
    if cache_tar_path is not None and limit == 0 and total_ready >= int(len(items) * 0.98) and not cache_tar_path.is_file():
        tmp_tar = cache_tar_path.with_suffix(".tar.tmp")
        try:
            cache_tar_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"  Caching UVDoc tar to Drive for instant future runs: {cache_tar_path} ...")
            with tarfile.open(tmp_tar, "w") as tf:
                for p in sorted(im_dir.glob("*.jpg")):
                    tf.add(p, arcname=f"clean_v22/uvdoc_ccby/images/{p.name}")
                for p in sorted(mk_dir.glob("*.png")):
                    tf.add(p, arcname=f"clean_v22/uvdoc_ccby/masks/{p.name}")
            os.replace(tmp_tar, cache_tar_path)
            print(f"  Cached {cache_tar_path.name} ({cache_tar_path.stat().st_size / (1024 * 1024):.1f} MB)")
        except Exception as e:
            tmp_tar.unlink(missing_ok=True)
            print(f"  [warn] could not cache tar to {cache_tar_path}: {e}")
    return total_ready


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--cache-tar", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    n = fetch_uvdoc_clean(args.out_dir, args.manifest, args.cache_tar, args.workers, args.limit)
    print(f"READY: {n} UVDoc pairs at {args.out_dir}")
    return 0 if n > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
