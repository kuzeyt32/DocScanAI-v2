#!/usr/bin/env python3
"""Export FairScan v1.2.0 PyTorch FP32 weights to a self-contained static ONNX opset 17 graph.

Architecture verified against pynicolas/fairscan-segmentation-model/train.py (GPL-3.0):
  smp.DeepLabV3Plus(encoder_name="mobilenet_v2", encoder_weights=None, in_channels=3, classes=1)

Wrapped with torch.sigmoid() so the ONNX output tensor `probs` yields calibrated probabilities
in [0, 1] directly.

Usage:
  E:\\DocScanAI-cache\\export-venv\\Scripts\\python.exe tools/export_fairscan_onnx.py --copy-to-assets
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import shutil
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

RELEASE_BASE = "https://github.com/pynicolas/fairscan-segmentation-model/releases/download/v1.2.0"
PT_URL = f"{RELEASE_BASE}/fairscan-segmentation-model.pt"
LICENSE_URL = f"{RELEASE_BASE}/LICENSE.txt"
EXPECTED_PT_BYTES = 17_803_505

CACHE_DIR = Path(r"E:\DocScanAI-cache\v2_bench_models")
DEFAULT_PT_PATH = CACHE_DIR / "fairscan_v1.2.0.pt"
DEFAULT_LICENSE_PATH = CACHE_DIR / "FAIRSCAN_LICENSE.txt"
DEFAULT_ONNX_PATH = CACHE_DIR / "fairscan_v1.2.0_fp32.onnx"

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSET_ONNX_PATH = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "fairscan_v1.2.0_fp32.onnx"
ASSET_LICENSE_PATH = REPO_ROOT / "app" / "src" / "main" / "assets" / "licenses" / "FAIRSCAN_GPL3_LICENSE.txt"
THIRD_PARTY_MD_PATH = REPO_ROOT / "THIRD_PARTY_LICENSES.md"

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

SAMPLE_REAL_IMAGES = [
    Path(r"C:\Users\Kuzey\Desktop\DocScanAI\app\src\androidTest\assets\bookspread_real\rb002.jpg"),
    Path(r"C:\Users\Kuzey\Desktop\DocScanAI\app\src\androidTest\assets\bookspread_real\rb015.jpg"),
]


class FairScanProbNet(nn.Module):
    """Wraps DeepLabV3+ logits with sigmoid so ONNX outputs probabilities in [0, 1]."""

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.model = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(x))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_if_missing(url: str, dst: Path, expected_bytes: int | None = None) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and (expected_bytes is None or dst.stat().st_size == expected_bytes):
        print(f"[cache] Using existing {dst} ({dst.stat().st_size:,} bytes)")
        return dst
    print(f"[download] {url} -> {dst}")
    req = urllib.request.Request(url, headers={"User-Agent": "DocScanAI-v2-Export"})
    with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as out:
        shutil.copyfileobj(resp, out)
    size = dst.stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        raise RuntimeError(f"Downloaded size mismatch for {dst}: got {size}, expected {expected_bytes}")
    print(f"[download] OK ({size:,} bytes)")
    return dst


def preprocess_real_image(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise RuntimeError(f"Failed to read test image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    norm = (resized - IMAGENET_MEAN) / IMAGENET_STD
    nchw = np.transpose(norm, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(nchw, dtype=np.float32)


def build_test_inputs() -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    inputs: list[tuple[str, np.ndarray]] = [
        ("random_seed42", rng.standard_normal((1, 3, 256, 256), dtype=np.float32)),
    ]
    for p in SAMPLE_REAL_IMAGES:
        if p.is_file():
            inputs.append((p.stem, preprocess_real_image(p)))
    while len(inputs) < 3:
        seed = 100 + len(inputs)
        r = np.random.default_rng(seed)
        inputs.append((f"random_seed{seed}", r.standard_normal((1, 3, 256, 256), dtype=np.float32)))
    return inputs


def export_onnx(pt_path: Path, out_path: Path) -> None:
    base = smp.DeepLabV3Plus(
        encoder_name="mobilenet_v2",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    state_dict = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    base.load_state_dict(state_dict)
    base.eval()

    model = FairScanProbNet(base)
    model.eval()

    dummy = torch.zeros((1, 3, 256, 256), dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.onnx")
    if tmp_path.exists():
        tmp_path.unlink()
    sidecar_tmp = Path(str(tmp_path) + ".data")
    if sidecar_tmp.exists():
        sidecar_tmp.unlink()

    export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["probs"],
        dynamic_axes=None,
    )
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False

    print(f"[export] Exporting static opset-17 ONNX -> {out_path}")
    with torch.no_grad():
        torch.onnx.export(model, dummy, str(tmp_path), **export_kwargs)

    # Guarantee single self-contained ONNX file with zero external-data sidecars
    proto = onnx.load(str(tmp_path), load_external_data=True)
    if out_path.exists():
        out_path.unlink()
    sidecar_final = Path(str(out_path) + ".data")
    if sidecar_final.exists():
        sidecar_final.unlink()
    onnx.save_model(proto, str(out_path), save_as_external_data=False)

    if tmp_path.exists():
        tmp_path.unlink()
    if sidecar_tmp.exists():
        sidecar_tmp.unlink()

    onnx.checker.check_model(str(out_path))
    reloaded = onnx.load(str(out_path), load_external_data=False)
    external_tensors = [
        init.name for init in reloaded.graph.initializer
        if init.data_location == onnx.TensorProto.EXTERNAL
    ]
    if external_tensors:
        raise RuntimeError(f"ONNX still references external tensors: {external_tensors[:5]}")

    in_shape = [d.dim_value for d in reloaded.graph.input[0].type.tensor_type.shape.dim]
    out_shape = [d.dim_value for d in reloaded.graph.output[0].type.tensor_type.shape.dim]
    if in_shape != [1, 3, 256, 256] or out_shape != [1, 1, 256, 256]:
        raise RuntimeError(f"Unexpected static shapes: input={in_shape} output={out_shape}")
    print(f"[export] Verified single-file ONNX: input={in_shape}, probs={out_shape}, size={out_path.stat().st_size:,} bytes")

    # Numerical parity check: PyTorch FP32 vs ORT CPU EP
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(out_path), sess_options=so, providers=["CPUExecutionProvider"])

    test_inputs = build_test_inputs()
    max_overall = 0.0
    print(f"[parity] Checking {len(test_inputs)} test inputs (PyTorch FP32 vs ORT CPU EP):")
    with torch.no_grad():
        for name, arr in test_inputs:
            pt_out = model(torch.from_numpy(arr)).numpy()
            ort_out = sess.run(["probs"], {"input": arr})[0]
            assert ort_out.shape == (1, 1, 256, 256), f"Bad ORT shape: {ort_out.shape}"
            assert np.isfinite(ort_out).all(), f"Non-finite values for {name}"
            assert float(ort_out.min()) >= 0.0 and float(ort_out.max()) <= 1.0, (
                f"Output out of [0,1] for {name}: [{ort_out.min()}, {ort_out.max()}]"
            )
            diff = np.abs(pt_out - ort_out)
            max_diff = float(diff.max())
            mean_diff = float(diff.mean())
            max_overall = max(max_overall, max_diff)
            print(f"  - {name:18s}: max_abs_diff={max_diff:.3e} mean_abs_diff={mean_diff:.3e} prob=[{ort_out.min():.4f}, {ort_out.max():.4f}]")

    if max_overall >= 1e-4:
        raise RuntimeError(f"Parity check FAILED: max_abs_diff={max_overall:.3e} >= 1e-4")

    # Latency benchmark (warmup 5, measure 25)
    bench_inp = test_inputs[0][1]
    for _ in range(5):
        sess.run(["probs"], {"input": bench_inp})
    times = []
    for _ in range(25):
        t0 = time.perf_counter()
        sess.run(["probs"], {"input": bench_inp})
        times.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(times))
    print(f"[parity] PASS (max_abs_diff={max_overall:.3e} < 1e-4)")
    print(f"[bench]  ORT CPU (4t) median={median_ms:.2f} ms | sha256={sha256_file(out_path)}")


def write_third_party_notices(onnx_path: Path, lic_path: Path) -> None:
    ASSET_ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_path, ASSET_ONNX_PATH)
    print(f"[assets] Copied ONNX -> {ASSET_ONNX_PATH} ({ASSET_ONNX_PATH.stat().st_size:,} bytes)")

    ASSET_LICENSE_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(lic_path, ASSET_LICENSE_PATH)
    print(f"[assets] Copied GPL-3.0 license -> {ASSET_LICENSE_PATH}")

    notices = f"""# Third-Party Licenses — DocScan AI v2

DocScan AI v2 includes or optionally downloads the following third-party models and libraries:

## 1. FairScan Segmentation Model v1.2.0 & Quad Extractor (`GPL-3.0`)
- **Upstream:** `https://github.com/pynicolas/fairscan-segmentation-model` (release `v1.2.0`) and `pynicolas/fairscan` (`ContourOrientation` contour-to-quad algorithm)
- **Author:** Pierre-Yves Nicolas
- **License:** GNU General Public License v3.0 (GPL-3.0)
- **Full license text:** Bundled at `app/src/main/assets/licenses/FAIRSCAN_GPL3_LICENSE.txt`
- **Local asset:** `app/src/main/assets/models/fairscan_v1.2.0_fp32.onnx` (exported reproducibly from `fairscan-segmentation-model.pt` via `tools/export_fairscan_onnx.py`)
- **SHA-256 (exported FP32 ONNX):** `{sha256_file(onnx_path)}`
- **Note:** Because FairScan components are GPL-3.0, any redistribution of DocScan AI v2 must comply with GPL-3.0 terms. DocScan AI v2 is developed primarily for personal use.

## 2. UVDoc 45×31 Grid Dewarp (`Apache-2.0`)
- **Upstream:** `https://huggingface.co/fredcallagan/uvdoc-grid-onnx` (derived from `PaddlePaddle/UVDoc_onnx` / UVDoc)
- **License:** Apache License 2.0 (optional one-time in-app download; not bundled inside APK)

## 3. Core Android & CV Dependencies
- **OpenCV for Android (`org.opencv:opencv:4.12.0`):** Apache License 2.0
- **ONNX Runtime Android (`com.microsoft.onnxruntime:onnxruntime-android:1.22.0`):** MIT License
- **AndroidX / CameraX / Jetpack Compose / Material3 / WorkManager / DataStore:** Apache License 2.0
- **OkHttp (`com.squareup.okhttp3:okhttp:4.12.0`):** Apache License 2.0
- **Coil (`io.coil-kt:coil-compose:2.7.0`):** Apache License 2.0
- **Accompanist Permissions (`com.google.accompanist:accompanist-permissions:0.36.0`):** Apache License 2.0
"""
    THIRD_PARTY_MD_PATH.write_text(notices, encoding="utf-8")
    print(f"[assets] Wrote {THIRD_PARTY_MD_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FairScan v1.2.0 PyTorch weights to static FP32 ONNX.")
    parser.add_argument("--pt", type=Path, default=DEFAULT_PT_PATH)
    parser.add_argument("--license", type=Path, default=DEFAULT_LICENSE_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--copy-to-assets", action="store_true", help="Copy exported ONNX and license notices into the Android repo.")
    args = parser.parse_args()

    pt_path = download_if_missing(PT_URL, args.pt, EXPECTED_PT_BYTES)
    lic_path = download_if_missing(LICENSE_URL, args.license, expected_bytes=None)
    export_onnx(pt_path, args.out)
    if args.copy_to_assets:
        write_third_party_notices(args.out, lic_path)


if __name__ == "__main__":
    main()
