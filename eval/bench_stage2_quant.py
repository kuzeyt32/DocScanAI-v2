#!/usr/bin/env python3
"""
Zero-Colab-CU quantization benchmark for Stage-2 ConvNeXt-Small 640 ONNX.

1. Unpacks `stage2_convnext_small_640_w16.onnx` FLOAT16+Cast initializers to clean FP32.
2. Runs `quant_pre_process`.
3. Builds a zero-leak 60-image calibration set (seed=42), strictly excluding all
   `data_private/field_regressions/` files.
4. Generates 4 INT8 candidates (dynamic U8, static QDQ MinMax, static QDQ P99.95,
   static QOperator P99.95) for Conv + MatMul.
5. Evaluates baseline_w16 + all generated candidates on:
   - Set A: all 6 field-regression cases (4 positives incl. 2 GT-masked colored-stripe
     cases + 2 negatives)
   - Set B: 15 real Vault photos (9 spiral + 6 diverse kept_clean_today)
   - File size (MB) + PC x86 CPU latency (4 threads, 1 warmup + 5 timed)
Outputs all artifacts under git-ignored `eval_out/stage2_quant_bench/`.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "eval"))
import run_field_regressions as rfr  # noqa: E402

SRC_W16 = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "stage2_convnext_small_640_w16.onnx"
OUT_DIR = REPO_ROOT / "eval_out" / "stage2_quant_bench"
MANIFEST_PATH = REPO_ROOT / "data_private" / "field_regressions" / "manifest.json"
CORPUS_OWNER = Path(r"C:\Users\Kuzey\Desktop\DocScanAI\corpus_owner")
WIKIMEDIA_DIR = REPO_ROOT / "data_private" / "wikimedia_cc_books" / "raw"
NEG_DIR = REPO_ROOT / "data_private" / "distractor_pack_640" / "synth_tech_neg" / "images"
SPIRAL_DIR = REPO_ROOT / "data_private" / "vault_inbox" / "pull_20270101_spiral"
CLEAN_DIR = REPO_ROOT / "data_private" / "vault_curated" / "20261231" / "kept_clean_today"

IMG_SIZE = 640
FS_MEAN = rfr.FS_MEAN
FS_STD = rfr.FS_STD


def load_bgr_exif(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        rgb = np.asarray(im)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def preprocess_nchw(bgr: np.ndarray, img_size: int = IMG_SIZE) -> np.ndarray:
    h, w = bgr.shape[:2]
    interp = cv2.INTER_AREA if (w > img_size or h > img_size) else cv2.INTER_LINEAR
    rgb = cv2.cvtColor(cv2.resize(bgr, (img_size, img_size), interpolation=interp), cv2.COLOR_BGR2RGB).astype(np.float32)
    return np.ascontiguousarray(np.transpose((rgb - FS_MEAN) / FS_STD, (2, 0, 1))[None, ...], dtype=np.float32)


def make_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def unpack_w16_to_fp32(src: Path, dst: Path) -> int:
    model = onnx.load(str(src))
    graph = model.graph
    converted: set[str] = set()
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT16:
            arr = numpy_helper.to_array(init).astype(np.float32)
            new_init = numpy_helper.from_array(arr, name=init.name)
            init.CopyFrom(new_init)
            converted.add(init.name)

    rewire: dict[str, str] = {}
    new_nodes = []
    removed = 0
    for node in graph.node:
        if (
            node.op_type == "Cast"
            and len(node.input) == 1
            and node.input[0] in converted
            and any(a.name == "to" and a.i == TensorProto.FLOAT for a in node.attribute)
        ):
            rewire[node.output[0]] = node.input[0]
            removed += 1
            continue
        new_nodes.append(node)

    # Resolve any chained rewires just in case.
    def resolve(name: str) -> str:
        while name in rewire:
            name = rewire[name]
        return name

    for node in new_nodes:
        for i, inp in enumerate(node.input):
            if inp in rewire:
                node.input[i] = resolve(inp)
    for out in graph.output:
        if out.name in rewire:
            out.name = resolve(out.name)

    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.save(model, str(dst))
    return removed


class CachedCalibReader(CalibrationDataReader):
    def __init__(self, input_name: str, tensors: list[np.ndarray]) -> None:
        self.input_name = input_name
        self.tensors = tensors
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= len(self.tensors):
            return None
        batch = {self.input_name: self.tensors[self._idx]}
        self._idx += 1
        return batch

    def rewind(self) -> None:
        self._idx = 0


def collect_jpgs(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})


def build_calib_paths(excluded_names: set[str], seed: int = 42) -> list[Path]:
    rng = random.Random(seed)
    selected: list[Path] = []

    def take(paths: list[Path], k: int, label: str) -> None:
        clean = [p for p in paths if p.name.lower() not in excluded_names and p.stem.lower() not in excluded_names]
        picked = rng.sample(clean, min(k, len(clean)))
        selected.extend(picked)
        print(f"  calib {label:16s}: {len(picked)} / {len(clean)} available")

    take(collect_jpgs(CORPUS_OWNER), 30, "corpus_owner")
    take(collect_jpgs(WIKIMEDIA_DIR), 20, "wikimedia_cc")
    take(collect_jpgs(NEG_DIR), 10, "synth_tech_neg")
    return selected


def max_corner_drift(q1: list[list[float]] | None, q2: list[list[float]] | None) -> float | None:
    if not q1 or not q2 or len(q1) != 4 or len(q2) != 4:
        return None
    return max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(q1, q2))


def binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(inter) / float(union) if union > 0 else 1.0


def eval_negative(sess: ort.InferenceSession, in_name: str, out_name: str, inp: np.ndarray) -> dict[str, float]:
    probs = sess.run([out_name], {in_name: inp})[0][0, 0]
    probs_c = np.where(np.isfinite(probs), np.clip(probs, 0.0, 1.0), 0.0)
    return {
        "max_prob": round(float(probs_c.max()), 4),
        "mean_prob": round(float(probs_c.mean()), 5),
        "area_50": round(float((probs_c >= 0.5).mean()), 5),
    }


def bench_latency(sess: ort.InferenceSession, in_name: str, out_name: str, inp: np.ndarray, warmup: int = 1, runs: int = 5) -> dict[str, float]:
    for _ in range(warmup):
        sess.run([out_name], {in_name: inp})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run([out_name], {in_name: inp})
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(statistics.mean(times), 1),
        "min_ms": round(min(times), 1),
        "runs_ms": [round(t, 1) for t in times],
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not SRC_W16.is_file():
        print(f"ERROR: missing {SRC_W16}")
        return 1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    fr_dir = MANIFEST_PATH.parent
    excluded: set[str] = set()
    for c in manifest["cases"]:
        fp = Path(c["file"])
        excluded.add(fp.name.lower())
        excluded.add(fp.stem.lower())

    print("=== 1. Unpack W16 -> FP32 ===")
    fp32_path = OUT_DIR / "stage2_fp32.onnx"
    prep_path = OUT_DIR / "stage2_fp32_prep.onnx"
    removed = unpack_w16_to_fp32(SRC_W16, fp32_path)
    print(f"  Converted FLOAT16 initializers, removed {removed} Cast(->FP32) nodes -> {fp32_path.stat().st_size / 1e6:.2f} MB")

    # Verify FP32 parity against W16 on first positive field regression.
    sample_case = next(c for c in manifest["cases"] if c["kind"] == "positive_crop")
    sample_bgr = load_bgr_exif(fr_dir / sample_case["file"])
    sample_inp = preprocess_nchw(sample_bgr)

    base_sess = make_session(SRC_W16)
    in_name = base_sess.get_inputs()[0].name
    out_name = base_sess.get_outputs()[0].name
    p_w16 = base_sess.run([out_name], {in_name: sample_inp})[0]

    fp32_sess = make_session(fp32_path)
    p_fp32 = fp32_sess.run([out_name], {in_name: sample_inp})[0]
    diff = float(np.abs(p_w16 - p_fp32).max())
    print(f"  Parity W16 vs FP32 max_abs_diff = {diff:.6e}")
    if diff >= 1e-3:
        print(f"ERROR: FP32 unpack parity failed ({diff})")
        return 2
    del fp32_sess

    print("=== 2. quant_pre_process ===")
    try:
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)
        print("  quant_pre_process(skip_symbolic_shape=False) OK")
    except Exception as e:
        print(f"  skip_symbolic_shape=False failed ({e}); retrying skip_symbolic_shape=True")
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
        print("  quant_pre_process(skip_symbolic_shape=True) OK")

    print("=== 3. Zero-leak calibration set ===")
    calib_paths = build_calib_paths(excluded, seed=42)
    calib_tensors = [preprocess_nchw(load_bgr_exif(p)) for p in calib_paths]
    reader = CachedCalibReader(in_name, calib_tensors)
    print(f"  Loaded {len(calib_tensors)} calibration tensors into RAM")

    print("=== 4. Generate INT8 candidates ===")
    candidates: list[tuple[str, Path]] = [("baseline_w16", SRC_W16)]
    gen_errors: dict[str, str] = {}

    specs = [
        ("dyn_int8_u8", "dynamic"),
        ("static_qdq_u8s8_minmax", "qdq_minmax"),
        ("static_qdq_u8s8_p9995", "qdq_p9995"),
        ("static_qop_u8s8_p9995", "qop_p9995"),
    ]
    for name, mode in specs:
        out_p = OUT_DIR / f"stage2_{name}.onnx"
        t0 = time.perf_counter()
        try:
            if mode == "dynamic":
                quantize_dynamic(
                    model_input=str(prep_path),
                    model_output=str(out_p),
                    op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                    per_channel=True,
                    weight_type=QuantType.QUInt8,
                )
            elif mode == "qdq_minmax":
                reader.rewind()
                quantize_static(
                    model_input=str(prep_path),
                    model_output=str(out_p),
                    calibration_data_reader=reader,
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                    calibrate_method=CalibrationMethod.MinMax,
                    op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                )
            elif mode == "qdq_p9995":
                reader.rewind()
                quantize_static(
                    model_input=str(prep_path),
                    model_output=str(out_p),
                    calibration_data_reader=reader,
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                    calibrate_method=CalibrationMethod.Percentile,
                    op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                    extra_options={
                        "CalibPercentile": 99.95,
                        "ActivationSymmetric": False,
                        "WeightSymmetric": True,
                    },
                )
            elif mode == "qop_p9995":
                reader.rewind()
                quantize_static(
                    model_input=str(prep_path),
                    model_output=str(out_p),
                    calibration_data_reader=reader,
                    quant_format=QuantFormat.QOperator,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                    calibrate_method=CalibrationMethod.Percentile,
                    op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                    extra_options={
                        "CalibPercentile": 99.95,
                        "ActivationSymmetric": False,
                        "WeightSymmetric": True,
                    },
                )
            dt = time.perf_counter() - t0
            qm = onnx.load(str(out_p))
            fp32_mb = sum(len(t.raw_data) or t.ByteSize() for t in qm.graph.initializer if t.data_type == 1) / (1024 * 1024)
            i8_mb = sum(len(t.raw_data) or t.ByteSize() for t in qm.graph.initializer if t.data_type in (2, 3)) / (1024 * 1024)
            del qm
            print(f"  [OK] {name:24s} -> {out_p.stat().st_size / (1024*1024):6.2f} MB (FP32={fp32_mb:.2f}MB INT8={i8_mb:.2f}MB, {dt:.1f}s)")
            candidates.append((name, out_p))
        except Exception as e:
            gen_errors[name] = f"{type(e).__name__}: {e}"
            print(f"  [FAIL] {name:24s} -> {gen_errors[name]}")

    print("=== 5. Load eval sets ===")
    fr_items = []
    for c in manifest["cases"]:
        bgr = load_bgr_exif(fr_dir / c["file"])
        gt_bool = None
        if c.get("gt_mask"):
            mk = cv2.imread(str(fr_dir / c["gt_mask"]), cv2.IMREAD_GRAYSCALE)
            if mk is not None:
                gt_bool = mk > 127
        fr_items.append({"case": c, "bgr": bgr, "inp": preprocess_nchw(bgr), "gt_bool": gt_bool})

    spiral_paths = collect_jpgs(SPIRAL_DIR)
    clean_all = [p for p in collect_jpgs(CLEAN_DIR) if p.name.lower() not in excluded and p.stem.lower() not in excluded]
    rng_v = random.Random(42)
    clean_pick = sorted(rng_v.sample(clean_all, min(6, len(clean_all))))
    vault_paths = spiral_paths + clean_pick
    vault_items = [{"name": f"{p.parent.name}/{p.name}", "bgr": load_bgr_exif(p)} for p in vault_paths]
    print(f"  field_regressions={len(fr_items)}, vault_photos={len(vault_items)} ({len(spiral_paths)} spiral + {len(clean_pick)} clean)")

    print("=== 6. Evaluate all candidates ===")
    base_fr_pos: dict[str, dict[str, Any]] = {}
    base_vault: dict[str, dict[str, Any]] = {}
    report: dict[str, Any] = {
        "fp32_parity_max_diff": diff,
        "calibration_count": len(calib_tensors),
        "generation_errors": gen_errors,
        "models": {},
    }

    for name, path in candidates:
        print(f"\n--- {name} ({path.stat().st_size / (1024*1024):.2f} MB) ---")
        try:
            sess = make_session(path)
        except Exception as e:
            report["models"][name] = {"error": f"load failed: {type(e).__name__}: {e}"}
            print(f"  LOAD FAIL: {e}")
            continue

        mi = sess.get_inputs()[0].name
        mo = sess.get_outputs()[0].name
        lat = bench_latency(sess, mi, mo, sample_inp)

        fr_results: dict[str, Any] = {}
        for item in fr_items:
            c = item["case"]
            cid = c["id"]
            if c["kind"] == "positive_crop":
                rep = rfr.eval_mask_crop(sess, mi, mo, item["bgr"], img_size=IMG_SIZE)
                probs = rep.get("_probs_c")
                entry: dict[str, Any] = {
                    "kind": "positive",
                    "found": rep["found"],
                    "mask_iou": rep["mask_iou"],
                    "soft_iou": rep["soft_iou"],
                    "quad_norm": rep.get("quad_norm"),
                }
                if item["gt_bool"] is not None:
                    entry.update(rfr.eval_vs_gt_mask(rep, item["gt_bool"]))
                if name == "baseline_w16":
                    base_fr_pos[cid] = {"probs": probs, "quad_norm": rep.get("quad_norm")}
                    entry["vs_base_mask_iou"] = 1.0
                    entry["vs_base_prob_mae"] = 0.0
                    entry["max_corner_drift"] = 0.0
                else:
                    b = base_fr_pos[cid]
                    if probs is not None and b["probs"] is not None:
                        entry["vs_base_mask_iou"] = round(binary_iou(probs >= 0.5, b["probs"] >= 0.5), 4)
                        entry["vs_base_prob_mae"] = round(float(np.abs(probs - b["probs"]).mean()), 5)
                    else:
                        entry["vs_base_mask_iou"] = 0.0
                        entry["vs_base_prob_mae"] = 1.0
                    dr = max_corner_drift(rep.get("quad_norm"), b["quad_norm"])
                    entry["max_corner_drift"] = round(dr, 4) if dr is not None else None
                fr_results[cid] = entry
            else:
                neg = eval_negative(sess, mi, mo, item["inp"])
                neg["kind"] = "negative"
                fr_results[cid] = neg

        vault_results: list[dict[str, Any]] = []
        for vi in vault_items:
            vn = vi["name"]
            rep = rfr.eval_mask_crop(sess, mi, mo, vi["bgr"], img_size=IMG_SIZE)
            probs = rep.get("_probs_c")
            v_entry: dict[str, Any] = {
                "name": vn,
                "found": rep["found"],
                "mask_iou": rep["mask_iou"],
                "soft_iou": rep["soft_iou"],
            }
            if name == "baseline_w16":
                base_vault[vn] = {"probs": probs, "quad_norm": rep.get("quad_norm")}
                v_entry["vs_base_mask_iou"] = 1.0
                v_entry["vs_base_prob_mae"] = 0.0
                v_entry["max_corner_drift"] = 0.0
            else:
                b = base_vault[vn]
                if probs is not None and b["probs"] is not None:
                    v_entry["vs_base_mask_iou"] = round(binary_iou(probs >= 0.5, b["probs"] >= 0.5), 4)
                    v_entry["vs_base_prob_mae"] = round(float(np.abs(probs - b["probs"]).mean()), 5)
                else:
                    v_entry["vs_base_mask_iou"] = 0.0
                    v_entry["vs_base_prob_mae"] = 1.0
                dr = max_corner_drift(rep.get("quad_norm"), b["quad_norm"])
                v_entry["max_corner_drift"] = round(dr, 4) if dr is not None else None
            vault_results.append(v_entry)

        ious = [v["vs_base_mask_iou"] for v in vault_results]
        drifts = [v["max_corner_drift"] for v in vault_results if v["max_corner_drift"] is not None]
        worst3 = sorted(vault_results, key=lambda v: (v["vs_base_mask_iou"], -(v["max_corner_drift"] or 0.0)))[:3]
        summary = {
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "latency": lat,
            "vault_mean_iou": round(statistics.mean(ious), 4),
            "vault_median_iou": round(statistics.median(ious), 4),
            "vault_min_iou": round(min(ious), 4),
            "vault_max_corner_drift": round(max(drifts), 4) if drifts else None,
            "vault_worst3": worst3,
            "field_regressions": fr_results,
            "vault_photos": vault_results,
        }
        report["models"][name] = summary

        print(f"  latency: mean={lat['mean_ms']}ms min={lat['min_ms']}ms | vault vs_base IoU mean={summary['vault_mean_iou']:.4f} min={summary['vault_min_iou']:.4f} maxDrift={summary['vault_max_corner_drift']}")
        for cid, e in fr_results.items():
            if e["kind"] == "positive":
                gt_s = f" gtMask={e['mask_gt_iou']:.4f} gtQ={e['quad_gt_iou']:.4f}" if "mask_gt_iou" in e else ""
                print(f"    FR [+] {cid:40s} vsBase={e['vs_base_mask_iou']:.4f} drift={e['max_corner_drift']} mae={e['vs_base_prob_mae']:.5f}{gt_s}")
            else:
                print(f"    FR [-] {cid:40s} maxP={e['max_prob']:.4f} meanP={e['mean_prob']:.5f} area50={e['area_50']:.5f}")
        if name != "baseline_w16":
            print("    Vault worst 3:")
            for w in worst3:
                print(f"      {w['name']:48s} vsBase={w['vs_base_mask_iou']:.4f} drift={w['max_corner_drift']} mae={w['vs_base_prob_mae']:.5f}")

    out_json = OUT_DIR / "report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full report -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
