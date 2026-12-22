#!/usr/bin/env python3
"""
Export MobileCLIP2-S0 vision encoder to weight-only FP16 ONNX (static [1,3,256,256]->[1,512])
and precompute L2-normalized document-vs-scene prompt embeddings for DocumentPresenceGate.

Outputs (git-ignored under app/src/main/assets/models/):
  - mobileclip2_s0_vision_w16.onnx (~21.87 MB)
  - doc_gate_prompts_v1.bin        (36,876 bytes)

Usage:
  E:\\DocScanAI-cache\\export-venv\\Scripts\\python.exe tools\\export_doc_gate_onnx.py
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = Path(r"E:\DocScanAI-cache\v2_bench_models\mobileclip2_s0")
ASSETS_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "models"
HF_BASE = "https://huggingface.co/felixhrdyn/mobileclip2-s0-onnx/resolve/main"

POS_PROMPTS = [
    "a photo of a paper document page",
    "a photo of an open book page",
    "a photo of a printed worksheet or test page",
    "a photo of a handwritten notebook page",
    "a photo of a textbook cover or magazine cover",
    "a photo of a sheet of paper, letter, or receipt",
    "a photo of printed text, diagrams, or handwriting on paper",
    "a photo of a blank white notebook or paper sheet",
]

NEG_PROMPTS = [
    "a photo of furniture, a closet, cabinet, or shelf",
    "a photo of clothing, fabric, or laundry",
    "a photo of a room interior, wall, floor, or door",
    "a photo of a television, computer monitor, or electronic screen",
    "a photo of an empty desk, table, or countertop",
    "a photo of everyday household items, bags, or accessories",
    "a photo of a person, hand, face, or pet",
    "a photo of food, dishes, or a kitchen",
    "a photo of a window, curtains, or outdoor scene",
    "a photo of a geometric pattern or solid colored wall",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_cached(filename: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / filename
    if path.is_file() and path.stat().st_size > 0:
        return path
    url = f"{HF_BASE}/{filename}"
    print(f"Downloading {url} -> {path}")
    req = urllib.request.Request(url, headers={"User-Agent": "DocScanAI-v2-Export"})
    with urllib.request.urlopen(req, timeout=180) as resp, path.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    return path


def export_vision_w16(fp32_path: Path, out_path: Path) -> None:
    model = onnx.load(str(fp32_path))
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
    model.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 1

    new_inits = []
    cast_nodes = []
    converted = 0
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT and len(init.dims) >= 2:
            arr = numpy_helper.to_array(init)
            if arr.size >= 256:
                f16_name = init.name + "__f16"
                f16_arr = arr.astype(np.float16)
                new_inits.append(numpy_helper.from_array(f16_arr, name=f16_name))
                cast_nodes.append(
                    helper.make_node("Cast", inputs=[f16_name], outputs=[init.name], to=TensorProto.FLOAT)
                )
                converted += 1
                continue
        new_inits.append(init)

    del model.graph.initializer[:]
    model.graph.initializer.extend(new_inits)
    for idx, node in enumerate(cast_nodes):
        model.graph.node.insert(idx, node)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    print(f"Saved W16 vision ONNX: {out_path} ({converted} tensors converted, {out_path.stat().st_size:,} bytes)")


def verify_vision_parity(fp32_path: Path, w16_path: Path) -> None:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s32 = ort.InferenceSession(str(fp32_path), sess_options=opts, providers=["CPUExecutionProvider"])
    s16 = ort.InferenceSession(str(w16_path), sess_options=opts, providers=["CPUExecutionProvider"])

    in_name = s32.get_inputs()[0].name
    rng = np.random.default_rng(123)
    min_cos = 1.0
    max_diff = 0.0
    for _ in range(3):
        x = rng.random((1, 3, 256, 256), dtype=np.float32)
        e32 = s32.run(None, {in_name: x})[0][0].astype(np.float64)
        e16 = s16.run(None, {in_name: x})[0][0].astype(np.float64)
        e32 /= np.linalg.norm(e32)
        e16 /= np.linalg.norm(e16)
        cos_sim = float(np.dot(e32, e16))
        diff = float(np.abs(e32 - e16).max())
        min_cos = min(min_cos, cos_sim)
        max_diff = max(max_diff, diff)

    if min_cos < 0.9999:
        raise RuntimeError(f"W16 parity check failed: min_cosine_sim={min_cos:.6f} < 0.9999")

    x_bench = rng.random((1, 3, 256, 256), dtype=np.float32)
    for _ in range(2):
        s16.run(None, {in_name: x_bench})
    timings = []
    for _ in range(15):
        t0 = time.perf_counter()
        s16.run(None, {in_name: x_bench})
        timings.append((time.perf_counter() - t0) * 1000.0)
    print(f"Parity FP32 vs W16: min_cosine_sim={min_cos:.6f} max_abs_diff={max_diff:.6f} median_4t_ms={np.median(timings):.2f}")


def build_prompt_bin(text_model_path: Path, tokenizer_path: Path, out_path: Path) -> None:
    tok_data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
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

    txt_sess = ort.InferenceSession(str(text_model_path), providers=["CPUExecutionProvider"])
    in_name = txt_sess.get_inputs()[0].name

    def embed_all(prompts: list[str]) -> np.ndarray:
        vecs = []
        for pr in prompts:
            e = txt_sess.run(None, {in_name: encode_text(pr)})[0][0].astype(np.float32)
            norm = float(np.linalg.norm(e))
            if not np.isfinite(norm) or norm <= 1e-9:
                raise RuntimeError(f"Invalid embedding for prompt: {pr}")
            vecs.append(e / norm)
        return np.stack(vecs, axis=0)

    pos_e = embed_all(POS_PROMPTS)
    neg_e = embed_all(NEG_PROMPTS)
    dim = int(pos_e.shape[1])
    if neg_e.shape[1] != dim:
        raise RuntimeError("Positive and negative embedding dimensions mismatch")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<iii", len(POS_PROMPTS), len(NEG_PROMPTS), dim))
        f.write(pos_e.astype("<f4").tobytes())
        f.write(neg_e.astype("<f4").tobytes())

    expected_size = 12 + (len(POS_PROMPTS) + len(NEG_PROMPTS)) * dim * 4
    actual_size = out_path.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(f"Prompt bin size mismatch: got {actual_size}, expected {expected_size}")
    print(f"Saved prompt bank: {out_path} ({len(POS_PROMPTS)} pos + {len(NEG_PROMPTS)} neg, dim={dim}, {actual_size:,} bytes)")


def main() -> None:
    fp32_vision = ensure_cached("vision_model.onnx")
    text_quant = ensure_cached("text_model_quantized.onnx")
    tokenizer = ensure_cached("tokenizer.json")

    out_vision = ASSETS_DIR / "mobileclip2_s0_vision_w16.onnx"
    out_prompts = ASSETS_DIR / "doc_gate_prompts_v1.bin"

    export_vision_w16(fp32_vision, out_vision)
    verify_vision_parity(fp32_vision, out_vision)
    build_prompt_bin(text_quant, tokenizer, out_prompts)

    print(f"SHA256 {out_vision.name}: {sha256_file(out_vision)}")
    print(f"SHA256 {out_prompts.name}: {sha256_file(out_prompts)}")


if __name__ == "__main__":
    main()
