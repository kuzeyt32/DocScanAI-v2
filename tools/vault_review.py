#!/usr/bin/env python3
"""
DocScan AI v2 — Private Active-Learning Vault Ingest, Guided SAM 2.1 & 4-Corner Review UI.

Strictly private local tool (all images/masks/caches stay under git-ignored `data_private/`).

Usage:
  1. Pull new captures from phone + run MobileCLIP2-S0 + Stage-2 0/180 + Guided SAM 2.1:
       E:\\DocScanAI-cache\\export-venv\\Scripts\\python.exe tools\\vault_review.py --pull

  2. Open interactive 4-corner + positive/negative point SAM 2.1 review UI in browser:
       E:\\DocScanAI-cache\\export-venv\\Scripts\\python.exe tools\\vault_review.py --serve
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
INBOX_DIR = REPO_ROOT / "data_private" / "vault_inbox"
CACHE_DIR = REPO_ROOT / "data_private" / "vault_cache"
EXPORT_DIR = REPO_ROOT / "data_private" / "extra_train"
INDEX_PATH = INBOX_DIR / "index.json"

_DEFAULT_ADB = shutil.which("adb") or r"C:\Users\Kuzey\AppData\Local\Android\Sdk\platform-tools\adb.exe"
ADB_EXE = Path(os.environ.get("DOCSCAN_ADB", _DEFAULT_ADB))
PHONE_VAULT_PATH = "/sdcard/Android/data/com.docscanai.v2/files/training_vault/."

SAM_DIR = Path(os.environ.get("DOCSCAN_SAM_DIR", r"E:\DocScanAI-cache\sam"))
SAM_ENC_PATH = SAM_DIR / "vision_encoder.onnx"
SAM_DEC_PATH = SAM_DIR / "prompt_encoder_mask_decoder.onnx"

MODELS_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "models"
DEFAULT_STAGE2 = MODELS_DIR / "stage2_convnext_nano_512_w16.onnx"
DOC_GATE_ONNX = MODELS_DIR / "mobileclip2_s0_vision_w16.onnx"
DOC_GATE_PROMPTS = MODELS_DIR / "doc_gate_prompts_v1.bin"

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

SAM_SIZE = 1024
SAM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
SAM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def make_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def load_prompt_bank(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    raw = path.read_bytes()
    num_pos, num_neg, dim = struct.unpack_from("<iii", raw, 0)
    vecs = np.frombuffer(raw, dtype="<f4", offset=12).reshape(num_pos + num_neg, dim).astype(np.float64)
    return vecs[:num_pos], vecs[num_pos:], dim


def doc_gate_margin(
    sess: ort.InferenceSession,
    bgr: np.ndarray,
    pos_prompts: np.ndarray,
    neg_prompts: np.ndarray,
) -> float:
    rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)
    in_name = sess.get_inputs()[0].name
    out_name = "image_embeds" if any(o.name == "image_embeds" for o in sess.get_outputs()) else sess.get_outputs()[0].name
    emb = sess.run([out_name], {in_name: inp})[0][0].astype(np.float64)
    n = float(np.linalg.norm(emb))
    if not math.isfinite(n) or n <= 1e-9:
        return -1.0
    emb /= n
    ps = np.sort(pos_prompts @ emb)
    ns = np.sort(neg_prompts @ emb)
    top2_pos = float(ps[-2:].mean()) if len(ps) >= 2 else float(ps[-1])
    top2_neg = float(ns[-2:].mean()) if len(ns) >= 2 else float(ns[-1])
    return round(top2_pos - top2_neg, 4)


def run_stage2(sess: ort.InferenceSession, bgr: np.ndarray) -> np.ndarray:
    in_meta = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]
    size = int(in_meta.shape[2]) if len(in_meta.shape) == 4 and isinstance(in_meta.shape[2], int) else 512
    rgb = cv2.cvtColor(cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32)
    inp = np.ascontiguousarray(np.transpose((rgb - IMAGENET_MEAN) / IMAGENET_STD, (2, 0, 1))[None, ...], dtype=np.float32)
    out = sess.run([out_meta.name], {in_meta.name: inp})[0]
    return np.clip(np.asarray(out[0, 0], dtype=np.float32), 0.0, 1.0)


def binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        b = cv2.resize(b.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(inter) / float(union) if union > 0 else 1.0


def build_guided_prompts(quad_norm: list[list[float]], extra_points: list[dict[str, Any]] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converts normalized 4 corners into SAM box + 5 interior positive + 4 exterior negative points."""
    pts = np.clip(np.array(quad_norm, dtype=np.float32), 0.0, 1.0)
    center = pts.mean(axis=0)
    pos_pts = [center]
    for p in pts:
        pos_pts.append(p * 0.85 + center * 0.15)
    neg_pts = []
    for i in range(4):
        p1, p2 = pts[i], pts[(i + 1) % 4]
        mid = (p1 + p2) * 0.5
        out_dir = mid - center
        norm = float(np.linalg.norm(out_dir))
        if norm > 1e-4:
            neg_pts.append(np.clip(mid + (out_dir / norm) * 0.055, 0.0, 1.0))

    coords = [[p[0] * SAM_SIZE, p[1] * SAM_SIZE] for p in pos_pts]
    labels = [1] * len(pos_pts)
    for p in neg_pts:
        coords.append([p[0] * SAM_SIZE, p[1] * SAM_SIZE])
        labels.append(0)
    for ep in extra_points or []:
        coords.append([float(ep["x"]) * SAM_SIZE, float(ep["y"]) * SAM_SIZE])
        labels.append(1 if int(ep.get("label", 1)) == 1 else 0)

    x1 = float(pts[:, 0].min()) * SAM_SIZE
    y1 = float(pts[:, 1].min()) * SAM_SIZE
    x2 = float(pts[:, 0].max()) * SAM_SIZE
    y2 = float(pts[:, 1].max()) * SAM_SIZE

    input_points = np.array([[coords]], dtype=np.float32)       # [1, 1, N, 2]
    input_labels = np.array([[labels]], dtype=np.int64)         # [1, 1, N]
    input_boxes = np.array([[[x1, y1, x2, y2]]], dtype=np.float32)  # [1, 1, 4]
    return input_points, input_labels, input_boxes


class Sam2Engine:
    def __init__(self) -> None:
        self._enc: ort.InferenceSession | None = None
        self._dec: ort.InferenceSession | None = None

    def available(self) -> bool:
        return SAM_ENC_PATH.is_file() and SAM_DEC_PATH.is_file()

    def _ensure_dec(self) -> ort.InferenceSession:
        if self._dec is None:
            print("Loading SAM 2.1 prompt encoder & mask decoder...")
            self._dec = make_session(SAM_DEC_PATH, threads=4)
        return self._dec

    def get_embeddings(self, page_id: str, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file = CACHE_DIR / f"{page_id}_sam_emb.npz"
        if cache_file.is_file():
            data = np.load(cache_file)
            return data["e0"], data["e1"], data["e2"]
        if self._enc is None:
            print("Loading SAM 2.1 Hiera Large vision encoder (first image only)...")
            self._enc = make_session(SAM_ENC_PATH, threads=6)
        rgb = cv2.cvtColor(cv2.resize(bgr, (SAM_SIZE, SAM_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - SAM_MEAN) / SAM_STD
        inp = np.ascontiguousarray(np.transpose(norm, (2, 0, 1))[None, ...], dtype=np.float32)
        e0, e1, e2 = self._enc.run(None, {"pixel_values": inp})
        np.savez(cache_file, e0=e0.astype(np.float16), e1=e1.astype(np.float16), e2=e2.astype(np.float16))
        return e0, e1, e2

    def predict_mask(
        self,
        page_id: str,
        bgr: np.ndarray,
        quad_norm: list[list[float]],
        extra_points: list[dict[str, Any]] | None = None,
    ) -> tuple[np.ndarray, float]:
        e0, e1, e2 = self.get_embeddings(page_id, bgr)
        dec = self._ensure_dec()
        pts, lbls, boxes = build_guided_prompts(quad_norm, extra_points)
        iou_scores, pred_masks, _ = dec.run(
            None,
            {
                "input_points": pts,
                "input_labels": lbls,
                "input_boxes": boxes,
                "image_embeddings.0": e0.astype(np.float32),
                "image_embeddings.1": e1.astype(np.float32),
                "image_embeddings.2": e2.astype(np.float32),
            },
        )
        scores = np.asarray(iou_scores[0, 0], dtype=np.float32)
        best_idx = int(np.argmax(scores))
        logits = np.asarray(pred_masks[0, 0, best_idx], dtype=np.float32)
        h, w = bgr.shape[:2]
        mask_u8 = (cv2.resize(logits, (w, h), interpolation=cv2.INTER_LINEAR) > 0.0).astype(np.uint8) * 255
        return mask_u8, float(scores[best_idx])


def load_index() -> dict[str, Any]:
    if INDEX_PATH.is_file():
        return json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    return {"items": {}}


def save_index(index: dict[str, Any]) -> None:
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(index, indent=2), encoding="utf-8")


def cmd_pull(stage2_path: Path, clear_phone: bool, skip_sam: bool, include_deleted: bool) -> int:
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    if ADB_EXE.is_file():
        print(f"Pulling vault from phone -> {INBOX_DIR} ...")
        res = subprocess.run([str(ADB_EXE), "pull", PHONE_VAULT_PATH, str(INBOX_DIR)], capture_output=True, text=True)
        print(res.stdout.strip() or res.stderr.strip())
        if clear_phone and res.returncode == 0:
            subprocess.run([str(ADB_EXE), "shell", "rm -rf /sdcard/Android/data/com.docscanai.v2/files/training_vault/*"], check=False)
            print("Cleared phone training vault.")
    else:
        print(f"WARNING: ADB not found at {ADB_EXE}; triaging local inbox only.")

    index = load_index()
    items = index.setdefault("items", {})
    meta_files = sorted(p for p in INBOX_DIR.glob("*.json") if p.name != "index.json")
    if not meta_files:
        print("No vault items found in", INBOX_DIR)
        return 0

    dg_sess = make_session(DOC_GATE_ONNX) if DOC_GATE_ONNX.is_file() and DOC_GATE_PROMPTS.is_file() else None
    pos_p, neg_p, _ = load_prompt_bank(DOC_GATE_PROMPTS) if dg_sess is not None else (None, None, 0)
    s2_sess = make_session(stage2_path) if stage2_path.is_file() else None
    sam = Sam2Engine()

    new_cnt = 0
    for mf in meta_files:
        meta = json.loads(mf.read_text(encoding="utf-8"))
        pid = str(meta.get("page_id") or mf.stem)
        jpg = INBOX_DIR / f"{pid}.jpg"
        if not jpg.is_file():
            continue
        existing = items.get(pid)
        user_deleted = bool(meta.get("user_deleted", False))
        if user_deleted and not include_deleted:
            items[pid] = {
                "page_id": pid,
                "session_id": meta.get("session_id", ""),
                "image_file": jpg.name,
                "user_deleted": True,
                "status": "excluded_deleted",
                "risk": "AUTO_SAFE",
                "reasons": ["user_deleted"],
                "triaged": False,
            }
            print(f"[SKIP_DEL ] {pid[:8]} | user_deleted=True (excluded by default)")
            continue
        if existing and existing.get("triaged") and existing.get("manually_corrected") == meta.get("manually_corrected"):
            continue
        bgr = cv2.imread(str(jpg))
        if bgr is None:
            continue

        quad_norm = meta.get("final_quad_norm") or meta.get("model_quad_norm") or [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
        gate_m = doc_gate_margin(dg_sess, bgr, pos_p, neg_p) if dg_sess is not None else 0.0
        rot180_iou = 1.0
        s2_mask_full = None
        if s2_sess is not None:
            p0 = run_stage2(s2_sess, bgr)
            p180 = run_stage2(s2_sess, cv2.rotate(bgr, cv2.ROTATE_180))
            rot180_iou = binary_iou(p0 >= 0.5, cv2.rotate((p180 >= 0.5).astype(np.uint8), cv2.ROTATE_180) > 0)
            s2_mask_full = cv2.resize((p0 >= 0.5).astype(np.uint8), (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST) > 0

        sam_iou_pred = 0.0
        s2_vs_sam = 1.0
        sam_mask_file = INBOX_DIR / f"{pid}_sam_mask.png"
        if not skip_sam and sam.available():
            try:
                sam_u8, sam_iou_pred = sam.predict_mask(pid, bgr, quad_norm)
                cv2.imwrite(str(sam_mask_file), sam_u8)
                if s2_mask_full is not None:
                    s2_vs_sam = binary_iou(s2_mask_full, sam_u8 > 127)
            except Exception as exc:
                print(f"  SAM failed for {pid}: {exc}")

        manually = bool(meta.get("manually_corrected", False))
        mask_score = float(meta.get("mask_score", 0.0))
        outside_mean = float(meta.get("outside_mean", 0.0))
        reasons = []
        if manually:
            reasons.append("manual_correction")
        if mask_score < 0.88:
            reasons.append(f"low_mask_score({mask_score:.2f})")
        if outside_mean > 0.08:
            reasons.append(f"outside_bleed({outside_mean:.2f})")
        if s2_vs_sam < 0.92:
            reasons.append(f"s2_vs_sam({s2_vs_sam:.2f})")
        if rot180_iou < 0.94:
            reasons.append(f"rot180({rot180_iou:.2f})")
        if gate_m < 0.02:
            reasons.append(f"low_doc_gate({gate_m:+.3f})")

        items[pid] = {
            "page_id": pid,
            "session_id": meta.get("session_id", ""),
            "image_file": jpg.name,
            "sam_mask_file": sam_mask_file.name if sam_mask_file.is_file() else None,
            "quad_norm": quad_norm,
            "extra_points": existing.get("extra_points", []) if existing else [],
            "manually_corrected": manually,
            "user_deleted": user_deleted,
            "mask_score": round(mask_score, 4),
            "outside_mean": round(outside_mean, 4),
            "rot180_iou": round(rot180_iou, 4),
            "stage2_vs_sam_iou": round(s2_vs_sam, 4),
            "sam_pred_iou": round(sam_iou_pred, 4),
            "doc_gate_margin": gate_m,
            "risk": "HIGH_RISK" if reasons else "AUTO_SAFE",
            "reasons": reasons,
            "status": existing.get("status", "pending") if existing else "pending",
            "triaged": True,
        }
        new_cnt += 1
        print(f"[{items[pid]['risk']:9s}] {pid[:8]} | s2_sam={s2_vs_sam:.3f} rot180={rot180_iou:.3f} gate={gate_m:+.3f} reasons={reasons}")

    save_index(index)
    high = sum(1 for v in items.values() if v.get("risk") == "HIGH_RISK" and v.get("status") == "pending")
    print(f"Triaged {new_cnt} new items. Pending HIGH_RISK={high}, total={len(items)}")
    return 0


HTML_PAGE = r"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>DocScan AI v2 — Vault Review (SAM 2.1 + 4-Corner)</title>
<style>
  body { margin:0; font-family: system-ui, sans-serif; background:#121316; color:#e9ecef; display:flex; height:100vh; overflow:hidden; }
  #side { width:340px; padding:16px; background:#1a1c21; border-right:1px solid #2c2f36; display:flex; flex-direction:column; gap:10px; overflow-y:auto; }
  #main { flex:1; display:flex; align-items:center; justify-content:center; position:relative; }
  canvas { max-width:96%; max-height:96%; cursor:crosshair; border:1px solid #333; background:#000; }
  button { padding:10px 12px; border:0; border-radius:8px; cursor:pointer; font-weight:600; color:#fff; background:#2f343d; text-align:left; }
  button:hover { filter:brightness(1.15); }
  .ok { background:#1f7a4c; }
  .quad { background:#2a5db0; }
  .neg { background:#9b2c2c; }
  .sam { background:#6b46c1; }
  .exp { background:#b7791f; }
  .badge { display:inline-block; padding:3px 8px; border-radius:12px; font-size:12px; font-weight:700; }
  .high { background:#b91c1c; }
  .safe { background:#15803d; }
  .small { font-size:12px; color:#aab; line-height:1.4; }
  #msg { font-size:12px; color:#68d391; min-height:18px; }
</style>
</head>
<body>
<div id="side">
  <h3 style="margin:0">DocScan Vault Review</h3>
  <div id="counter" class="small">Yükleniyor...</div>
  <div id="meta" class="small"></div>
  <div class="small"><b>Kontroller:</b><br>• 4 köşeyi sürükle (cyan)<br>• Sol tık: +pozitif nokta (yeşil)<br>• Sağ tık: -negatif nokta (kırmızı)</div>
  <button class="sam" onclick="remask()">R — SAM 2.1 Yeniden Çalıştır</button>
  <button class="ok" onclick="decide('approved_sam')">Enter — SAM Maskesini Onayla</button>
  <button class="quad" onclick="decide('approved_quad')">Q — 4-Köşe Poligonu Onayla</button>
  <button class="neg" onclick="decide('approved_neg')">X — Negatif / Belge Yok</button>
  <button onclick="decide('skipped')">S — Atla</button>
  <button onclick="clearPoints()">Noktaları Temizle</button>
  <hr style="border-color:#2c2f36; width:100%">
  <button class="exp" onclick="exportAll()">extra_train Klasörüne Dışa Aktar</button>
  <div id="msg"></div>
</div>
<div id="main"><canvas id="cv"></canvas></div>
<script>
let items = [], idx = 0, img = new Image(), maskImg = null, dragCorner = -1, curPts = [];
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');

async function load() {
  const r = await fetch('/api/items');
  items = await r.json();
  idx = 0;
  showCurrent();
}
function showCurrent() {
  document.getElementById('counter').textContent = items.length ? `Kalan: ${items.length} | #${idx+1}` : 'İncelenecek bekleyen öğe yok!';
  if (!items.length) { ctx.clearRect(0,0,cv.width,cv.height); document.getElementById('meta').textContent = ''; return; }
  const it = items[idx];
  curPts = (it.extra_points || []).slice();
  const badge = it.risk === 'HIGH_RISK' ? '<span class="badge high">HIGH_RISK</span>' : '<span class="badge safe">AUTO_SAFE</span>';
  document.getElementById('meta').innerHTML = `${badge} <b>${it.page_id.slice(0,8)}</b><br>mask=${it.mask_score} out=${it.outside_mean}<br>s2/sam=${it.stage2_vs_sam_iou} rot180=${it.rot180_iou} gate=${it.doc_gate_margin}<br>${(it.reasons||[]).join(', ')}`;
  maskImg = null;
  img = new Image();
  img.onload = () => {
    cv.width = img.naturalWidth; cv.height = img.naturalHeight;
    if (it.sam_mask_file) {
      const m = new Image();
      m.onload = () => { maskImg = m; draw(); };
      m.src = '/file/' + encodeURIComponent(it.sam_mask_file) + '?t=' + Date.now();
    }
    draw();
  };
  img.src = '/file/' + encodeURIComponent(it.image_file);
}
function draw() {
  if (!img.naturalWidth) return;
  ctx.clearRect(0,0,cv.width,cv.height);
  ctx.drawImage(img,0,0);
  if (maskImg) {
    const off = document.createElement('canvas');
    off.width = cv.width; off.height = cv.height;
    const octx = off.getContext('2d');
    octx.drawImage(maskImg,0,0,cv.width,cv.height);
    const id = octx.getImageData(0,0,cv.width,cv.height);
    for (let i=0;i<id.data.length;i+=4) {
      const v = id.data[i];
      id.data[i]=0; id.data[i+1]=230; id.data[i+2]=118; id.data[i+3]= v>127 ? 95 : 0;
    }
    octx.putImageData(id,0,0);
    ctx.drawImage(off,0,0);
  }
  const q = items[idx].quad_norm;
  ctx.strokeStyle='#00e5ff'; ctx.lineWidth=Math.max(3, cv.width/300);
  ctx.beginPath(); q.forEach((p,i)=> i?ctx.lineTo(p[0]*cv.width,p[1]*cv.height):ctx.moveTo(p[0]*cv.width,p[1]*cv.height)); ctx.closePath(); ctx.stroke();
  q.forEach(p=>{ ctx.fillStyle='#00e5ff'; ctx.beginPath(); ctx.arc(p[0]*cv.width,p[1]*cv.height,Math.max(10,cv.width/90),0,Math.PI*2); ctx.fill(); });
  curPts.forEach(p=>{ ctx.fillStyle=p.label===1?'#22c55e':'#ef4444'; ctx.beginPath(); ctx.arc(p.x*cv.width,p.y*cv.height,Math.max(7,cv.width/130),0,Math.PI*2); ctx.fill(); });
}
function normPos(e) {
  const r = cv.getBoundingClientRect();
  return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
}
cv.addEventListener('contextmenu', e => e.preventDefault());
cv.addEventListener('mousedown', e => {
  if (!items.length) return;
  const [x,y] = normPos(e);
  if (e.button === 0) {
    const q = items[idx].quad_norm;
    let best=-1, bd=0.04;
    q.forEach((p,i)=>{ const d=Math.hypot(p[0]-x,p[1]-y); if(d<bd){bd=d;best=i;} });
    if (best>=0) { dragCorner=best; return; }
  }
  curPts.push({x, y, label: e.button===2 ? 0 : 1});
  draw();
});
cv.addEventListener('mousemove', e => {
  if (dragCorner<0 || !items.length) return;
  const [x,y] = normPos(e);
  items[idx].quad_norm[dragCorner] = [Math.max(0,Math.min(1,x)), Math.max(0,Math.min(1,y))];
  draw();
});
window.addEventListener('mouseup', () => dragCorner=-1);
function clearPoints() { curPts = []; draw(); }
async function remask() {
  if (!items.length) return;
  document.getElementById('msg').textContent = 'SAM 2.1 çalışıyor...';
  const it = items[idx];
  const r = await fetch('/api/sam_remask', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({page_id:it.page_id, quad_norm:it.quad_norm, extra_points:curPts})});
  const d = await r.json();
  if (d.ok) {
    it.sam_mask_file = d.sam_mask_file;
    const m = new Image(); m.onload=()=>{maskImg=m; draw();}; m.src='/file/'+encodeURIComponent(d.sam_mask_file)+'?t='+Date.now();
    document.getElementById('msg').textContent = `SAM IoU=${d.sam_pred_iou.toFixed(3)}`;
  } else document.getElementById('msg').textContent = 'Hata: '+d.error;
}
async function decide(status) {
  if (!items.length) return;
  const it = items[idx];
  await fetch('/api/decide', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({page_id:it.page_id, status, quad_norm:it.quad_norm, extra_points:curPts})});
  items.splice(idx, 1);
  if (idx >= items.length) idx = 0;
  document.getElementById('msg').textContent = status;
  showCurrent();
}
async function exportAll() {
  const r = await fetch('/api/export', {method:'POST'});
  const d = await r.json();
  document.getElementById('msg').textContent = `Dışa aktarıldı: ${d.exported} örnek -> ${d.path}`;
}
window.addEventListener('keydown', e => {
  if (e.key==='r'||e.key==='R') remask();
  else if (e.key==='Enter') decide('approved_sam');
  else if (e.key==='q'||e.key==='Q') decide('approved_quad');
  else if (e.key==='x'||e.key==='X') decide('approved_neg');
  else if (e.key==='s'||e.key==='S') decide('skipped');
});
load();
</script>
</body></html>
"""


def cmd_serve(port: int, include_deleted: bool) -> int:
    sam = Sam2Engine()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, obj: Any, code: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/api/items":
                idx = load_index().get("items", {})
                pending = [
                    v for v in idx.values()
                    if v.get("status", "pending") == "pending" and (include_deleted or not v.get("user_deleted", False))
                ]
                pending.sort(key=lambda x: (0 if x.get("risk") == "HIGH_RISK" else 1, 0 if x.get("manually_corrected") else 1, x.get("page_id", "")))
                self._send_json(pending)
                return
            if parsed.path.startswith("/file/"):
                name = Path(urllib.parse.unquote(parsed.path[6:])).name
                fp = INBOX_DIR / name
                if not fp.is_file():
                    self.send_response(404)
                    self.end_headers()
                    return
                raw = fp.read_bytes()
                ctype = "image/png" if fp.suffix.lower() == ".png" else "image/jpeg"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            index = load_index()
            items = index.setdefault("items", {})

            if self.path == "/api/sam_remask":
                pid = str(body.get("page_id", ""))
                it = items.get(pid)
                if not it or not sam.available():
                    self._send_json({"ok": False, "error": "item or SAM unavailable"}, 400)
                    return
                bgr = cv2.imread(str(INBOX_DIR / it["image_file"]))
                mask_u8, iou = sam.predict_mask(pid, bgr, body["quad_norm"], body.get("extra_points"))
                out_name = f"{pid}_sam_mask.png"
                cv2.imwrite(str(INBOX_DIR / out_name), mask_u8)
                it["sam_mask_file"] = out_name
                it["quad_norm"] = body["quad_norm"]
                it["extra_points"] = body.get("extra_points", [])
                it["sam_pred_iou"] = round(iou, 4)
                save_index(index)
                self._send_json({"ok": True, "sam_mask_file": out_name, "sam_pred_iou": iou})
                return

            if self.path == "/api/decide":
                pid = str(body.get("page_id", ""))
                it = items.get(pid)
                if not it:
                    self._send_json({"ok": False}, 404)
                    return
                it["status"] = str(body.get("status", "skipped"))
                if "quad_norm" in body:
                    it["quad_norm"] = body["quad_norm"]
                if "extra_points" in body:
                    it["extra_points"] = body["extra_points"]
                save_index(index)
                self._send_json({"ok": True})
                return

            if self.path == "/api/export":
                img_out = EXPORT_DIR / "images"
                msk_out = EXPORT_DIR / "masks"
                img_out.mkdir(parents=True, exist_ok=True)
                msk_out.mkdir(parents=True, exist_ok=True)
                exported = 0
                for pid, it in items.items():
                    st = it.get("status")
                    if st not in ("approved_sam", "approved_quad", "approved_neg"):
                        continue
                    src = INBOX_DIR / it["image_file"]
                    if not src.is_file():
                        continue
                    bgr = cv2.imread(str(src))
                    if bgr is None:
                        continue
                    h, w = bgr.shape[:2]
                    if st == "approved_neg":
                        msk = np.zeros((h, w), dtype=np.uint8)
                    elif st == "approved_sam" and it.get("sam_mask_file") and (INBOX_DIR / it["sam_mask_file"]).is_file():
                        msk = (cv2.imread(str(INBOX_DIR / it["sam_mask_file"]), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8) * 255
                    else:
                        msk = np.zeros((h, w), dtype=np.uint8)
                        pts = np.round(np.array(it["quad_norm"], dtype=np.float32) * np.array([w - 1, h - 1], dtype=np.float32)).astype(np.int32)
                        cv2.fillPoly(msk, [pts], 255)
                    shutil.copy2(src, img_out / f"{pid}.jpg")
                    cv2.imwrite(str(msk_out / f"{pid}.png"), msk)
                    exported += 1
                self._send_json({"ok": True, "exported": exported, "path": str(EXPORT_DIR)})
                return

            self.send_response(404)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", port), Handler)
    print(f"Vault Review UI running at http://127.0.0.1:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pull", action="store_true", help="Pull vault from phone via ADB and run triage + Guided SAM 2.1")
    parser.add_argument("--serve", action="store_true", help="Start local 4-corner + SAM 2.1 review web UI")
    parser.add_argument("--clear-phone", action="store_true", help="Clear phone vault after successful ADB pull")
    parser.add_argument("--skip-sam", action="store_true", help="Skip SAM 2.1 during --pull triage")
    parser.add_argument("--include-deleted", action="store_true", help="Include single-deleted phone pages in triage/review")
    parser.add_argument("--stage2", type=Path, default=DEFAULT_STAGE2, help="Path to Stage-2 ONNX model")
    parser.add_argument("--port", type=int, default=8765, help="Port for --serve")
    args = parser.parse_args()

    if not args.pull and not args.serve:
        parser.print_help()
        return 0
    if args.pull:
        cmd_pull(args.stage2, clear_phone=args.clear_phone, skip_sam=args.skip_sam, include_deleted=args.include_deleted)
    if args.serve:
        cmd_serve(args.port, include_deleted=args.include_deleted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
