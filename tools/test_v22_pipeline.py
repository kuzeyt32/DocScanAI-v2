#!/usr/bin/env python3
"""
Fast, deterministic unit & invariant tests for the DocScan AI v2.2.2 Python ML pipeline:
  1. `compute_seg_loss` exact mathematical equivalence (boundary_weight=0.0 vs reference split)
     plus finite/monotonic boundary emphasis (boundary_weight=1.5) across mixed/all-pos/all-neg.
  2. `gpu_batch_augment` shape, dtype (uint8 & float32 parity), value range, and binary mask invariants.
  3. `augment_hard_cases` realism invariants (no black-border bleed, aligned eroded GT mask,
     deterministic unified camera noise, white-desk non-doc distractor negative generation,
     colored header stripe injection).
  4. `tools/v22_denylist.json` schema & banned-bucket integrity.
  5. `tools/uvdoc_ccby_clean_manifest.json` schema & uniqueness (2,565 unique files/sample_ids/geoms).

Run:
  E:\\DocScanAI-cache\\export-venv\\Scripts\\python.exe tools\\test_v22_pipeline.py
"""
from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import augment_hard_cases as aug_hc  # noqa: E402
import colab_train_v22 as trainer  # noqa: E402
import fetch_abo_hard_neg as abo_fetch  # noqa: E402
import fetch_cord_v2_roi as cord_fetch  # noqa: E402


def _reference_seg_loss(m_log, y_m, y_d, bce_none, neg_ohem_frac: float = 0.15):
    pos_mask = y_d.squeeze(1) > 0.5
    neg_mask = ~pos_mask
    bs = max(1, m_log.size(0))
    total = m_log.new_zeros(())
    if pos_mask.any():
        lm = m_log[pos_mask].float()
        ym = y_m[pos_mask].float()
        bce_pos = bce_none(lm, ym).mean()
        p = torch.sigmoid(lm)
        inter = (p * ym).sum(dim=(1, 2, 3))
        union = p.sum(dim=(1, 2, 3)) + ym.sum(dim=(1, 2, 3))
        dice_pos = (1.0 - (2.0 * inter + 1.0) / (union + 1.0)).mean()
        total = total + (float(pos_mask.sum().item()) / float(bs)) * (bce_pos + dice_pos)
    if neg_mask.any():
        ln = m_log[neg_mask].float()
        yn = y_m[neg_mask].float()
        bn = bce_none(ln, yn).flatten(1)
        k = max(1, int(round(bn.size(1) * neg_ohem_frac)))
        bce_neg = 0.5 * bn.mean() + 0.5 * bn.topk(k, dim=1).values.mean()
        total = total + (float(neg_mask.sum().item()) / float(bs)) * bce_neg
    return total


class TestV222Pipeline(unittest.TestCase):
    def test_compute_seg_loss_matches_reference_all_regimes(self) -> None:
        torch.manual_seed(0)
        bce_none = nn.BCEWithLogitsLoss(reduction="none")
        for regime, yd_vals in [
            ("mixed", [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]),
            ("all_pos", [1.0, 1.0, 1.0, 1.0]),
            ("all_neg", [0.0, 0.0, 0.0, 0.0]),
        ]:
            bs = len(yd_vals)
            logits = torch.randn(bs, 1, 32, 32, requires_grad=True)
            ym = torch.zeros(bs, 1, 32, 32)
            ym[:, :, 6:26, 6:26] = 1.0
            yd = torch.tensor(yd_vals, dtype=torch.float32).view(bs, 1)
            ym[yd.squeeze(1) < 0.5] = 0.0

            ref = _reference_seg_loss(logits, ym, yd, bce_none)
            got = trainer.compute_seg_loss(logits, ym, yd, bce_none, boundary_weight=0.0)
            self.assertTrue(torch.isfinite(got).item(), f"{regime} produced non-finite loss")
            self.assertAlmostEqual(float(ref.item()), float(got.item()), places=5)

            got_b = trainer.compute_seg_loss(logits, ym, yd, bce_none, boundary_weight=1.5)
            self.assertTrue(torch.isfinite(got_b).item(), f"{regime} boundary loss non-finite")
            got_b.backward()
            self.assertTrue(torch.isfinite(logits.grad).all().item(), f"{regime} boundary grad non-finite")

    def test_boundary_weight_emphasizes_edge_errors(self) -> None:
        bce_none = nn.BCEWithLogitsLoss(reduction="none")
        ym = torch.zeros(1, 1, 32, 32)
        ym[:, :, 8:24, 8:24] = 1.0
        yd = torch.ones(1, 1)

        # Error strictly inside the center vs strictly on the boundary edge
        logits_interior_err = torch.where(ym > 0.5, torch.full_like(ym, 5.0), torch.full_like(ym, -5.0))
        logits_interior_err[:, :, 15:17, 15:17] = -5.0

        logits_edge_err = torch.where(ym > 0.5, torch.full_like(ym, 5.0), torch.full_like(ym, -5.0))
        logits_edge_err[:, :, 8:10, 15:17] = -5.0

        loss_int = trainer.compute_seg_loss(logits_interior_err, ym, yd, bce_none, boundary_weight=1.5)
        loss_edg = trainer.compute_seg_loss(logits_edge_err, ym, yd, bce_none, boundary_weight=1.5)
        self.assertGreater(float(loss_edg.item()), float(loss_int.item()))

    def test_gpu_batch_augment_uint8_and_float32_invariants(self) -> None:
        torch.manual_seed(7)
        random.seed(7)
        x_u8 = torch.randint(0, 256, (4, 3, 64, 64), dtype=torch.uint8)
        y_u8 = torch.zeros((4, 1, 64, 64), dtype=torch.uint8)
        y_u8[:, :, 16:48, 16:48] = 1

        x_ev, y_ev = trainer.gpu_batch_augment(x_u8.clone(), y_u8.clone(), is_train=False)
        self.assertEqual(x_ev.dtype, torch.float32)
        self.assertEqual(y_ev.dtype, torch.float32)
        self.assertTrue(torch.isfinite(x_ev).all().item())

        x_f32, y_f32 = trainer.gpu_batch_augment(x_u8.float() / 255.0, y_u8.float(), is_train=False)
        self.assertLess((x_ev - x_f32).abs().max().item(), 1e-5)
        self.assertEqual((y_ev - y_f32).abs().max().item(), 0.0)

        x_tr, y_tr = trainer.gpu_batch_augment(x_u8.clone(), y_u8.clone(), is_train=True)
        self.assertEqual(tuple(x_tr.shape), (4, 3, 64, 64))
        self.assertTrue(torch.isfinite(x_tr).all().item())
        for v in torch.unique(y_tr).tolist():
            self.assertIn(v, (0.0, 1.0))

    def test_augment_hard_cases_no_black_halo_and_determinism(self) -> None:
        # Bright 240-white page on bright 240-white background -> zero black border bleed!
        fg = np.full((200, 160, 3), 240, dtype=np.uint8)
        msk = np.full((200, 160), 255, dtype=np.uint8)
        bg = np.full((200, 160, 3), 240, dtype=np.uint8)

        out1, m1 = aug_hc.composite_on_background(
            fg, msk, bg, random.Random(99), vivid=False, add_cast_shadow=False,
            is_scene_bg=True, scale_range=(0.55, 0.75), unified_camera=True
        )
        out2, m2 = aug_hc.composite_on_background(
            fg, msk, bg, random.Random(99), vivid=False, add_cast_shadow=False,
            is_scene_bg=True, scale_range=(0.55, 0.75), unified_camera=True
        )
        # Strict RNG determinism
        np.testing.assert_array_equal(out1, out2)
        np.testing.assert_array_equal(m1, m2)
        # Mask pixels must NOT have black border bleed (minimum inside bright page should stay high)
        inside_min = int(out1[m1 > 127].min())
        self.assertGreater(inside_min, 150, f"Detected dark border bleed inside composited mask: min={inside_min}")

        # Verify header stripe & white-desk distractor negative
        rng = random.Random(123)
        striped = aug_hc.inject_colored_header_stripe(out1.copy(), m1, rng)
        self.assertEqual(striped.shape, out1.shape)
        desk = np.full((240, 320, 3), 235, dtype=np.uint8)
        tex = np.full((240, 320, 3), (80, 110, 160), dtype=np.uint8)
        distractor = aug_hc.make_white_desk_distractor_negative(desk, tex, rng)
        self.assertEqual(distractor.shape, desk.shape)
        self.assertGreater(float(np.abs(distractor.astype(np.int16) - desk.astype(np.int16)).mean()), 1.0)

        # Verify v2.2.3 small-scale & narrow-receipt aspect_jitter support
        sm_out, sm_mk = aug_hc.composite_on_background(
            fg, msk, bg, random.Random(7), scale_range=(0.20, 0.28), aspect_jitter=0.30, is_scene_bg=True
        )
        self.assertEqual(sm_out.shape, fg.shape)
        sm_area = float((sm_mk > 127).mean())
        self.assertGreater(sm_area, 0.01)
        self.assertLess(sm_area, 0.20)

    def test_neg_weight_scales_negative_only(self) -> None:
        bce_none = nn.BCEWithLogitsLoss(reduction="none")
        torch.manual_seed(3)
        logits_pos = torch.randn(2, 1, 16, 16)
        ym_pos = torch.ones(2, 1, 16, 16)
        yd_pos = torch.ones(2, 1)
        self.assertAlmostEqual(
            float(trainer.compute_seg_loss(logits_pos, ym_pos, yd_pos, bce_none, neg_weight=0.5).item()),
            float(trainer.compute_seg_loss(logits_pos, ym_pos, yd_pos, bce_none, neg_weight=1.0).item()),
            places=6,
        )
        ym_neg = torch.zeros(2, 1, 16, 16)
        yd_neg = torch.zeros(2, 1)
        l_full = float(trainer.compute_seg_loss(logits_pos, ym_neg, yd_neg, bce_none, neg_weight=1.0).item())
        l_half = float(trainer.compute_seg_loss(logits_pos, ym_neg, yd_neg, bce_none, neg_weight=0.5).item())
        self.assertAlmostEqual(l_half, 0.5 * l_full, places=5)

    def test_selection_score_penalizes_bimodal_zeros(self) -> None:
        balanced = trainer.compute_selection_score(mean_iou=0.955, p10_iou=0.89, miss50_rate=0.0, neg_fp=0.0)
        bimodal = trainer.compute_selection_score(mean_iou=0.970, p10_iou=0.00, miss50_rate=0.14, neg_fp=0.0)
        self.assertGreater(balanced, bimodal)

    def test_compute_kd_loss_resizes_and_backprops(self) -> None:
        torch.manual_seed(11)
        student_logits = torch.randn(2, 1, 256, 256, requires_grad=True)
        teacher_probs = torch.sigmoid(torch.randn(2, 1, 512, 512))
        loss = trainer.compute_kd_loss(student_logits, teacher_probs)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertTrue(torch.isfinite(student_logits.grad).all().item())
        self.assertGreater(float(student_logits.grad.abs().max().item()), 0.0)

    def test_cord_roi_parser_filters_invalid_and_scales(self) -> None:
        gt_valid = json.dumps({
            "meta": {"image_size": {"width": 1000, "height": 1500}},
            "roi": {"x1": 150, "y1": 100, "x2": 850, "y2": 100, "x3": 850, "y3": 1350, "x4": 150, "y4": 1350},
        })
        pts, af = cord_fetch.parse_roi_quad(gt_valid, 500, 750)
        self.assertIsNotNone(pts)
        self.assertAlmostEqual(float(af), 0.70 * (1250 / 1500), places=2)
        self.assertAlmostEqual(float(pts[0, 0]), 75.0, places=1)

        gt_empty = json.dumps({"meta": {"image_size": {"width": 1000, "height": 1000}}, "roi": {}})
        self.assertEqual(cord_fetch.parse_roi_quad(gt_empty, 500, 500), (None, "empty_roi"))

        gt_full = json.dumps({
            "meta": {"image_size": {"width": 1000, "height": 1000}},
            "roi": {"x1": 0, "y1": 0, "x2": 999, "y2": 0, "x3": 999, "y3": 999, "x4": 0, "y4": 999},
        })
        self.assertEqual(cord_fetch.parse_roi_quad(gt_full, 500, 500), (None, "full_like"))

    def test_denylist_and_uvdoc_manifest_integrity(self) -> None:
        dl = json.loads((REPO_ROOT / "tools" / "v22_denylist.json").read_text(encoding="utf-8"))
        excl_b = {b.lower() for b in dl.get("excluded_buckets", [])}
        for must_excl in (
            "distractor_pack_640",
            "commercial_data_640/synth_curved_spread",
            "commercial_data_640/synth_dark_cover",
            "commercial_data_640/synth_white_desk_pos",
        ):
            self.assertIn(must_excl, excl_b)

        mf = json.loads((REPO_ROOT / "tools" / "uvdoc_ccby_clean_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(mf.get("license"), "CC-BY-4.0")
        items = mf.get("items", [])
        self.assertEqual(len(items), 2565)
        self.assertEqual(len({it[0] for it in items}), 2565)
        self.assertEqual(len({it[1] for it in items}), 2565)
        self.assertEqual(len({it[2] for it in items}), 2565)

    def test_inject_photo_page_content_invariants(self) -> None:
        img = np.full((240, 200, 3), 230, dtype=np.uint8)
        msk = np.zeros((240, 200), dtype=np.uint8)
        msk[30:210, 25:175] = 255
        photo = np.zeros((160, 160, 3), dtype=np.uint8)
        photo[:, :, 0] = 40
        photo[:, :, 1] = 120
        photo[:, :, 2] = 200
        out1 = aug_hc.inject_photo_page_content(img, msk, photo, random.Random(17))
        out2 = aug_hc.inject_photo_page_content(img, msk, photo, random.Random(17))
        self.assertEqual(out1.shape, img.shape)
        self.assertEqual(out1.dtype, np.uint8)
        np.testing.assert_array_equal(out1, out2)
        eroded = np.zeros_like(msk)
        import cv2 as _cv2
        eroded = _cv2.erode((msk > 127).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
        np.testing.assert_array_equal(out1[eroded == 0], img[eroded == 0])
        diff_inside = float(np.abs(out1[eroded > 0].astype(np.float32) - img[eroded > 0].astype(np.float32)).mean())
        self.assertGreater(diff_inside, 15.0)

    def test_abo_hard_neg_filter_and_scene_bg_isolation(self) -> None:
        def mk(ptype: str, name: str, img_id: str = "abc123"):
            return {"main_image_id": img_id, "product_type": [{"value": ptype}], "item_name": [{"value": name}]}

        for pt, nm in [
            ("SOCKS", "Cotton Crew Ankle Socks"),
            ("SHOES", "Running Sneaker Blue"),
            ("HEADPHONES", "Wireless Over-Ear Headphones"),
            ("DRINKING_CUP", "Ceramic Coffee Mug"),
        ]:
            ok, reason = abo_fetch.is_clean_abo_listing(mk(pt, nm))
            self.assertTrue(ok, f"Expected accept for {(pt, nm)}, got {reason}")

        for pt, nm in [
            ("BOOK", "Hardcover Novel"),
            ("WALL_ART", "Minimalist Abstract Canvas"),
            ("OFFICE_PRODUCTS", "Spiral Notebook"),
            ("SHOES", "Shoe Box Packaging"),
            ("HAT", "Canvas Poster Art Print"),
            ("PILLOW", "Decorative Photo Frame Pillow"),
            ("CELLULAR_PHONE_CASE", "Leather Folio Wallet Case for iPhone"),
            ("HEADPHONES", "Wireless Headphones (Renewed)"),
        ]:
            ok, _ = abo_fetch.is_clean_abo_listing(mk(pt, nm))
            self.assertFalse(ok, f"Expected reject for {(pt, nm)}")

        blank = np.full((200, 200, 3), 255, dtype=np.uint8)
        blank[95:105, 60:140] = 30  # small logo
        self.assertEqual(abo_fetch.is_clean_abo_image(blank), (False, "too_blank_placeholder"))

        renewed = np.full((200, 200, 3), 180, dtype=np.uint8)
        renewed[165:195, 20:180] = (140, 150, 20)  # BGR teal banner
        self.assertEqual(abo_fetch.is_clean_abo_image(renewed), (False, "renewed_teal_banner"))

        clean_obj = np.full((200, 200, 3), 255, dtype=np.uint8)
        clean_obj[40:170, 50:150] = (90, 110, 150)
        self.assertEqual(abo_fetch.is_clean_abo_image(clean_obj), (True, "ok"))

        self.assertNotIn("abo_obj", trainer.SCENE_BG_TAGS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
