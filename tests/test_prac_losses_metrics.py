"""Milestone 2 verification tests for PRAC-2.5D v3.2.6 losses, metrics, and post-processing."""

from pathlib import Path
import unittest

import numpy as np
import torch

from data.preprocessing import load_config
from models import build_stage2_model_from_config
from training.prac_losses import (
    Flat3ClassLoss,
    HierarchicalSDFLoss,
    Stage1UnionLoss,
    build_prac_loss_from_config,
    focal_tversky,
    masked_mean,
    soft_dice_loss,
)
from training.prac_metrics import (
    aggregate_prac_cohort_metrics,
    apply_postprocessing,
    compute_lesion_detection_metrics,
    compute_max_3d_diameter_mm,
    compute_nsd_mm,
    compute_paired_wilcoxon,
    compute_prac_patient_metrics,
    compute_tcia_fp_metrics,
)


CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


class TestPRACLosses(unittest.TestCase):
    """Tests for float32 broadcast-safe Stage-1 and Stage-2 losses."""

    def test_loss_primitives_precision_and_zero_mask_safety(self) -> None:
        x = torch.tensor([[[[[1.0, 3.0], [5.0, 7.0]]]]], dtype=torch.float16)
        mask = torch.tensor([[[[[True, False], [True, False]]]]])
        mm = masked_mean(x, mask)
        self.assertEqual(mm.dtype, torch.float32)
        self.assertAlmostEqual(mm.item(), 3.0, places=5)

        # All-zero mask must remain finite (0 / eps = 0)
        mm_zero = masked_mean(x, torch.zeros_like(mask))
        self.assertTrue(torch.isfinite(mm_zero).item())
        self.assertEqual(mm_zero.item(), 0.0)

        # Near-exact prediction must not trigger (-eps)**1.33 -> NaN
        y = torch.ones((1, 2, 1, 8, 8), dtype=torch.float32)
        p = torch.ones((1, 2, 1, 8, 8), dtype=torch.float32, requires_grad=True)
        ft = focal_tversky(p, y, torch.ones((1, 2, 1, 1, 1), dtype=torch.bool))
        self.assertTrue(torch.isfinite(ft).item())
        self.assertAlmostEqual(ft.item(), 0.0, places=6)
        ft.backward()
        self.assertTrue(torch.isfinite(p.grad).all().item())

        sd = soft_dice_loss(
            torch.zeros((1, 2, 1, 8, 8)),
            torch.zeros((1, 2, 1, 8, 8)),
            torch.ones((1, 2, 1, 1, 1), dtype=torch.bool),
        )
        self.assertTrue(torch.isfinite(sd).item())
        self.assertAlmostEqual(sd.item(), 0.0, places=6)

    def test_stage1_union_loss_fp16_and_empty_target(self) -> None:
        loss_fn = Stage1UnionLoss()
        logits = torch.randn(2, 1, 32, 32, dtype=torch.float16, requires_grad=True)
        y_empty = torch.zeros(2, 1, 32, 32)
        loss_empty = loss_fn(logits, y_empty)
        self.assertEqual(loss_empty.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss_empty).item())
        loss_empty.backward()
        self.assertTrue(torch.isfinite(logits.grad).all().item())

        logits2 = torch.randn(2, 1, 32, 32, dtype=torch.float32, requires_grad=True)
        y_pos = torch.zeros(2, 1, 32, 32)
        y_pos[:, :, 8:20, 8:20] = 1.0
        loss_pos = loss_fn(logits2, y_pos)
        self.assertTrue(torch.isfinite(loss_pos).item())
        loss_pos.backward()
        self.assertTrue(torch.isfinite(logits2.grad).all().item())

    def test_flat3class_loss_compositions_fp16_and_valid_z_isolation(self) -> None:
        loss_fn = build_prac_loss_from_config(load_config(CONFIGS_DIR / "m1.yaml"))
        self.assertIsInstance(loss_fn, Flat3ClassLoss)

        B, Z, H, W = 2, 16, 16, 16
        valid_z = torch.ones((B, Z), dtype=torch.bool)
        valid_z[1, :4] = False
        valid_z[1, -4:] = False

        y_bg = torch.zeros((B, Z, H, W), dtype=torch.long)
        y_pan = torch.zeros((B, Z, H, W), dtype=torch.long)
        y_pan[:, 4:12, 4:10, 4:10] = 1
        y_both = y_pan.clone()
        y_both[0, 5:10, 5:8, 5:8] = 2

        for dtype in (torch.float32, torch.float16):
            for name, tgt in (("bg", y_bg), ("pan_only", y_pan), ("both", y_both)):
                logits = torch.randn(B, Z, 3, H, W, dtype=dtype, requires_grad=True)
                comps = loss_fn.compute_components({"logits": logits}, tgt, valid_z=valid_z)
                self.assertEqual(comps["total"].dtype, torch.float32, msg=name)
                self.assertTrue(torch.isfinite(comps["total"]).item(), msg=name)
                comps["total"].backward()
                self.assertTrue(torch.isfinite(logits.grad).all().item(), msg=name)
                # Masked slices receive exactly zero gradient
                self.assertEqual(logits.grad[1, :4].abs().max().item(), 0.0, msg=name)
                self.assertEqual(logits.grad[1, -4:].abs().max().item(), 0.0, msg=name)

        # Changing logits and putting sentinel label 255 in masked slices must not alter loss
        logits_a = torch.randn(B, Z, 3, H, W)
        logits_b = logits_a.clone()
        logits_b[1, :4] += 100.0
        tgt_a = y_both.clone()
        tgt_b = y_both.clone()
        tgt_b[1, :4] = 255
        self.assertAlmostEqual(
            loss_fn(logits_a, tgt_a, valid_z).item(),
            loss_fn(logits_b, tgt_b, valid_z).item(),
            places=5,
        )

    def test_hierarchical_sdf_loss_all_terms_fp16_mixed_batch_and_valid_z(self) -> None:
        loss_fn = build_prac_loss_from_config(load_config(CONFIGS_DIR / "m4.yaml"))
        self.assertIsInstance(loss_fn, HierarchicalSDFLoss)

        B, Z, H, W = 2, 16, 16, 16
        valid_z = torch.ones((B, Z), dtype=torch.bool)
        valid_z[1, :3] = False
        valid_z[1, -3:] = False

        # Mixed batch: sample 0 has pancreas+tumor, sample 1 has pancreas only
        y_mix = torch.zeros((B, Z, H, W), dtype=torch.long)
        y_mix[:, 4:12, 4:12, 4:12] = 1
        y_mix[0, 6:10, 6:9, 6:9] = 2

        y_bg = torch.zeros((B, Z, H, W), dtype=torch.long)
        y_pan = torch.zeros((B, Z, H, W), dtype=torch.long)
        y_pan[:, 4:12, 4:12, 4:12] = 1

        s_gt = torch.zeros((B, Z, 1, H, W), dtype=torch.float32)
        s_gt[:, 4:12, :, 4:12, 4:12] = 0.5
        y_edge = torch.zeros((B, Z, 1, H, W), dtype=torch.float32)
        y_edge[0, 6:10, :, 6, 6:9] = 1.0

        for dtype in (torch.float32, torch.float16):
            for name, tgt, edge in (
                ("bg", y_bg, torch.zeros_like(y_edge)),
                ("pan_only", y_pan, torch.zeros_like(y_edge)),
                ("mixed", y_mix, y_edge),
            ):
                lu = torch.randn(B, Z, 1, H, W, dtype=dtype, requires_grad=True)
                lc = torch.randn(B, Z, 1, H, W, dtype=dtype, requires_grad=True)
                sh = torch.tanh(torch.randn(B, Z, 1, H, W, dtype=dtype)).detach().requires_grad_(True)
                le = torch.randn(B, Z, 1, H, W, dtype=dtype, requires_grad=True)
                outs = {
                    "logit_union": lu,
                    "p_union": torch.sigmoid(lu),
                    "S_hat": sh,
                    "logit_cond": lc,
                    "p_cond": torch.sigmoid(lc),
                    "logit_edge": le,
                }
                comps = loss_fn.compute_components(outs, tgt, s_gt, edge, valid_z=valid_z)
                for k, v in comps.items():
                    self.assertEqual(v.dtype, torch.float32, msg=f"{name}.{k}")
                    self.assertTrue(torch.isfinite(v).item(), msg=f"{name}.{k}")
                comps["total"].backward()
                for t in (lu, lc, sh, le):
                    self.assertTrue(torch.isfinite(t.grad).all().item(), msg=name)
                    self.assertEqual(t.grad[1, :3].abs().max().item(), 0.0, msg=name)
                    self.assertEqual(t.grad[1, -3:].abs().max().item(), 0.0, msg=name)

    def test_m4_model_and_hierarchical_loss_backward_integration(self) -> None:
        torch.manual_seed(42)
        cfg = load_config(CONFIGS_DIR / "m4.yaml")
        model = build_stage2_model_from_config(cfg)
        loss_fn = build_prac_loss_from_config(cfg)
        x = torch.randn(2, 16, 4, 32, 32)
        dz = torch.tensor([[2.5], [2.5]])
        valid_z = torch.ones((2, 16), dtype=torch.bool)
        valid_z[1, :2] = False
        y = torch.zeros((2, 16, 32, 32), dtype=torch.long)
        y[:, 4:12, 8:24, 8:24] = 1
        y[0, 6:10, 12:18, 12:18] = 2
        s_gt = torch.zeros((2, 16, 1, 32, 32))
        y_edge = torch.zeros((2, 16, 1, 32, 32))
        y_edge[0, 6:10, :, 12, 12:18] = 1.0

        outs = model(x, dz=dz, valid_z=valid_z)
        loss = loss_fn(outs, y, s_gt, y_edge, valid_z=valid_z)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all().item())


class TestPRACMetricsAndPostProcessing(unittest.TestCase):
    """Tests for Section 7 evaluation metrics, Wilcoxon test, and PP0/PP1/PP2."""

    def test_nsd_2mm_exact_within_and_outside_tolerance(self) -> None:
        gt = np.zeros((20, 20, 10), dtype=bool)
        gt[5:15, 5:15, 2:8] = True
        spacing = (1.0, 1.0, 2.5)

        self.assertAlmostEqual(compute_nsd_mm(gt, gt, spacing=spacing, tolerance_mm=2.0), 1.0)

        # Shift by 1 voxel in X (1.0 mm <= 2.0 mm): all surface shifts <= 2.0 mm
        pred_1mm = np.zeros_like(gt)
        pred_1mm[6:16, 5:15, 2:8] = True
        self.assertAlmostEqual(
            compute_nsd_mm(pred_1mm, gt, spacing=spacing, tolerance_mm=2.0), 1.0
        )

        # Disjoint mask shifted far away (> 2 mm) -> 0.0
        pred_far = np.zeros((30, 30, 10), dtype=bool)
        pred_far[20:28, 20:28, 2:8] = True
        gt_far = np.zeros((30, 30, 10), dtype=bool)
        gt_far[2:10, 2:10, 2:8] = True
        self.assertAlmostEqual(
            compute_nsd_mm(pred_far, gt_far, spacing=spacing, tolerance_mm=2.0), 0.0
        )

        # One empty, one non-empty -> 0.0; both empty -> 1.0
        self.assertAlmostEqual(compute_nsd_mm(np.zeros_like(gt), gt, spacing=spacing), 0.0)
        self.assertAlmostEqual(
            compute_nsd_mm(np.zeros_like(gt), np.zeros_like(gt), spacing=spacing), 1.0
        )

    def test_max_3d_diameter_mm_regular_convex_hull_and_coplanar_fallback(self) -> None:
        spacing = (0.8, 0.8, 2.5)
        mask = np.zeros((16, 16, 8), dtype=bool)
        mask[2:7, 3:9, 1:4] = True  # spans dx*4=3.2, dy*5=4.0, dz*2=5.0
        expected = float(np.sqrt((4 * 0.8) ** 2 + (5 * 0.8) ** 2 + (2 * 2.5) ** 2))
        self.assertAlmostEqual(
            compute_max_3d_diameter_mm(mask, spacing=spacing), expected, places=5
        )

        # Single voxel -> 0.0
        single = np.zeros((8, 8, 4), dtype=bool)
        single[3, 3, 2] = True
        self.assertAlmostEqual(compute_max_3d_diameter_mm(single, spacing=spacing), 0.0)

        # > 2000 boundary voxels (ConvexHull path)
        big = np.zeros((60, 60, 20), dtype=bool)
        big[5:45, 5:45, 2:15] = True  # spans (39*0.8, 39*0.8, 12*2.5)
        expected_big = float(np.sqrt((39 * 0.8) ** 2 + (39 * 0.8) ** 2 + (12 * 2.5) ** 2))
        self.assertAlmostEqual(
            compute_max_3d_diameter_mm(big, spacing=spacing), expected_big, places=4
        )

        # Coplanar single-slice > 2000 voxels (QhullError -> chunked exact fallback)
        coplanar = np.zeros((60, 60, 3), dtype=bool)
        coplanar[5:55, 5:55, 1] = True  # 2500 boundary voxels all on z=1
        expected_cop = float(np.sqrt((49 * 0.8) ** 2 + (49 * 0.8) ** 2))
        self.assertAlmostEqual(
            compute_max_3d_diameter_mm(coplanar, spacing=spacing), expected_cop, places=4
        )

    def test_lesion_detection_26cc_and_exact_bipartite_matching(self) -> None:
        spacing = (1.0, 1.0, 2.0)

        # 26-connectivity: diagonally touching voxels are 1 lesion, not 2
        gt_diag = np.zeros((10, 10, 10), dtype=bool)
        gt_diag[2, 2, 2] = True
        gt_diag[3, 3, 3] = True
        res_diag = compute_lesion_detection_metrics(gt_diag, gt_diag, spacing=spacing)
        self.assertEqual(res_diag["lesion_gt_count"], 1)
        self.assertEqual(res_diag["lesion_tp"], 1)
        self.assertEqual(res_diag["lesion_f1"], 1.0)

        # Non-greedy bipartite matching:
        # G0 at x=0..3 (IoU with P0 = 0.5, IoU with P1 = 0.2), G1 at x=12 (d_mm to P0 = 10 <= 15, to P1 > 15)
        gt = np.zeros((30, 10, 4), dtype=bool)
        pred = np.zeros((30, 10, 4), dtype=bool)
        gt[0:4, 2:4, 1] = True       # G0 (centroid x=1.5)
        gt[12:14, 2:4, 1] = True     # G1 (centroid x=12.5)
        pred[2:6, 2:4, 1] = True     # P0 (overlaps G0 IoU=1/3, dist to G1 = 9.0 <= 15)
        pred[0:2, 5:7, 1] = True     # P1 (adjacent to G0: centroid (0.5, 5.5) -> d to G0 = 3.16 <= 15, to G1 > 12)
        # Wait: let's isolate G1 exclusively to P0 via d_mm <= 15, while P1 is only eligible for G0
        gt.fill(False)
        pred.fill(False)
        gt[2:6, 2:6, 1] = True       # G0 centroid (3.5, 3.5, 1)
        gt[20:22, 2:6, 1] = True     # G1 centroid (20.5, 3.5, 1)
        pred[6:10, 2:6, 1] = True    # P0 centroid (7.5, 3.5, 1): d(G0,P0)=4.0<=15, d(G1,P0)=13.0<=15
        pred[0:2, 2:6, 1] = True     # P1 centroid (0.5, 3.5, 1): d(G0,P1)=3.0<=15, d(G1,P1)=20.0>15
        res = compute_lesion_detection_metrics(pred, gt, spacing=spacing)
        self.assertEqual(res["lesion_tp"], 2)
        self.assertEqual(res["lesion_fp"], 0)
        self.assertEqual(res["lesion_fn"], 0)
        self.assertAlmostEqual(res["lesion_sensitivity"], 1.0)
        self.assertAlmostEqual(res["lesion_precision"], 1.0)

        # Ineligible far component
        pred_far = np.zeros((40, 10, 4), dtype=bool)
        gt_far = np.zeros((40, 10, 4), dtype=bool)
        gt_far[2:5, 2:5, 1] = True
        pred_far[30:33, 2:5, 1] = True
        res_far = compute_lesion_detection_metrics(pred_far, gt_far, spacing=spacing)
        self.assertEqual(res_far["lesion_tp"], 0)
        self.assertEqual(res_far["lesion_fp"], 1)
        self.assertEqual(res_far["lesion_fn"], 1)
        self.assertAlmostEqual(res_far["lesion_sensitivity"], 0.0)
        self.assertAlmostEqual(res_far["lesion_precision"], 0.0)

    def test_postprocessing_pp0_pp1_pp2_and_halo_gating(self) -> None:
        spacing = (1.0, 1.0, 2.0)  # 2.0 mm^3 per voxel
        pred = np.zeros((30, 30, 10), dtype=np.uint8)
        # Largest pancreas union CC
        pred[5:15, 5:15, 2:8] = 1
        # Tiny tumor inside pancreas (4 voxels = 8 mm^3 < 50 mm^3)
        pred[8:10, 8:10, 4] = 2
        # Large tumor disconnected by 1 bg voxel (2.0 mm <= 2 mm halo) outside pancreas union (30 voxels = 60 mm^3)
        pred[16, 5:15, 3:6] = 2
        # Distant FP union+tumor island (> 2 mm away)
        pred[25:28, 25:28, 2:4] = 1
        pred[26, 26, 3] = 2

        pp0 = apply_postprocessing(pred, spacing=spacing, mode="pp0")
        self.assertEqual(int((pp0[25:28, 25:28, 2:4] > 0).sum()), 0)  # distant island removed
        self.assertTrue(np.all(pp0[8:10, 8:10, 4] == 2))  # PP0 keeps tiny tumor
        self.assertTrue(np.all(pp0[16, 5:15, 3:6] == 2))  # PP0 keeps <=2mm halo tumor

        pp1 = apply_postprocessing(pred, spacing=spacing, mode="pp1")
        # Dropped tiny tumor inside pancreas reverts to class 1 (no hole!), not 0
        self.assertTrue(np.all(pp1[8:10, 8:10, 4] == 1))
        # Large 60 mm^3 tumor kept
        self.assertTrue(np.all(pp1[16, 5:15, 3:6] == 2))

        # PP2 with V_min=100 drops the 60 mm^3 exterior halo tumor back to 0
        pp2 = apply_postprocessing(pred, spacing=spacing, mode="pp2", v_min_mm3=100.0)
        self.assertTrue(np.all(pp2[16, 5:15, 3:6] == 0))

        with self.assertRaises(ValueError):
            apply_postprocessing(pred, spacing=spacing, mode="pp2")

    def test_cohort_aggregation_subgroups_wilcoxon_and_tcia(self) -> None:
        spacing = (1.0, 1.0, 2.0)

        # Patient 0: Small tumor (< 0.05 vol ratio AND < 2.0 cm diam)
        gt0 = np.zeros((30, 30, 12), dtype=np.uint8)
        gt0[5:25, 5:25, 2:10] = 1  # union ~ 3200 voxels
        gt0[12:14, 12:14, 5:7] = 2  # tumor = 8 voxels -> ratio 0.0025 < 0.05, diam ~ 2.45 mm < 20 mm
        pred0 = gt0.copy()

        # Patient 1: Large tumor (>= 0.05 vol ratio AND >= 2.0 cm diam)
        gt1 = np.zeros((40, 40, 20), dtype=np.uint8)
        gt1[5:35, 5:35, 2:18] = 1
        gt1[10:32, 10:20, 4:10] = 2  # X span 21 mm >= 20 mm, ratio >> 0.05
        pred1 = gt1.copy()
        pred1[10:20, 10:20, 4:10] = 1  # partial miss

        # Patient 2: Tumor-free healthy control with small FP tumor
        gt2 = np.zeros((20, 20, 10), dtype=np.uint8)
        gt2[4:16, 4:16, 2:8] = 1
        pred2 = gt2.copy()
        pred2[6:8, 6:8, 4] = 2  # 4 voxels * 2 mm^3 = 8 mm^3 = 0.008 mL

        m0 = compute_prac_patient_metrics(pred0, gt0, spacing=spacing)
        m1 = compute_prac_patient_metrics(pred1, gt1, spacing=spacing)
        m2 = compute_prac_patient_metrics(pred2, gt2, spacing=spacing)

        self.assertTrue(m0["is_small_tumor_ratio_lt_005"])
        self.assertTrue(m0["is_small_tumor_diam_lt_2cm"])
        self.assertFalse(m1["is_small_tumor_ratio_lt_005"])
        self.assertFalse(m1["is_small_tumor_diam_lt_2cm"])

        agg = aggregate_prac_cohort_metrics([m0, m1, m2])
        self.assertEqual(agg["num_patients_evaluated"], 3)
        self.assertEqual(agg["num_tumor_positive"], 2)
        self.assertEqual(agg["num_tumor_negative"], 1)
        self.assertEqual(agg["small_tumor_ratio_lt_005"]["dice"]["count"], 1)
        self.assertEqual(agg["small_tumor_diam_lt_2cm"]["dice"]["count"], 1)
        self.assertAlmostEqual(agg["small_tumor_ratio_lt_005"]["dice"]["median"], 1.0)
        self.assertIn("median", agg["tumor_3d"]["dice"])
        self.assertIn("std", agg["tumor_3d"]["dice"])
        self.assertEqual(agg["lesion_level"]["tp"], 2)
        self.assertEqual(agg["lesion_level"]["fp"], 1)
        self.assertAlmostEqual(agg["lesion_level"]["sensitivity"], 1.0)
        self.assertAlmostEqual(agg["lesion_level"]["precision"], 2.0 / 3.0)

        tcia = compute_tcia_fp_metrics([m2])
        self.assertEqual(tcia["num_scans"], 1)
        self.assertEqual(tcia["scans_with_fp"], 1)
        self.assertAlmostEqual(tcia["pct_scans_with_fp"], 100.0)
        self.assertAlmostEqual(tcia["mean_fp_tumor_vol_ml"], 0.008)

        # Wilcoxon signed-rank test: identical vs significantly improved
        w_eq = compute_paired_wilcoxon([0.5, 0.6, 0.7], [0.5, 0.6, 0.7])
        self.assertEqual(w_eq["statistic"], 0.0)
        self.assertEqual(w_eq["p_value"], 1.0)
        self.assertFalse(w_eq["significant_005"])

        a = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
        b = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
        w_sig = compute_paired_wilcoxon(a, b)
        self.assertTrue(w_sig["significant_005"])
        self.assertLess(w_sig["p_value"], 0.05)


if __name__ == "__main__":
    unittest.main()
