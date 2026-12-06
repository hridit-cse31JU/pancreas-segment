"""Milestone 3 tests for PRAC-2.5D RAS+ preprocessing, native reconstruction, SDF, and dataset."""

from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader

from data.prac_dataset import (
    PRACSlabBatchSampler,
    PRACStage2SlabDataset,
    create_stage2_train_dataloader,
    prac_stage2_collate_fn,
    select_training_slab_and_tile,
)
from data.prac_preprocessing import (
    build_hu_windows,
    build_xy_tile_grid,
    compute_delta_hu,
    compute_halo_sizes,
    compute_online_3d_sdf_and_edge,
    extract_z_slab_with_valid_mask,
    get_z_slab_plan,
    load_cached_mask,
    load_cached_patient,
    prepare_patient_cache,
    reconstruct_to_native_grid,
    reorient_and_resample_patient,
)
from data.preprocessing import load_config
from data.splitting import create_kfold_splits, create_patient_splits, discover_labelled_patients


CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


class TestPRACPreprocessingAndReconstruction(unittest.TestCase):
    """Verify RAS+ orientation, (Z,Y,X) order, resampling, and native-grid reconstruction."""

    def test_lps_oblique_resampling_and_native_grid_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Non-RAS (LPS + mild oblique) original volume with asymmetric blob
            orig_affine = np.array(
                [
                    [-0.75, 0.04, 0.0, 120.0],
                    [0.04, -0.75, 0.08, 130.0],
                    [0.0, 0.08, 2.5, -40.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            orig_shape = (64, 64, 14)
            ct = np.full(orig_shape, -100.0, dtype=np.float32)
            mask = np.zeros(orig_shape, dtype=np.uint8)
            # Place pancreas + eccentric tumor
            mask[20:44, 18:40, 4:10] = 1
            mask[24:32, 22:30, 6:8] = 2
            ct[mask == 1] = 85.0
            ct[mask == 2] = 35.0

            img_path = root / "pat_img.nii.gz"
            lbl_path = root / "pat_lbl.nii.gz"
            nib.save(nib.Nifti1Image(ct, orig_affine), str(img_path))
            nib.save(nib.Nifti1Image(mask, orig_affine), str(lbl_path))

            ct_zyx, mask_zyx, meta = reorient_and_resample_patient(
                img_path, lbl_path, patient_id="pat_001"
            )
            self.assertEqual(ct_zyx.dtype, np.float16)
            self.assertEqual(mask_zyx.dtype, np.uint8)
            self.assertGreaterEqual(float(ct_zyx.min()), -150.0)
            self.assertLessEqual(float(ct_zyx.max()), 300.0)
            self.assertTrue(set(np.unique(mask_zyx).tolist()).issubset({0, 1, 2}))

            # Network axis 0 is Z (D=14 preserved because native dz ~ 2.5mm is in [1, 5])
            self.assertEqual(ct_zyx.shape[0], 14)
            self.assertAlmostEqual(meta["res_zooms"][0], 0.80, places=4)
            self.assertAlmostEqual(meta["res_zooms"][1], 0.80, places=4)
            self.assertAlmostEqual(meta["res_zooms"][2], meta["can_zooms"][2], places=4)
            for key in (
                "orig_shape",
                "orig_affine",
                "can_shape",
                "can_affine",
                "can_zooms",
                "res_shape",
                "res_affine",
                "res_zooms",
            ):
                self.assertIn(key, meta)

            # Reconstruct discrete mask & continuous probability map back to native grid
            inv_mask_nii = reconstruct_to_native_grid(
                mask_zyx, meta, is_probability=False
            )
            self.assertEqual(inv_mask_nii.shape, orig_shape)
            self.assertTrue(np.allclose(inv_mask_nii.affine, orig_affine))
            inv_mask = np.asarray(inv_mask_nii.dataobj)
            dice_pan = (
                2.0
                * np.sum((inv_mask == 1) & (mask == 1))
                / (np.sum(inv_mask == 1) + np.sum(mask == 1))
            )
            dice_tum = (
                2.0
                * np.sum((inv_mask == 2) & (mask == 2))
                / (np.sum(inv_mask == 2) + np.sum(mask == 2))
            )
            self.assertGreater(dice_pan, 0.94)
            self.assertGreater(dice_tum, 0.90)

            prob_zyx = (mask_zyx == 2).astype(np.float32)
            inv_prob_nii = reconstruct_to_native_grid(
                prob_zyx, meta, is_probability=True
            )
            self.assertEqual(inv_prob_nii.shape, orig_shape)
            inv_prob = np.asarray(inv_prob_nii.dataobj)
            self.assertGreater(float(inv_prob[mask == 2].mean()), 0.80)

    def test_outlier_dz_resampled_to_25mm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dz_val in (0.5, 6.0):
                aff = np.diag([1.0, 1.0, dz_val, 1.0])
                vol = np.zeros((32, 32, 10), dtype=np.float32)
                img_p = root / f"img_{dz_val}.nii.gz"
                nib.save(nib.Nifti1Image(vol, aff), str(img_p))
                ct_zyx, _, meta = reorient_and_resample_patient(img_p)
                self.assertAlmostEqual(meta["res_zooms"][2], 2.5, places=4)
                expected_d = max(1, int(round(10 * dz_val / 2.5)))
                self.assertEqual(ct_zyx.shape[0], expected_d)

    def test_npz_cache_and_legacy_npy_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "data"
            cache_dir = root / "cache"
            (data_root / "imagesTr").mkdir(parents=True)
            (data_root / "labelsTr").mkdir(parents=True)
            aff = np.diag([0.8, 0.8, 2.5, 1.0])

            vol = np.full((24, 24, 6), 40.0, dtype=np.float32)
            msk = np.zeros((24, 24, 6), dtype=np.uint8)
            msk[6:16, 6:16, 1:5] = 1
            nib.save(nib.Nifti1Image(vol, aff), str(data_root / "imagesTr" / "p_masked.nii.gz"))
            nib.save(nib.Nifti1Image(msk, aff), str(data_root / "labelsTr" / "p_masked.nii.gz"))
            nib.save(nib.Nifti1Image(vol, aff), str(data_root / "imagesTr" / "p_unmasked.nii.gz"))

            records = [
                {
                    "patient_id": "p_masked",
                    "image_relpath": "imagesTr/p_masked.nii.gz",
                    "mask_relpath": "labelsTr/p_masked.nii.gz",
                },
                {
                    "patient_id": "p_unmasked",
                    "image_relpath": "imagesTr/p_unmasked.nii.gz",
                    "mask_relpath": None,
                },
            ]
            manifest = prepare_patient_cache(records, data_root, cache_dir, overwrite=True)
            self.assertEqual(len(manifest), 2)
            self.assertTrue((cache_dir / "cache_manifest.json").is_file())
            self.assertTrue((cache_dir / "p_masked.npz").is_file())
            self.assertTrue((cache_dir / "p_unmasked.npz").is_file())
            self.assertFalse((cache_dir / "p_masked_ct.npy").exists())
            self.assertFalse((cache_dir / "p_masked_mask.npy").exists())

            with np.load(cache_dir / "p_unmasked.npz") as data:
                self.assertEqual(set(data.files), {"ct"})

            ct_m, mask_m, meta_m = load_cached_patient(cache_dir, "p_masked", load_mask=True)
            self.assertEqual(ct_m.dtype, np.float16)
            self.assertIsNotNone(mask_m)
            self.assertEqual(mask_m.dtype, np.uint8)
            self.assertEqual(meta_m["patient_id"], "p_masked")
            self.assertTrue(np.array_equal(load_cached_mask(cache_dir, "p_masked"), mask_m))

            ct_nomask, mask_none, _ = load_cached_patient(cache_dir, "p_masked", load_mask=False)
            self.assertIsNone(mask_none)
            self.assertTrue(np.array_equal(ct_nomask, ct_m))

            ct_u, mask_u, _ = load_cached_patient(cache_dir, "p_unmasked", load_mask=True)
            self.assertIsNone(mask_u)
            self.assertEqual(ct_u.dtype, np.float16)

            # Skip recomputation when overwrite=False
            manifest_cached = prepare_patient_cache(records, data_root, cache_dir, overwrite=False)
            self.assertEqual(len(manifest_cached), 2)

            # Legacy _ct.npy / _mask.npy fallback
            legacy_dir = root / "legacy_cache"
            legacy_dir.mkdir()
            np.save(legacy_dir / "leg_001_ct.npy", ct_m)
            np.save(legacy_dir / "leg_001_mask.npy", mask_m)
            with (legacy_dir / "leg_001_meta.json").open("w", encoding="utf-8") as f:
                import json
                json.dump(meta_m, f)

            ct_leg, mask_leg, meta_leg = load_cached_patient(legacy_dir, "leg_001", load_mask=True)
            self.assertTrue(np.array_equal(ct_leg, ct_m))
            self.assertTrue(np.array_equal(mask_leg, mask_m))
            self.assertEqual(meta_leg["patient_id"], "p_masked")
            self.assertTrue(np.array_equal(load_cached_mask(legacy_dir, "leg_001"), mask_m))

            _, mask_leg_off, _ = load_cached_patient(legacy_dir, "leg_001", load_mask=False)
            self.assertIsNone(mask_leg_off)

    def test_hu_windows_raw_shift_and_safe_delta_hu(self) -> None:
        # Raw HU shift at window boundary (-125 + 10 = -115 > -120) vs post-norm shift
        raw = np.array([[-150.0, -125.0, 0.0, 120.0, 300.0]], dtype=np.float32)
        w_unshifted = build_hu_windows(raw, delta_hu=0.0)
        self.assertEqual(w_unshifted.shape, (3, 1, 5))
        self.assertAlmostEqual(float(w_unshifted[0, 0, 1]), 0.0, places=6)  # -125 clipped to -120

        w_shifted = build_hu_windows(raw, delta_hu=10.0)
        # -125 + 10 = -115 -> (-115 - (-120)) / 360 = 5 / 360
        self.assertAlmostEqual(float(w_shifted[0, 0, 1]), 5.0 / 360.0, places=6)
        self.assertAlmostEqual(float(w_shifted[2, 0, 3]), 1.0, places=6)  # 130 clipped at 120

        # Empty / insufficient Omega (< 50 voxels) -> fallback (85.0, 25.0)
        hu_vol = np.full((8, 16, 16), 60.0, dtype=np.float32)
        p_small = np.zeros_like(hu_vol)
        p_small[0, :5, :5] = 0.9  # 25 voxels < 50
        dhu_fb, mu_fb, sig_fb, n_fb = compute_delta_hu(hu_vol, p_small)
        self.assertEqual(n_fb, 25)
        self.assertEqual(mu_fb, 85.0)
        self.assertEqual(sig_fb, 25.0)
        self.assertTrue(np.all(np.isfinite(dhu_fb)))
        self.assertTrue(np.all((dhu_fb >= -1.0) & (dhu_fb <= 1.0)))

        # Sufficient Omega (>= 50 voxels)
        p_large = np.zeros_like(hu_vol)
        p_large[2:6, 2:14, 2:14] = 0.9  # 4*12*12 = 576 voxels
        hu_vol[2:6, 2:14, 2:14] = 95.0
        dhu_ok, mu_ok, sig_ok, n_ok = compute_delta_hu(hu_vol, p_large)
        self.assertEqual(n_ok, 576)
        self.assertGreater(mu_ok, 85.0)
        self.assertGreaterEqual(sig_ok, 5.0)
        self.assertTrue(np.all((dhu_ok >= -1.0) & (dhu_ok <= 1.0)))


class TestPRACSlabsTilesAndOnlineSDF(unittest.TestCase):
    """Verify Case A/B/C slabs, XY tiling, 3D halo SDF, and Y_edge."""

    def test_z_slab_cases_a_b_c_and_xy_tiling(self) -> None:
        # Case A: L_act = 25 >= 16 (z_start=10, z_end=34, D=60)
        plan_a = get_z_slab_plan(10, 34, depth_d=60)
        self.assertEqual(plan_a["case"], "A")
        self.assertEqual(plan_a["train_starts"], list(range(10, 20)))  # [10..19]
        self.assertEqual(plan_a["infer_starts"], [10, 18, 19])  # appends uncovered tail 19

        # Case B: L_act = 8 < 16, D = 30 >= 16 -> 16 real slices, zero padding
        plan_b = get_z_slab_plan(10, 17, depth_d=30)
        self.assertEqual(plan_b["case"], "B")
        self.assertEqual(len(plan_b["train_starts"]), 1)
        s_b = plan_b["train_starts"][0]
        self.assertLessEqual(s_b, 10)
        self.assertGreaterEqual(s_b + 15, 17)
        slab_b, vz_b = extract_z_slab_with_valid_mask(np.ones((30, 8, 8)), s_b)
        self.assertEqual(slab_b.shape, (16, 8, 8))
        self.assertTrue(np.all(vz_b))

        # Case C: D = 10 < 16 -> symmetric Z zero-padding + valid_z mask
        plan_c = get_z_slab_plan(2, 7, depth_d=10)
        self.assertEqual(plan_c["case"], "C")
        vol_c = np.arange(1, 11, dtype=np.float32)[:, None, None] * np.ones((10, 4, 4))
        slab_c, vz_c = extract_z_slab_with_valid_mask(vol_c, plan_c["train_starts"][0])
        self.assertEqual(int(vz_c.sum()), 10)
        self.assertFalse(np.any(vz_c[:3]))
        self.assertFalse(np.any(vz_c[13:]))
        self.assertEqual(float(slab_c[0].max()), 0.0)
        self.assertEqual(float(slab_c[3, 0, 0]), 1.0)
        self.assertEqual(float(slab_c[12, 0, 0]), 10.0)

        # XY tiling: single tile vs multi-tile + 192-span floor edge case
        tiles_small, _ = build_xy_tile_grid((100, 200, 100, 200), (400, 400), margin_px=30)
        self.assertEqual(len(tiles_small), 1)
        tiles_exact192, exp_box = build_xy_tile_grid((10, 201, 10, 201), (400, 400), margin_px=0)
        self.assertEqual(len(tiles_exact192), 1)
        y0_ex, x0_ex = tiles_exact192[0]
        self.assertLessEqual(y0_ex, exp_box[0])
        self.assertGreaterEqual(y0_ex + 191, exp_box[1])

        tiles_multi, exp_multi = build_xy_tile_grid((50, 250, 50, 250), (400, 400), margin_px=30)
        self.assertGreater(len(tiles_multi), 1)
        ys = sorted({t[0] for t in tiles_multi})
        self.assertEqual(ys[0], exp_multi[0])
        self.assertGreaterEqual(ys[-1] + 191, exp_multi[1])

    def test_online_3d_halo_sdf_and_morphological_edge(self) -> None:
        dz = 2.5
        h_z, h_xy = compute_halo_sizes(dz=dz, sdf_halo_mm=30.0, inplane_mm=0.80)
        self.assertEqual((h_z, h_xy), (12, 38))

        # Place foreground ONLY in the outer halo (z=h_z-2, inside 30mm halo above central crop!)
        z_ext_len = 16 + 2 * h_z
        y_ext = np.zeros((z_ext_len, 268, 268), dtype=np.uint8)
        y_ext[h_z - 2, 100:140, 100:140] = 1  # 2*2.5 = 5.0 mm above slice t=0 of central crop!

        valid_z = np.ones(16, dtype=bool)
        y_crop, s_gt, y_edge = compute_online_3d_sdf_and_edge(
            y_ext, valid_z=valid_z, h_z=h_z, h_xy=h_xy, dz=dz
        )
        self.assertEqual(y_crop.shape, (16, 192, 192))
        self.assertEqual(s_gt.shape, (16, 192, 192))
        self.assertEqual(y_edge.shape, (16, 192, 192))
        self.assertEqual(int(y_crop.sum()), 0)
        # At slice t=0, pixel (100-38=62, 62) is 5.0 mm from halo pancreas -> S_gt = tanh(-5/10) = -0.4621
        self.assertAlmostEqual(float(s_gt[0, 62, 62]), float(np.tanh(-5.0 / 10.0)), places=4)

        # Edge test with tumor inside central crop + Case C invalid Z masking
        y_ext.fill(0)
        y_ext[h_z + 3 : h_z + 10, 80:110, 80:110] = 1
        y_ext[h_z + 4 : h_z + 8, 90:100, 90:100] = 2
        vz_case_c = np.ones(16, dtype=bool)
        vz_case_c[:2] = False
        _, s_gt2, y_edge2 = compute_online_3d_sdf_and_edge(
            y_ext, valid_z=vz_case_c, h_z=h_z, h_xy=h_xy, dz=dz
        )
        self.assertGreater(float(s_gt2[5, 95 - h_xy, 95 - h_xy]), 0.0)
        self.assertLess(float(s_gt2[5, 10, 10]), 0.0)
        # Boundary of 10x10 tumor square has 36 boundary pixels per slice; interior is 0
        self.assertEqual(int(y_edge2[5].sum()), 36)
        self.assertEqual(float(s_gt2[:2].max()), 0.0)
        self.assertEqual(float(y_edge2[:2].max()), 0.0)

        # All-0 -> -1.0; All-1 -> +1.0
        _, s_all0, _ = compute_online_3d_sdf_and_edge(
            np.zeros_like(y_ext), valid_z=valid_z, h_z=h_z, h_xy=h_xy, dz=dz
        )
        _, s_all1, _ = compute_online_3d_sdf_and_edge(
            np.ones_like(y_ext), valid_z=valid_z, h_z=h_z, h_xy=h_xy, dz=dz
        )
        self.assertTrue(np.allclose(s_all0, -1.0))
        self.assertTrue(np.allclose(s_all1, 1.0))


class TestPRACDatasetAndSampling(unittest.TestCase):
    """Verify k-fold splitting, multi-tier fallback, 75/25 sampling, and M3/M4 dataset."""

    def test_tile_selection_tiers_and_fallback_rejection(self) -> None:
        mask = np.zeros((24, 300, 300), dtype=np.uint8)
        mask[4:20, 40:80, 40:80] = 1
        mask[6:18, 50:70, 50:70] = 2  # tumor at (50..70, 50..70)
        rng = np.random.default_rng(42)

        # Tier 1: ROI overlaps tumor
        res1 = select_training_slab_and_tile(
            mask,
            {"z_start": 2, "z_end": 22, "bbox_yxyx": (40, 80, 40, 80), "localization_failed": False},
            want_tumor=True,
            rng=rng,
        )
        self.assertEqual(res1["fallback_tier"], "stage1_roi")

        # Tier 2: +30 px misses tumor at x=50..69 (ROI box x_min=290..295 -> exp +30=260 -> tile 108..299! Wait: put tumor at y=10..20, x=10..20, ROI y=240..242 -> +30 -> 210..272 -> tile 108..299 misses y=10..20! +48 -> 192..290 -> misses too! Let's make ROI y=230..250 -> +30: y_min=200 -> 108..299 misses y=10..20; wait if y_min=225 -> +30: 195 -> misses y=180..190; +48: 177 -> hits y=180..190!)
        mask2 = np.zeros((24, 400, 400), dtype=np.uint8)
        mask2[4:20, 220:260, 220:260] = 1
        mask2[6:18, 175:185, 220:230] = 2
        # Stage-1 box at y=225..245, x=225..245:
        # +30 px -> y_min=195, span<=192 -> tile y0 = clip((195+275)//2 - 96 = 139) ->Wait: 139 covers 139..330!
        # To make +30 miss and +48 hit, use span > 192 (so tile starts at y_min):
        # Put ROI box y=215..390 (span=175; +30 -> y=185..399 span=215 > 192 -> starts at y_min=185 -> misses y=175!)
        # With +48 -> y_min = 215 - 48 = 167 -> starts at y=167 -> covers y=175!
        res2 = select_training_slab_and_tile(
            mask2,
            {"z_start": 2, "z_end": 22, "bbox_yxyx": (215, 390, 215, 390), "localization_failed": False},
            want_tumor=True,
            rng=rng,
        )
        self.assertEqual(res2["fallback_tier"], "expanded_48px")

        # Tier 3: +48 also misses tumor at y=20..30 -> full_image fallback finds it
        mask3 = np.zeros((24, 400, 400), dtype=np.uint8)
        mask3[4:20, 220:260, 220:260] = 1
        mask3[6:18, 20:30, 20:30] = 2
        res3 = select_training_slab_and_tile(
            mask3,
            {"z_start": 2, "z_end": 22, "bbox_yxyx": (215, 390, 215, 390), "localization_failed": False},
            want_tumor=True,
            rng=rng,
        )
        self.assertEqual(res3["fallback_tier"], "full_image")

        # Tier 4: ROI Z-window [0, 16] contains NO tumor (tumor is at z=20..22), must return None
        mask4 = np.zeros((24, 250, 250), dtype=np.uint8)
        mask4[2:18, 80:120, 80:120] = 1
        mask4[20:22, 90:100, 90:100] = 2
        # Suppose Z-ROI is [0, 15] (Case B -> z0=0 -> [0, 16) has zero tumor!)
        res4 = select_training_slab_and_tile(
            mask4,
            {"z_start": 0, "z_end": 14, "bbox_yxyx": (80, 120, 80, 120), "localization_failed": False},
            want_tumor=True,
            rng=rng,
        )
        self.assertIsNone(res4)

    def test_cache_kfold_and_stage2_m3_m4_dataloader_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "Task07_Pancreas"
            cache_dir = root / "prac_cache"
            (data_root / "imagesTr").mkdir(parents=True)
            (data_root / "labelsTr").mkdir(parents=True)

            aff = np.diag([0.8, 0.8, 2.5, 1.0])
            rng = np.random.default_rng(7)
            for idx in range(10):
                pid = f"pan_{idx:03d}"
                # Use 220x220x20 so resampled matches 220x220x20 and Case A (>=16) holds
                vol = rng.normal(40.0, 25.0, size=(220, 220, 20)).astype(np.float32)
                mask = np.zeros((220, 220, 20), dtype=np.uint8)
                mask[70:140, 70:140, 2:18] = 1
                vol[mask == 1] = 90.0
                if idx < 7:
                    mask[90:115, 90:115, 5:14] = 2
                    vol[mask == 2] = 35.0
                nib.save(nib.Nifti1Image(vol, aff), str(data_root / "imagesTr" / f"{pid}.nii.gz"))
                nib.save(nib.Nifti1Image(mask, aff), str(data_root / "labelsTr" / f"{pid}.nii.gz"))

            splits = create_patient_splits(
                data_root, root / "splits.json", train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, seed=42
            )
            train_recs = splits["splits"]["train"]
            val_ids = {r["patient_id"] for r in splits["splits"]["val"]}
            test_ids = {r["patient_id"] for r in splits["splits"]["test"]}

            kfold = create_kfold_splits(train_recs, output_path=root / "kfold.json", n_folds=3, seed=42)
            self.assertEqual(len(kfold["folds"]), 3)

            all_recs, _ = discover_labelled_patients(data_root)
            prepare_patient_cache(all_recs, data_root, cache_dir, overwrite=True)

            roi_records = {}
            for rec in train_recs:
                pid = rec["patient_id"]
                _, m_zyx, _ = load_cached_patient(cache_dir, pid)
                zs = np.where(np.any(m_zyx >= 1, axis=(1, 2)))[0]
                ys, xs = np.where(np.any(m_zyx >= 1, axis=0))
                roi_records[pid] = {
                    "z_start": int(max(0, zs.min() - 2)),
                    "z_end": int(min(m_zyx.shape[0] - 1, zs.max() + 2)),
                    "bbox_yxyx": [int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())],
                    "mu_eff": 90.0,
                    "sigma_eff": 20.0,
                    "localization_failed": False,
                }

            for cfg_name, expected_c in (("m3", 3), ("m4", 4)):
                cfg = load_config(CONFIGS_DIR / f"{cfg_name}.yaml")
                cfg["data"]["num_workers"] = 0
                cfg["data"]["pin_memory"] = False
                loader = create_stage2_train_dataloader(
                    train_recs, cache_dir, roi_records, cfg, device=torch.device("cpu")
                )
                self.assertEqual(len(loader), len(train_recs))  # 2 slabs/patient / batch_size=2

                seen_types: list[str] = []
                for batch in loader:
                    self.assertEqual(batch["image"].shape, (2, 16, expected_c, 192, 192))
                    self.assertEqual(batch["mask"].shape, (2, 16, 192, 192))
                    self.assertEqual(batch["s_gt"].shape, (2, 16, 1, 192, 192))
                    self.assertEqual(batch["y_edge"].shape, (2, 16, 1, 192, 192))
                    self.assertEqual(batch["dz"].shape, (2, 1))
                    self.assertEqual(batch["valid_z"].shape, (2, 16))
                    self.assertTrue(torch.isfinite(batch["image"]).all().item())
                    self.assertTrue((batch["image"][:, :, :3] >= 0.0).all().item())
                    self.assertTrue((batch["image"][:, :, :3] <= 1.0).all().item())
                    if expected_c == 4:
                        self.assertTrue((batch["image"][:, :, 3] >= -1.0).all().item())
                        self.assertTrue((batch["image"][:, :, 3] <= 1.0).all().item())
                    for pid in batch["patient_id"]:
                        self.assertNotIn(pid, val_ids)
                        self.assertNotIn(pid, test_ids)
                    seen_types.extend(batch["slab_type"])

                # 75% tumor / 25% pancreas ratio over 2*len(train_recs) slabs
                expected_tum = int(round(2 * len(train_recs) * 0.75))
                self.assertEqual(seen_types.count("tumor"), expected_tum)

    def test_case_c_padding_and_post_augmentation_ct_mask_sdf_alignment(self) -> None:
        """Verify Case C (D < 16) valid_z zeroing and post-T CT/mask/SDF correspondence."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "cache"
            cache_dir.mkdir()
            pid = "case_c_001"

            # D=10 < 16 with distinct HU bands separated by > 25 HU (> +/-10 HU shift)
            ct = np.full((10, 200, 200), -120.0, dtype=np.float16)
            mask = np.zeros((10, 200, 200), dtype=np.uint8)
            mask[2:8, 60:140, 60:140] = 1
            mask[4:6, 85:115, 85:115] = 2
            ct[mask == 1] = 110.0
            ct[mask == 2] = 45.0
            meta = {
                "patient_id": pid,
                "res_zooms": [0.80, 0.80, 2.5],
            }
            np.savez_compressed(cache_dir / f"{pid}.npz", ct=ct, mask=mask)
            with (cache_dir / f"{pid}_meta.json").open("w", encoding="utf-8") as f:
                import json
                json.dump(meta, f)

            roi = {
                pid: {
                    "z_start": 0,
                    "z_end": 9,
                    "bbox_yxyx": [60, 139, 60, 139],
                    "mu_eff": 110.0,
                    "sigma_eff": 20.0,
                    "localization_failed": False,
                }
            }
            cfg = load_config(CONFIGS_DIR / "m4.yaml")
            ds = PRACStage2SlabDataset(
                patient_records=[{"patient_id": pid}],
                cache_dir=cache_dir,
                roi_records=roi,
                config=cfg,
                is_train=True,
            )
            item = ds[(0, True, 123)]
            vz = item["valid_z"]
            self.assertEqual(int(vz.sum().item()), 10)
            self.assertFalse(bool(vz[:3].any().item()))
            self.assertFalse(bool(vz[13:].any().item()))

            # Padded Z slices must be exact zero across image, mask, s_gt, y_edge
            self.assertEqual(float(item["image"][~vz].abs().max().item()), 0.0)
            self.assertEqual(int(item["mask"][~vz].abs().max().item()), 0)
            self.assertEqual(float(item["s_gt"][~vz].abs().max().item()), 0.0)
            self.assertEqual(float(item["y_edge"][~vz].abs().max().item()), 0.0)

            # On valid slices, post-augmentation SDF sign and W3 (0..120 HU) must match mask
            m_valid = item["mask"][vz]
            s_valid = item["s_gt"][vz, 0]
            w3_valid = item["image"][vz, 2]
            self.assertTrue((s_valid[m_valid >= 1] > 0.0).all().item())
            self.assertTrue((s_valid[m_valid == 0] < 0.0).all().item())
            self.assertGreater(float(w3_valid[m_valid == 1].mean()), float(w3_valid[m_valid == 2].mean()))
            self.assertGreater(float(w3_valid[m_valid == 2].mean()), float(w3_valid[m_valid == 0].mean()))

    def test_prepare_prac_cache_cli_smoke(self) -> None:
        from scripts.prepare_prac_cache import main as prepare_main
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "Task07_Pancreas"
            cache_dir = root / "cache_out"
            (data_root / "imagesTr").mkdir(parents=True)
            (data_root / "labelsTr").mkdir(parents=True)
            aff = np.diag([1.0, 1.0, 2.5, 1.0])
            for idx in range(6):
                pid = f"cli_{idx:03d}"
                vol = np.zeros((24, 24, 8), dtype=np.float32)
                msk = np.zeros((24, 24, 8), dtype=np.uint8)
                msk[6:16, 6:16, 2:6] = 1
                if idx < 4:
                    msk[9:13, 9:13, 3:5] = 2
                nib.save(nib.Nifti1Image(vol, aff), str(data_root / "imagesTr" / f"{pid}.nii.gz"))
                nib.save(nib.Nifti1Image(msk, aff), str(data_root / "labelsTr" / f"{pid}.nii.gz"))

            old_argv = sys.argv
            try:
                sys.argv = [
                    "prepare_prac_cache.py",
                    "--config",
                    str(CONFIGS_DIR / "prac_stage2_base.yaml"),
                    "--data-root",
                    str(data_root),
                    "--cache-dir",
                    str(cache_dir),
                    "--n-folds",
                    "3",
                ]
                prepare_main()
            finally:
                sys.argv = old_argv

            self.assertTrue((cache_dir / "splits.json").is_file())
            self.assertTrue((cache_dir / "stage1_5fold_splits.json").is_file())
            self.assertTrue((cache_dir / "protocol_b_5fold_splits.json").is_file())
            self.assertTrue((cache_dir / "cache_manifest.json").is_file())
            self.assertTrue((cache_dir / "cli_000.npz").is_file())
            self.assertFalse((cache_dir / "cli_000_ct.npy").exists())
            self.assertFalse((cache_dir / "cli_000_mask.npy").exists())
            self.assertTrue((cache_dir / "cli_000_meta.json").is_file())


if __name__ == "__main__":
    unittest.main()
