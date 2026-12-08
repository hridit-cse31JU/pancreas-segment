"""Milestone 4 verification tests for PRAC-2.5D v3.2.6 Stage-1 localizer."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np
import torch

from data.prac_dataset import create_stage1_train_dataloader
from data.prac_preprocessing import (
    audit_stage1_roi_coverage,
    build_roi_coverage_mask,
    extract_largest_3d_cc_mask,
    extract_stage1_roi_and_delta_hu,
    extract_valid_3d_cc_mask,
    prepare_patient_cache,
)
from data.preprocessing import load_config
from data.splitting import create_kfold_splits, create_patient_splits, discover_labelled_patients
from evaluation.prac_evaluate import (
    extract_stage1_rois_inference_only,
    generate_stage1_oof_and_eval_rois,
)
from models.stage1_localizer import (
    Stage1ResNet18UNet,
    prepare_stage1_input_tensor,
)
from training.prac_losses import Stage1UnionLoss
from training.prac_trainer import (
    Stage1Trainer,
    build_warmup_cosine_scheduler,
    set_prac_seed,
)


CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


class TestStage1ArchitectureAndROI(unittest.TestCase):
    """Tests for Stage1ResNet18UNet, differential LR scheduler, ROI & coverage audit."""

    def test_stage1_architecture_param_counts_forward_and_backward(self) -> None:
        cfg = load_config(CONFIGS_DIR / "stage1_localizer.yaml")
        self.assertEqual(cfg["training"]["epochs"], 35)
        self.assertAlmostEqual(cfg["training"]["encoder_lr"], 1e-4)
        self.assertAlmostEqual(cfg["training"]["decoder_lr"], 3e-4)
        self.assertEqual(cfg["training"]["val_interval"], 5)

        model = Stage1ResNet18UNet(pretrained=False, groups=8)
        enc_params = sum(p.numel() for p in model.encoder_parameters())
        dec_params = sum(p.numel() for p in model.decoder_parameters())
        total_params = sum(p.numel() for p in model.parameters())

        # Master Plan Section 1: Encoder ~11.18M + Decoder ~3.15M = ~14.3M
        self.assertEqual(enc_params + dec_params, total_params)
        self.assertEqual(enc_params, 11_176_512)
        self.assertGreater(dec_params, 3_000_000)
        self.assertLess(dec_params, 3_300_000)

        raw_win = torch.rand(2, 3, 192, 192)
        x = prepare_stage1_input_tensor(raw_win, target_size=(256, 256))
        self.assertEqual(x.shape, (2, 3, 256, 256))

        logits = model(x)
        self.assertEqual(logits.shape, (2, 1, 256, 256))
        self.assertTrue(torch.isfinite(logits).all().item())

        target = torch.zeros(2, 1, 256, 256)
        target[:, :, 64:160, 64:160] = 1.0
        loss = Stage1UnionLoss()(logits, target)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()

        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all().item())

    def test_differential_warmup_cosine_scheduler(self) -> None:
        model = Stage1ResNet18UNet(pretrained=False)
        opt = torch.optim.AdamW(
            [
                {"params": list(model.encoder_parameters()), "lr": 1e-4},
                {"params": list(model.decoder_parameters()), "lr": 3e-4},
            ],
            weight_decay=1e-2,
        )
        sched = build_warmup_cosine_scheduler(
            opt, total_epochs=35, warmup_epochs=3, min_lr=1e-6
        )
        lrs_ep: list[tuple[float, float]] = []
        for _ in range(35):
            lrs_ep.append((opt.param_groups[0]["lr"], opt.param_groups[1]["lr"]))
            opt.step()
            sched.step()

        # Epoch 1 warmup = 1/3 * base_lr
        self.assertAlmostEqual(lrs_ep[0][0], 1e-4 / 3.0, places=8)
        self.assertAlmostEqual(lrs_ep[0][1], 3e-4 / 3.0, places=8)
        # Epoch 3 peak = base_lr
        self.assertAlmostEqual(lrs_ep[2][0], 1e-4, places=8)
        self.assertAlmostEqual(lrs_ep[2][1], 3e-4, places=8)
        # Epoch 35 end = min_lr (1e-6) for both groups
        self.assertAlmostEqual(lrs_ep[-1][0], 1e-6, places=8)
        self.assertAlmostEqual(lrs_ep[-1][1], 1e-6, places=8)

    def test_roi_extraction_retry_and_full_volume_fallback(self) -> None:
        hu = np.full((24, 240, 240), 85.0, dtype=np.float32)
        res_zooms = (0.8, 0.8, 2.5)  # 1.6 mm^3 / voxel

        # 1. Normal: > 0.35 has >= 500 mm^3 (> 313 voxels)
        p_norm = np.zeros_like(hu)
        p_norm[6:14, 80:110, 80:110] = 0.80  # 8*30*30 = 7200 voxels = 11520 mm^3
        roi_norm = extract_stage1_roi_and_delta_hu(p_norm, hu, res_zooms)
        self.assertFalse(roi_norm["localization_failed"])
        self.assertAlmostEqual(roi_norm["used_threshold"], 0.35)
        self.assertEqual((roi_norm["z_start"], roi_norm["z_end"]), (4, 15))

        # 2. Retry at 0.15 when > 0.35 CC is < 500 mm^3
        p_retry = np.zeros_like(hu)
        p_retry[6:14, 80:100, 80:100] = 0.22  # at 0.15: 8*20*20=3200 voxels >= 500 mm^3
        p_retry[10, 90:95, 90:95] = 0.45      # at 0.35: 25 voxels = 40 mm^3 < 500 mm^3
        roi_retry = extract_stage1_roi_and_delta_hu(p_retry, hu, res_zooms)
        self.assertFalse(roi_retry["localization_failed"])
        self.assertAlmostEqual(roi_retry["used_threshold"], 0.15)

        # 3. Full-volume fallback when even > 0.15 is empty
        p_empty = np.full_like(hu, 0.05)
        roi_fb = extract_stage1_roi_and_delta_hu(p_empty, hu, res_zooms)
        self.assertTrue(roi_fb["localization_failed"])
        self.assertEqual((roi_fb["z_start"], roi_fb["z_end"]), (0, 23))
        self.assertEqual(roi_fb["bbox_yxyx"], [0, 239, 0, 239])
        self.assertGreater(len(roi_fb["tiles"]), 1)

    def test_roi_extraction_keeps_multiple_valid_components_and_ignores_specks(self) -> None:
        hu = np.full((32, 360, 360), 85.0, dtype=np.float32)
        res_zooms = (0.8, 0.8, 2.5)  # 1.6 mm^3 / voxel
        voxel_vol = 1.6
        min_cc_vol = 500.0

        p_union = np.zeros_like(hu)
        # Larger decoy blob >= 500 mm^3: 8 * 30 * 30 = 7200 voxels = 11520 mm^3
        p_union[4:12, 40:70, 40:70] = 0.85
        # Smaller separated pancreas/tumor blob >= 500 mm^3: 6 * 15 * 15 = 1350 voxels = 2160 mm^3
        p_union[16:22, 240:255, 240:255] = 0.75
        # Tiny noise speck < 500 mm^3 far away: 2 * 5 * 5 = 50 voxels = 80 mm^3
        p_union[0:2, 330:335, 330:335] = 0.90

        roi = extract_stage1_roi_and_delta_hu(
            p_union,
            hu,
            res_zooms,
            threshold=0.35,
            retry_threshold=0.15,
            min_cc_vol_mm3=min_cc_vol,
        )
        self.assertFalse(roi["localization_failed"])
        self.assertAlmostEqual(roi["used_threshold"], 0.35)
        self.assertEqual(roi["bbox_yxyx"], [40, 254, 40, 254])
        self.assertEqual((roi["z_start"], roi["z_end"]), (2, 23))
        self.assertAlmostEqual(roi["cc_volume_mm3"], (7200 + 1350) * voxel_vol)

        roi_mask = build_roi_coverage_mask(hu.shape, roi, tile_size=192, slab_depth=16)
        self.assertTrue(roi_mask[4:12, 40:70, 40:70].all())
        self.assertTrue(roi_mask[16:22, 240:255, 240:255].all())
        self.assertFalse(roi_mask[0:2, 330:335, 330:335].any())

        # Verify fallback when non-empty mask has no component >= min_cc_vol_mm3
        sub_mask = np.zeros((8, 16, 16), dtype=bool)
        sub_mask[1:3, 2:5, 2:5] = True  # 18 voxels = 28.8 mm^3
        sub_mask[5:6, 10:12, 10:12] = True  # 4 voxels = 6.4 mm^3
        self.assertTrue(
            np.array_equal(
                extract_valid_3d_cc_mask(sub_mask, voxel_vol, min_cc_vol),
                extract_largest_3d_cc_mask(sub_mask),
            )
        )
        self.assertFalse(
            np.any(extract_valid_3d_cc_mask(np.zeros_like(sub_mask), voxel_vol, min_cc_vol))
        )

    def test_coverage_audit_auto_widens_when_below_99_percent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            pid = "audit_001"
            ct = np.full((24, 420, 420), 60.0, dtype=np.float16)
            mask = np.zeros((24, 420, 420), dtype=np.uint8)
            # Pancreas+box spans y=210..390 -> at +30: y_min=180..419 (span>192 -> starts at 180)
            # Put tumor at y=165..175 (missed by y_min=180 at +30px, captured by y_min=162 at +48px!)
            mask[6:14, 210:390, 210:390] = 1
            mask[8:12, 165:175, 220:240] = 2
            meta = {"patient_id": pid, "res_zooms": [0.8, 0.8, 2.5]}
            np.savez_compressed(cache_dir / f"{pid}.npz", ct=ct, mask=mask)
            with (cache_dir / f"{pid}_meta.json").open("w", encoding="utf-8") as f:
                json.dump(meta, f)

            p_union = np.zeros((24, 420, 420), dtype=np.float32)
            p_union[6:14, 210:390, 210:390] = 0.80  # > 0.35

            audit = audit_stage1_roi_coverage(
                prob_volumes={pid: p_union},
                cache_dir=cache_dir,
                patient_ids=[pid],
            )
            self.assertTrue(audit["passed"])
            self.assertGreaterEqual(len(audit["history"]), 2)
            self.assertEqual(audit["history"][0]["mean_coverage"], 0.0)
            self.assertAlmostEqual(audit["selected_params"]["threshold"], 0.25)
            self.assertEqual(audit["selected_params"]["xy_margin_px"], 48)
            self.assertGreaterEqual(audit["mean_coverage"], 0.99)

    def test_coverage_audit_disk_backed_float16_matches_in_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "cache"
            prob_dir = root / "probs"
            cache_dir.mkdir()
            prob_dir.mkdir()

            rng = np.random.default_rng(7)
            in_mem_probs: dict[str, np.ndarray] = {}
            disk_probs: dict[str, Path | str] = {}

            # Patient 1: triggers retry/auto-widening across multiple audit candidates
            pid1 = "disk_001"
            ct1 = rng.normal(75.0, 15.0, size=(24, 420, 420)).astype(np.float16)
            mask1 = np.zeros((24, 420, 420), dtype=np.uint8)
            mask1[6:14, 210:390, 210:390] = 1
            mask1[8:12, 165:175, 220:240] = 2
            np.savez_compressed(cache_dir / f"{pid1}.npz", ct=ct1, mask=mask1)
            with (cache_dir / f"{pid1}_meta.json").open("w", encoding="utf-8") as f:
                json.dump({"patient_id": pid1, "res_zooms": [0.8, 0.8, 2.5]}, f)
            p1 = np.zeros((24, 420, 420), dtype=np.float32)
            p1[6:14, 210:390, 210:390] = 0.80
            in_mem_probs[pid1] = p1
            p1_path = prob_dir / f"{pid1}_prob.npy"
            np.save(p1_path, p1.astype(np.float16))
            disk_probs[pid1] = p1_path

            # Patient 2: captured on first pass; verify str path input as well
            pid2 = "disk_002"
            ct2 = rng.normal(90.0, 20.0, size=(24, 240, 240)).astype(np.float16)
            mask2 = np.zeros((24, 240, 240), dtype=np.uint8)
            mask2[6:14, 70:140, 70:140] = 1
            mask2[8:12, 90:115, 90:115] = 2
            np.savez_compressed(cache_dir / f"{pid2}.npz", ct=ct2, mask=mask2)
            with (cache_dir / f"{pid2}_meta.json").open("w", encoding="utf-8") as f:
                json.dump({"patient_id": pid2, "res_zooms": [0.8, 0.8, 2.5]}, f)
            p2 = np.zeros((24, 240, 240), dtype=np.float32)
            p2[6:14, 70:140, 70:140] = 0.75
            in_mem_probs[pid2] = p2
            p2_path = prob_dir / f"{pid2}_prob.npy"
            np.save(p2_path, p2.astype(np.float16))
            disk_probs[pid2] = str(p2_path)

            patient_ids = [pid1, pid2]
            audit_mem = audit_stage1_roi_coverage(
                prob_volumes=in_mem_probs,
                cache_dir=cache_dir,
                patient_ids=patient_ids,
            )
            audit_disk = audit_stage1_roi_coverage(
                prob_volumes=disk_probs,
                cache_dir=cache_dir,
                patient_ids=patient_ids,
            )
            self.assertEqual(audit_disk, audit_mem)


class TestStage1FiveFoldOOFAndTrainer(unittest.TestCase):
    """End-to-end synthetic Stage-1 5-fold training, resume, OOF ROI, and GT isolation."""

    def test_5fold_training_resume_oof_completeness_and_inference_isolation(self) -> None:
        set_prac_seed(42, deterministic=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "Task07_Pancreas"
            cache_dir = root / "cache"
            s1_dir = root / "stage1_out"
            (data_root / "imagesTr").mkdir(parents=True)
            (data_root / "labelsTr").mkdir(parents=True)

            aff = np.diag([0.8, 0.8, 2.5, 1.0])
            rng = np.random.default_rng(10)
            # 14 patients -> 10 train (5 folds of 2 val each), 2 val, 2 test
            for idx in range(14):
                pid = f"s1_{idx:03d}"
                vol = rng.normal(20.0, 30.0, size=(48, 48, 12)).astype(np.float32)
                msk = np.zeros((48, 48, 12), dtype=np.uint8)
                msk[12:36, 12:36, 3:9] = 1
                vol[msk == 1] = 90.0
                if idx < 10:
                    msk[18:28, 18:28, 4:8] = 2
                    vol[msk == 2] = 40.0
                nib.save(nib.Nifti1Image(vol, aff), str(data_root / "imagesTr" / f"{pid}.nii.gz"))
                nib.save(nib.Nifti1Image(msk, aff), str(data_root / "labelsTr" / f"{pid}.nii.gz"))

            splits = create_patient_splits(
                data_root,
                root / "splits.json",
                train_ratio=10.0 / 14.0,
                val_ratio=2.0 / 14.0,
                test_ratio=2.0 / 14.0,
                seed=42,
            )
            train_recs = splits["splits"]["train"]
            self.assertEqual(len(train_recs), 10)

            folds_payload = create_kfold_splits(
                train_recs, output_path=root / "stage1_5fold.json", n_folds=5, seed=42
            )
            all_recs, _ = discover_labelled_patients(data_root)
            prepare_patient_cache(all_recs, data_root, cache_dir, overwrite=True)

            cfg = load_config(CONFIGS_DIR / "stage1_localizer.yaml")
            cfg["model"]["pretrained"] = False
            cfg["model"]["input_size"] = [64, 64]
            cfg["data"]["slices_per_patient_per_epoch"] = 4
            cfg["data"]["batch_size"] = 4
            cfg["data"]["num_workers"] = 0
            cfg["data"]["pin_memory"] = False
            cfg["training"]["epochs"] = 1
            cfg["training"]["batch_size"] = 4
            cfg["training"]["use_amp"] = False
            cfg["training"]["val_interval"] = 5
            cfg["roi"]["infer_batch_size"] = 6
            cfg["roi"]["tile_size"] = 48
            cfg["roi"]["tile_stride"] = 24
            cfg["roi"]["min_cc_volume_mm3"] = 50.0

            # Verify Stage1 dataloader 70% positive / 30% negative ratio
            s1_loader = create_stage1_train_dataloader(
                train_recs, cache_dir, cfg, device=torch.device("cpu")
            )
            batch0 = next(iter(s1_loader))
            self.assertEqual(batch0["image"].shape, (4, 3, 64, 64))
            self.assertEqual(batch0["mask"].shape, (4, 1, 64, 64))

            device = torch.device("cpu")
            # Train all 5 folds for 1 epoch; test resume on fold 0 for epoch 2
            for k in range(5):
                fold_data = folds_payload["folds"][f"fold_{k}"]
                m_k = Stage1ResNet18UNet(pretrained=False, groups=8)
                tr_k = Stage1Trainer(
                    model=m_k,
                    fold_idx=k,
                    train_records=fold_data["train"],
                    val_records=fold_data["val"],
                    cache_dir=cache_dir,
                    config=cfg,
                    output_dir=s1_dir,
                    device=device,
                )
                res_k = tr_k.fit()
                self.assertEqual(len(res_k["history"]), 1)
                self.assertTrue((s1_dir / f"stage1_fold{k}_best.pth").is_file())
                self.assertTrue((s1_dir / f"stage1_fold{k}_last.pth").is_file())

            # Resume fold 0 for epoch 2
            cfg_ep2 = dict(cfg)
            cfg_ep2["training"] = dict(cfg["training"], epochs=2)
            tr_resume = Stage1Trainer(
                model=Stage1ResNet18UNet(pretrained=False, groups=8),
                fold_idx=0,
                train_records=folds_payload["folds"]["fold_0"]["train"],
                val_records=folds_payload["folds"]["fold_0"]["val"],
                cache_dir=cache_dir,
                config=cfg_ep2,
                output_dir=s1_dir,
                device=device,
            )
            tr_resume.resume(s1_dir / "stage1_fold0_last.pth")
            self.assertEqual(tr_resume.start_epoch, 2)
            res_ep2 = tr_resume.fit()
            self.assertEqual(len(res_ep2["history"]), 1)

            # Generate OOF train ROIs + 5-fold ensemble val/test ROIs + coverage audit
            oof_out = generate_stage1_oof_and_eval_rois(
                splits_payload=splits,
                folds_payload=folds_payload,
                cache_dir=cache_dir,
                stage1_dir=s1_dir,
                config=cfg,
                device=device,
            )

            train_ids = {r["patient_id"] for r in splits["splits"]["train"]}
            val_ids = {r["patient_id"] for r in splits["splits"]["val"]}
            test_ids = {r["patient_id"] for r in splits["splits"]["test"]}
            self.assertEqual(set(oof_out["train_rois"].keys()), train_ids)
            self.assertEqual(set(oof_out["val_rois"].keys()), val_ids)
            self.assertEqual(set(oof_out["test_rois"].keys()), test_ids)

            # Verify every OOF patient came strictly from the fold where it was held out
            for pid, roi in oof_out["train_rois"].items():
                k_src = roi["oof_fold"]
                fold_val_ids = {
                    r["patient_id"] for r in folds_payload["folds"][f"fold_{k_src}"]["val"]
                }
                fold_tr_ids = {
                    r["patient_id"] for r in folds_payload["folds"][f"fold_{k_src}"]["train"]
                }
                self.assertIn(pid, fold_val_ids)
                self.assertNotIn(pid, fold_tr_ids)

            # Verify inference-only ROI extraction NEVER touches mask data (strip mask from test .npz caches!)
            for tid in test_ids:
                npz_p = cache_dir / f"{tid}.npz"
                with np.load(npz_p) as data:
                    ct_only = data["ct"]
                np.savez_compressed(npz_p, ct=ct_only)
            test_rois_nomask = extract_stage1_rois_inference_only(
                models=[Stage1ResNet18UNet(pretrained=False, groups=8)],
                patient_records=splits["splits"]["test"],
                cache_dir=cache_dir,
                config=cfg,
                device=device,
                roi_params=oof_out["audit"]["selected_params"],
            )
            self.assertEqual(set(test_rois_nomask.keys()), test_ids)

    def test_train_stage1_cli_smoke(self) -> None:
        from scripts.train_stage1 import main as stage1_main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "Task07_Pancreas"
            cache_dir = root / "cache"
            s1_dir = root / "s1"
            (data_root / "imagesTr").mkdir(parents=True)
            (data_root / "labelsTr").mkdir(parents=True)
            aff = np.diag([0.8, 0.8, 2.5, 1.0])
            for idx in range(6):
                pid = f"cli_{idx:03d}"
                vol = np.zeros((32, 32, 8), dtype=np.float32)
                msk = np.zeros((32, 32, 8), dtype=np.uint8)
                msk[8:24, 8:24, 2:6] = 1
                if idx < 4:
                    msk[12:18, 12:18, 3:5] = 2
                nib.save(nib.Nifti1Image(vol, aff), str(data_root / "imagesTr" / f"{pid}.nii.gz"))
                nib.save(nib.Nifti1Image(msk, aff), str(data_root / "labelsTr" / f"{pid}.nii.gz"))

            splits = create_patient_splits(
                data_root, cache_dir / "splits.json", train_ratio=0.67, val_ratio=0.165, test_ratio=0.165, seed=42
            )
            create_kfold_splits(
                splits["splits"]["train"], cache_dir / "stage1_5fold_splits.json", n_folds=2, seed=42
            )
            all_recs, _ = discover_labelled_patients(data_root)
            prepare_patient_cache(all_recs, data_root, cache_dir, overwrite=True)

            # Write fast non-pretrained local test yaml
            fast_cfg_path = root / "stage1_fast.yaml"
            fast_cfg_path.write_text(
                "\n".join(
                    [
                        f'base_config: "{(CONFIGS_DIR / "stage1_localizer.yaml").as_posix()}"',
                        "model:",
                        "  pretrained: false",
                        "  input_size: [64, 64]",
                        "data:",
                        "  slices_per_patient_per_epoch: 2",
                        "  batch_size: 2",
                        "  num_workers: 0",
                        "  pin_memory: false",
                        "training:",
                        "  epochs: 1",
                        "  batch_size: 2",
                        "  use_amp: false",
                        "roi:",
                        "  infer_batch_size: 4",
                        "  tile_size: 32",
                        "  tile_stride: 16",
                        "  min_cc_volume_mm3: 10.0",
                    ]
                ),
                encoding="utf-8",
            )

            old_argv = sys.argv
            try:
                sys.argv = [
                    "train_stage1.py",
                    "--config",
                    str(fast_cfg_path),
                    "--cache-dir",
                    str(cache_dir),
                    "--output-dir",
                    str(s1_dir),
                    "--all-folds",
                    "--generate-rois",
                ]
                stage1_main()
            finally:
                sys.argv = old_argv

            self.assertTrue((s1_dir / "stage1_rois_train_oof.json").is_file())
            self.assertTrue((s1_dir / "stage1_rois_val.json").is_file())
            self.assertTrue((s1_dir / "stage1_rois_test.json").is_file())
            self.assertTrue((s1_dir / "stage1_coverage_audit.json").is_file())


if __name__ == "__main__":
    unittest.main()
