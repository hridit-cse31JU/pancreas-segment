"""Milestone 5 end-to-end integration tests for Stage-2 training, 3D eval, Wilcoxon, and TCIA."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np
import torch

from data.prac_preprocessing import prepare_patient_cache
from data.preprocessing import load_config
from data.splitting import create_kfold_splits, create_patient_splits, discover_labelled_patients
from evaluation.prac_evaluate import (
    compare_prac_runs_wilcoxon,
    evaluate_prac_cohort,
    evaluate_tcia_healthy_controls,
    generate_stage1_oof_and_eval_rois,
    load_stage1_fold_models,
    tune_prac_on_validation,
)
from models.prac_unet import build_stage2_model_from_config
from models.stage1_localizer import Stage1ResNet18UNet
from training.checkpoint import load_checkpoint
from training.prac_trainer import (
    Stage1Trainer,
    Stage2Trainer,
    build_3d_gaussian_weights,
    build_warmup_cosine_scheduler,
    predict_stage2_patient_probs,
    probabilities_to_discrete_mask,
    run_stage2_dry_run,
    set_prac_seed,
)


CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


class TestStage2ScheduleGaussianAndDryRun(unittest.TestCase):
    """Verify Stage-2 LR schedule, validation schedule, Gaussian blending, and dry-run."""

    def test_stage2_lr_schedule_and_gaussian_weights(self) -> None:
        w3d = build_3d_gaussian_weights(slab_depth=16, crop_size=(192, 192))
        self.assertEqual(w3d.shape, (16, 192, 192))
        self.assertEqual(w3d.dtype, np.float32)
        expected_corner_xy = max(0.05, float(np.exp(-0.5 * ((0.0 - 95.5) / 48.0) ** 2)))
        expected_corner_z = float(np.exp(-0.5 * ((0.0 - 7.5) / 4.0) ** 2))
        self.assertAlmostEqual(
            float(w3d[0, 0, 0]),
            expected_corner_z * expected_corner_xy * expected_corner_xy,
            places=5,
        )
        self.assertGreater(float(w3d[7, 95, 95]), float(w3d[0, 0, 0]))

        # 5-epoch warmup + cosine to 1e-6 over 80 epochs
        m = build_stage2_model_from_config(load_config(CONFIGS_DIR / "m0_hard.yaml"))
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-2)
        sched = build_warmup_cosine_scheduler(
            opt, total_epochs=80, warmup_epochs=5, min_lr=1e-6
        )
        lrs = []
        for _ in range(80):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        self.assertAlmostEqual(lrs[0], 3e-4 / 5.0, places=8)
        self.assertAlmostEqual(lrs[4], 3e-4, places=8)
        self.assertAlmostEqual(lrs[-1], 1e-6, places=8)

    def test_dry_run_helper_records_exact_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(CONFIGS_DIR / "m4.yaml")
            report_path = Path(tmp) / "dry_run_report.json"
            rep = run_stage2_dry_run(
                cfg,
                device=torch.device("cpu"),
                batch_size=2,
                slab_depth=16,
                crop_size=(48, 48),
                output_path=report_path,
            )
            self.assertTrue(report_path.is_file())
            self.assertEqual(rep["input_shape"], [2, 16, 4, 48, 48])
            self.assertEqual(rep["trainable_params"], 8_379_629)
            self.assertTrue(rep["loss_finite"])
            self.assertTrue(rep["all_grads_finite"])
            self.assertGreater(rep["step_time_sec"], 0.0)
            self.assertIsNone(rep["peak_vram_allocated_mb"])  # CPU-only


class TestPRACEndToEndPipeline(unittest.TestCase):
    """End-to-end Stage 1 -> OOF/Ensemble ROIs -> Stage 2 -> Val Tuning -> Test -> Wilcoxon -> TCIA."""

    def test_full_two_stage_pipeline_m0_hard_vs_m4_and_tcia(self) -> None:
        set_prac_seed(42, deterministic=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "Task07_Pancreas"
            cache_dir = root / "prac_cache"
            s1_dir = root / "stage1_out"
            tcia_root = root / "TCIA_Pancreas"
            tcia_cache = root / "tcia_cache"
            (data_root / "imagesTr").mkdir(parents=True)
            (data_root / "labelsTr").mkdir(parents=True)
            (tcia_root / "imagesTr").mkdir(parents=True)
            (tcia_root / "labelsTr").mkdir(parents=True)

            # Use non-RAS LPS affine to verify full native-grid alignment end-to-end
            lps_affine = np.array(
                [
                    [-0.8, 0.0, 0.0, 40.0],
                    [0.0, -0.8, 0.0, 40.0],
                    [0.0, 0.0, 2.5, -10.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            rng = np.random.default_rng(123)
            # 10 MSD patients -> 6 train (2 folds of 3), 2 val, 2 test
            for idx in range(10):
                pid = f"msd_{idx:03d}"
                vol = rng.normal(-20.0, 25.0, size=(64, 64, 18)).astype(np.float32)
                msk = np.zeros((64, 64, 18), dtype=np.uint8)
                msk[16:48, 16:48, 3:15] = 1
                vol[msk == 1] = 95.0
                if idx < 8:
                    msk[24:36, 24:36, 6:11] = 2
                    vol[msk == 2] = 40.0
                nib.save(nib.Nifti1Image(vol, lps_affine), str(data_root / "imagesTr" / f"{pid}.nii.gz"))
                nib.save(nib.Nifti1Image(msk, lps_affine), str(data_root / "labelsTr" / f"{pid}.nii.gz"))

            # 2 TCIA tumor-free healthy controls (1 with pancreas GT, 1 unmasked)
            for idx in range(2):
                pid = f"tcia_{idx:03d}"
                vol = rng.normal(-20.0, 20.0, size=(64, 64, 18)).astype(np.float32)
                msk = np.zeros((64, 64, 18), dtype=np.uint8)
                msk[16:48, 16:48, 3:15] = 1
                vol[msk == 1] = 95.0
                nib.save(nib.Nifti1Image(vol, lps_affine), str(tcia_root / "imagesTr" / f"{pid}.nii.gz"))
                if idx == 0:
                    nib.save(nib.Nifti1Image(msk, lps_affine), str(tcia_root / "labelsTr" / f"{pid}.nii.gz"))

            splits = create_patient_splits(
                data_root,
                cache_dir / "splits.json",
                train_ratio=0.60,
                val_ratio=0.20,
                test_ratio=0.20,
                seed=42,
            )
            folds = create_kfold_splits(
                splits["splits"]["train"],
                output_path=cache_dir / "stage1_5fold_splits.json",
                n_folds=2,
                seed=42,
            )
            all_recs, _ = discover_labelled_patients(data_root)
            prepare_patient_cache(all_recs, data_root, cache_dir, overwrite=True)

            # 1. Stage-1 2-fold training + OOF/Val/Test ROIs + Coverage Audit
            s1_cfg = load_config(CONFIGS_DIR / "stage1_localizer.yaml")
            s1_cfg["model"]["pretrained"] = False
            s1_cfg["model"]["input_size"] = [64, 64]
            s1_cfg["data"]["slices_per_patient_per_epoch"] = 4
            s1_cfg["data"]["batch_size"] = 4
            s1_cfg["data"]["num_workers"] = 0
            s1_cfg["data"]["pin_memory"] = False
            s1_cfg["training"]["epochs"] = 1
            s1_cfg["training"]["batch_size"] = 4
            s1_cfg["training"]["use_amp"] = False
            s1_cfg["splitting"]["n_folds"] = 2
            s1_cfg["roi"]["infer_batch_size"] = 8
            s1_cfg["roi"]["tile_size"] = 32
            s1_cfg["roi"]["tile_stride"] = 16
            s1_cfg["roi"]["min_cc_volume_mm3"] = 50.0

            device = torch.device("cpu")
            for k in range(2):
                fdata = folds["folds"][f"fold_{k}"]
                tr_s1 = Stage1Trainer(
                    model=Stage1ResNet18UNet(pretrained=False, groups=8),
                    fold_idx=k,
                    train_records=fdata["train"],
                    val_records=fdata["val"],
                    cache_dir=cache_dir,
                    config=s1_cfg,
                    output_dir=s1_dir,
                    device=device,
                )
                tr_s1.fit()

            roi_bundle = generate_stage1_oof_and_eval_rois(
                splits_payload=splits,
                folds_payload=folds,
                cache_dir=cache_dir,
                stage1_dir=s1_dir,
                config=s1_cfg,
                device=device,
            )
            train_rois = roi_bundle["train_rois"]
            val_rois = roi_bundle["val_rois"]
            test_rois = roi_bundle["test_rois"]

            # 2. Train M0_hard and M4 separately (1 epoch each + resume test on M0_hard)
            def _make_fast_stage2_cfg(base_yaml: str, out_subdir: str) -> dict:
                c = load_config(CONFIGS_DIR / base_yaml)
                c["paths"]["output_dir"] = str(root / out_subdir)
                c["model"]["encoder_channels"] = [8, 16, 24, 32]
                c["model"]["bottleneck_channels"] = 32
                c["model"]["groups"] = 4
                c["data"]["crop_size"] = [32, 32]
                c["data"]["tile_stride"] = 16
                c["data"]["sdf_halo_mm"] = 8.0
                c["data"]["slabs_per_patient_per_epoch"] = 1
                c["data"]["batch_size"] = 2
                c["data"]["num_workers"] = 0
                c["data"]["pin_memory"] = False
                c["training"]["epochs"] = 1
                c["training"]["batch_size"] = 2
                c["training"]["grad_accum_steps"] = 2
                c["training"]["use_amp"] = False
                c["training"]["val_tta"] = False
                c["training"]["val_infer_batch_size"] = 2
                c["evaluation"]["threshold_grid"] = [0.35, 0.50]
                c["evaluation"]["postprocessing_vmin_candidates"] = [0, 50]
                c["evaluation"]["infer_batch_size"] = 2
                c["evaluation"]["max_visualizations"] = 1
                return c

            cfg_m0 = _make_fast_stage2_cfg("m0_hard.yaml", "out_m0_hard")
            m0_model = build_stage2_model_from_config(cfg_m0)
            tr_m0 = Stage2Trainer(
                model=m0_model,
                train_records=splits["splits"]["train"],
                val_records=splits["splits"]["val"],
                train_rois=train_rois,
                val_rois=val_rois,
                cache_dir=cache_dir,
                data_root=data_root,
                config=cfg_m0,
                output_dir=cfg_m0["paths"]["output_dir"],
                device=device,
                splits_path=cache_dir / "splits.json",
            )
            # Verify validation schedule helper
            self.assertTrue(tr_m0._should_validate(5))
            self.assertTrue(tr_m0._should_validate(10))
            self.assertFalse(tr_m0._should_validate(11))
            self.assertTrue(tr_m0._should_validate(12))

            res_m0 = tr_m0.fit()
            self.assertEqual(res_m0["history"][0]["opt_steps"], 2)  # 6*1 / bs=2 = 3 batches -> accum=2 gives 2 steps!
            self.assertTrue((Path(cfg_m0["paths"]["output_dir"]) / "best_model.pth").is_file())
            self.assertTrue((Path(cfg_m0["paths"]["output_dir"]) / "last_checkpoint.pth").is_file())

            # Resume M0_hard for epoch 2
            cfg_m0["training"]["epochs"] = 2
            tr_m0_res = Stage2Trainer(
                model=build_stage2_model_from_config(cfg_m0),
                train_records=splits["splits"]["train"],
                val_records=splits["splits"]["val"],
                train_rois=train_rois,
                val_rois=val_rois,
                cache_dir=cache_dir,
                data_root=data_root,
                config=cfg_m0,
                output_dir=cfg_m0["paths"]["output_dir"],
                device=device,
                splits_path=cache_dir / "splits.json",
            )
            tr_m0_res.resume(Path(cfg_m0["paths"]["output_dir"]) / "last_checkpoint.pth")
            self.assertEqual(tr_m0_res.start_epoch, 2)
            res_m0_2 = tr_m0_res.fit()
            self.assertEqual(len(res_m0_2["history"]), 1)

            # Train M4 independently
            cfg_m4 = _make_fast_stage2_cfg("m4.yaml", "out_m4")
            m4_model = build_stage2_model_from_config(cfg_m4)
            tr_m4 = Stage2Trainer(
                model=m4_model,
                train_records=splits["splits"]["train"],
                val_records=splits["splits"]["val"],
                train_rois=train_rois,
                val_rois=val_rois,
                cache_dir=cache_dir,
                data_root=data_root,
                config=cfg_m4,
                output_dir=cfg_m4["paths"]["output_dir"],
                device=device,
                splits_path=cache_dir / "splits.json",
            )
            tr_m4.fit()
            self.assertTrue((Path(cfg_m4["paths"]["output_dir"]) / "best_model.pth").is_file())

            # 3. Validation tuning (PP0/PP1/PP2 + tau) then locked Test evaluation for both models
            for cfg_run in (cfg_m0, cfg_m4):
                out_dir = Path(cfg_run["paths"]["output_dir"])
                eval_model = build_stage2_model_from_config(cfg_run).to(device)
                load_checkpoint(out_dir / "best_model.pth", model=eval_model, map_location=device)

                tuning = tune_prac_on_validation(
                    model=eval_model,
                    val_records=splits["splits"]["val"],
                    val_rois=val_rois,
                    cache_dir=cache_dir,
                    data_root=data_root,
                    output_dir=out_dir,
                    config=cfg_run,
                    device=device,
                )
                self.assertTrue((out_dir / "val_tuning_results.json").is_file())
                self.assertTrue((out_dir / "locked_eval_decision.json").is_file())
                self.assertIn("pp0", tuning["pp_ablation_at_best_tau"])
                self.assertIn("pp1", tuning["pp_ablation_at_best_tau"])
                self.assertIn("pp2_best", tuning["pp_ablation_at_best_tau"])

                dec = tuning["locked_decision"]
                test_eval = evaluate_prac_cohort(
                    model=eval_model,
                    patient_records=splits["splits"]["test"],
                    rois=test_rois,
                    cache_dir=cache_dir,
                    data_root=data_root,
                    output_dir=out_dir / "eval_test",
                    config=cfg_run,
                    device=device,
                    tumor_threshold=dec["tumor_threshold"],
                    pp_mode=dec["pp_mode"],
                    v_min_mm3=dec["v_min_mm3"],
                )
                self.assertTrue((out_dir / "eval_test" / "evaluation_summary.json").is_file())
                self.assertTrue((out_dir / "eval_test" / "evaluation_per_patient.csv").is_file())

                # Verify native-grid NIfTI output matches original LPS affine & shape
                first_test_pid = splits["splits"]["test"][0]["patient_id"]
                pred_nii = nib.load(
                    str(out_dir / "eval_test" / "predictions" / f"{first_test_pid}_pred.nii.gz")
                )
                self.assertEqual(pred_nii.shape, (64, 64, 18))
                self.assertTrue(np.allclose(pred_nii.affine, lps_affine))

            # 4. Paired Wilcoxon comparison between M0_hard and M4
            wilcoxon_res = compare_prac_runs_wilcoxon(
                Path(cfg_m0["paths"]["output_dir"]) / "eval_test" / "evaluation_summary.json",
                Path(cfg_m4["paths"]["output_dir"]) / "eval_test" / "evaluation_summary.json",
                output_path=root / "wilcoxon_m0_vs_m4.json",
            )
            self.assertTrue((root / "wilcoxon_m0_vs_m4.json").is_file())
            self.assertEqual(wilcoxon_res["metric_key"], "tumor_dice")
            self.assertIn("p_value", wilcoxon_res)

            # 5. TCIA healthy-control zero-shot inference (with and without GT pancreas mask)
            s1_models = load_stage1_fold_models(s1_dir, 2, s1_cfg, device)
            m4_eval = build_stage2_model_from_config(cfg_m4).to(device)
            load_checkpoint(
                Path(cfg_m4["paths"]["output_dir"]) / "best_model.pth",
                model=m4_eval,
                map_location=device,
            )
            tcia_res = evaluate_tcia_healthy_controls(
                stage1_models=s1_models,
                stage2_model=m4_eval,
                tcia_root=tcia_root,
                tcia_cache_dir=tcia_cache,
                output_dir=Path(cfg_m4["paths"]["output_dir"]) / "eval_tcia",
                stage1_config=s1_cfg,
                stage2_config=cfg_m4,
                device=device,
                roi_params=roi_bundle["audit"]["selected_params"],
            )
            self.assertEqual(tcia_res["summary"]["num_scans"], 2)
            self.assertIn("mean_fp_tumor_vol_ml", tcia_res["summary"])
            self.assertIn("pct_scans_with_fp", tcia_res["summary"])
            self.assertTrue(
                (Path(cfg_m4["paths"]["output_dir"]) / "eval_tcia" / "tcia_evaluation_summary.json").is_file()
            )
            self.assertTrue(
                (Path(cfg_m4["paths"]["output_dir"]) / "eval_tcia" / "tcia_per_patient.csv").is_file()
            )

    def test_evaluate_prac_blocks_unlocked_test_eval_and_supports_cli(self) -> None:
        from scripts.evaluate_prac import main as eval_main
        from scripts.train_prac import main as train_main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "m0_out"
            out_dir.mkdir()
            cfg_path = root / "m0_fast.yaml"
            cfg_path.write_text(
                "\n".join(
                    [
                        f'base_config: "{(CONFIGS_DIR / "m0_hard.yaml").as_posix()}"',
                        "data:",
                        "  crop_size: [32, 32]",
                        "training:",
                        "  batch_size: 1",
                        "  use_amp: false",
                    ]
                ),
                encoding="utf-8",
            )

            # Test train_prac.py --dry-run CLI
            old_argv = sys.argv
            try:
                sys.argv = [
                    "train_prac.py",
                    "--config",
                    str(cfg_path),
                    "--output-dir",
                    str(out_dir),
                    "--dry-run",
                ]
                train_main()
            finally:
                sys.argv = old_argv
            self.assertTrue((out_dir / "dry_run_report.json").is_file())

            # Test evaluate_prac.py refuses --split test without locked validation decision
            ckpt_p = out_dir / "best_model.pth"
            m0 = build_stage2_model_from_config(load_config(cfg_path))
            torch.save({"model_state_dict": m0.state_dict()}, ckpt_p)
            old_argv = sys.argv
            try:
                sys.argv = [
                    "evaluate_prac.py",
                    "--config",
                    str(cfg_path),
                    "--checkpoint",
                    str(ckpt_p),
                    "--output-dir",
                    str(out_dir),
                    "--split",
                    "test",
                ]
                with self.assertRaises(RuntimeError):
                    eval_main()
            finally:
                sys.argv = old_argv

    def test_stop_epoch_and_compute_sdf_skip(self) -> None:
        from unittest.mock import patch
        from data.prac_dataset import PRACStage2SlabDataset
        from data.prac_preprocessing import extract_stage1_roi_and_delta_hu

        set_prac_seed(42, deterministic=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "Task07_Pancreas"
            cache_dir = root / "prac_cache"
            (data_root / "imagesTr").mkdir(parents=True)
            (data_root / "labelsTr").mkdir(parents=True)

            affine = np.diag([-0.8, -0.8, 2.5, 1.0])
            rng = np.random.default_rng(7)
            for idx in range(4):
                pid = f"msd_{idx:03d}"
                vol = rng.normal(-20.0, 20.0, size=(64, 64, 18)).astype(np.float32)
                msk = np.zeros((64, 64, 18), dtype=np.uint8)
                msk[16:48, 16:48, 3:15] = 1
                msk[24:36, 24:36, 6:11] = 2
                vol[msk == 1] = 95.0
                vol[msk == 2] = 40.0
                nib.save(nib.Nifti1Image(vol, affine), str(data_root / "imagesTr" / f"{pid}.nii.gz"))
                nib.save(nib.Nifti1Image(msk, affine), str(data_root / "labelsTr" / f"{pid}.nii.gz"))

            splits = create_patient_splits(
                data_root, cache_dir / "splits.json", train_ratio=0.50, val_ratio=0.25, test_ratio=0.25, seed=42
            )
            all_recs, _ = discover_labelled_patients(data_root)
            prepare_patient_cache(all_recs, data_root, cache_dir, overwrite=True)

            rois: dict[str, dict] = {}
            for rec in all_recs:
                pid = rec["patient_id"]
                with np.load(cache_dir / f"{pid}.npz") as npz_d:
                    ct = npz_d["ct"]
                    msk = npz_d["mask"]
                with (cache_dir / f"{pid}_meta.json").open("r", encoding="utf-8") as f:
                    meta = json.load(f)
                rois[pid] = extract_stage1_roi_and_delta_hu(
                    p_union_zyx=(msk >= 1).astype(np.float32),
                    hu_raw_zyx=ct,
                    res_zooms=meta["res_zooms"],
                    tile_size=32,
                    stride=16,
                    min_cc_vol_mm3=50.0,
                )

            cfg_m0 = load_config(CONFIGS_DIR / "m0_hard.yaml")
            cfg_m0["model"]["encoder_channels"] = [8, 16, 24, 32]
            cfg_m0["model"]["bottleneck_channels"] = 32
            cfg_m0["model"]["groups"] = 4
            cfg_m0["data"]["crop_size"] = [32, 32]
            cfg_m0["data"]["tile_stride"] = 16
            cfg_m0["data"]["sdf_halo_mm"] = 8.0
            cfg_m0["data"]["slabs_per_patient_per_epoch"] = 1
            cfg_m0["data"]["batch_size"] = 2
            cfg_m0["data"]["num_workers"] = 0
            cfg_m0["data"]["pin_memory"] = False
            cfg_m0["training"]["epochs"] = 10
            cfg_m0["training"]["batch_size"] = 2
            cfg_m0["training"]["grad_accum_steps"] = 1
            cfg_m0["training"]["use_amp"] = False
            cfg_m0["training"]["val_epochs"] = [5, 10]

            train_recs = splits["splits"]["train"]
            val_recs = splits["splits"]["val"]

            ds_sdf = PRACStage2SlabDataset(
                train_recs, cache_dir, rois, cfg_m0, is_train=True, compute_sdf=True
            )
            ds_nosdf = PRACStage2SlabDataset(
                train_recs, cache_dir, rois, cfg_m0, is_train=True, compute_sdf=False
            )
            sample_sdf = ds_sdf[(0, True, 12345)]
            with patch(
                "data.prac_dataset.compute_online_3d_sdf_and_edge",
                side_effect=AssertionError("Should not compute 3D SDF when compute_sdf=False"),
            ):
                sample_nosdf = ds_nosdf[(0, True, 12345)]

            self.assertEqual(set(sample_nosdf.keys()), set(sample_sdf.keys()))
            self.assertTrue(torch.equal(sample_nosdf["image"], sample_sdf["image"]))
            self.assertTrue(torch.equal(sample_nosdf["mask"], sample_sdf["mask"]))
            self.assertEqual(sample_nosdf["s_gt"].shape, sample_sdf["s_gt"].shape)
            self.assertEqual(sample_nosdf["y_edge"].shape, sample_sdf["y_edge"].shape)
            self.assertEqual(sample_nosdf["s_gt"].dtype, torch.float32)
            self.assertEqual(sample_nosdf["y_edge"].dtype, torch.float32)
            self.assertEqual(float(sample_nosdf["s_gt"].abs().max().item()), 0.0)
            self.assertEqual(float(sample_nosdf["y_edge"].abs().max().item()), 0.0)
            self.assertTrue(torch.isfinite(sample_nosdf["image"]).all().item())

            out_dir = root / "m0_stop_resume"
            tr1 = Stage2Trainer(
                model=build_stage2_model_from_config(cfg_m0),
                train_records=train_recs,
                val_records=val_recs,
                train_rois=rois,
                val_rois=rois,
                cache_dir=cache_dir,
                data_root=data_root,
                config=cfg_m0,
                output_dir=out_dir,
                device=torch.device("cpu"),
                splits_path=cache_dir / "splits.json",
            )
            self.assertFalse(tr1.compute_sdf)
            self.assertFalse(tr1.train_loader.dataset.compute_sdf)
            res1 = tr1.fit(stop_epoch=2)
            self.assertEqual([r["epoch"] for r in res1["history"]], [1, 2])
            self.assertAlmostEqual(res1["history"][1]["lr"], 3e-4 * (2.0 / 5.0), places=8)
            ckpt = torch.load(out_dir / "last_checkpoint.pth", map_location="cpu", weights_only=False)
            self.assertEqual(int(ckpt["epoch"]), 2)
            self.assertEqual(int(ckpt["scheduler_state_dict"]["lr_lambdas"][0]["total_epochs"]), 10)

            tr2 = Stage2Trainer(
                model=build_stage2_model_from_config(cfg_m0),
                train_records=train_recs,
                val_records=val_recs,
                train_rois=rois,
                val_rois=rois,
                cache_dir=cache_dir,
                data_root=data_root,
                config=cfg_m0,
                output_dir=out_dir,
                device=torch.device("cpu"),
                splits_path=cache_dir / "splits.json",
            )
            tr2.resume(out_dir / "last_checkpoint.pth")
            self.assertEqual(tr2.start_epoch, 3)
            res2 = tr2.fit(stop_epoch=4)
            self.assertEqual([r["epoch"] for r in res2["history"]], [3, 4])
            self.assertAlmostEqual(res2["history"][1]["lr"], 3e-4 * (4.0 / 5.0), places=8)

            # Verify full-size M0_hard vs M4 param counts and compute_sdf flags
            full_m0_cfg = load_config(CONFIGS_DIR / "m0_hard.yaml")
            full_m4_cfg = load_config(CONFIGS_DIR / "m4.yaml")
            full_m0_model = build_stage2_model_from_config(full_m0_cfg)
            full_m4_model = build_stage2_model_from_config(full_m4_cfg)
            self.assertEqual(sum(p.numel() for p in full_m0_model.parameters()), 7_024_707)
            self.assertEqual(sum(p.numel() for p in full_m4_model.parameters()), 8_379_629)
            self.assertNotEqual(full_m0_cfg["loss"]["type"], "hierarchical_5term")
            self.assertEqual(full_m4_cfg["loss"]["type"], "hierarchical_5term")


if __name__ == "__main__":
    unittest.main()
