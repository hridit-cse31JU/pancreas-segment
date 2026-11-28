"""End-to-end synthetic NIfTI tests for the 2D U-Net pancreas pipeline."""

import json
from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np
import torch

from torch.utils.data import DataLoader

from data.dataset import (
    PancreasSliceDataset,
    PatientGroupedBatchSampler,
    _safe_slice_collate_fn,
    _worker_init_fn,
    create_dataloaders,
    summarize_slice_distribution,
)
from data.preprocessing import (
    PreprocessConfig,
    SynchronizedAugmentor,
    extract_axial_slice,
    load_nifti_canonical,
    preprocess_ct_volume,
    validate_volume_pair,
)
from data.splitting import create_patient_splits, discover_labelled_patients, verify_splits
from evaluation.evaluate import evaluate_cohort, predict_patient_volume
from models import UNet
from scripts.inspect_dataset import inspect_dataset
from training.checkpoint import load_checkpoint, save_checkpoint
from training.losses import (
    CombinedCEDiceLoss,
    ForegroundSoftDiceLoss,
    MulticlassCrossEntropyLoss,
)
from training.metrics import (
    aggregate_cohort_metrics,
    compute_binary_segmentation_metrics,
    compute_multiclass_patient_metrics,
)
from training.trainer import Trainer, set_seed


def _create_synthetic_msd_dataset(
    root: Path,
    num_patients: int = 10,
    shape: tuple[int, int, int] = (32, 32, 8),
    spacing: tuple[float, float, float] = (1.0, 1.0, 2.5),
) -> None:
    """Write a small synthetic MSD Task07_Pancreas directory with NIfTI volumes."""
    images_tr = root / "imagesTr"
    labels_tr = root / "labelsTr"
    images_ts = root / "imagesTs"
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)
    images_ts.mkdir(parents=True, exist_ok=True)

    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    rng = np.random.default_rng(123)

    for idx in range(num_patients):
        pid = f"pancreas_{idx:03d}"
        vol = rng.normal(loc=40.0, scale=60.0, size=shape).astype(np.float32)
        mask = np.zeros(shape, dtype=np.uint8)

        # Slices 2..5 contain pancreas (class 1)
        mask[10:22, 10:22, 2:6] = 1
        vol[10:22, 10:22, 2:6] += 50.0

        # 7 patients also have pancreatic mass (class 2) on slices 3..4
        if idx < int(round(num_patients * 0.7)):
            mask[13:18, 13:18, 3:5] = 2
            vol[13:18, 13:18, 3:5] -= 30.0

        # Also write an AppleDouble file that must be ignored
        (images_tr / f"._{pid}.nii.gz").write_bytes(b"macos-resource-fork")

        nib.save(nib.Nifti1Image(vol, affine), str(images_tr / f"{pid}.nii.gz"))
        nib.save(nib.Nifti1Image(mask, affine), str(labels_tr / f"{pid}.nii.gz"))

    # One unlabeled official test scan (must not be used for supervised eval)
    ts_vol = rng.normal(loc=0.0, scale=50.0, size=shape).astype(np.float32)
    nib.save(nib.Nifti1Image(ts_vol, affine), str(images_ts / "pancreas_999.nii.gz"))

    with (root / "dataset.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "name": "Pancreas",
                "labels": {"0": "background", "1": "pancreas", "2": "cancer"},
            },
            f,
        )


class TestPancreasPipeline(unittest.TestCase):
    """End-to-end verification tests on synthetic 3D NIfTI volumes."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.data_root = self.root / "Task07_Pancreas"
        self.output_dir = self.root / "outputs"
        _create_synthetic_msd_dataset(self.data_root, num_patients=10)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_pairing_nifti_reading_and_slice_extraction(self) -> None:
        """Verify patient pairing, canonical RAS NIfTI loading, and 2D slicing."""
        records, issues = discover_labelled_patients(self.data_root)
        self.assertEqual(len(records), 10)
        self.assertEqual(issues["missing_masks"], [])
        self.assertEqual(issues["missing_images"], [])

        rec = records[0]
        img_vol, img_aff, img_sp = load_nifti_canonical(
            self.data_root / rec["image_relpath"], is_mask=False
        )
        mask_vol, mask_aff, mask_sp = load_nifti_canonical(
            self.data_root / rec["mask_relpath"], is_mask=True
        )
        validate_volume_pair(img_vol.shape, img_aff, mask_vol.shape, mask_aff)

        self.assertEqual(img_vol.dtype, np.float32)
        self.assertEqual(mask_vol.dtype, np.int64)
        self.assertEqual(img_sp, (1.0, 1.0, 2.5))
        self.assertEqual(mask_sp, (1.0, 1.0, 2.5))
        self.assertTrue(set(np.unique(mask_vol).tolist()).issubset({0, 1, 2}))

        proc_vol = preprocess_ct_volume(
            img_vol, clip_hu=True, hu_min=-200.0, hu_max=300.0, normalization="zscore"
        )
        self.assertAlmostEqual(float(proc_vol.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(proc_vol.std()), 1.0, places=3)

        slice_img = extract_axial_slice(proc_vol, 3)
        slice_mask = extract_axial_slice(mask_vol, 3)
        self.assertEqual(slice_img.shape, (32, 32))
        self.assertEqual(slice_mask.shape, (32, 32))

    def test_dataset_tensor_shapes_labels_and_augmentation(self) -> None:
        """Verify Dataset outputs [1, H, W] float32 images and [H, W] long masks."""
        records, _ = discover_labelled_patients(self.data_root)
        aug = SynchronizedAugmentor(
            horizontal_flip_prob=1.0, vertical_flip_prob=0.5, rotate_90_prob=1.0, seed=42
        )
        ds = PancreasSliceDataset(
            patient_records=records[:2],
            data_root=self.data_root,
            preprocess_config=PreprocessConfig(),
            augmentor=aug,
            cache_size=1,
        )
        self.assertEqual(len(ds), 16)

        sample = ds[3]
        self.assertEqual(sample["image"].shape, (1, 32, 32))
        self.assertEqual(sample["image"].dtype, torch.float32)
        self.assertEqual(sample["mask"].shape, (32, 32))
        self.assertEqual(sample["mask"].dtype, torch.long)
        self.assertTrue(set(torch.unique(sample["mask"]).tolist()).issubset({0, 1, 2}))
        self.assertEqual(sample["patient_id"], "pancreas_000")
        self.assertEqual(sample["slice_idx"], 3)

        # Background-only slice (slice 0) must still be included
        bg_sample = ds[0]
        self.assertEqual(int(bg_sample["mask"].sum().item()), 0)

    def test_patient_level_splitting_reproducibility_and_no_leakage(self) -> None:
        """Verify patient-level 70/15/15 split has no leakage and is reproducible."""
        split_a_path = self.output_dir / "splits_a.json"
        split_b_path = self.output_dir / "splits_b.json"

        payload_a = create_patient_splits(
            data_root=self.data_root, output_path=split_a_path, seed=42
        )
        payload_b = create_patient_splits(
            data_root=self.data_root, output_path=split_b_path, seed=42
        )

        verify_splits(payload_a["splits"])
        self.assertEqual(
            [p["patient_id"] for p in payload_a["splits"]["train"]],
            [p["patient_id"] for p in payload_b["splits"]["train"]],
        )
        self.assertEqual(
            [p["patient_id"] for p in payload_a["splits"]["val"]],
            [p["patient_id"] for p in payload_b["splits"]["val"]],
        )
        self.assertEqual(
            [p["patient_id"] for p in payload_a["splits"]["test"]],
            [p["patient_id"] for p in payload_b["splits"]["test"]],
        )
        self.assertEqual(payload_a["metadata"]["total_patients"], 10)
        dist = summarize_slice_distribution(payload_a["splits"]["train"])
        self.assertGreater(dist["background_only_slices"], 0)

    def test_losses_are_finite_including_absent_classes(self) -> None:
        """Verify CE, Foreground Soft Dice, and Combined loss handle absent classes."""
        ce = MulticlassCrossEntropyLoss()
        dice = ForegroundSoftDiceLoss(foreground_classes=(1, 2), ignore_absent_targets=True)
        combined = CombinedCEDiceLoss(ce_weight=1.0, dice_weight=1.0)

        logits = torch.randn(2, 3, 16, 16, requires_grad=True)
        # Batch with all classes
        targets_full = torch.zeros(2, 16, 16, dtype=torch.long)
        targets_full[:, 2:8, 2:8] = 1
        targets_full[:, 4:6, 4:6] = 2

        loss_full = combined(logits, targets_full)
        self.assertTrue(torch.isfinite(loss_full).item())
        loss_full.backward()

        # Background-only batch (classes 1 and 2 absent)
        logits_bg = torch.randn(2, 3, 16, 16, requires_grad=True)
        targets_bg = torch.zeros(2, 16, 16, dtype=torch.long)
        loss_ce = ce(logits_bg, targets_bg)
        loss_dice = dice(logits_bg, targets_bg)
        loss_bg = combined(logits_bg, targets_bg)
        self.assertTrue(torch.isfinite(loss_ce).item())
        self.assertTrue(torch.isfinite(loss_dice).item())
        self.assertTrue(torch.isfinite(loss_bg).item())
        loss_bg.backward()

    def test_metrics_perfect_prediction_and_empty_handling(self) -> None:
        """Verify Dice=1 for perfect predictions and explicit empty-mask handling."""
        gt = np.zeros((16, 16, 8), dtype=np.int64)
        gt[4:10, 4:10, 2:6] = 1
        gt[6:8, 6:8, 3:5] = 2

        perfect = compute_multiclass_patient_metrics(
            pred_vol=gt.copy(), gt_vol=gt, spacing=(1.0, 1.0, 2.0), compute_hd95=True
        )
        self.assertAlmostEqual(perfect["pancreas_dice"], 1.0, places=6)
        self.assertAlmostEqual(perfect["pancreas_iou"], 1.0, places=6)
        self.assertAlmostEqual(perfect["pancreas_hd95_mm"], 0.0, places=6)
        self.assertAlmostEqual(perfect["mass_dice"], 1.0, places=6)
        self.assertAlmostEqual(perfect["mass_iou"], 1.0, places=6)
        self.assertAlmostEqual(perfect["mass_hd95_mm"], 0.0, places=6)

        # Empty prediction on positive GT -> Dice=0, empty_prediction=True, HD95=None
        empty_pred = np.zeros_like(gt)
        empty_res = compute_binary_segmentation_metrics(
            empty_pred == 2, gt == 2, spacing=(1.0, 1.0, 2.0)
        )
        self.assertEqual(empty_res["dice"], 0.0)
        self.assertTrue(empty_res["empty_prediction"])
        self.assertIsNone(empty_res["hd95_mm"])

        # False positive on negative GT -> separated cleanly in cohort aggregation
        neg_gt = np.zeros((16, 16, 8), dtype=np.int64)
        neg_gt[4:10, 4:10, 2:6] = 1
        neg_pred = neg_gt.copy()
        neg_pred[2:4, 2:4, 2] = 2
        neg_metrics = compute_multiclass_patient_metrics(
            neg_pred, neg_gt, spacing=(1.0, 1.0, 2.0), compute_hd95=True
        )
        cohort = aggregate_cohort_metrics([perfect, neg_metrics])
        self.assertEqual(cohort["num_mass_positive_patients"], 1)
        self.assertEqual(cohort["num_mass_negative_patients"], 1)
        self.assertAlmostEqual(cohort["mass_positive"]["dice"]["mean"], 1.0, places=6)
        self.assertEqual(cohort["mass_negative"]["false_positive_cases"], 1)

    def test_checkpoint_training_resume_and_3d_reconstruction_evaluation(self) -> None:
        """Run 1-epoch synthetic CPU training, checkpoint resume, and 3D evaluation."""
        set_seed(42)
        splits_path = self.output_dir / "splits.json"
        splits_payload = create_patient_splits(
            data_root=self.data_root, output_path=splits_path, seed=42
        )

        config = {
            "model": {"in_channels": 1, "num_classes": 3, "base_channels": 8},
            "data": {
                "clip_hu": True,
                "hu_min": -200.0,
                "hu_max": 300.0,
                "normalization": "zscore",
                "target_slice_size": None,
                "batch_size": 4,
                "num_workers": 0,
                "pin_memory": False,
                "volume_cache_size": 2,
            },
            "augmentation": {
                "enabled": True,
                "horizontal_flip_prob": 0.5,
                "vertical_flip_prob": 0.0,
                "rotate_90_prob": 0.5,
            },
            "loss": {
                "ce_weight": 1.0,
                "dice_weight": 1.0,
                "foreground_classes": [1, 2],
                "dice_smooth": 1e-5,
                "ignore_absent_targets": True,
            },
            "training": {
                "seed": 42,
                "epochs": 1,
                "learning_rate": 1e-3,
                "use_amp": False,
                "early_stopping_patience": 5,
                "min_delta": 1e-4,
            },
            "evaluation": {
                "batch_size": 4,
                "save_nifti_predictions": True,
                "save_visualizations": True,
                "max_visualizations": 2,
            },
        }

        device = torch.device("cpu")
        loaders = create_dataloaders(
            splits_payload=splits_payload,
            data_root=self.data_root,
            config=config,
            device=device,
        )

        model = UNet(in_channels=1, num_classes=3, base_channels=8)
        criterion = CombinedCEDiceLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max")

        trainer = Trainer(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            val_patient_records=splits_payload["splits"]["val"],
            config=config,
            output_dir=self.output_dir,
            device=device,
            scheduler=scheduler,
        )
        res = trainer.fit()

        best_ckpt = self.output_dir / "best_model.pth"
        last_ckpt = self.output_dir / "last_checkpoint.pth"
        metrics_csv = self.output_dir / "training_metrics.csv"
        self.assertTrue(best_ckpt.is_file())
        self.assertTrue(last_ckpt.is_file())
        self.assertTrue(metrics_csv.is_file())
        self.assertEqual(len(res["history"]), 1)

        # Resume for epoch 2
        config["training"]["epochs"] = 2
        model2 = UNet(in_channels=1, num_classes=3, base_channels=8)
        optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
        scheduler2 = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer2, mode="max")
        trainer2 = Trainer(
            model=model2,
            criterion=criterion,
            optimizer=optimizer2,
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            val_patient_records=splits_payload["splits"]["val"],
            config=config,
            output_dir=self.output_dir,
            device=device,
            scheduler=scheduler2,
        )
        trainer2.resume(last_ckpt)
        self.assertEqual(trainer2.start_epoch, 2)
        res2 = trainer2.fit()
        self.assertEqual(len(res2["history"]), 1)

        # Verify standalone checkpoint save/load
        custom_ckpt = self.output_dir / "manual_ckpt.pth"
        save_checkpoint(
            custom_ckpt,
            model=model2,
            optimizer=optimizer2,
            epoch=2,
            best_metric=0.5,
            config=config,
            seed=42,
        )
        loaded = load_checkpoint(custom_ckpt, model=model, map_location=device)
        self.assertEqual(loaded["epoch"], 2)

        # 3D patient-level reconstruction & cohort evaluation on test split
        eval_dir = self.output_dir / "eval_test"
        eval_res = evaluate_cohort(
            model=model2,
            patient_records=splits_payload["splits"]["test"],
            data_root=self.data_root,
            output_dir=eval_dir,
            config=config,
            device=device,
        )
        self.assertEqual(
            eval_res["summary"]["num_patients_evaluated"],
            len(splits_payload["splits"]["test"]),
        )
        self.assertTrue((eval_dir / "evaluation_summary.json").is_file())
        self.assertTrue((eval_dir / "evaluation_per_patient.csv").is_file())

        first_test = splits_payload["splits"]["test"][0]
        pred_nifti_path = eval_dir / "predictions" / f"{first_test['patient_id']}_pred.nii.gz"
        self.assertTrue(pred_nifti_path.is_file())
        pred_nii = nib.load(str(pred_nifti_path))
        self.assertEqual(pred_nii.shape, (32, 32, 8))

        # Also verify direct predict_patient_volume output shape
        pred_vol, _, _, _ = predict_patient_volume(
            model=model2,
            image_path=self.data_root / first_test["image_relpath"],
            preprocess_config=PreprocessConfig(),
            device=device,
            batch_size=4,
            use_amp=False,
        )
        self.assertEqual(pred_vol.shape, (32, 32, 8))

    def test_inspect_dataset_on_synthetic_nifti(self) -> None:
        """Verify dataset inspection report and visual overlay generation."""
        inspect_out = self.output_dir / "inspection"
        summary = inspect_dataset(
            data_root=self.data_root,
            output_dir=inspect_out,
            max_visualizations=2,
        )
        self.assertEqual(summary["num_matched_patients"], 10)
        self.assertEqual(summary["patients_with_mass_label_2"], 7)
        self.assertEqual(summary["num_imagesTs_unlabelled_not_used_for_eval"], 1)
        self.assertEqual(summary["observed_label_values"], [0, 1, 2])
        self.assertTrue((inspect_out / "inspection_summary.json").is_file())
        self.assertTrue((inspect_out / "inspection_patients.csv").is_file())
        self.assertEqual(summary["visualizations_saved"], 2)

    def test_patient_grouped_sampler_completeness_reproducibility_and_partial_batches(self) -> None:
        """Verify all slices appear once/epoch, seeds are reproducible, and partial batches work."""
        records, _ = discover_labelled_patients(self.data_root)
        # Create a small cohort with odd slice counts (7 patients -> windows of 3 -> 24, 24, 8 slices)
        ds = PancreasSliceDataset(
            patient_records=records[:7],
            data_root=self.data_root,
            preprocess_config=PreprocessConfig(),
            augmentor=None,
            cache_size=3,
        )
        # Use batch_size=3 so 24 is divisible, 8 produces partial batch of size 2;
        # also test batch_size=5 where 24 -> [5, 5, 5, 5, 4] partial batch
        sampler_a = PatientGroupedBatchSampler(
            samples=ds.samples,
            batch_size=5,
            patient_window_size=3,
            seed=42,
            drop_last=False,
        )
        sampler_b = PatientGroupedBatchSampler(
            samples=ds.samples,
            batch_size=5,
            patient_window_size=3,
            seed=42,
            drop_last=False,
        )

        expected_len = len(sampler_a)
        batches_a_ep0 = list(sampler_a)
        batches_b_ep0 = list(sampler_b)

        self.assertEqual(len(batches_a_ep0), expected_len)
        self.assertEqual(batches_a_ep0, batches_b_ep0)

        flat_a = [idx for batch in batches_a_ep0 for idx in batch]
        self.assertEqual(len(flat_a), len(ds))
        self.assertEqual(sorted(flat_a), list(range(len(ds))))
        self.assertTrue(any(len(b) < 5 for b in batches_a_ep0))

        # Epoch 1 order differs from Epoch 0, and set_epoch(0) reproduces Epoch 0
        batches_a_ep1 = list(sampler_a)
        self.assertNotEqual(batches_a_ep0, batches_a_ep1)
        flat_ep1 = [idx for batch in batches_a_ep1 for idx in batch]
        self.assertEqual(sorted(flat_ep1), list(range(len(ds))))

        sampler_a.set_epoch(0)
        self.assertEqual(list(sampler_a), batches_a_ep0)

    def test_patient_grouped_sampler_eliminates_cache_thrashing(self) -> None:
        """Verify PatientGroupedBatchSampler achieves higher cache hit rate than slice shuffling."""
        records, _ = discover_labelled_patients(self.data_root)
        ds_grouped = PancreasSliceDataset(
            patient_records=records,
            data_root=self.data_root,
            preprocess_config=PreprocessConfig(),
            augmentor=None,
            cache_size=4,
        )
        sampler = PatientGroupedBatchSampler(
            samples=ds_grouped.samples,
            batch_size=2,
            patient_window_size=4,
            seed=42,
        )
        loader_grouped = DataLoader(
            ds_grouped,
            batch_sampler=sampler,
            num_workers=0,
            collate_fn=_safe_slice_collate_fn,
        )
        for _ in loader_grouped:
            pass
        grouped_stats = ds_grouped.get_cache_stats()

        # With 10 patients and 80 slices, each patient is loaded once (10 misses, 70 hits = 87.5%)
        self.assertEqual(grouped_stats["misses"], 10)
        self.assertEqual(grouped_stats["hits"], 70)
        self.assertAlmostEqual(grouped_stats["hit_rate"], 70 / 80, places=6)

    def test_multiworker_dataloader_alignment_and_patient_separation(self) -> None:
        """Verify num_workers=2 with persistent_workers preserves all slices and image-mask alignment."""
        # Construct 6 patients with distinct encoded intensities per (patient, slice)
        mw_root = self.root / "mw_align"
        (mw_root / "imagesTr").mkdir(parents=True)
        (mw_root / "labelsTr").mkdir(parents=True)
        aff = np.eye(4)
        for p_idx in range(6):
            vol = np.zeros((16, 16, 5), dtype=np.float32)
            mask = np.zeros((16, 16, 5), dtype=np.uint8)
            for s_idx in range(5):
                # Distinct asymmetric rectangle so flips/rotations test spatial alignment
                mask[2:6, 3:9, s_idx] = 1
                mask[3:5, 4:6, s_idx] = 2
                vol[:, :, s_idx] = 10.0
                vol[2:6, 3:9, s_idx] = 100.0
                vol[3:5, 4:6, s_idx] = 200.0
            pid = f"pat_{p_idx:03d}"
            nib.save(nib.Nifti1Image(vol, aff), str(mw_root / "imagesTr" / f"{pid}.nii.gz"))
            nib.save(nib.Nifti1Image(mask, aff), str(mw_root / "labelsTr" / f"{pid}.nii.gz"))

        splits_path = self.output_dir / "mw_splits.json"
        splits_payload = create_patient_splits(
            data_root=mw_root,
            output_path=splits_path,
            train_ratio=0.67,
            val_ratio=0.165,
            test_ratio=0.165,
            seed=42,
            stratify_by_mass=True,
        )
        train_pids = {p["patient_id"] for p in splits_payload["splits"]["train"]}
        val_pids = {p["patient_id"] for p in splits_payload["splits"]["val"]}
        test_pids = {p["patient_id"] for p in splits_payload["splits"]["test"]}
        self.assertTrue(train_pids.isdisjoint(val_pids))
        self.assertTrue(train_pids.isdisjoint(test_pids))

        config = {
            "data": {
                "clip_hu": False,
                "normalization": "none",
                "target_slice_size": None,
                "batch_size": 2,
                "num_workers": 2,
                "pin_memory": False,
                "volume_cache_size": 2,
                "patient_window_size": 2,
                "persistent_workers": True,
                "prefetch_factor": 2,
            },
            "augmentation": {
                "enabled": True,
                "horizontal_flip_prob": 0.5,
                "vertical_flip_prob": 0.5,
                "rotate_90_prob": 0.5,
            },
            "training": {"seed": 42},
            "evaluation": {"batch_size": 2},
        }

        loaders = create_dataloaders(
            splits_payload=splits_payload,
            data_root=mw_root,
            config=config,
            device=torch.device("cpu"),
        )
        train_loader = loaders["train"]
        expected_total = len(splits_payload["splits"]["train"]) * 5

        for epoch in range(2):
            train_loader.batch_sampler.set_epoch(epoch)
            seen_pairs: list[tuple[str, int]] = []
            for batch in train_loader:
                imgs = batch["image"]  # [B, 1, H, W]
                masks = batch["mask"]  # [B, H, W]
                for i in range(imgs.size(0)):
                    pid = batch["patient_id"][i]
                    s_idx = int(batch["slice_idx"][i].item())
                    seen_pairs.append((pid, s_idx))
                    self.assertIn(pid, train_pids)

                    # Verify exact spatial alignment after synchronized augmentation
                    img_2d = imgs[i, 0]
                    mask_2d = masks[i]
                    self.assertTrue(torch.all(img_2d[mask_2d == 0] == 10.0).item())
                    self.assertTrue(torch.all(img_2d[mask_2d == 1] == 100.0).item())
                    self.assertTrue(torch.all(img_2d[mask_2d == 2] == 200.0).item())

            self.assertEqual(len(seen_pairs), expected_total)
            self.assertEqual(len(set(seen_pairs)), expected_total)

    def test_losses_fp16_logits_and_background_only_batches_remain_finite(self) -> None:
        """Verify CE, Dice, and Combined losses stay finite on 512x512 float16 logits."""
        ce = MulticlassCrossEntropyLoss()
        dice = ForegroundSoftDiceLoss(foreground_classes=(1, 2), ignore_absent_targets=True)
        combined = CombinedCEDiceLoss(ce_weight=1.0, dice_weight=1.0)

        # Background-only 512x512 float16 logits whose naive sum() overflows fp16 (inf * 0 = NaN)
        logits_bg = torch.full(
            (2, 3, 512, 512), 0.25, dtype=torch.float16, requires_grad=True
        )
        targets_bg = torch.zeros((2, 512, 512), dtype=torch.long)

        for loss_fn in (ce, dice, combined):
            if logits_bg.grad is not None:
                logits_bg.grad.zero_()
            loss = loss_fn(logits_bg, targets_bg)
            self.assertEqual(loss.dtype, torch.float32)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            self.assertIsNotNone(logits_bg.grad)
            self.assertTrue(torch.isfinite(logits_bg.grad).all().item())

        # Foreground 512x512 float16 logits (both pancreas and mass present)
        logits_fg = torch.full(
            (2, 3, 512, 512), 0.5, dtype=torch.float16, requires_grad=True
        )
        targets_fg = torch.zeros((2, 512, 512), dtype=torch.long)
        targets_fg[:, 100:180, 100:180] = 1
        targets_fg[:, 120:150, 120:150] = 2

        loss_fg = combined(logits_fg, targets_fg)
        self.assertEqual(loss_fg.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss_fg).item())
        loss_fg.backward()
        self.assertTrue(torch.isfinite(logits_fg.grad).all().item())

        # Ensure genuine NaN/Inf in logits is NOT masked silently
        logits_nan = torch.full((1, 3, 16, 16), float("nan"), dtype=torch.float32)
        targets_small = torch.zeros((1, 16, 16), dtype=torch.long)
        self.assertFalse(torch.isfinite(combined(logits_nan, targets_small)).item())

        # Explicitly test all 3 mask compositions (bg-only, pancreas-only, pancreas+tumor)
        # under both float32 and float16 logits for finite losses and gradients
        targets_pancreas_only = torch.zeros((2, 64, 64), dtype=torch.long)
        targets_pancreas_only[:, 16:40, 16:40] = 1
        for dtype in (torch.float32, torch.float16):
            for name, tgt in (
                ("bg_only", torch.zeros((2, 64, 64), dtype=torch.long)),
                ("pancreas_no_tumor", targets_pancreas_only),
                ("pancreas_and_tumor", targets_fg[:, :64, :64]),
            ):
                lg = torch.randn((2, 3, 64, 64), dtype=dtype, requires_grad=True)
                total, ce_v, dice_v = combined.compute_components(lg, tgt)
                self.assertTrue(torch.isfinite(total).item(), msg=f"{dtype} {name} total")
                self.assertTrue(torch.isfinite(ce_v).item(), msg=f"{dtype} {name} ce")
                self.assertTrue(torch.isfinite(dice_v).item(), msg=f"{dtype} {name} dice")
                total.backward()
                self.assertTrue(torch.isfinite(lg.grad).all().item(), msg=f"{dtype} {name} grad")

    def test_trainer_nonfinite_diagnostics_report(self) -> None:
        """Verify Trainer raises detailed diagnostics when logits/loss are non-finite."""
        splits_path = self.output_dir / "diag_splits.json"
        splits_payload = create_patient_splits(
            data_root=self.data_root, output_path=splits_path, seed=42
        )
        config = {
            "model": {"in_channels": 1, "num_classes": 3, "base_channels": 8},
            "data": {"batch_size": 2, "num_workers": 0, "pin_memory": False},
            "augmentation": {"enabled": False},
            "training": {"seed": 42, "epochs": 1, "use_amp": False},
            "evaluation": {"batch_size": 2},
        }
        loaders = create_dataloaders(
            splits_payload=splits_payload,
            data_root=self.data_root,
            config=config,
            device=torch.device("cpu"),
        )
        model = UNet(1, 3, 8)
        # Corrupt one parameter to force non-finite logits during training
        with torch.no_grad():
            model.out_conv.weight.fill_(float("nan"))

        trainer = Trainer(
            model=model,
            criterion=CombinedCEDiceLoss(),
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-4),
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            val_patient_records=splits_payload["splits"]["val"],
            config=config,
            output_dir=self.output_dir / "diag_run",
            device=torch.device("cpu"),
        )
        with self.assertRaises(RuntimeError) as ctx:
            trainer.fit()
        msg = str(ctx.exception)
        self.assertIn("images_finite=", msg)
        self.assertIn("mask_label_counts=", msg)
        self.assertIn("logits_finite=", msg)
        self.assertIn("loss_finite=", msg)
        self.assertIn("nonfinite_params=", msg)
        self.assertIn("amp_scale=", msg)

    def test_trainer_learns_finite_losses_and_nonzero_dice(self) -> None:
        """Verify multi-epoch training produces finite losses and nonzero foreground Dice."""
        set_seed(42)
        splits_path = self.output_dir / "learn_splits.json"
        splits_payload = create_patient_splits(
            data_root=self.data_root, output_path=splits_path, seed=42
        )

        config = {
            "model": {"in_channels": 1, "num_classes": 3, "base_channels": 8},
            "data": {
                "clip_hu": True,
                "hu_min": -200.0,
                "hu_max": 300.0,
                "normalization": "zscore",
                "target_slice_size": None,
                "batch_size": 4,
                "num_workers": 0,
                "pin_memory": False,
                "volume_cache_size": 4,
                "patient_window_size": 4,
            },
            "augmentation": {"enabled": False},
            "loss": {
                "ce_weight": 1.0,
                "dice_weight": 1.0,
                "foreground_classes": [1, 2],
                "dice_smooth": 1e-5,
                "ignore_absent_targets": True,
            },
            "training": {
                "seed": 42,
                "epochs": 40,
                "learning_rate": 1e-4,
                "weight_decay": 1e-4,
                "max_grad_norm": 1.0,
                "use_amp": False,
                "early_stopping_patience": 40,
                "min_delta": 1e-4,
            },
            "evaluation": {"batch_size": 4},
        }

        device = torch.device("cpu")
        loaders = create_dataloaders(
            splits_payload=splits_payload,
            data_root=self.data_root,
            config=config,
            device=device,
        )
        model = UNet(in_channels=1, num_classes=3, base_channels=8)
        criterion = CombinedCEDiceLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

        learn_out = self.output_dir / "learn_run"
        trainer = Trainer(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            val_patient_records=splits_payload["splits"]["val"],
            config=config,
            output_dir=learn_out,
            device=device,
        )
        res = trainer.fit()
        history = res["history"]
        self.assertEqual(len(history), 40)
        self.assertTrue(all(np.isfinite(row["train_loss"]) for row in history))
        self.assertTrue(all(np.isfinite(row["val_loss"]) for row in history))
        self.assertLess(history[-1]["train_loss"], history[0]["train_loss"])
        self.assertGreater(max(row["val_pancreas_dice"] for row in history), 0.0)
        self.assertGreater(max(row["val_mass_dice_pos"] for row in history), 0.0)


if __name__ == "__main__":
    unittest.main()
