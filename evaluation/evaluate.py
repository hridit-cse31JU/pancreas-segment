"""Patient-level 3D volumetric evaluation from 2D axial U-Net predictions."""

import csv
import json
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from data.preprocessing import (
    PreprocessConfig,
    extract_axial_slice,
    load_nifti_canonical,
    pad_or_crop_slice_pair,
    preprocess_ct_volume,
    validate_volume_pair,
)
from training.metrics import (
    aggregate_cohort_metrics,
    compute_multiclass_patient_metrics,
)


def _restore_slice_size(
    pred_2d: np.ndarray,
    orig_h: int,
    orig_w: int,
) -> np.ndarray:
    """Restore a padded/cropped 2D prediction slice back to native (orig_h, orig_w)."""
    cur_h, cur_w = pred_2d.shape
    if cur_h == orig_h and cur_w == orig_w:
        return pred_2d

    out = np.zeros((orig_h, orig_w), dtype=pred_2d.dtype)

    # Compute centered source/destination ranges
    if cur_h >= orig_h:
        src_h_start = (cur_h - orig_h) // 2
        dst_h_start = 0
        copy_h = orig_h
    else:
        src_h_start = 0
        dst_h_start = (orig_h - cur_h) // 2
        copy_h = cur_h

    if cur_w >= orig_w:
        src_w_start = (cur_w - orig_w) // 2
        dst_w_start = 0
        copy_w = orig_w
    else:
        src_w_start = 0
        dst_w_start = (orig_w - cur_w) // 2
        copy_w = cur_w

    out[
        dst_h_start : dst_h_start + copy_h,
        dst_w_start : dst_w_start + copy_w,
    ] = pred_2d[
        src_h_start : src_h_start + copy_h,
        src_w_start : src_w_start + copy_w,
    ]
    return out


@torch.no_grad()
def predict_patient_volume(
    model: nn.Module,
    image_path: str | Path,
    preprocess_config: PreprocessConfig,
    device: torch.device,
    batch_size: int = 8,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Run slice-by-slice 2D inference and reconstruct a 3D prediction volume.

    Returns:
        Tuple of ``(pred_vol_3d, preprocessed_ct_3d, canonical_affine, spacing)``.
    """
    model.eval()
    raw_vol, affine, spacing = load_nifti_canonical(image_path, is_mask=False)
    proc_vol = preprocess_ct_volume(
        raw_vol,
        clip_hu=preprocess_config.clip_hu,
        hu_min=preprocess_config.hu_min,
        hu_max=preprocess_config.hu_max,
        normalization=preprocess_config.normalization,
    )

    orig_h, orig_w, num_slices = proc_vol.shape
    amp_enabled = bool(use_amp) and device.type == "cuda"

    dummy_mask_slice = np.zeros((orig_h, orig_w), dtype=np.int64)
    predicted_slices: list[np.ndarray] = []

    for start in range(0, num_slices, batch_size):
        end = min(start + batch_size, num_slices)
        batch_arrays = []
        for s_idx in range(start, end):
            img_slice = extract_axial_slice(proc_vol, s_idx)
            if preprocess_config.target_slice_size is not None:
                img_slice, _ = pad_or_crop_slice_pair(
                    img_slice, dummy_mask_slice, preprocess_config.target_slice_size
                )
            batch_arrays.append(img_slice)

        batch_np = np.stack(batch_arrays, axis=0)  # [B, H, W]
        batch_tensor = (
            torch.from_numpy(np.ascontiguousarray(batch_np))
            .unsqueeze(1)
            .to(device=device, dtype=torch.float32)
        )

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(batch_tensor)
        preds = torch.argmax(logits, dim=1).cpu().numpy().astype(np.uint8)

        for i in range(preds.shape[0]):
            restored = _restore_slice_size(preds[i], orig_h, orig_w)
            predicted_slices.append(restored)

    pred_vol = np.stack(predicted_slices, axis=2)  # [H, W, Z]
    return pred_vol, proc_vol, affine, spacing


def save_prediction_nifti(
    pred_vol: np.ndarray,
    affine: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Save a 3D integer segmentation prediction as a NIfTI file preserving geometry."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nii = nib.Nifti1Image(pred_vol.astype(np.uint8), affine)
    nib.save(nii, str(out_path))
    return out_path


def save_qualitative_visualization(
    ct_vol: np.ndarray,
    gt_vol: np.ndarray,
    pred_vol: np.ndarray,
    patient_id: str,
    output_path: str | Path,
) -> Path:
    """Save a 3-panel (CT, Ground Truth, Prediction) axial slice PNG."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Choose the slice with the largest tumor area, else largest pancreas area, else mid-slice
    mass_counts = np.sum(gt_vol == 2, axis=(0, 1))
    pancreas_counts = np.sum(gt_vol == 1, axis=(0, 1))
    if np.any(mass_counts > 0):
        slice_idx = int(np.argmax(mass_counts))
    elif np.any(pancreas_counts > 0):
        slice_idx = int(np.argmax(pancreas_counts))
    else:
        slice_idx = int(ct_vol.shape[2] // 2)

    ct_slice = np.rot90(ct_vol[:, :, slice_idx])
    gt_slice = np.rot90(gt_vol[:, :, slice_idx])
    pred_slice = np.rot90(pred_vol[:, :, slice_idx])

    cmap = ListedColormap(["black", "#00d4aa", "#ff4b5c"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(ct_slice, cmap="gray")
    axes[0].set_title(f"{patient_id} (slice {slice_idx})\nPreprocessed CT")
    axes[0].axis("off")

    axes[1].imshow(ct_slice, cmap="gray")
    axes[1].imshow(
        np.ma.masked_where(gt_slice == 0, gt_slice),
        cmap=cmap,
        vmin=0,
        vmax=2,
        alpha=0.55,
        interpolation="nearest",
    )
    axes[1].set_title("Ground Truth Overlay\n(Green=Pancreas, Red=Mass)")
    axes[1].axis("off")

    axes[2].imshow(ct_slice, cmap="gray")
    axes[2].imshow(
        np.ma.masked_where(pred_slice == 0, pred_slice),
        cmap=cmap,
        vmin=0,
        vmax=2,
        alpha=0.55,
        interpolation="nearest",
    )
    axes[2].set_title("U-Net Prediction Overlay\n(Green=Pancreas, Red=Mass)")
    axes[2].axis("off")

    plt.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def evaluate_cohort(
    model: nn.Module,
    patient_records: list[dict[str, Any]],
    data_root: str | Path,
    output_dir: str | Path,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate 3D patient-level segmentation on all patients in a labelled split."""
    root = Path(data_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = config.get("data", {})
    eval_cfg = config.get("evaluation", {})
    train_cfg = config.get("training", {})

    target_size = data_cfg.get("target_slice_size")
    if target_size is not None:
        target_size = (int(target_size[0]), int(target_size[1]))

    preprocess_cfg = PreprocessConfig(
        clip_hu=bool(data_cfg.get("clip_hu", True)),
        hu_min=float(data_cfg.get("hu_min", -200.0)),
        hu_max=float(data_cfg.get("hu_max", 300.0)),
        normalization=str(data_cfg.get("normalization", "zscore")),
        target_slice_size=target_size,
    )

    batch_size = int(eval_cfg.get("batch_size", 8))
    save_nifti = bool(eval_cfg.get("save_nifti_predictions", True))
    save_vis = bool(eval_cfg.get("save_visualizations", True))
    max_vis = int(eval_cfg.get("max_visualizations", 10))
    use_amp = bool(train_cfg.get("use_amp", True))

    per_patient_results: list[dict[str, Any]] = []
    vis_saved = 0

    for record in tqdm(patient_records, desc="Evaluating 3D volumes"):
        pid = record["patient_id"]
        img_path = root / record["image_relpath"]
        mask_path = root / record["mask_relpath"]

        gt_vol, gt_affine, gt_spacing = load_nifti_canonical(mask_path, is_mask=True)
        pred_vol, proc_ct, pred_affine, pred_spacing = predict_patient_volume(
            model=model,
            image_path=img_path,
            preprocess_config=preprocess_cfg,
            device=device,
            batch_size=batch_size,
            use_amp=use_amp,
        )
        validate_volume_pair(
            pred_vol.shape,
            pred_affine,
            gt_vol.shape,
            gt_affine,
            patient_id=pid,
        )

        metrics = compute_multiclass_patient_metrics(
            pred_vol=pred_vol,
            gt_vol=gt_vol,
            spacing=gt_spacing,
            compute_hd95=True,
        )
        metrics["patient_id"] = pid
        metrics["volume_shape"] = list(gt_vol.shape)
        metrics["voxel_spacing_mm"] = list(gt_spacing)
        per_patient_results.append(metrics)

        if save_nifti:
            save_prediction_nifti(
                pred_vol,
                affine=gt_affine,
                output_path=out_dir / "predictions" / f"{pid}_pred.nii.gz",
            )

        if save_vis and vis_saved < max_vis:
            save_qualitative_visualization(
                ct_vol=proc_ct,
                gt_vol=gt_vol,
                pred_vol=pred_vol,
                patient_id=pid,
                output_path=out_dir / "visualizations" / f"{pid}_overlay.png",
            )
            vis_saved += 1

    summary = aggregate_cohort_metrics(per_patient_results)

    # Save per-patient CSV
    if per_patient_results:
        csv_path = out_dir / "evaluation_per_patient.csv"
        fieldnames = ["patient_id"] + [
            k for k in per_patient_results[0].keys() if k != "patient_id"
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_patient_results)

    # Save summary JSON
    summary_payload = {
        "summary": summary,
        "per_patient": per_patient_results,
    }
    with (out_dir / "evaluation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return summary_payload
