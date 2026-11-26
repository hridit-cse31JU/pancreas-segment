"""Volumetric segmentation metrics for pancreas and pancreatic mass evaluation."""

from typing import Any, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def _extract_surface_mask(mask: np.ndarray) -> np.ndarray:
    """Extract surface voxels of a binary 2D/3D mask using 1-voxel erosion."""
    if not np.any(mask):
        return mask
    eroded = binary_erosion(mask, border_value=0)
    surface = np.logical_xor(mask, eroded)
    if not np.any(surface):
        return mask
    return surface


def compute_hd95_mm(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    spacing: Optional[Tuple[float, ...]] = None,
) -> Optional[float]:
    """Compute 95th percentile Hausdorff Distance in millimetres.

    Returns ``None`` when either the prediction or ground truth is empty,
    because surface-to-surface distance is undefined for empty masks.
    """
    pred = np.asarray(pred_bin, dtype=bool)
    gt = np.asarray(gt_bin, dtype=bool)

    if not np.any(pred) or not np.any(gt):
        return None

    if spacing is None:
        sampling = tuple(1.0 for _ in range(pred.ndim))
    else:
        sampling = tuple(float(s) for s in spacing[: pred.ndim])

    pred_surface = _extract_surface_mask(pred)
    gt_surface = _extract_surface_mask(gt)

    # Distance from every voxel to the opposite surface in physical mm
    dist_to_gt = distance_transform_edt(~gt_surface, sampling=sampling)
    dist_to_pred = distance_transform_edt(~pred_surface, sampling=sampling)

    d_pred_to_gt = dist_to_gt[pred_surface]
    d_gt_to_pred = dist_to_pred[gt_surface]
    all_distances = np.concatenate([d_pred_to_gt, d_gt_to_pred])

    return float(np.percentile(all_distances, 95))


def compute_binary_segmentation_metrics(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    spacing: Optional[Tuple[float, ...]] = None,
    compute_hd95: bool = True,
) -> dict[str, Any]:
    """Compute Dice, IoU, precision, recall, and optional HD95 with explicit empty handling."""
    pred = np.asarray(pred_bin, dtype=bool)
    gt = np.asarray(gt_bin, dtype=bool)

    pred_sum = int(pred.sum())
    gt_sum = int(gt.sum())
    tp = int(np.logical_and(pred, gt).sum())
    fp = pred_sum - tp
    fn = gt_sum - tp

    gt_positive = gt_sum > 0
    pred_positive = pred_sum > 0
    empty_prediction = gt_positive and not pred_positive
    false_positive_case = (not gt_positive) and pred_positive

    if not gt_positive and not pred_positive:
        dice = 1.0
        iou = 1.0
        precision: Optional[float] = 1.0
        recall: Optional[float] = 1.0
    elif not gt_positive and pred_positive:
        dice = 0.0
        iou = 0.0
        precision = 0.0
        recall = None
    elif gt_positive and not pred_positive:
        dice = 0.0
        iou = 0.0
        precision = None
        recall = 0.0
    else:
        dice = float((2.0 * tp) / (2.0 * tp + fp + fn))
        iou = float(tp / (tp + fp + fn))
        precision = float(tp / (tp + fp))
        recall = float(tp / (tp + fn))

    hd95 = (
        compute_hd95_mm(pred, gt, spacing=spacing)
        if compute_hd95 and gt_positive and pred_positive
        else None
    )

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "hd95_mm": hd95,
        "gt_voxels": gt_sum,
        "pred_voxels": pred_sum,
        "tp_voxels": tp,
        "fp_voxels": fp,
        "fn_voxels": fn,
        "gt_positive": gt_positive,
        "pred_positive": pred_positive,
        "empty_prediction": empty_prediction,
        "false_positive_case": false_positive_case,
    }


def compute_multiclass_patient_metrics(
    pred_vol: np.ndarray,
    gt_vol: np.ndarray,
    spacing: Optional[Tuple[float, float, float]] = None,
    compute_hd95: bool = True,
) -> dict[str, Any]:
    """Compute patient-level metrics for pancreas (class 1) and mass (class 2)."""
    pancreas_metrics = compute_binary_segmentation_metrics(
        pred_vol == 1, gt_vol == 1, spacing=spacing, compute_hd95=compute_hd95
    )
    mass_metrics = compute_binary_segmentation_metrics(
        pred_vol == 2, gt_vol == 2, spacing=spacing, compute_hd95=compute_hd95
    )

    return {
        "pancreas_dice": pancreas_metrics["dice"],
        "pancreas_iou": pancreas_metrics["iou"],
        "pancreas_precision": pancreas_metrics["precision"],
        "pancreas_recall": pancreas_metrics["recall"],
        "pancreas_hd95_mm": pancreas_metrics["hd95_mm"],
        "pancreas_gt_positive": pancreas_metrics["gt_positive"],
        "pancreas_empty_prediction": pancreas_metrics["empty_prediction"],
        "pancreas_gt_voxels": pancreas_metrics["gt_voxels"],
        "pancreas_pred_voxels": pancreas_metrics["pred_voxels"],
        "mass_dice": mass_metrics["dice"],
        "mass_iou": mass_metrics["iou"],
        "mass_precision": mass_metrics["precision"],
        "mass_recall": mass_metrics["recall"],
        "mass_hd95_mm": mass_metrics["hd95_mm"],
        "mass_gt_positive": mass_metrics["gt_positive"],
        "mass_pred_positive": mass_metrics["pred_positive"],
        "mass_empty_prediction": mass_metrics["empty_prediction"],
        "mass_false_positive_case": mass_metrics["false_positive_case"],
        "mass_gt_voxels": mass_metrics["gt_voxels"],
        "mass_pred_voxels": mass_metrics["pred_voxels"],
    }


def _mean_std(values: list[float]) -> dict[str, Optional[float]]:
    if not values:
        return {"mean": None, "std": None, "count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "count": int(len(values)),
    }


def aggregate_cohort_metrics(
    per_patient_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate patient-level metrics, separating tumor-positive and negative cases."""
    pos_patients = [r for r in per_patient_results if r["mass_gt_positive"]]
    neg_patients = [r for r in per_patient_results if not r["mass_gt_positive"]]
    pancreas_pos = [r for r in per_patient_results if r["pancreas_gt_positive"]]

    mass_pos_dice = [float(r["mass_dice"]) for r in pos_patients]
    mass_pos_iou = [float(r["mass_iou"]) for r in pos_patients]
    mass_pos_prec = [
        float(r["mass_precision"])
        for r in pos_patients
        if r["mass_precision"] is not None
    ]
    mass_pos_rec = [
        float(r["mass_recall"]) for r in pos_patients if r["mass_recall"] is not None
    ]
    mass_pos_hd95 = [
        float(r["mass_hd95_mm"]) for r in pos_patients if r["mass_hd95_mm"] is not None
    ]

    pancreas_dice = [float(r["pancreas_dice"]) for r in pancreas_pos]
    pancreas_iou = [float(r["pancreas_iou"]) for r in pancreas_pos]
    pancreas_hd95 = [
        float(r["pancreas_hd95_mm"])
        for r in pancreas_pos
        if r["pancreas_hd95_mm"] is not None
    ]

    neg_fp_cases = sum(1 for r in neg_patients if r["mass_false_positive_case"])
    neg_fp_voxels = [int(r["mass_pred_voxels"]) for r in neg_patients]
    empty_mass_predictions = sum(
        1 for r in pos_patients if r["mass_empty_prediction"]
    )
    empty_pancreas_predictions = sum(
        1 for r in pancreas_pos if r["pancreas_empty_prediction"]
    )

    return {
        "num_patients_evaluated": len(per_patient_results),
        "num_mass_positive_patients": len(pos_patients),
        "num_mass_negative_patients": len(neg_patients),
        "num_mass_empty_predictions_on_positive": empty_mass_predictions,
        "num_pancreas_empty_predictions_on_positive": empty_pancreas_predictions,
        "mass_positive": {
            "dice": _mean_std(mass_pos_dice),
            "iou": _mean_std(mass_pos_iou),
            "precision": _mean_std(mass_pos_prec),
            "recall": _mean_std(mass_pos_rec),
            "hd95_mm": _mean_std(mass_pos_hd95),
        },
        "mass_negative": {
            "false_positive_cases": neg_fp_cases,
            "false_positive_rate": (
                float(neg_fp_cases / len(neg_patients)) if neg_patients else None
            ),
            "false_positive_voxels": _mean_std([float(v) for v in neg_fp_voxels]),
        },
        "pancreas_positive": {
            "dice": _mean_std(pancreas_dice),
            "iou": _mean_std(pancreas_iou),
            "hd95_mm": _mean_std(pancreas_hd95),
        },
    }
