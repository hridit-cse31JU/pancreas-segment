"""Evaluation metrics, statistical tests, and post-processing for PRAC-2.5D v3.2.6.

Reuses surface extraction, HD95, and binary/multiclass primitives from
``training/metrics.py`` while implementing all Section 7 requirements:
    - NSD @ 2.0 mm physical tolerance
    - Exact 3D maximum tumor diameter across boundary voxels (no spherical assumption)
    - 26-connected 3D lesion detection with exact 1-to-1 bipartite matching
      (IoU >= 0.10 OR centroid d_mm <= 15.0)
    - Small-tumor subgroup metrics (Vol(Tumor)/Vol(Union) < 0.05 and max_diam < 2.0 cm)
    - Post-processing ablation PP0, PP1 (< 50 mm^3), PP2 (tunable V_min)
    - Paired two-sided Wilcoxon signed-rank test
    - TCIA-80 healthy-control false-positive tumor volume metrics
"""

from typing import Any, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, label as ndimage_label
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist
from scipy.stats import wilcoxon

from training.metrics import (
    _extract_surface_mask,
    compute_binary_segmentation_metrics,
    compute_multiclass_patient_metrics,
)


_CONN_26 = np.ones((3, 3, 3), dtype=int)


def compute_nsd_mm(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    spacing: Optional[Tuple[float, ...]] = None,
    tolerance_mm: float = 2.0,
) -> float:
    """Compute Normalized Surface Dice (NSD) at ``tolerance_mm`` physical distance."""
    pred = np.asarray(pred_bin, dtype=bool)
    gt = np.asarray(gt_bin, dtype=bool)

    pred_any = bool(np.any(pred))
    gt_any = bool(np.any(gt))
    if not pred_any and not gt_any:
        return 1.0
    if not pred_any or not gt_any:
        return 0.0

    if spacing is None:
        sampling = tuple(1.0 for _ in range(pred.ndim))
    else:
        sampling = tuple(float(s) for s in spacing[: pred.ndim])

    pred_surface = _extract_surface_mask(pred)
    gt_surface = _extract_surface_mask(gt)

    dist_to_gt = distance_transform_edt(~gt_surface, sampling=sampling)
    dist_to_pred = distance_transform_edt(~pred_surface, sampling=sampling)

    tol = float(tolerance_mm)
    n_pred_within = int(np.sum(dist_to_gt[pred_surface] <= tol))
    n_gt_within = int(np.sum(dist_to_pred[gt_surface] <= tol))
    denom = int(pred_surface.sum()) + int(gt_surface.sum())
    if denom == 0:
        return 1.0
    return float((n_pred_within + n_gt_within) / denom)


def compute_max_3d_diameter_mm(
    mask_bin: np.ndarray,
    spacing: Tuple[float, float, float],
) -> float:
    """Compute largest pairwise Euclidean distance in physical mm across boundary voxels."""
    mask = np.asarray(mask_bin, dtype=bool)
    if not np.any(mask):
        return 0.0

    surface = _extract_surface_mask(mask)
    coords = np.argwhere(surface).astype(np.float64)
    if len(coords) <= 1:
        return 0.0

    sp = np.asarray(spacing[: mask.ndim], dtype=np.float64)
    pts_mm = coords * sp

    if len(pts_mm) <= 2000:
        return float(pdist(pts_mm).max())

    # Convex hull vertices attain the exact Euclidean diameter for non-degenerate 3D sets
    try:
        hull = ConvexHull(pts_mm)
        hull_pts = pts_mm[hull.vertices]
        if len(hull_pts) <= 1:
            return 0.0
        return float(pdist(hull_pts).max())
    except QhullError:
        # Degenerate (e.g. single-slice coplanar) boundary: exact chunked search
        max_sq = 0.0
        block = 512
        n_pts = len(pts_mm)
        for i in range(0, n_pts, block):
            a = pts_mm[i : i + block]
            for j in range(i, n_pts, block):
                b = pts_mm[j : j + block]
                diff = a[:, None, :] - b[None, :, :]
                sq = float(np.sum(diff * diff, axis=-1).max())
                if sq > max_sq:
                    max_sq = sq
        return float(np.sqrt(max_sq))


def compute_lesion_detection_metrics(
    pred_tumor: np.ndarray,
    gt_tumor: np.ndarray,
    spacing: Tuple[float, float, float],
    iou_threshold: float = 0.10,
    centroid_dist_mm: float = 15.0,
) -> dict[str, Any]:
    """Compute lesion-level TP/FP/FN via 26-CC and exact 1-to-1 bipartite matching."""
    pred_bin = np.asarray(pred_tumor, dtype=bool)
    gt_bin = np.asarray(gt_tumor, dtype=bool)

    gt_labels, n_gt = ndimage_label(gt_bin, structure=_CONN_26)
    pred_labels, n_pred = ndimage_label(pred_bin, structure=_CONN_26)

    if n_gt == 0 and n_pred == 0:
        return {
            "lesion_tp": 0,
            "lesion_fp": 0,
            "lesion_fn": 0,
            "lesion_gt_count": 0,
            "lesion_pred_count": 0,
            "lesion_sensitivity": None,
            "lesion_precision": None,
            "lesion_f1": None,
        }
    if n_gt == 0:
        return {
            "lesion_tp": 0,
            "lesion_fp": int(n_pred),
            "lesion_fn": 0,
            "lesion_gt_count": 0,
            "lesion_pred_count": int(n_pred),
            "lesion_sensitivity": None,
            "lesion_precision": 0.0,
            "lesion_f1": 0.0,
        }
    if n_pred == 0:
        return {
            "lesion_tp": 0,
            "lesion_fp": 0,
            "lesion_fn": int(n_gt),
            "lesion_gt_count": int(n_gt),
            "lesion_pred_count": 0,
            "lesion_sensitivity": 0.0,
            "lesion_precision": None,
            "lesion_f1": 0.0,
        }

    sp = np.asarray(spacing[:3], dtype=np.float64)

    def _component_stats(
        lbl_vol: np.ndarray, n_comp: int
    ) -> tuple[np.ndarray, np.ndarray]:
        slices = find_objects(lbl_vol)
        vols = np.zeros(n_comp, dtype=np.int64)
        centroids = np.zeros((n_comp, 3), dtype=np.float64)
        for idx in range(n_comp):
            sl = slices[idx]
            comp_mask = lbl_vol[sl] == (idx + 1)
            vols[idx] = int(comp_mask.sum())
            local_coords = np.argwhere(comp_mask).astype(np.float64)
            offsets = np.array([s.start for s in sl], dtype=np.float64)
            centroids[idx] = (local_coords.mean(axis=0) + offsets) * sp
        return vols, centroids

    gt_vols, gt_centroids = _component_stats(gt_labels, n_gt)
    pred_vols, pred_centroids = _component_stats(pred_labels, n_pred)

    inter = np.zeros((n_gt, n_pred), dtype=np.int64)
    overlap_mask = (gt_labels > 0) & (pred_labels > 0)
    if np.any(overlap_mask):
        g_ov = gt_labels[overlap_mask].astype(np.int64) - 1
        p_ov = pred_labels[overlap_mask].astype(np.int64) - 1
        pair_ids = g_ov * n_pred + p_ov
        unique_pairs, counts = np.unique(pair_ids, return_counts=True)
        for pair_id, cnt in zip(unique_pairs, counts):
            inter[int(pair_id // n_pred), int(pair_id % n_pred)] = int(cnt)

    union = gt_vols[:, None] + pred_vols[None, :] - inter
    iou = inter.astype(np.float64) / np.maximum(union, 1).astype(np.float64)
    d_mm = np.linalg.norm(
        gt_centroids[:, None, :] - pred_centroids[None, :, :], axis=-1
    )

    eligible = (iou >= float(iou_threshold)) | (d_mm <= float(centroid_dist_mm))
    ineligible_cost = 1e6 * max(n_gt, n_pred) + 1e6
    cost = np.where(eligible, -10.0 - iou + 1e-4 * d_mm, ineligible_cost)

    row_ind, col_ind = linear_sum_assignment(cost)
    tp = int(sum(1 for r, c in zip(row_ind, col_ind) if eligible[r, c]))
    fp = int(n_pred - tp)
    fn = int(n_gt - tp)

    sensitivity = float(tp / n_gt)
    precision = float(tp / n_pred)
    f1 = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    return {
        "lesion_tp": tp,
        "lesion_fp": fp,
        "lesion_fn": fn,
        "lesion_gt_count": int(n_gt),
        "lesion_pred_count": int(n_pred),
        "lesion_sensitivity": sensitivity,
        "lesion_precision": precision,
        "lesion_f1": f1,
    }


def apply_postprocessing(
    pred_vol: np.ndarray,
    spacing: Tuple[float, float, float],
    mode: str = "pp0",
    v_min_mm3: Optional[float] = None,
    dilation_mm: float = 2.0,
) -> np.ndarray:
    """Apply PRAC-2.5D post-processing (PP0, PP1, or PP2) on 3D discrete predictions.

    Modes:
        - ``pp0``: Largest 3D 26-connected union CC + 2 mm dilated union gating, no tumor drop.
        - ``pp1``: ``pp0`` + drop tumor 26-CCs smaller than 50 mm^3.
        - ``pp2``: ``pp0`` + drop tumor 26-CCs smaller than ``v_min_mm3``.
    """
    pred = np.asarray(pred_vol, dtype=np.uint8)
    mode_norm = str(mode).lower()
    if mode_norm == "pp0":
        eff_v_min = 0.0
    elif mode_norm == "pp1":
        eff_v_min = 50.0
    elif mode_norm == "pp2":
        if v_min_mm3 is None:
            raise ValueError("v_min_mm3 must be provided for mode='pp2'.")
        eff_v_min = float(v_min_mm3)
    else:
        raise ValueError(
            f"Unsupported post-processing mode '{mode}'. Expected 'pp0', 'pp1', or 'pp2'."
        )

    union = pred >= 1
    if not np.any(union):
        return np.zeros_like(pred, dtype=np.uint8)

    union_cc, n_union = ndimage_label(union, structure=_CONN_26)
    counts = np.bincount(union_cc.ravel())
    counts[0] = 0
    largest_label = int(np.argmax(counts))
    largest_union_cc = union_cc == largest_label

    sp = tuple(float(s) for s in spacing[: pred.ndim])
    if np.all(largest_union_cc):
        dilated_union = np.ones_like(largest_union_cc, dtype=bool)
    else:
        dilated_union = (
            distance_transform_edt(~largest_union_cc, sampling=sp) <= float(dilation_mm)
        )

    tumor_gated = (pred == 2) & dilated_union

    if eff_v_min > 0.0 and np.any(tumor_gated):
        tum_cc, n_tum = ndimage_label(tumor_gated, structure=_CONN_26)
        tum_counts = np.bincount(tum_cc.ravel())
        voxel_vol_mm3 = float(np.prod(sp))
        keep = np.zeros(n_tum + 1, dtype=bool)
        for comp_id in range(1, n_tum + 1):
            if float(tum_counts[comp_id]) * voxel_vol_mm3 >= eff_v_min:
                keep[comp_id] = True
        tumor_kept = keep[tum_cc]
    else:
        tumor_kept = tumor_gated

    out = np.zeros_like(pred, dtype=np.uint8)
    out[largest_union_cc] = 1
    out[tumor_kept] = 2
    return out


def compute_prac_patient_metrics(
    pred_vol: np.ndarray,
    gt_vol: np.ndarray,
    spacing: Tuple[float, float, float],
    compute_surfaces: bool = True,
) -> dict[str, Any]:
    """Compute complete Section 7 PRAC-2.5D metrics for one 3D patient volume."""
    base = compute_multiclass_patient_metrics(
        pred_vol=pred_vol,
        gt_vol=gt_vol,
        spacing=spacing,
        compute_hd95=compute_surfaces,
    )

    pred_union = pred_vol >= 1
    gt_union = gt_vol >= 1
    union_metrics = compute_binary_segmentation_metrics(
        pred_union, gt_union, spacing=spacing, compute_hd95=compute_surfaces
    )

    pred_pan = pred_vol == 1
    gt_pan = gt_vol == 1
    pred_tum = pred_vol == 2
    gt_tum = gt_vol == 2

    if compute_surfaces:
        pan_nsd = (
            compute_nsd_mm(pred_pan, gt_pan, spacing=spacing, tolerance_mm=2.0)
            if np.any(gt_pan)
            else None
        )
        union_nsd = (
            compute_nsd_mm(pred_union, gt_union, spacing=spacing, tolerance_mm=2.0)
            if np.any(gt_union)
            else None
        )
        tum_nsd = (
            compute_nsd_mm(pred_tum, gt_tum, spacing=spacing, tolerance_mm=2.0)
            if np.any(gt_tum)
            else None
        )
    else:
        pan_nsd = None
        union_nsd = None
        tum_nsd = None

    voxel_vol_mm3 = float(np.prod(spacing[:3]))
    gt_tum_voxels = int(gt_tum.sum())
    gt_union_voxels = int(gt_union.sum())
    gt_tum_vol_mm3 = float(gt_tum_voxels * voxel_vol_mm3)
    gt_union_vol_mm3 = float(gt_union_voxels * voxel_vol_mm3)
    pred_tum_vol_ml = float(int(pred_tum.sum()) * voxel_vol_mm3 / 1000.0)

    if gt_tum_voxels > 0:
        rel_vol_ratio = (
            float(gt_tum_voxels / gt_union_voxels) if gt_union_voxels > 0 else 1.0
        )
        max_diam_mm = (
            compute_max_3d_diameter_mm(gt_tum, spacing=spacing)
            if compute_surfaces
            else 0.0
        )
        small_ratio = rel_vol_ratio < 0.05
        small_diam = max_diam_mm < 20.0
    else:
        rel_vol_ratio = None
        max_diam_mm = None
        small_ratio = False
        small_diam = False

    lesion_metrics = compute_lesion_detection_metrics(
        pred_tumor=pred_tum, gt_tumor=gt_tum, spacing=spacing
    )

    result = dict(base)
    result.update(
        {
            "union_dice": union_metrics["dice"],
            "union_iou": union_metrics["iou"],
            "union_hd95_mm": union_metrics["hd95_mm"],
            "union_gt_positive": union_metrics["gt_positive"],
            "pancreas_nsd_2mm": pan_nsd,
            "union_nsd_2mm": union_nsd,
            "tumor_dice": base["mass_dice"],
            "tumor_hd95_mm": base["mass_hd95_mm"],
            "tumor_nsd_2mm": tum_nsd,
            "tumor_gt_positive": base["mass_gt_positive"],
            "gt_tumor_volume_mm3": gt_tum_vol_mm3,
            "gt_union_volume_mm3": gt_union_vol_mm3,
            "pred_tumor_volume_ml": pred_tum_vol_ml,
            "tumor_union_vol_ratio": rel_vol_ratio,
            "gt_tumor_max_diameter_mm": max_diam_mm,
            "is_small_tumor_ratio_lt_005": small_ratio,
            "is_small_tumor_diam_lt_2cm": small_diam,
        }
    )
    result.update(lesion_metrics)
    return result


def _summary_stats(values: list[float]) -> dict[str, Optional[float] | int]:
    if not values:
        return {"mean": None, "std": None, "median": None, "count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "median": float(np.median(arr)),
        "count": int(len(values)),
    }


def _collect_metric(
    records: list[dict[str, Any]], key: str
) -> list[float]:
    return [float(r[key]) for r in records if r.get(key) is not None]


def aggregate_prac_cohort_metrics(
    per_patient_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate all Section 7 metrics (mean +/- SD, median, subgroups, lesion-level, FP)."""
    pan_pos = [r for r in per_patient_results if r.get("pancreas_gt_positive")]
    union_pos = [r for r in per_patient_results if r.get("union_gt_positive")]
    tum_pos = [r for r in per_patient_results if r.get("tumor_gt_positive")]
    tum_neg = [r for r in per_patient_results if not r.get("tumor_gt_positive")]

    small_ratio = [r for r in tum_pos if r.get("is_small_tumor_ratio_lt_005")]
    small_diam = [r for r in tum_pos if r.get("is_small_tumor_diam_lt_2cm")]
    small_any = [
        r
        for r in tum_pos
        if r.get("is_small_tumor_ratio_lt_005") or r.get("is_small_tumor_diam_lt_2cm")
    ]

    total_tp = sum(int(r.get("lesion_tp", 0)) for r in per_patient_results)
    total_fp = sum(int(r.get("lesion_fp", 0)) for r in per_patient_results)
    total_fn = sum(int(r.get("lesion_fn", 0)) for r in per_patient_results)

    lesion_sens = (
        float(total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else None
    )
    lesion_prec = (
        float(total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else None
    )
    lesion_f1 = (
        float((2 * total_tp) / (2 * total_tp + total_fp + total_fn))
        if (2 * total_tp + total_fp + total_fn) > 0
        else None
    )

    neg_fp_vols_ml = [float(r.get("pred_tumor_volume_ml", 0.0)) for r in tum_neg]
    neg_fp_cases = sum(1 for r in tum_neg if int(r.get("mass_pred_voxels", 0)) > 0)

    return {
        "num_patients_evaluated": len(per_patient_results),
        "num_tumor_positive": len(tum_pos),
        "num_tumor_negative": len(tum_neg),
        "pancreas_3d": {
            "dice": _summary_stats(_collect_metric(pan_pos, "pancreas_dice")),
            "hd95_mm": _summary_stats(_collect_metric(pan_pos, "pancreas_hd95_mm")),
            "nsd_2mm": _summary_stats(_collect_metric(pan_pos, "pancreas_nsd_2mm")),
        },
        "union_3d": {
            "dice": _summary_stats(_collect_metric(union_pos, "union_dice")),
            "hd95_mm": _summary_stats(_collect_metric(union_pos, "union_hd95_mm")),
            "nsd_2mm": _summary_stats(_collect_metric(union_pos, "union_nsd_2mm")),
        },
        "tumor_3d": {
            "dice": _summary_stats(_collect_metric(tum_pos, "tumor_dice")),
            "hd95_mm": _summary_stats(_collect_metric(tum_pos, "tumor_hd95_mm")),
            "nsd_2mm": _summary_stats(_collect_metric(tum_pos, "tumor_nsd_2mm")),
        },
        "small_tumor_ratio_lt_005": {
            "dice": _summary_stats(_collect_metric(small_ratio, "tumor_dice")),
            "hd95_mm": _summary_stats(_collect_metric(small_ratio, "tumor_hd95_mm")),
            "nsd_2mm": _summary_stats(_collect_metric(small_ratio, "tumor_nsd_2mm")),
        },
        "small_tumor_diam_lt_2cm": {
            "dice": _summary_stats(_collect_metric(small_diam, "tumor_dice")),
            "hd95_mm": _summary_stats(_collect_metric(small_diam, "tumor_hd95_mm")),
            "nsd_2mm": _summary_stats(_collect_metric(small_diam, "tumor_nsd_2mm")),
        },
        "small_tumor_combined": {
            "dice": _summary_stats(_collect_metric(small_any, "tumor_dice")),
        },
        "lesion_level": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "sensitivity": lesion_sens,
            "precision": lesion_prec,
            "f1": lesion_f1,
        },
        "tumor_negative_fp": {
            "num_scans": len(tum_neg),
            "scans_with_fp": neg_fp_cases,
            "pct_scans_with_fp": (
                float(100.0 * neg_fp_cases / len(tum_neg)) if tum_neg else None
            ),
            "fp_tumor_volume_ml": _summary_stats(neg_fp_vols_ml),
        },
    }


def compute_paired_wilcoxon(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> dict[str, Any]:
    """Run paired two-sided Wilcoxon signed-rank test on patient-level scores."""
    a = np.asarray(list(scores_a), dtype=np.float64)
    b = np.asarray(list(scores_b), dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b):
        raise ValueError(
            f"Expected equal-length 1D sequences, got {a.shape} and {b.shape}."
        )
    if len(a) == 0:
        raise ValueError("Cannot compute Wilcoxon test on empty sequences.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Non-finite values found in Wilcoxon input scores.")

    diff = b - a
    if np.all(diff == 0.0):
        stat = 0.0
        p_val = 1.0
    else:
        res = wilcoxon(a, b, alternative="two-sided")
        stat = float(res.statistic)
        p_val = float(res.pvalue)

    return {
        "n": int(len(a)),
        "statistic": stat,
        "p_value": p_val,
        "significant_005": bool(p_val < 0.05),
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
    }


def compute_tcia_fp_metrics(
    per_patient_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize TCIA-80 healthy-control Pancreas 3D Dice and FP tumor volume."""
    agg = aggregate_prac_cohort_metrics(per_patient_results)
    fp_info = agg["tumor_negative_fp"]
    return {
        "num_scans": fp_info["num_scans"],
        "scans_with_fp": fp_info["scans_with_fp"],
        "pct_scans_with_fp": fp_info["pct_scans_with_fp"],
        "mean_fp_tumor_vol_ml": fp_info["fp_tumor_volume_ml"]["mean"],
        "std_fp_tumor_vol_ml": fp_info["fp_tumor_volume_ml"]["std"],
        "median_fp_tumor_vol_ml": fp_info["fp_tumor_volume_ml"]["median"],
        "pancreas_3d_dice": agg["pancreas_3d"]["dice"],
    }
