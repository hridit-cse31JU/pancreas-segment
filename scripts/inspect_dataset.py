"""Inspect MSD Task07 Pancreas dataset structure, intensities, labels, and slices."""

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocessing import (
    extract_patient_id,
    is_nifti_file,
    load_config,
    load_nifti_canonical,
    resolve_data_root,
    validate_volume_pair,
)


def _save_inspection_figure(
    ct_vol: np.ndarray,
    mask_vol: np.ndarray,
    patient_id: str,
    out_path: Path,
) -> None:
    """Save visual example with CT slice, ground-truth mask, and overlay."""
    mass_counts = np.sum(mask_vol == 2, axis=(0, 1))
    pancreas_counts = np.sum(mask_vol == 1, axis=(0, 1))
    if np.any(mass_counts > 0):
        z = int(np.argmax(mass_counts))
    elif np.any(pancreas_counts > 0):
        z = int(np.argmax(pancreas_counts))
    else:
        z = int(ct_vol.shape[2] // 2)

    ct_slice = np.rot90(np.clip(ct_vol[:, :, z], -200.0, 300.0))
    mask_slice = np.rot90(mask_vol[:, :, z])
    cmap = ListedColormap(["black", "#00d4aa", "#ff4b5c"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(ct_slice, cmap="gray")
    axes[0].set_title(f"{patient_id} (slice {z})\nCT [-200, 300 HU]")
    axes[0].axis("off")

    axes[1].imshow(mask_slice, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    axes[1].set_title("Ground-Truth Mask\n(0=BG, 1=Pancreas, 2=Mass)")
    axes[1].axis("off")

    axes[2].imshow(ct_slice, cmap="gray")
    axes[2].imshow(
        np.ma.masked_where(mask_slice == 0, mask_slice),
        cmap=cmap,
        vmin=0,
        vmax=2,
        alpha=0.55,
        interpolation="nearest",
    )
    axes[2].set_title("Mask Overlay on CT")
    axes[2].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def inspect_dataset(
    data_root: str | Path,
    output_dir: str | Path,
    max_visualizations: int = 5,
) -> dict[str, Any]:
    """Inspect MSD Task07 Pancreas dataset and generate CSV/JSON reports and PNGs."""
    root = Path(data_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images_tr_dir = root / "imagesTr"
    labels_tr_dir = root / "labelsTr"
    images_ts_dir = root / "imagesTs"
    dataset_json_path = root / "dataset.json"

    if not images_tr_dir.is_dir() or not labels_tr_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'imagesTr' and 'labelsTr' inside {root}"
        )

    images_tr = {
        extract_patient_id(p): p
        for p in sorted(images_tr_dir.iterdir())
        if is_nifti_file(p)
    }
    labels_tr = {
        extract_patient_id(p): p
        for p in sorted(labels_tr_dir.iterdir())
        if is_nifti_file(p)
    }

    images_ts_count = (
        sum(1 for p in images_ts_dir.iterdir() if is_nifti_file(p))
        if images_ts_dir.is_dir()
        else 0
    )

    matched_ids = sorted(set(images_tr.keys()) & set(labels_tr.keys()))
    missing_masks = sorted(set(images_tr.keys()) - set(labels_tr.keys()))
    missing_images = sorted(set(labels_tr.keys()) - set(images_tr.keys()))

    dataset_metadata = None
    if dataset_json_path.is_file():
        with dataset_json_path.open("r", encoding="utf-8") as f:
            dataset_metadata = json.load(f)

    patient_rows: list[dict[str, Any]] = []
    all_labels: set[int] = set()
    shape_set: set[tuple[int, int]] = set()
    geometry_mismatches: list[str] = []

    total_slices = 0
    slices_with_pancreas = 0
    slices_with_mass = 0
    slices_pancreas_only = 0
    slices_mass_only = 0
    slices_with_both = 0
    slices_with_neither = 0

    vis_saved = 0

    for pid in tqdm(matched_ids, desc="Inspecting labelled patients"):
        img_vol, img_affine, img_spacing = load_nifti_canonical(
            images_tr[pid], is_mask=False
        )
        mask_vol, mask_affine, mask_spacing = load_nifti_canonical(
            labels_tr[pid], is_mask=True
        )

        try:
            validate_volume_pair(
                img_vol.shape, img_affine, mask_vol.shape, mask_affine, patient_id=pid
            )
            geometry_ok = True
        except ValueError as exc:
            geometry_ok = False
            geometry_mismatches.append(f"{pid}: {exc}")

        unique_vals = [int(v) for v in np.unique(mask_vol)]
        all_labels.update(unique_vals)
        shape_set.add((int(img_vol.shape[0]), int(img_vol.shape[1])))

        has_1 = np.any(mask_vol == 1, axis=(0, 1))
        has_2 = np.any(mask_vol == 2, axis=(0, 1))

        n_slices = int(img_vol.shape[2])
        n_pancreas = int(np.sum(has_1))
        n_mass = int(np.sum(has_2))
        n_both = int(np.sum(has_1 & has_2))
        n_neither = int(np.sum((~has_1) & (~has_2)))
        n_pancreas_only = int(np.sum(has_1 & (~has_2)))
        n_mass_only = int(np.sum((~has_1) & has_2))

        total_slices += n_slices
        slices_with_pancreas += n_pancreas
        slices_with_mass += n_mass
        slices_pancreas_only += n_pancreas_only
        slices_mass_only += n_mass_only
        slices_with_both += n_both
        slices_with_neither += n_neither

        p01, p50, p99 = np.percentile(img_vol, [1, 50, 99])

        row = {
            "patient_id": pid,
            "shape_x": int(img_vol.shape[0]),
            "shape_y": int(img_vol.shape[1]),
            "num_slices": n_slices,
            "spacing_x_mm": round(img_spacing[0], 4),
            "spacing_y_mm": round(img_spacing[1], 4),
            "spacing_z_mm": round(img_spacing[2], 4),
            "intensity_min": float(img_vol.min()),
            "intensity_max": float(img_vol.max()),
            "intensity_mean": float(img_vol.mean()),
            "intensity_std": float(img_vol.std()),
            "intensity_p01": float(p01),
            "intensity_p50": float(p50),
            "intensity_p99": float(p99),
            "unique_labels": str(unique_vals),
            "has_pancreas_label_1": bool(np.any(has_1)),
            "has_mass_label_2": bool(np.any(has_2)),
            "slices_with_pancreas": n_pancreas,
            "slices_with_mass": n_mass,
            "slices_with_both": n_both,
            "slices_with_neither": n_neither,
            "geometry_ok": geometry_ok,
        }
        patient_rows.append(row)

        if vis_saved < max_visualizations and (np.any(has_2) or np.any(has_1)):
            _save_inspection_figure(
                img_vol,
                mask_vol,
                patient_id=pid,
                out_path=out_dir / "visualizations" / f"{pid}_inspect.png",
            )
            vis_saved += 1

    # Save per-patient CSV
    csv_path = out_dir / "inspection_patients.csv"
    if patient_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(patient_rows[0].keys()))
            writer.writeheader()
            writer.writerows(patient_rows)

    summary: dict[str, Any] = {
        "data_root": str(root),
        "dataset_json_present": dataset_metadata is not None,
        "dataset_json_labels": (
            dataset_metadata.get("labels") if dataset_metadata else None
        ),
        "num_imagesTr": len(images_tr),
        "num_labelsTr": len(labels_tr),
        "num_matched_patients": len(matched_ids),
        "missing_masks": missing_masks,
        "missing_images": missing_images,
        "num_imagesTs_unlabelled_not_used_for_eval": images_ts_count,
        "patients_with_pancreas_label_1": sum(
            1 for r in patient_rows if r["has_pancreas_label_1"]
        ),
        "patients_with_mass_label_2": sum(
            1 for r in patient_rows if r["has_mass_label_2"]
        ),
        "observed_label_values": sorted(all_labels),
        "unique_axial_xy_shapes": [list(s) for s in sorted(shape_set)],
        "geometry_mismatches": geometry_mismatches,
        "slice_counts": {
            "total_slices": total_slices,
            "slices_with_pancreas": slices_with_pancreas,
            "slices_with_mass": slices_with_mass,
            "slices_pancreas_only": slices_pancreas_only,
            "slices_mass_only": slices_mass_only,
            "slices_with_both": slices_with_both,
            "slices_with_neither_background_only": slices_with_neither,
        },
        "intensity_summary_across_patients": {
            "global_min": min((r["intensity_min"] for r in patient_rows), default=None),
            "global_max": max((r["intensity_max"] for r in patient_rows), default=None),
            "mean_of_patient_means": (
                float(np.mean([r["intensity_mean"] for r in patient_rows]))
                if patient_rows
                else None
            ),
            "median_p01": (
                float(np.median([r["intensity_p01"] for r in patient_rows]))
                if patient_rows
                else None
            ),
            "median_p99": (
                float(np.median([r["intensity_p99"] for r in patient_rows]))
                if patient_rows
                else None
            ),
        },
        "visualizations_saved": vis_saved,
    }

    summary_path = out_dir / "inspection_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect MSD Task07 Pancreas dataset and generate reports."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Root directory of Task07_Pancreas (overrides MSD_DATA_ROOT and config).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write inspection reports and figures.",
    )
    parser.add_argument(
        "--max-visualizations",
        type=int,
        default=5,
        help="Maximum number of sample PNG overlays to save.",
    )
    args = parser.parse_args()

    config = load_config(args.config) if Path(args.config).is_file() else {}
    data_root = resolve_data_root(args.data_root, config)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(config.get("paths", {}).get("output_dir", "./outputs/baseline_unet"))
        / "inspection"
    )

    summary = inspect_dataset(
        data_root=data_root,
        output_dir=output_dir,
        max_visualizations=args.max_visualizations,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
