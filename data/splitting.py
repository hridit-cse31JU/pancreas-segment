"""Patient-level dataset splitting for MSD Task07 Pancreas."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Optional
import warnings

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from data.preprocessing import (
    extract_patient_id,
    is_nifti_file,
    load_nifti_canonical,
)


def discover_labelled_patients(
    data_root: str | Path,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Discover and pair training CT scans (`imagesTr`) with masks (`labelsTr`).

    Returns:
        Tuple of ``(matched_records, issues)`` where ``issues`` lists
        ``missing_masks`` and ``missing_images`` patient IDs.
    """
    root = Path(data_root)
    images_dir = root / "imagesTr"
    labels_dir = root / "labelsTr"

    if not images_dir.is_dir():
        raise FileNotFoundError(f"imagesTr directory not found under {root}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"labelsTr directory not found under {root}")

    images = {
        extract_patient_id(p): p
        for p in sorted(images_dir.iterdir())
        if is_nifti_file(p)
    }
    masks = {
        extract_patient_id(p): p
        for p in sorted(labels_dir.iterdir())
        if is_nifti_file(p)
    }

    image_ids = set(images.keys())
    mask_ids = set(masks.keys())
    matched_ids = sorted(image_ids & mask_ids)
    missing_masks = sorted(image_ids - mask_ids)
    missing_images = sorted(mask_ids - image_ids)

    if missing_masks:
        warnings.warn(
            f"Found {len(missing_masks)} images without matching masks: {missing_masks[:5]}",
            stacklevel=2,
        )
    if missing_images:
        warnings.warn(
            f"Found {len(missing_images)} masks without matching images: {missing_images[:5]}",
            stacklevel=2,
        )

    if not matched_ids:
        raise RuntimeError(
            f"No matched image-mask pairs found in {images_dir} and {labels_dir}."
        )

    records: list[dict[str, Any]] = []
    for pid in matched_ids:
        records.append(
            {
                "patient_id": pid,
                "image_relpath": images[pid].relative_to(root).as_posix(),
                "mask_relpath": masks[pid].relative_to(root).as_posix(),
            }
        )

    issues = {
        "missing_masks": missing_masks,
        "missing_images": missing_images,
    }
    return records, issues


def _compute_patient_label_summary(
    data_root: Path, record: dict[str, Any]
) -> dict[str, Any]:
    """Load one canonical mask at a time to record slice counts and tumor presence."""
    mask_path = data_root / record["mask_relpath"]
    mask_vol, _, _ = load_nifti_canonical(mask_path, is_mask=True)

    num_slices = int(mask_vol.shape[2])
    has_1 = np.any(mask_vol == 1, axis=(0, 1))
    has_2 = np.any(mask_vol == 2, axis=(0, 1))

    both_slices = int(np.sum(has_1 & has_2))
    pancreas_slices = int(np.sum(has_1))
    mass_slices = int(np.sum(has_2))
    bg_only_slices = int(np.sum((~has_1) & (~has_2)))

    enriched = dict(record)
    enriched.update(
        {
            "num_slices": num_slices,
            "has_pancreas": bool(np.any(has_1)),
            "has_mass": bool(np.any(has_2)),
            "bg_only_slices": bg_only_slices,
            "pancreas_slices": pancreas_slices,
            "mass_slices": mass_slices,
            "both_slices": both_slices,
        }
    )
    return enriched


def _can_stratify(labels: list[int], test_size: float | int) -> bool:
    """Return True if sklearn train_test_split can stratify on ``labels``."""
    if len(set(labels)) < 2:
        return False
    counts = {lbl: labels.count(lbl) for lbl in set(labels)}
    if min(counts.values()) < 2:
        return False
    n_total = len(labels)
    n_test = (
        int(np.ceil(test_size * n_total))
        if isinstance(test_size, float)
        else int(test_size)
    )
    n_train = n_total - n_test
    return n_test >= len(counts) and n_train >= len(counts)


def verify_splits(
    splits: dict[str, list[dict[str, Any]]],
    expected_patient_ids: Optional[list[str]] = None,
) -> None:
    """Verify zero patient leakage across splits and complete accounting."""
    train_ids = {p["patient_id"] for p in splits["train"]}
    val_ids = {p["patient_id"] for p in splits["val"]}
    test_ids = {p["patient_id"] for p in splits["test"]}

    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise AssertionError(
            "Patient leakage detected: a patient appears in multiple splits."
        )

    all_split_ids = train_ids | val_ids | test_ids
    total_entries = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
    if len(all_split_ids) != total_entries:
        raise AssertionError("Duplicate patient entries found within a split.")

    if expected_patient_ids is not None:
        expected_set = set(expected_patient_ids)
        if all_split_ids != expected_set:
            missing = sorted(expected_set - all_split_ids)
            extra = sorted(all_split_ids - expected_set)
            raise AssertionError(
                f"Split patient mismatch. Missing: {missing}, Extra: {extra}"
            )


def create_patient_splits(
    data_root: str | Path,
    output_path: str | Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    stratify_by_mass: bool = True,
) -> dict[str, Any]:
    """Create reproducible patient-level train/val/test splits and save ``splits.json``."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio} + {val_ratio} + {test_ratio} = {ratio_sum}"
        )

    root = Path(data_root)
    raw_records, issues = discover_labelled_patients(root)
    patients = [_compute_patient_label_summary(root, rec) for rec in raw_records]

    n_total = len(patients)
    if n_total < 3:
        raise ValueError(
            f"At least 3 labelled patients are required for train/val/test splitting, found {n_total}."
        )

    indices = list(range(n_total))
    strat_labels = [1 if p["has_mass"] else 0 for p in patients]

    val_test_ratio = val_ratio + test_ratio
    use_strat_1 = stratify_by_mass and _can_stratify(strat_labels, val_test_ratio)
    if stratify_by_mass and not use_strat_1:
        warnings.warn(
            "Insufficient class counts for stratified train/temp split; falling back to unstratified split.",
            stacklevel=2,
        )

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=val_test_ratio,
        random_state=seed,
        stratify=strat_labels if use_strat_1 else None,
    )

    temp_strat_labels = [strat_labels[i] for i in temp_idx]
    relative_test_ratio = test_ratio / val_test_ratio
    use_strat_2 = stratify_by_mass and _can_stratify(
        temp_strat_labels, relative_test_ratio
    )
    if stratify_by_mass and not use_strat_2:
        warnings.warn(
            "Insufficient class counts for stratified val/test split; falling back to unstratified split.",
            stacklevel=2,
        )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=temp_strat_labels if use_strat_2 else None,
    )

    splits = {
        "train": [patients[i] for i in sorted(train_idx)],
        "val": [patients[i] for i in sorted(val_idx)],
        "test": [patients[i] for i in sorted(test_idx)],
    }

    verify_splits(splits, expected_patient_ids=[p["patient_id"] for p in patients])

    payload: dict[str, Any] = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": int(seed),
            "ratios": {
                "train": float(train_ratio),
                "val": float(val_ratio),
                "test": float(test_ratio),
            },
            "stratify_by_mass": bool(stratify_by_mass),
            "stratified_applied": bool(use_strat_1 and use_strat_2),
            "total_patients": n_total,
            "counts": {k: len(v) for k, v in splits.items()},
            "mass_positive_counts": {
                k: sum(1 for p in v if p["has_mass"]) for k, v in splits.items()
            },
            "discovery_issues": issues,
        },
        "splits": splits,
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


def load_splits(splits_path: str | Path) -> dict[str, Any]:
    """Load and verify a saved ``splits.json`` file."""
    path = Path(splits_path)
    if not path.is_file():
        raise FileNotFoundError(f"Splits file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    verify_splits(payload["splits"])
    return payload


def create_kfold_splits(
    patient_records: list[dict[str, Any]],
    output_path: Optional[str | Path] = None,
    n_folds: int = 5,
    seed: int = 42,
    stratify_by_mass: bool = True,
) -> dict[str, Any]:
    """Create reproducible patient-level k-fold CV splits (Stage-1 OOF & Protocol B).

    Verifies zero patient leakage between train and val inside every fold and
    exact coverage of ``patient_records`` across all validation folds.
    """
    n_total = len(patient_records)
    if n_folds < 2 or n_total < n_folds:
        raise ValueError(
            f"Need at least n_folds={n_folds} patients, got {n_total}."
        )

    indices = np.arange(n_total)
    strat_labels = [1 if bool(r.get("has_mass", False)) else 0 for r in patient_records]
    counts = {lbl: strat_labels.count(lbl) for lbl in set(strat_labels)}
    use_strat = (
        bool(stratify_by_mass)
        and len(counts) >= 2
        and min(counts.values()) >= int(n_folds)
    )
    if stratify_by_mass and not use_strat:
        warnings.warn(
            "Insufficient class counts for stratified k-fold split; falling back to KFold.",
            stacklevel=2,
        )

    splitter = (
        StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=int(seed))
        if use_strat
        else KFold(n_splits=n_folds, shuffle=True, random_state=int(seed))
    )

    folds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    all_val_ids: list[str] = []
    expected_ids = {r["patient_id"] for r in patient_records}

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(indices, strat_labels)):
        train_recs = [patient_records[int(i)] for i in sorted(train_idx)]
        val_recs = [patient_records[int(i)] for i in sorted(val_idx)]
        tr_ids = {r["patient_id"] for r in train_recs}
        va_ids = {r["patient_id"] for r in val_recs}
        if tr_ids & va_ids:
            raise AssertionError(f"Fold {fold_idx} patient leakage detected.")
        if (tr_ids | va_ids) != expected_ids:
            raise AssertionError(f"Fold {fold_idx} patient accounting mismatch.")
        folds[f"fold_{fold_idx}"] = {"train": train_recs, "val": val_recs}
        all_val_ids.extend(sorted(va_ids))

    if len(all_val_ids) != len(expected_ids) or set(all_val_ids) != expected_ids:
        raise AssertionError("OOF validation union across folds does not match patient set.")

    payload: dict[str, Any] = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "n_folds": int(n_folds),
            "seed": int(seed),
            "stratified_applied": bool(use_strat),
            "total_patients": n_total,
            "fold_val_counts": {k: len(v["val"]) for k, v in folds.items()},
        },
        "folds": folds,
    }

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    return payload
