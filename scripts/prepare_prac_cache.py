"""Prepare PRAC-2.5D 0.80 mm disk cache (.npy + meta.json) and patient splits."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.prac_preprocessing import prepare_patient_cache
from data.preprocessing import load_config, resolve_data_root
from data.splitting import create_kfold_splits, create_patient_splits, load_splits


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build PRAC-2.5D 0.80 mm RAS+ disk cache and Protocol A/B splits."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/prac_stage2_base.yaml",
        help="Path to PRAC YAML configuration file.",
    )
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--splits-path", type=str, default=None)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    paths_cfg = config.get("paths", {})
    split_cfg = config.get("splitting", {})

    data_root = resolve_data_root(args.data_root, config)
    cache_dir = Path(args.cache_dir or paths_cfg.get("cache_dir", "./outputs/prac_cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)

    splits_path = (
        Path(args.splits_path)
        if args.splits_path
        else cache_dir / paths_cfg.get("splits_file", "splits.json")
    )

    if splits_path.is_file():
        splits_payload = load_splits(splits_path)
    else:
        splits_payload = create_patient_splits(
            data_root=data_root,
            output_path=splits_path,
            train_ratio=float(split_cfg.get("train_ratio", 0.70)),
            val_ratio=float(split_cfg.get("val_ratio", 0.15)),
            test_ratio=float(split_cfg.get("test_ratio", 0.15)),
            seed=int(split_cfg.get("seed", 42)),
            stratify_by_mass=bool(split_cfg.get("stratify_by_mass", True)),
        )

    # Stage-1 5-fold OOF splits over the Protocol A training cohort (196 patients)
    stage1_folds_path = cache_dir / "stage1_5fold_splits.json"
    if not stage1_folds_path.is_file() or args.overwrite:
        create_kfold_splits(
            patient_records=splits_payload["splits"]["train"],
            output_path=stage1_folds_path,
            n_folds=int(args.n_folds),
            seed=int(split_cfg.get("seed", 42)),
            stratify_by_mass=bool(split_cfg.get("stratify_by_mass", True)),
        )

    # Protocol B nested 5-fold splits over all 281 labelled patients
    all_patients = sorted(
        splits_payload["splits"]["train"]
        + splits_payload["splits"]["val"]
        + splits_payload["splits"]["test"],
        key=lambda r: r["patient_id"],
    )
    prot_b_folds_path = cache_dir / "protocol_b_5fold_splits.json"
    if not prot_b_folds_path.is_file() or args.overwrite:
        create_kfold_splits(
            patient_records=all_patients,
            output_path=prot_b_folds_path,
            n_folds=int(args.n_folds),
            seed=int(split_cfg.get("seed", 42)),
            stratify_by_mass=bool(split_cfg.get("stratify_by_mass", True)),
        )

    manifest = prepare_patient_cache(
        patient_records=all_patients,
        data_root=data_root,
        cache_dir=cache_dir,
        config=config,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "cached_patients": len(manifest),
                "cache_dir": str(cache_dir),
                "splits_path": str(splits_path),
                "stage1_5fold_splits": str(stage1_folds_path),
                "protocol_b_5fold_splits": str(prot_b_folds_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
