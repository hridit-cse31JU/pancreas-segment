"""Create reproducible patient-level train/val/test splits (splits.json)."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import summarize_slice_distribution
from data.preprocessing import load_config, resolve_data_root
from data.splitting import create_patient_splits


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create stratified patient-level train/val/test splits."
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
        help="Root directory of Task07_Pancreas.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory where splits.json will be saved.",
    )
    parser.add_argument(
        "--splits-path",
        type=str,
        default=None,
        help="Explicit file path for splits.json (overrides output-dir).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    data_root = resolve_data_root(args.data_root, config)
    output_dir = Path(
        args.output_dir or config.get("paths", {}).get("output_dir", "./outputs/baseline_unet")
    )
    splits_path = (
        Path(args.splits_path)
        if args.splits_path
        else output_dir / config.get("paths", {}).get("splits_file", "splits.json")
    )

    split_cfg = config.get("splitting", {})
    payload = create_patient_splits(
        data_root=data_root,
        output_path=splits_path,
        train_ratio=float(split_cfg.get("train_ratio", 0.70)),
        val_ratio=float(split_cfg.get("val_ratio", 0.15)),
        test_ratio=float(split_cfg.get("test_ratio", 0.15)),
        seed=int(split_cfg.get("seed", 42)),
        stratify_by_mass=bool(split_cfg.get("stratify_by_mass", True)),
    )

    print(f"Saved patient-level splits to: {splits_path}")
    print(json.dumps(payload["metadata"], indent=2))
    for split_name in ("train", "val", "test"):
        dist = summarize_slice_distribution(payload["splits"][split_name])
        print(f"Slice distribution [{split_name}]: {dist}")


if __name__ == "__main__":
    main()
