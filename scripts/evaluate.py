"""Evaluate a trained 2D U-Net checkpoint at the 3D patient level."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocessing import load_config, resolve_data_root
from data.splitting import load_splits
from evaluation.evaluate import evaluate_cohort
from models import UNet
from training.checkpoint import load_checkpoint
from training.trainer import select_device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate 2D U-Net on 3D patient volumes."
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
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained model checkpoint (e.g. best_model.pth).",
    )
    parser.add_argument(
        "--splits-path",
        type=str,
        default=None,
        help="Path to splits.json (defaults to <output_dir>/splits.json).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["val", "test"],
        help="Labelled split to evaluate (internal 'test' or 'val'; never unlabeled imagesTs).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for evaluation metrics, NIfTI predictions, and overlays.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    data_root = resolve_data_root(args.data_root, config)
    base_output_dir = Path(
        args.output_dir or config.get("paths", {}).get("output_dir", "./outputs/baseline_unet")
    )
    splits_path = (
        Path(args.splits_path)
        if args.splits_path
        else base_output_dir / config.get("paths", {}).get("splits_file", "splits.json")
    )
    if not splits_path.is_file():
        # Also check next to the checkpoint if output_dir differs
        ckpt_sibling = Path(args.checkpoint).parent / config.get("paths", {}).get(
            "splits_file", "splits.json"
        )
        if ckpt_sibling.is_file():
            splits_path = ckpt_sibling

    splits_payload = load_splits(splits_path)
    patient_records = splits_payload["splits"][args.split]

    device = select_device()
    model_cfg = config.get("model", {})
    model = UNet(
        in_channels=int(model_cfg.get("in_channels", 1)),
        num_classes=int(model_cfg.get("num_classes", 3)),
        base_channels=int(model_cfg.get("base_channels", 32)),
    ).to(device)

    load_checkpoint(args.checkpoint, model=model, map_location=device)
    eval_output_dir = base_output_dir / f"eval_{args.split}"

    results = evaluate_cohort(
        model=model,
        patient_records=patient_records,
        data_root=data_root,
        output_dir=eval_output_dir,
        config=config,
        device=device,
    )
    print(f"Evaluation ({args.split}) saved to: {eval_output_dir}")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
