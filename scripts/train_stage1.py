"""Train Stage-1 5-fold ResNet18-U-Net localizer and generate OOF/val/test ROIs."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocessing import load_config
from data.splitting import load_splits
from evaluation.prac_evaluate import generate_stage1_oof_and_eval_rois
from models.stage1_localizer import build_stage1_model_from_config
from training.drive_backup import DriveBackupManager
from training.prac_trainer import Stage1Trainer, set_prac_seed
from training.trainer import select_device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Stage-1 5-fold ResNet18-U-Net localizer and build ROIs."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/stage1_localizer.yaml",
    )
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--splits-path", type=str, default=None)
    parser.add_argument("--folds-path", type=str, default=None)
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Single fold index (0..4) to train.",
    )
    parser.add_argument(
        "--all-folds",
        action="store_true",
        help="Train all folds sequentially.",
    )
    parser.add_argument(
        "--generate-rois",
        action="store_true",
        help="Generate OOF train ROIs, 5-fold ensemble val/test ROIs, and run coverage audit.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--backup-required", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = int(args.epochs)

    paths_cfg = config.get("paths", {})
    cache_dir = Path(args.cache_dir or paths_cfg.get("cache_dir", "./outputs/prac_cache"))
    output_dir = Path(
        args.output_dir or paths_cfg.get("output_dir", "./outputs/stage1_localizer")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    splits_path = Path(
        args.splits_path or cache_dir / paths_cfg.get("splits_file", "splits.json")
    )
    folds_path = Path(
        args.folds_path
        or cache_dir / paths_cfg.get("stage1_folds_file", "stage1_5fold_splits.json")
    )

    splits_payload = load_splits(splits_path)
    with folds_path.open("r", encoding="utf-8") as f:
        folds_payload = json.load(f)

    train_cfg = config.get("training", {})
    set_prac_seed(
        seed=int(train_cfg.get("seed", 42)),
        deterministic=bool(train_cfg.get("deterministic", True)),
    )
    device = select_device()
    backup_mgr = DriveBackupManager.from_env_and_config(
        config, required_override=True if args.backup_required else None
    )

    folds = folds_payload["folds"]
    folds_to_run: list[int] = []
    if args.all_folds:
        folds_to_run = list(range(len(folds)))
    elif args.fold is not None:
        folds_to_run = [int(args.fold)]
    elif not args.generate_rois:
        raise ValueError("Specify --fold <k>, --all-folds, or --generate-rois.")

    for k in folds_to_run:
        fold_data = folds[f"fold_{k}"]
        model = build_stage1_model_from_config(config)
        trainer = Stage1Trainer(
            model=model,
            fold_idx=k,
            train_records=fold_data["train"],
            val_records=fold_data["val"],
            cache_dir=cache_dir,
            config=config,
            output_dir=output_dir,
            device=device,
            backup_manager=backup_mgr,
        )
        if args.resume and len(folds_to_run) == 1:
            trainer.resume(args.resume)
        res = trainer.fit()
        print(
            f"Stage-1 Fold {k} finished. Best 3D Organ-Union Dice: "
            f"{res['best_val_union_dice_3d']:.4f}"
        )

    if args.generate_rois:
        roi_res = generate_stage1_oof_and_eval_rois(
            splits_payload=splits_payload,
            folds_payload=folds_payload,
            cache_dir=cache_dir,
            stage1_dir=output_dir,
            config=config,
            device=device,
        )
        print(json.dumps(roi_res["audit"], indent=2))


if __name__ == "__main__":
    main()
