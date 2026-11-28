"""Train or resume the standard 2D U-Net baseline on MSD Task07 Pancreas."""

import argparse
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import create_dataloaders, summarize_slice_distribution
from data.preprocessing import load_config, resolve_data_root
from data.splitting import create_patient_splits, load_splits
from models import UNet
from training.drive_backup import DriveBackupManager
from training.losses import build_loss_from_config
from training.trainer import Trainer, select_device, set_seed


def _build_scheduler(
    optimizer: torch.optim.Optimizer, config: dict
) -> torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None:
    train_cfg = config.get("training", {})
    sched_cfg = train_cfg.get("scheduler", {})
    sched_type = str(sched_cfg.get("type", "reduce_on_plateau")).lower()

    if sched_type == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(sched_cfg.get("factor", 0.5)),
            patience=int(sched_cfg.get("patience", 5)),
            min_lr=float(sched_cfg.get("min_lr", 1e-6)),
        )
    if sched_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(train_cfg.get("epochs", 100)),
            eta_min=float(sched_cfg.get("min_lr", 1e-6)),
        )
    if sched_type == "none":
        return None
    raise ValueError(f"Unsupported scheduler type: {sched_type}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train standard 2D U-Net for MSD Task07 Pancreas."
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
        help="Dataset root directory (overrides MSD_DATA_ROOT and config).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for checkpoints, splits, and CSV metrics.",
    )
    parser.add_argument(
        "--splits-path",
        type=str,
        default=None,
        help="Path to existing splits.json (created automatically if omitted/missing).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint (.pth) to resume training from.",
    )
    parser.add_argument(
        "--restore-from-drive",
        action="store_true",
        help="Restore last_checkpoint.pth (and splits/metrics/log if missing) from Google Drive before training.",
    )
    parser.add_argument(
        "--backup-required",
        action="store_true",
        help="Fail loudly if Google Drive backup/restore fails after retries.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional override for training batch size.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        config.setdefault("data", {})["batch_size"] = int(args.batch_size)

    data_root = resolve_data_root(args.data_root, config)
    output_dir = Path(
        args.output_dir or config.get("paths", {}).get("output_dir", "./outputs/baseline_unet")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = config.get("training", {})
    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)

    device = select_device()
    print(f"Using device: {device} | Data root: {data_root} | Output dir: {output_dir}")

    log_file = output_dir / "training.log"

    def _script_log(msg: str) -> None:
        print(msg)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    backup_manager = DriveBackupManager.from_env_and_config(
        config,
        required_override=True if args.backup_required else None,
        logger=_script_log,
    )

    splits_path = (
        Path(args.splits_path)
        if args.splits_path
        else output_dir / config.get("paths", {}).get("splits_file", "splits.json")
    )

    restored_ckpt: Path | None = None
    if args.restore_from_drive:
        if not backup_manager.config.enabled:
            raise RuntimeError(
                "--restore-from-drive was requested, but Google Drive backup is not "
                "configured (set RCLONE_DRIVE_FOLDER and RCLONE_CONFIG)."
            )
        restored_ckpt = backup_manager.restore_for_resume(
            output_dir=output_dir,
            checkpoint_name="last_checkpoint.pth",
            splits_filename=splits_path.name,
        )

    if splits_path.is_file():
        splits_payload = load_splits(splits_path)
    else:
        split_cfg = config.get("splitting", {})
        splits_payload = create_patient_splits(
            data_root=data_root,
            output_path=splits_path,
            train_ratio=float(split_cfg.get("train_ratio", 0.70)),
            val_ratio=float(split_cfg.get("val_ratio", 0.15)),
            test_ratio=float(split_cfg.get("test_ratio", 0.15)),
            seed=int(split_cfg.get("seed", 42)),
            stratify_by_mass=bool(split_cfg.get("stratify_by_mass", True)),
        )

    for split_name in ("train", "val", "test"):
        dist = summarize_slice_distribution(splits_payload["splits"][split_name])
        print(f"Split '{split_name}' slice distribution: {dist}")

    loaders = create_dataloaders(
        splits_payload=splits_payload,
        data_root=data_root,
        config=config,
        device=device,
    )

    model_cfg = config.get("model", {})
    model = UNet(
        in_channels=int(model_cfg.get("in_channels", 1)),
        num_classes=int(model_cfg.get("num_classes", 3)),
        base_channels=int(model_cfg.get("base_channels", 32)),
    )

    criterion = build_loss_from_config(config)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    scheduler = _build_scheduler(optimizer, config)

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        val_patient_records=splits_payload["splits"]["val"],
        config=config,
        output_dir=output_dir,
        device=device,
        scheduler=scheduler,
        backup_manager=backup_manager,
        splits_path=splits_path,
    )

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file() and args.restore_from_drive:
            backup_manager.download_file(resume_path.name, resume_path)
        trainer.resume(resume_path)
    elif args.restore_from_drive and restored_ckpt is not None and restored_ckpt.is_file():
        trainer.resume(restored_ckpt)

    results = trainer.fit()
    print(
        f"Training complete. Best validation mass Dice (positive patients): "
        f"{results['best_val_mass_dice_pos']:.4f}"
    )


if __name__ == "__main__":
    main()
