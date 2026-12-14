"""Train, resume, or dry-run any Stage-2 PRAC-2.5D configuration (M0_hard..M4)."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocessing import load_config, resolve_data_root
from data.splitting import load_splits
from models.prac_unet import build_stage2_model_from_config
from training.drive_backup import DriveBackupManager
from training.prac_trainer import (
    Stage2Trainer,
    run_stage2_dry_run,
    set_prac_seed,
)
from training.trainer import select_device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train, resume, or dry-run PRAC-2.5D Stage-2 experiments (M0_hard..M4)."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Experiment YAML config (e.g. configs/m0_hard.yaml .. configs/m4.yaml).",
    )
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--stage1-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--splits-path", type=str, default=None)
    parser.add_argument("--train-rois-path", type=str, default=None)
    parser.add_argument("--val-rois-path", type=str, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run mandatory 1-batch dry-run measuring params, peak VRAM, and step time.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--stop-epoch",
        type=int,
        default=None,
        help="Optional epoch cap to stop early without altering the --epochs cosine LR horizon.",
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--restore-from-drive", action="store_true")
    parser.add_argument("--backup-required", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = int(args.epochs)

    paths_cfg = config.get("paths", {})
    exp_name = config.get("experiment_name", "stage2")
    output_dir = Path(
        args.output_dir or paths_cfg.get("output_dir", f"./outputs/{exp_name}")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = config.get("training", {})
    set_prac_seed(
        seed=int(train_cfg.get("seed", 42)),
        deterministic=bool(train_cfg.get("deterministic", True)),
    )
    device = select_device()

    if args.dry_run:
        report = run_stage2_dry_run(
            config=config,
            device=device,
            output_path=output_dir / "dry_run_report.json",
        )
        print(json.dumps(report, indent=2))
        return

    data_root = resolve_data_root(args.data_root, config)
    cache_dir = Path(args.cache_dir or paths_cfg.get("cache_dir", "./outputs/prac_cache"))
    stage1_dir = Path(
        args.stage1_dir or paths_cfg.get("stage1_dir", "./outputs/stage1_localizer")
    )

    backup_mgr = DriveBackupManager.from_env_and_config(
        config, required_override=True if args.backup_required else None
    )

    splits_path = Path(
        args.splits_path or cache_dir / paths_cfg.get("splits_file", "splits.json")
    )
    restored_ckpt: Path | None = None
    if args.restore_from_drive:
        if not backup_mgr.config.enabled:
            raise RuntimeError(
                "--restore-from-drive requested, but Google Drive backup is not enabled."
            )
        restored_ckpt = backup_mgr.restore_for_resume(
            output_dir=output_dir,
            checkpoint_name="last_checkpoint.pth",
            splits_filename=splits_path.name,
        )

    splits_payload = load_splits(splits_path)

    train_rois_path = Path(
        args.train_rois_path or stage1_dir / "stage1_rois_train_oof.json"
    )
    val_rois_path = Path(args.val_rois_path or stage1_dir / "stage1_rois_val.json")
    with train_rois_path.open("r", encoding="utf-8") as f:
        train_rois = json.load(f)
    with val_rois_path.open("r", encoding="utf-8") as f:
        val_rois = json.load(f)

    model = build_stage2_model_from_config(config)
    trainer = Stage2Trainer(
        model=model,
        train_records=splits_payload["splits"]["train"],
        val_records=splits_payload["splits"]["val"],
        train_rois=train_rois,
        val_rois=val_rois,
        cache_dir=cache_dir,
        data_root=data_root,
        config=config,
        output_dir=output_dir,
        device=device,
        backup_manager=backup_mgr,
        splits_path=splits_path,
    )

    if args.resume:
        resume_p = Path(args.resume)
        if not resume_p.is_file() and args.restore_from_drive:
            backup_mgr.download_file(resume_p.name, resume_p)
        trainer.resume(resume_p)
    elif args.restore_from_drive and restored_ckpt is not None and restored_ckpt.is_file():
        trainer.resume(restored_ckpt)

    results = trainer.fit(stop_epoch=args.stop_epoch)
    print(
        f"[{exp_name}] Training complete. Best Val Tumor Dice: "
        f"{results['best_val_tumor_dice']:.4f} "
        f"(Small-Tumor tie-breaker: {results['best_val_small_tumor_dice']:.4f})"
    )


if __name__ == "__main__":
    main()
