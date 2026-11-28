"""Training loop with patient-level validation, AMP, LR scheduling, early stopping, and resume."""

import csv
from datetime import datetime, timezone
from pathlib import Path
import random
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.checkpoint import load_checkpoint, save_checkpoint
from training.drive_backup import DriveBackupManager


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    """Automatically select CUDA GPU when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Trainer:
    """Manages training, validation, checkpointing, CSV logging, and early stopping."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        val_loader: DataLoader,
        val_patient_records: list[dict[str, Any]],
        config: dict[str, Any],
        output_dir: str | Path,
        device: torch.device,
        scheduler: Optional[Any] = None,
        backup_manager: Optional[DriveBackupManager] = None,
        splits_path: Optional[str | Path] = None,
    ) -> None:
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.val_patient_records = val_patient_records
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.scheduler = scheduler
        self.backup_manager = backup_manager
        self.splits_path = Path(splits_path) if splits_path else (self.output_dir / "splits.json")

        train_cfg = config.get("training", {})
        self.seed = int(train_cfg.get("seed", 42))
        self.epochs = int(train_cfg.get("epochs", 100))
        self.patience = int(train_cfg.get("early_stopping_patience", 15))
        self.min_delta = float(train_cfg.get("min_delta", 1e-4))
        self.max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
        self.use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # Verify at least one ground-truth tumor-positive patient exists in validation
        self.val_mass_pos_ids = {
            r["patient_id"] for r in val_patient_records if r.get("has_mass", False)
        }
        self.val_mass_neg_ids = {
            r["patient_id"] for r in val_patient_records if not r.get("has_mass", False)
        }
        if not self.val_mass_pos_ids:
            raise ValueError(
                "Validation split contains 0 pancreatic-mass-positive patients (label 2). "
                "Cannot select best checkpoint using validation pancreatic mass Dice. "
                "Adjust your split or seed in configs/default.yaml."
            )

        self.start_epoch = 1
        self.best_metric = -1.0
        self.epochs_without_improvement = 0
        self.metrics_csv_path = self.output_dir / "training_metrics.csv"
        self.log_path = self.output_dir / "training.log"

    def _collect_nonfinite_diagnostics(
        self,
        stage: str,
        epoch: int,
        batch_idx: int,
        images: torch.Tensor,
        masks: torch.Tensor,
        logits: torch.Tensor,
        loss: torch.Tensor,
        patient_ids: Any,
        slice_indices: Any,
    ) -> str:
        """Collect compact scalar diagnostics when logits or loss become non-finite."""
        with torch.no_grad():
            img_finite = bool(torch.isfinite(images).all().item())
            img_fin = images[torch.isfinite(images)]
            if img_fin.numel() > 0:
                img_stats = (
                    f"min={img_fin.min().item():.4f}, max={img_fin.max().item():.4f}, "
                    f"mean={img_fin.mean().item():.4f}, std={img_fin.std().item():.4f}"
                )
            else:
                img_stats = "no finite elements"

            logits_finite = bool(torch.isfinite(logits).all().item())
            logits_fin = logits[torch.isfinite(logits)]
            if logits_fin.numel() > 0:
                logits_stats = (
                    f"min={logits_fin.min().item():.4f}, max={logits_fin.max().item():.4f}, "
                    f"nonfinite_count={int((~torch.isfinite(logits)).sum().item())}/{logits.numel()}"
                )
            else:
                logits_stats = f"all non-finite ({logits.numel()} elements)"

            loss_finite = bool(torch.isfinite(loss).item())
            if hasattr(self.criterion, "compute_components"):
                _, ce_val, dice_val = self.criterion.compute_components(logits, masks)
                ce_str = f"{ce_val.item():.6f}"
                dice_str = f"{dice_val.item():.6f}"
            else:
                ce_str = "n/a"
                dice_str = "n/a"

            unique_labels, counts = torch.unique(masks, return_counts=True)
            label_counts = {
                int(lbl.item()): int(cnt.item())
                for lbl, cnt in zip(unique_labels, counts)
            }

            nonfinite_params = [
                name
                for name, p in self.model.named_parameters()
                if not torch.isfinite(p).all().item()
            ]
            nonfinite_opt_tensors = 0
            for state in self.optimizer.state.values():
                for val in state.values():
                    if isinstance(val, torch.Tensor) and not torch.isfinite(val).all().item():
                        nonfinite_opt_tensors += 1

            amp_scale = self.scaler.get_scale() if self.use_amp else None
            lr = float(self.optimizer.param_groups[0]["lr"])
            slices_list = (
                slice_indices.tolist()
                if isinstance(slice_indices, torch.Tensor)
                else list(slice_indices) if slice_indices is not None else []
            )

        return (
            f"Non-finite {stage} logits/loss at epoch {epoch}, batch {batch_idx}:\n"
            f"  patients={list(patient_ids)}, slice_indices={slices_list}\n"
            f"  images_finite={img_finite} ({img_stats})\n"
            f"  mask_label_counts={label_counts}\n"
            f"  logits_finite={logits_finite} (dtype={logits.dtype}, {logits_stats})\n"
            f"  loss_finite={loss_finite} (total={loss.item()}, ce={ce_str}, dice={dice_str})\n"
            f"  nonfinite_params={nonfinite_params[:10]} (total={len(nonfinite_params)}), "
            f"nonfinite_optimizer_tensors={nonfinite_opt_tensors}\n"
            f"  lr={lr:.2e}, use_amp={self.use_amp}, amp_scale={amp_scale}"
        )

    def _log(self, message: str) -> None:
        """Print message to stdout and append to ``training.log``."""
        print(message)
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] {message}\n")

    def resume(self, checkpoint_path: str | Path) -> None:
        """Restore training state from a saved checkpoint."""
        ckpt = load_checkpoint(
            checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler if self.use_amp else None,
            map_location=self.device,
        )
        self.start_epoch = int(ckpt["epoch"]) + 1
        self.best_metric = float(ckpt.get("best_metric", -1.0))
        self.epochs_without_improvement = int(
            ckpt.get("epochs_without_improvement", 0)
        )
        self._log(
            f"Resumed from {checkpoint_path} at epoch {ckpt['epoch']} "
            f"(best val mass Dice={self.best_metric:.4f})."
        )

    def _train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        if hasattr(self.train_loader.batch_sampler, "set_epoch"):
            self.train_loader.batch_sampler.set_epoch(epoch - 1)
        running_loss = 0.0
        num_samples = 0

        progress = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch}/{self.epochs} [Train]",
            leave=False,
        )
        for batch_idx, batch in enumerate(progress):
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)
            batch_size = images.size(0)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(images)
                loss = self.criterion(logits, masks)

            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                diag = self._collect_nonfinite_diagnostics(
                    stage="training",
                    epoch=epoch,
                    batch_idx=batch_idx,
                    images=images,
                    masks=masks,
                    logits=logits,
                    loss=loss,
                    patient_ids=batch["patient_id"],
                    slice_indices=batch.get("slice_idx"),
                )
                self._log(diag)
                raise RuntimeError(diag)

            if self.use_amp:
                self.scaler.scale(loss).backward()
                if self.max_grad_norm > 0.0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                self.optimizer.step()

            running_loss += float(loss.item()) * batch_size
            num_samples += batch_size
            progress.set_postfix(loss=f"{loss.item():.4f}")

        return running_loss / max(1, num_samples)

    @torch.no_grad()
    def _validate(self, epoch: int) -> dict[str, float]:
        self.model.eval()
        running_loss = 0.0
        num_samples = 0

        # Accumulate volumetric TP, PredSum, GTSum per patient_id
        patient_stats: dict[str, dict[int, list[int]]] = {}

        progress = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch}/{self.epochs} [Val]",
            leave=False,
        )
        for batch_idx, batch in enumerate(progress):
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)
            patient_ids = batch["patient_id"]
            batch_size = images.size(0)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(images)
                loss = self.criterion(logits, masks)

            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                diag = self._collect_nonfinite_diagnostics(
                    stage="validation",
                    epoch=epoch,
                    batch_idx=batch_idx,
                    images=images,
                    masks=masks,
                    logits=logits,
                    loss=loss,
                    patient_ids=patient_ids,
                    slice_indices=batch.get("slice_idx"),
                )
                self._log(diag)
                raise RuntimeError(diag)

            running_loss += float(loss.item()) * batch_size
            num_samples += batch_size

            preds = torch.argmax(logits, dim=1)  # [B, H, W]

            for i, pid in enumerate(patient_ids):
                if pid not in patient_stats:
                    # [tp, pred_sum, gt_sum] for class 1 and class 2
                    patient_stats[pid] = {1: [0, 0, 0], 2: [0, 0, 0]}

                pred_i = preds[i]
                mask_i = masks[i]
                for cls_idx in (1, 2):
                    p_bin = pred_i == cls_idx
                    g_bin = mask_i == cls_idx
                    tp = int(torch.logical_and(p_bin, g_bin).sum().item())
                    p_sum = int(p_bin.sum().item())
                    g_sum = int(g_bin.sum().item())
                    patient_stats[pid][cls_idx][0] += tp
                    patient_stats[pid][cls_idx][1] += p_sum
                    patient_stats[pid][cls_idx][2] += g_sum

        pancreas_dices: list[float] = []
        mass_pos_dices: list[float] = []
        mass_neg_fp_cases = 0
        mass_neg_fp_voxels = 0

        for pid, cls_dict in patient_stats.items():
            # Pancreas Dice (class 1)
            tp1, p1, g1 = cls_dict[1]
            if g1 > 0:
                pancreas_dices.append((2.0 * tp1) / (p1 + g1) if (p1 + g1) > 0 else 0.0)

            # Pancreatic mass Dice (class 2): separate GT-positive and GT-negative
            tp2, p2, g2 = cls_dict[2]
            if g2 > 0:
                mass_pos_dices.append((2.0 * tp2) / (p2 + g2) if (p2 + g2) > 0 else 0.0)
            else:
                if p2 > 0:
                    mass_neg_fp_cases += 1
                    mass_neg_fp_voxels += p2

        if not mass_pos_dices:
            raise RuntimeError(
                "No ground-truth pancreatic mass voxels observed during validation."
            )

        val_loss = running_loss / max(1, num_samples)
        val_pancreas_dice = float(np.mean(pancreas_dices)) if pancreas_dices else 0.0
        val_mass_dice_pos = float(np.mean(mass_pos_dices))
        n_neg = len(self.val_mass_neg_ids)
        val_mass_neg_fp_rate = (
            float(mass_neg_fp_cases / n_neg) if n_neg > 0 else 0.0
        )

        return {
            "val_loss": val_loss,
            "val_pancreas_dice": val_pancreas_dice,
            "val_mass_dice_pos": val_mass_dice_pos,
            "val_mass_neg_fp_rate": val_mass_neg_fp_rate,
            "val_mass_neg_fp_voxels": float(mass_neg_fp_voxels),
        }

    def _append_metrics_csv(self, row: dict[str, Any]) -> None:
        file_exists = self.metrics_csv_path.is_file()
        fieldnames = list(row.keys())
        with self.metrics_csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

    def _step_scheduler(self, val_metric: float) -> None:
        if self.scheduler is None:
            return
        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(val_metric)
        else:
            self.scheduler.step()

    def fit(self) -> dict[str, Any]:
        """Execute full training loop up to configured epochs or early stopping."""
        history: list[dict[str, Any]] = []
        best_ckpt_path = self.output_dir / "best_model.pth"
        last_ckpt_path = self.output_dir / "last_checkpoint.pth"

        for epoch in range(self.start_epoch, self.epochs + 1):
            train_loss = self._train_one_epoch(epoch)
            val_metrics = self._validate(epoch)
            current_lr = float(self.optimizer.param_groups[0]["lr"])

            val_mass_dice = val_metrics["val_mass_dice_pos"]
            self._step_scheduler(val_mass_dice)

            improved = val_mass_dice > (self.best_metric + self.min_delta)
            if improved:
                self.best_metric = val_mass_dice
                self.epochs_without_improvement = 0
                save_checkpoint(
                    best_ckpt_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    best_metric=self.best_metric,
                    config=self.config,
                    seed=self.seed,
                    scheduler=self.scheduler,
                    scaler=self.scaler if self.use_amp else None,
                    epochs_without_improvement=self.epochs_without_improvement,
                )
            else:
                self.epochs_without_improvement += 1

            save_checkpoint(
                last_ckpt_path,
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                best_metric=self.best_metric,
                config=self.config,
                seed=self.seed,
                scheduler=self.scheduler,
                scaler=self.scaler if self.use_amp else None,
                epochs_without_improvement=self.epochs_without_improvement,
            )

            row = {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": train_loss,
                "val_loss": val_metrics["val_loss"],
                "val_pancreas_dice": val_metrics["val_pancreas_dice"],
                "val_mass_dice_pos": val_mass_dice,
                "val_mass_neg_fp_rate": val_metrics["val_mass_neg_fp_rate"],
                "val_mass_neg_fp_voxels": int(val_metrics["val_mass_neg_fp_voxels"]),
                "best_val_mass_dice_pos": self.best_metric,
                "improved": improved,
            }
            self._append_metrics_csv(row)
            history.append(row)

            self._log(
                f"Epoch {epoch:03d}/{self.epochs:03d} | "
                f"LR: {current_lr:.2e} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_metrics['val_loss']:.4f} | "
                f"Val Pancreas Dice: {val_metrics['val_pancreas_dice']:.4f} | "
                f"Val Mass Dice (pos): {val_mass_dice:.4f} | "
                f"Best: {self.best_metric:.4f}"
                + (" *" if improved else "")
            )

            # Back up local artifacts after checkpoints, CSV, and training.log are written
            if self.backup_manager is not None:
                self.backup_manager.backup_epoch_artifacts(
                    output_dir=self.output_dir,
                    improved=improved,
                    splits_path=self.splits_path,
                    log_path=self.log_path,
                )

            if self.epochs_without_improvement >= self.patience:
                self._log(
                    f"Early stopping triggered after {self.patience} epochs "
                    f"without improvement."
                )
                break

        return {
            "best_val_mass_dice_pos": self.best_metric,
            "best_checkpoint": str(best_ckpt_path),
            "last_checkpoint": str(last_ckpt_path),
            "history": history,
        }
