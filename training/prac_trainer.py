"""Training loops, deterministic seeding, and warmup+cosine scheduling for PRAC-2.5D v3.2.6.

Preserves ``training/trainer.py`` intact for the ``M0_raw`` baseline while
providing Stage-1 (and Milestone-5 Stage-2) trainers.
"""

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.prac_dataset import (
    create_stage1_train_dataloader,
    create_stage2_train_dataloader,
)
from data.prac_preprocessing import (
    apply_delta_hu_normalization,
    build_hu_windows,
    load_cached_patient,
    load_native_nifti,
    reconstruct_to_native_grid,
)
from models.prac_unet import PRAC25DUNet, build_stage2_model_from_config
from models.stage1_localizer import (
    Stage1ResNet18UNet,
    prepare_stage1_input_tensor,
)
from training.checkpoint import load_checkpoint, save_checkpoint
from training.drive_backup import DriveBackupManager
from training.prac_losses import (
    Flat3ClassLoss,
    HierarchicalSDFLoss,
    Stage1UnionLoss,
    build_prac_loss_from_config,
)
from training.prac_metrics import (
    aggregate_prac_cohort_metrics,
    compute_max_3d_diameter_mm,
    compute_prac_patient_metrics,
)


def set_prac_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Fix seeds across random, NumPy, PyTorch CPU/CUDA, and cuDNN determinism."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class _WarmupCosineFactor:
    """Picklable per-epoch LR multiplier for linear warmup + cosine annealing."""

    def __init__(
        self,
        base_lr: float,
        total_epochs: int,
        warmup_epochs: int,
        min_lr: float,
    ) -> None:
        self.base_lr = float(base_lr)
        self.total_epochs = max(1, int(total_epochs))
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.min_ratio = float(min_lr) / max(self.base_lr, 1e-12)

    def __call__(self, step_idx: int) -> float:
        if self.warmup_epochs > 0 and step_idx < self.warmup_epochs:
            return float(step_idx + 1) / float(self.warmup_epochs)
        decay_epochs = max(1, self.total_epochs - self.warmup_epochs)
        progress = min(
            1.0,
            float(step_idx - max(0, self.warmup_epochs - 1)) / float(decay_epochs),
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_ratio + (1.0 - self.min_ratio) * cosine


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    min_lr: float = 1e-6,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Build per-group linear warmup + CosineAnnealing LR scheduler stepped once/epoch."""
    lambdas = [
        _WarmupCosineFactor(
            base_lr=float(pg["lr"]),
            total_epochs=total_epochs,
            warmup_epochs=warmup_epochs,
            min_lr=min_lr,
        )
        for pg in optimizer.param_groups
    ]
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas)


@torch.no_grad()
def predict_stage1_union_prob_volume(
    models: Stage1ResNet18UNet | Sequence[Stage1ResNet18UNet],
    ct_zyx: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
    input_size: tuple[int, int] = (256, 256),
    use_amp: bool = True,
) -> np.ndarray:
    """Predict full 3D Organ-Union probability volume (D, H_res, W_res) in [0, 1].

    Bilinearly upsamples Stage-1 probabilities (D, 256, 256) -> (D, H_res, W_res)
    with ``align_corners=False`` cleanly without ground-truth information.
    """
    model_list = [models] if isinstance(models, nn.Module) else list(models)
    if not model_list:
        raise ValueError("At least one Stage-1 model is required for inference.")
    for m in model_list:
        m.eval()

    d, h_res, w_res = ct_zyx.shape
    win_zyx = build_hu_windows(ct_zyx, delta_hu=0.0)  # (D, 3, H_res, W_res)
    amp_enabled = bool(use_amp) and device.type == "cuda"

    probs_slices: list[np.ndarray] = []
    for start in range(0, d, int(batch_size)):
        end = min(d, start + int(batch_size))
        chunk = torch.from_numpy(np.ascontiguousarray(win_zyx[start:end])).to(
            device=device, dtype=torch.float32
        )
        x_in = prepare_stage1_input_tensor(chunk, target_size=input_size)

        prob_sum_256 = None
        for m in model_list:
            with torch.amp.autocast(device.type, enabled=amp_enabled):
                logits_256 = m(x_in)
            p_256 = torch.sigmoid(logits_256.float())
            prob_sum_256 = p_256 if prob_sum_256 is None else (prob_sum_256 + p_256)

        prob_mean_256 = prob_sum_256 / float(len(model_list))
        if (h_res, w_res) != tuple(input_size):
            prob_res = F.interpolate(
                prob_mean_256,
                size=(h_res, w_res),
                mode="bilinear",
                align_corners=False,
            )
        else:
            prob_res = prob_mean_256
        probs_slices.append(prob_res.squeeze(1).cpu().numpy().astype(np.float32))

    return np.concatenate(probs_slices, axis=0)


class Stage1Trainer:
    """Trains one fold of the Stage-1 ResNet18-U-Net coarse localizer."""

    def __init__(
        self,
        model: Stage1ResNet18UNet,
        fold_idx: int,
        train_records: Sequence[dict[str, Any]],
        val_records: Sequence[dict[str, Any]],
        cache_dir: str | Path,
        config: dict[str, Any],
        output_dir: str | Path,
        device: torch.device,
        backup_manager: Optional[DriveBackupManager] = None,
    ) -> None:
        self.model = model.to(device)
        self.fold_idx = int(fold_idx)
        self.train_records = list(train_records)
        self.val_records = list(val_records)
        self.cache_dir = Path(cache_dir)
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.backup_manager = backup_manager

        train_cfg = config.get("training", {})
        loss_cfg = config.get("loss", {})
        roi_cfg = config.get("roi", {})
        model_cfg = config.get("model", {})

        self.seed = int(train_cfg.get("seed", 42))
        self.epochs = int(train_cfg.get("epochs", 35))
        self.max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
        self.val_interval = max(1, int(train_cfg.get("val_interval", 5)))
        self.use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.roi_threshold = float(roi_cfg.get("threshold", 0.35))
        self.infer_batch_size = int(roi_cfg.get("infer_batch_size", 32))
        in_sz = model_cfg.get("input_size", [256, 256])
        self.input_size = (int(in_sz[0]), int(in_sz[1]))

        self.train_loader: DataLoader = create_stage1_train_dataloader(
            train_records=self.train_records,
            cache_dir=self.cache_dir,
            config=self.config,
            device=self.device,
        )
        self.criterion = Stage1UnionLoss(
            dice_weight=float(loss_cfg.get("dice_weight", 0.5)),
            bce_weight=float(loss_cfg.get("bce_weight", 0.5)),
            eps=float(loss_cfg.get("epsilon", 1.0)),
        )
        self.optimizer = torch.optim.AdamW(
            [
                {
                    "params": list(self.model.encoder_parameters()),
                    "lr": float(train_cfg.get("encoder_lr", 1e-4)),
                },
                {
                    "params": list(self.model.decoder_parameters()),
                    "lr": float(train_cfg.get("decoder_lr", 3e-4)),
                },
            ],
            weight_decay=float(train_cfg.get("weight_decay", 1e-2)),
        )
        self.scheduler = build_warmup_cosine_scheduler(
            self.optimizer,
            total_epochs=self.epochs,
            warmup_epochs=int(train_cfg.get("warmup_epochs", 3)),
            min_lr=float(train_cfg.get("min_lr", 1e-6)),
        )

        self.start_epoch = 1
        self.best_metric = -1.0
        self.metrics_csv_path = self.output_dir / f"stage1_fold{self.fold_idx}_metrics.csv"
        self.log_path = self.output_dir / f"stage1_fold{self.fold_idx}.log"
        self.best_ckpt_path = self.output_dir / f"stage1_fold{self.fold_idx}_best.pth"
        self.last_ckpt_path = self.output_dir / f"stage1_fold{self.fold_idx}_last.pth"

    def _log(self, msg: str) -> None:
        print(msg)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")

    def resume(self, checkpoint_path: str | Path) -> None:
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
        self._log(
            f"Resumed Stage-1 fold {self.fold_idx} from {checkpoint_path} "
            f"at epoch {ckpt['epoch']} (best Union Dice={self.best_metric:.4f})."
        )

    def _train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        if hasattr(self.train_loader.batch_sampler, "set_epoch"):
            self.train_loader.batch_sampler.set_epoch(epoch - 1)

        running_loss = 0.0
        n_samples = 0
        progress = tqdm(
            self.train_loader,
            desc=f"Stage1 Fold {self.fold_idx} Ep {epoch}/{self.epochs}",
            leave=False,
        )
        for batch in progress:
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)
            bs = images.size(0)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(self.device.type, enabled=self.use_amp):
                logits = self.model(images)
                loss = self.criterion(logits, masks)

            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite Stage-1 loss/logits at fold={self.fold_idx}, epoch={epoch}."
                )

            if self.use_amp:
                self.scaler.scale(loss).backward()
                if self.max_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                self.optimizer.step()

            running_loss += float(loss.item()) * bs
            n_samples += bs
            progress.set_postfix(loss=f"{loss.item():.4f}")

        return running_loss / max(1, n_samples)

    @torch.no_grad()
    def validate_full_3d(self) -> float:
        """Compute mean patient-level 3D Organ-Union Dice across fold val patients."""
        self.model.eval()
        dices: list[float] = []
        for rec in self.val_records:
            pid = str(rec["patient_id"])
            ct_zyx, mask_zyx, _ = load_cached_patient(self.cache_dir, pid, load_mask=True)
            if mask_zyx is None:
                raise FileNotFoundError(f"Cached mask missing for Stage-1 val '{pid}'.")
            p_union = predict_stage1_union_prob_volume(
                self.model,
                ct_zyx=ct_zyx,
                device=self.device,
                batch_size=self.infer_batch_size,
                input_size=self.input_size,
                use_amp=self.use_amp,
            )
            pred_bin = p_union > self.roi_threshold
            gt_bin = mask_zyx >= 1
            gt_sum = int(gt_bin.sum())
            pred_sum = int(pred_bin.sum())
            if gt_sum == 0 and pred_sum == 0:
                dices.append(1.0)
            elif gt_sum == 0 or pred_sum == 0:
                dices.append(0.0)
            else:
                tp = int(np.logical_and(pred_bin, gt_bin).sum())
                dices.append(float((2.0 * tp) / (pred_sum + gt_sum)))
        return float(np.mean(dices)) if dices else 0.0

    def _append_metrics_csv(self, row: dict[str, Any]) -> None:
        exists = self.metrics_csv_path.is_file()
        with self.metrics_csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    def fit(self) -> dict[str, Any]:
        history: list[dict[str, Any]] = []
        for epoch in range(self.start_epoch, self.epochs + 1):
            train_loss = self._train_one_epoch(epoch)
            enc_lr = float(self.optimizer.param_groups[0]["lr"])
            dec_lr = float(self.optimizer.param_groups[1]["lr"])
            self.scheduler.step()

            run_val = (epoch % self.val_interval == 0) or (epoch == self.epochs)
            val_union_dice: Optional[float] = None
            improved = False
            if run_val:
                val_union_dice = self.validate_full_3d()
                if val_union_dice > self.best_metric:
                    self.best_metric = val_union_dice
                    improved = True
                    save_checkpoint(
                        self.best_ckpt_path,
                        model=self.model,
                        optimizer=self.optimizer,
                        epoch=epoch,
                        best_metric=self.best_metric,
                        config=self.config,
                        seed=self.seed,
                        scheduler=self.scheduler,
                        scaler=self.scaler if self.use_amp else None,
                    )

            save_checkpoint(
                self.last_ckpt_path,
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                best_metric=self.best_metric,
                config=self.config,
                seed=self.seed,
                scheduler=self.scheduler,
                scaler=self.scaler if self.use_amp else None,
            )

            row = {
                "epoch": epoch,
                "enc_lr": enc_lr,
                "dec_lr": dec_lr,
                "train_loss": train_loss,
                "val_union_dice_3d": val_union_dice if val_union_dice is not None else "",
                "best_val_union_dice_3d": self.best_metric,
                "improved": improved,
            }
            self._append_metrics_csv(row)
            history.append(row)

            val_str = f"{val_union_dice:.4f}" if val_union_dice is not None else "skipped"
            self._log(
                f"[Stage1 Fold {self.fold_idx}] Ep {epoch:02d}/{self.epochs:02d} | "
                f"LR={enc_lr:.2e}/{dec_lr:.2e} | TrainLoss={train_loss:.4f} | "
                f"ValUnionDice3D={val_str} | Best={self.best_metric:.4f}"
                + (" *" if improved else "")
            )

            if self.backup_manager is not None and self.backup_manager.config.enabled:
                self.backup_manager.upload_file(self.last_ckpt_path)
                self.backup_manager.upload_file(self.metrics_csv_path)
                self.backup_manager.upload_file(self.log_path)
                if improved and self.best_ckpt_path.is_file():
                    self.backup_manager.upload_file(self.best_ckpt_path)

        return {
            "fold": self.fold_idx,
            "best_val_union_dice_3d": self.best_metric,
            "best_checkpoint": str(self.best_ckpt_path),
            "last_checkpoint": str(self.last_ckpt_path),
            "history": history,
        }


def build_3d_gaussian_weights(
    slab_depth: int = 16,
    crop_size: tuple[int, int] = (192, 192),
) -> np.ndarray:
    """Build separable 3D Gaussian blending weights W_3d(t, y, x) in float32."""
    crop_h, crop_w = int(crop_size[0]), int(crop_size[1])
    t = np.arange(slab_depth, dtype=np.float32)
    z_c = (float(slab_depth) - 1.0) / 2.0
    z_sig = max(float(slab_depth) / 4.0, 1e-6)
    w_z = np.exp(-0.5 * ((t - z_c) / z_sig) ** 2)

    y = np.arange(crop_h, dtype=np.float32)
    y_c = (float(crop_h) - 1.0) / 2.0
    y_sig = max(float(crop_h) / 4.0, 1e-6)
    w_y = np.maximum(0.05, np.exp(-0.5 * ((y - y_c) / y_sig) ** 2))

    x = np.arange(crop_w, dtype=np.float32)
    x_c = (float(crop_w) - 1.0) / 2.0
    x_sig = max(float(crop_w) / 4.0, 1e-6)
    w_x = np.maximum(0.05, np.exp(-0.5 * ((x - x_c) / x_sig) ** 2))

    return (w_z[:, None, None] * w_y[None, :, None] * w_x[None, None, :]).astype(
        np.float32
    )


def _stage2_outputs_to_probs_3(
    outputs: dict[str, torch.Tensor], head_type: str
) -> torch.Tensor:
    """Convert Stage-2 model outputs into (B, Z, 3, H, W) probabilities [bg, pan, tum]."""
    if head_type == "flat_3class":
        return F.softmax(outputs["logits"].float(), dim=2)
    p_union = torch.sigmoid(outputs["logit_union"].float())
    p_cond = torch.sigmoid(outputs["logit_cond"].float())
    p_tum = p_union * p_cond
    p_pan = p_union * (1.0 - p_cond)
    p_bg = 1.0 - p_union
    return torch.cat([p_bg, p_pan, p_tum], dim=2)


def probabilities_to_discrete_mask(
    probs_3: np.ndarray,
    tumor_threshold: float = 0.50,
    union_threshold: float = 0.50,
) -> np.ndarray:
    """Convert 3-class probability volume (3, ...) to discrete {0, 1, 2} labels."""
    p_pan = probs_3[1]
    p_tum = probs_3[2]
    out = np.zeros(p_pan.shape, dtype=np.uint8)
    out[(p_pan + p_tum) >= float(union_threshold)] = 1
    out[p_tum >= float(tumor_threshold)] = 2
    return out


def _extract_inference_slab_tile(
    ct_zyx: np.ndarray,
    delta_hu_vol: Optional[np.ndarray],
    z0: int,
    y0: int,
    x0: int,
    slab_depth: int,
    crop_size: tuple[int, int],
    hu_clip_min: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract unaugmented (slab_depth, C_in, crop_h, crop_w) input & valid_z mask."""
    d, h_res, w_res = ct_zyx.shape
    crop_h, crop_w = int(crop_size[0]), int(crop_size[1])

    ct_raw = np.full((slab_depth, crop_h, crop_w), hu_clip_min, dtype=np.float32)
    valid_z = np.zeros(slab_depth, dtype=bool)

    sz0, sz1 = max(0, int(z0)), min(d, int(z0) + slab_depth)
    sy0, sy1 = max(0, int(y0)), min(h_res, int(y0) + crop_h)
    sx0, sx1 = max(0, int(x0)), min(w_res, int(x0) + crop_w)

    if sz1 > sz0 and sy1 > sy0 and sx1 > sx0:
        dz0, dz1 = sz0 - int(z0), (sz0 - int(z0)) + (sz1 - sz0)
        dy0, dy1 = sy0 - int(y0), (sy0 - int(y0)) + (sy1 - sy0)
        dx0, dx1 = sx0 - int(x0), (sx0 - int(x0)) + (sx1 - sx0)
        ct_raw[dz0:dz1, dy0:dy1, dx0:dx1] = ct_zyx[sz0:sz1, sy0:sy1, sx0:sx1]
        valid_z[dz0:dz1] = True

    ct_win = build_hu_windows(ct_raw, delta_hu=0.0)
    if delta_hu_vol is not None:
        dhu = np.zeros((slab_depth, crop_h, crop_w), dtype=np.float32)
        if sz1 > sz0 and sy1 > sy0 and sx1 > sx0:
            dhu[dz0:dz1, dy0:dy1, dx0:dx1] = delta_hu_vol[sz0:sz1, sy0:sy1, sx0:sx1]
        img = np.concatenate([ct_win, dhu[:, None, :, :]], axis=1).astype(
            np.float32, copy=False
        )
    else:
        img = ct_win

    img[~valid_z] = 0.0
    return img, valid_z


@torch.no_grad()
def predict_stage2_patient_probs(
    model: PRAC25DUNet,
    ct_zyx: np.ndarray,
    meta: dict[str, Any],
    roi_dict: dict[str, Any],
    config: dict[str, Any],
    device: torch.device,
    use_tta: bool = True,
    infer_batch_size: int = 2,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run full 3D Stage-2 sliding-window inference with 3D Gaussian blending & 4x TTA.

    Returns ``(probs_native_3d, probs_res_3d)`` where:
        - ``probs_native_3d`` has shape ``(3, orig_W, orig_H, orig_D)`` on native NIfTI grid.
        - ``probs_res_3d`` has shape ``(3, D_res, H_res, W_res)`` on resampled grid.
    Ground truth is strictly excluded from all inference steps.
    """
    model.eval()
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})

    slab_depth = int(data_cfg.get("slab_depth", 16))
    crop_sz = data_cfg.get("crop_size", [192, 192])
    crop_size = (int(crop_sz[0]), int(crop_sz[1]))
    crop_h, crop_w = crop_size
    hu_clip_min = float(data_cfg.get("hu_clip_min", -150.0))

    in_channels = int(model_cfg.get("in_channels", 3))
    head_type = str(model_cfg.get("head_type", "flat_3class")).lower()
    use_sabzc = bool(model_cfg.get("use_sabzc", False))
    amp_enabled = bool(use_amp) and device.type == "cuda"

    d, h_res, w_res = ct_zyx.shape
    dz_val = float(meta["res_zooms"][2])

    delta_hu_vol: Optional[np.ndarray] = None
    if in_channels == 4:
        delta_hu_vol = apply_delta_hu_normalization(
            ct_zyx, float(roi_dict["mu_eff"]), float(roi_dict["sigma_eff"])
        )

    w_3d = build_3d_gaussian_weights(slab_depth=slab_depth, crop_size=crop_size)
    prob_acc = np.zeros((3, d, h_res, w_res), dtype=np.float32)
    weight_acc = np.zeros((d, h_res, w_res), dtype=np.float32)

    z_starts = [int(z) for z in roi_dict["z_plan"]["infer_starts"]]
    tiles = [(int(t[0]), int(t[1])) for t in roi_dict["tiles"]]
    windows = [(z0, y0, x0) for z0 in z_starts for (y0, x0) in tiles]

    tta_flips = (
        ((), (-1,), (-2,), (-2, -1))
        if use_tta
        else ((),)
    )

    for b_start in range(0, len(windows), max(1, int(infer_batch_size))):
        batch_wins = windows[b_start : b_start + max(1, int(infer_batch_size))]
        imgs_list = []
        vz_list = []
        for z0, y0, x0 in batch_wins:
            img_np, vz_np = _extract_inference_slab_tile(
                ct_zyx=ct_zyx,
                delta_hu_vol=delta_hu_vol,
                z0=z0,
                y0=y0,
                x0=x0,
                slab_depth=slab_depth,
                crop_size=crop_size,
                hu_clip_min=hu_clip_min,
            )
            imgs_list.append(img_np)
            vz_list.append(vz_np)

        x_b = torch.from_numpy(np.stack(imgs_list, axis=0)).to(
            device=device, dtype=torch.float32
        )
        vz_b = torch.from_numpy(np.stack(vz_list, axis=0)).to(
            device=device, dtype=torch.bool
        )
        dz_b = (
            torch.full((len(batch_wins), 1), dz_val, device=device, dtype=torch.float32)
            if use_sabzc
            else None
        )

        probs_sum = None
        for flip_dims in tta_flips:
            x_aug = x_b.flip(dims=flip_dims) if flip_dims else x_b
            with torch.amp.autocast(device.type, enabled=amp_enabled):
                outs = model(
                    x_aug,
                    dz=dz_b if use_sabzc else None,
                    valid_z=vz_b if use_sabzc else None,
                )
            p3 = _stage2_outputs_to_probs_3(outs, head_type=head_type)
            if flip_dims:
                p3 = p3.flip(dims=flip_dims)
            probs_sum = p3 if probs_sum is None else (probs_sum + p3)

        probs_mean = (probs_sum / float(len(tta_flips))).cpu().numpy()  # (B, Z, 3, H, W)
        for idx, (z0, y0, x0) in enumerate(batch_wins):
            p_slab = np.transpose(probs_mean[idx], (1, 0, 2, 3))  # (3, Z, H, W)
            zs, ze = max(0, z0), min(d, z0 + slab_depth)
            ys, ye = max(0, y0), min(h_res, y0 + crop_h)
            xs, xe = max(0, x0), min(w_res, x0 + crop_w)
            if ze <= zs or ye <= ys or xe <= xs:
                continue
            tz0, tz1 = zs - z0, (zs - z0) + (ze - zs)
            ty0, ty1 = ys - y0, (ys - y0) + (ye - ys)
            tx0, tx1 = xs - x0, (xs - x0) + (xe - xs)
            w_sub = w_3d[tz0:tz1, ty0:ty1, tx0:tx1]
            prob_acc[:, zs:ze, ys:ye, xs:xe] += (
                p_slab[:, tz0:tz1, ty0:ty1, tx0:tx1] * w_sub[None]
            )
            weight_acc[zs:ze, ys:ye, xs:xe] += w_sub

    covered = weight_acc > 0
    probs_res = np.zeros_like(prob_acc)
    probs_res[0, ~covered] = 1.0
    probs_res[:, covered] = prob_acc[:, covered] / weight_acc[covered][None, :]

    # Reconstruct foreground channels (pancreas, tumor) onto native grid via linear interp
    fg_native_nii = reconstruct_to_native_grid(
        probs_res[1:3], meta=meta, is_probability=True
    )
    fg_native = np.asarray(fg_native_nii.dataobj, dtype=np.float32)  # (W, H, D, 2)
    p_pan_nat = np.clip(fg_native[..., 0], 0.0, 1.0)
    p_tum_nat = np.clip(fg_native[..., 1], 0.0, 1.0)
    fg_sum = np.maximum(p_pan_nat + p_tum_nat, 1.0)
    p_pan_nat = p_pan_nat / fg_sum
    p_tum_nat = p_tum_nat / fg_sum
    p_bg_nat = np.clip(1.0 - p_pan_nat - p_tum_nat, 0.0, 1.0)

    probs_native = np.stack([p_bg_nat, p_pan_nat, p_tum_nat], axis=0).astype(
        np.float32, copy=False
    )
    return probs_native, probs_res


def run_stage2_dry_run(
    config: dict[str, Any],
    device: Optional[torch.device] = None,
    batch_size: Optional[int] = None,
    slab_depth: Optional[int] = None,
    crop_size: Optional[tuple[int, int]] = None,
    output_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Execute mandatory 1-batch dry-run measuring exact params, peak VRAM, and step time."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_cfg = config.get("training", {})
    data_cfg = config.get("data", {})

    b = int(batch_size or train_cfg.get("batch_size", 2))
    z = int(slab_depth or data_cfg.get("slab_depth", 16))
    if crop_size is None:
        cs = data_cfg.get("crop_size", [192, 192])
        crop_size = (int(cs[0]), int(cs[1]))
    h, w = int(crop_size[0]), int(crop_size[1])

    model = build_stage2_model_from_config(config).to(dev)
    criterion = build_prac_loss_from_config(config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-2)),
    )
    use_amp = bool(train_cfg.get("use_amp", True)) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    c_in = int(model.config.in_channels)
    use_sabzc = bool(model.config.use_sabzc)
    head_type = model.config.head_type

    x = torch.randn(b, z, c_in, h, w, device=dev, dtype=torch.float32)
    dz = torch.full((b, 1), 2.5, device=dev, dtype=torch.float32)
    valid_z = torch.ones((b, z), device=dev, dtype=torch.bool)
    y = torch.zeros((b, z, h, w), device=dev, dtype=torch.long)
    y[:, 3 : z - 3, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1
    y[:, 5 : max(6, z - 5), 3 * h // 8 : 5 * h // 8, 3 * w // 8 : 5 * w // 8] = 2
    s_gt = torch.zeros((b, z, 1, h, w), device=dev, dtype=torch.float32)
    y_edge = (y == 2).unsqueeze(2).float()

    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    t0 = time.perf_counter()

    with torch.amp.autocast(dev.type, enabled=use_amp):
        outs = model(
            x,
            dz=dz if use_sabzc else None,
            valid_z=valid_z if use_sabzc else None,
        )
        if head_type == "flat_3class":
            loss = criterion(outs, y, valid_z=valid_z)
        else:
            loss = criterion(outs, y, s_gt, y_edge, valid_z=valid_z)

    if use_amp:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(train_cfg.get("max_grad_norm", 1.0))
        )
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(train_cfg.get("max_grad_norm", 1.0))
        )
        optimizer.step()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    step_time = time.perf_counter() - t0

    all_grads_finite = all(
        (p.grad is not None and bool(torch.isfinite(p.grad).all().item()))
        for p in model.parameters()
        if p.requires_grad
    )

    if dev.type == "cuda":
        props = torch.cuda.get_device_properties(dev)
        gpu_name = props.name
        sm_cap = f"sm_{props.major}{props.minor}"
        peak_alloc_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        peak_res_mb = float(torch.cuda.max_memory_reserved(dev) / (1024.0 ** 2))
    else:
        gpu_name = "cpu"
        sm_cap = "cpu"
        peak_alloc_mb = None
        peak_res_mb = None

    report = {
        "experiment_name": config.get("experiment_name", "stage2"),
        "input_shape": [b, z, c_in, h, w],
        "device": str(dev),
        "gpu_name": gpu_name,
        "compute_capability": sm_cap,
        "use_amp": use_amp,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "loss_value": float(loss.item()),
        "loss_finite": bool(torch.isfinite(loss).item()),
        "all_grads_finite": bool(all_grads_finite),
        "step_time_sec": float(step_time),
        "peak_vram_allocated_mb": peak_alloc_mb,
        "peak_vram_reserved_mb": peak_res_mb,
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


class Stage2Trainer:
    """Trains any configured Stage-2 PRAC25DUNet (M0_hard through M4)."""

    def __init__(
        self,
        model: PRAC25DUNet,
        train_records: Sequence[dict[str, Any]],
        val_records: Sequence[dict[str, Any]],
        train_rois: dict[str, dict[str, Any]],
        val_rois: dict[str, dict[str, Any]],
        cache_dir: str | Path,
        data_root: str | Path,
        config: dict[str, Any],
        output_dir: str | Path,
        device: torch.device,
        backup_manager: Optional[DriveBackupManager] = None,
        splits_path: Optional[str | Path] = None,
    ) -> None:
        self.model = model.to(device)
        self.train_records = list(train_records)
        self.val_records = list(val_records)
        self.train_rois = train_rois
        self.val_rois = val_rois
        self.cache_dir = Path(cache_dir)
        self.data_root = Path(data_root)
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.backup_manager = backup_manager
        self.splits_path = (
            Path(splits_path) if splits_path else (self.output_dir / "splits.json")
        )

        train_cfg = config.get("training", {})
        self.seed = int(train_cfg.get("seed", 42))
        self.epochs = int(train_cfg.get("epochs", 80))
        self.grad_accum_steps = max(1, int(train_cfg.get("grad_accum_steps", 2)))
        self.max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
        self.use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.val_epochs = {int(e) for e in train_cfg.get("val_epochs", [5, 10])}
        self.val_interval_after_10 = max(
            1, int(train_cfg.get("val_interval_after_10", 2))
        )
        self.val_tta = bool(train_cfg.get("val_tta", False))
        self.val_infer_batch_size = int(
            train_cfg.get("val_infer_batch_size", 2)
        )

        self.head_type = self.model.config.head_type
        self.use_sabzc = bool(self.model.config.use_sabzc)

        loss_type = str(config.get("loss", {}).get("type", "flat_3class")).lower()
        self.compute_sdf = loss_type != "flat_3class"

        self.train_loader: DataLoader = create_stage2_train_dataloader(
            train_records=self.train_records,
            cache_dir=self.cache_dir,
            roi_records=self.train_rois,
            config=self.config,
            device=self.device,
            compute_sdf=self.compute_sdf,
        )
        self.criterion = build_prac_loss_from_config(config)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(train_cfg.get("learning_rate", 3e-4)),
            weight_decay=float(train_cfg.get("weight_decay", 1e-2)),
        )
        self.scheduler = build_warmup_cosine_scheduler(
            self.optimizer,
            total_epochs=self.epochs,
            warmup_epochs=int(train_cfg.get("warmup_epochs", 5)),
            min_lr=float(train_cfg.get("min_lr", 1e-6)),
        )

        # Precompute native-grid GT small-tumor flags once for fast checkpoint tie-breaking
        self._val_gt_cache: dict[str, dict[str, Any]] = {}
        for rec in self.val_records:
            pid = str(rec["patient_id"])
            if pid not in self.val_rois:
                raise KeyError(f"Missing Stage-1 ROI for validation patient '{pid}'.")
            gt_vol, _, gt_spacing = load_native_nifti(
                self.data_root / rec["mask_relpath"], is_mask=True
            )
            gt_tum = gt_vol == 2
            gt_union = gt_vol >= 1
            if np.any(gt_tum):
                ratio = (
                    float(gt_tum.sum() / gt_union.sum()) if np.any(gt_union) else 1.0
                )
                diam = compute_max_3d_diameter_mm(gt_tum, spacing=gt_spacing)
                is_small = (ratio < 0.05) or (diam < 20.0)
            else:
                is_small = False
            self._val_gt_cache[pid] = {
                "gt_vol": gt_vol,
                "spacing": gt_spacing,
                "is_small_tumor": is_small,
            }

        self.start_epoch = 1
        self.best_metric = -1.0
        self.best_tiebreaker = -1.0
        self.metrics_csv_path = self.output_dir / "training_metrics.csv"
        self.log_path = self.output_dir / "training.log"
        self.best_ckpt_path = self.output_dir / "best_model.pth"
        self.last_ckpt_path = self.output_dir / "last_checkpoint.pth"

    def _log(self, msg: str) -> None:
        print(msg)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")

    def _should_validate(self, epoch: int) -> bool:
        if epoch == self.epochs or epoch in self.val_epochs:
            return True
        if epoch > 10 and (epoch - 10) % self.val_interval_after_10 == 0:
            return True
        return False

    def resume(self, checkpoint_path: str | Path) -> None:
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
        extra = ckpt.get("extra_state") or {}
        self.best_tiebreaker = float(extra.get("best_tiebreaker", -1.0))
        self._log(
            f"Resumed Stage-2 from {checkpoint_path} at epoch {ckpt['epoch']} "
            f"(best Tumor Dice={self.best_metric:.4f}, Small-Tumor={self.best_tiebreaker:.4f})."
        )

    def _train_one_epoch(self, epoch: int) -> tuple[float, int]:
        self.model.train()
        if hasattr(self.train_loader.batch_sampler, "set_epoch"):
            self.train_loader.batch_sampler.set_epoch(epoch - 1)

        total_batches = len(self.train_loader)
        running_loss = 0.0
        n_samples = 0
        opt_steps = 0

        self.optimizer.zero_grad(set_to_none=True)
        progress = tqdm(
            self.train_loader,
            desc=f"Stage2 Ep {epoch}/{self.epochs}",
            leave=False,
        )
        for batch_idx, batch in enumerate(progress):
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)
            valid_z = batch["valid_z"].to(self.device, non_blocking=True)
            dz = batch["dz"].to(self.device, non_blocking=True)
            bs = images.size(0)

            window_start = (batch_idx // self.grad_accum_steps) * self.grad_accum_steps
            window_len = min(self.grad_accum_steps, total_batches - window_start)

            with torch.amp.autocast(self.device.type, enabled=self.use_amp):
                outs = self.model(
                    images,
                    dz=dz if self.use_sabzc else None,
                    valid_z=valid_z if self.use_sabzc else None,
                )
                if isinstance(self.criterion, Flat3ClassLoss):
                    loss = self.criterion(outs, masks, valid_z=valid_z)
                else:
                    assert isinstance(self.criterion, HierarchicalSDFLoss)
                    s_gt = batch["s_gt"].to(self.device, non_blocking=True)
                    y_edge = batch["y_edge"].to(self.device, non_blocking=True)
                    loss = self.criterion(outs, masks, s_gt, y_edge, valid_z=valid_z)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite Stage-2 training loss at epoch={epoch}, batch={batch_idx}."
                )

            scaled_loss = loss / float(window_len)
            if self.use_amp:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            is_step = ((batch_idx + 1) % self.grad_accum_steps == 0) or (
                batch_idx + 1 == total_batches
            )
            if is_step:
                if self.use_amp:
                    if self.max_grad_norm > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.max_grad_norm
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    if self.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.max_grad_norm
                        )
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                opt_steps += 1

            running_loss += float(loss.item()) * bs
            n_samples += bs
            progress.set_postfix(loss=f"{loss.item():.4f}")

        return running_loss / max(1, n_samples), opt_steps

    @torch.no_grad()
    def validate_full_3d(self) -> dict[str, float]:
        """Run full 3D inference on validation scans (zero GT used during prediction)."""
        self.model.eval()
        per_patient: list[dict[str, Any]] = []
        small_dices: list[float] = []

        for rec in self.val_records:
            pid = str(rec["patient_id"])
            ct_zyx, _, meta = load_cached_patient(self.cache_dir, pid, load_mask=False)
            probs_native, _ = predict_stage2_patient_probs(
                model=self.model,
                ct_zyx=ct_zyx,
                meta=meta,
                roi_dict=self.val_rois[pid],
                config=self.config,
                device=self.device,
                use_tta=self.val_tta,
                infer_batch_size=self.val_infer_batch_size,
                use_amp=self.use_amp,
            )
            pred_native = probabilities_to_discrete_mask(
                probs_native, tumor_threshold=0.50, union_threshold=0.50
            )
            gt_info = self._val_gt_cache[pid]
            m = compute_prac_patient_metrics(
                pred_vol=pred_native,
                gt_vol=gt_info["gt_vol"],
                spacing=gt_info["spacing"],
                compute_surfaces=False,
            )
            per_patient.append(m)
            if gt_info["is_small_tumor"]:
                small_dices.append(float(m["tumor_dice"]))

        agg = aggregate_prac_cohort_metrics(per_patient)
        tum_mean = agg["tumor_3d"]["dice"]["mean"]
        pan_mean = agg["pancreas_3d"]["dice"]["mean"]
        small_mean = float(np.mean(small_dices)) if small_dices else (tum_mean or 0.0)
        return {
            "val_tumor_dice": float(tum_mean) if tum_mean is not None else 0.0,
            "val_pancreas_dice": float(pan_mean) if pan_mean is not None else 0.0,
            "val_small_tumor_dice": float(small_mean),
        }

    def _append_metrics_csv(self, row: dict[str, Any]) -> None:
        exists = self.metrics_csv_path.is_file()
        with self.metrics_csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    def fit(self, stop_epoch: Optional[int] = None) -> dict[str, Any]:
        if stop_epoch is not None and int(stop_epoch) < 1:
            raise ValueError(f"stop_epoch must be >= 1, got {stop_epoch}.")
        end_epoch = (
            self.epochs
            if stop_epoch is None
            else min(self.epochs, int(stop_epoch))
        )
        history: list[dict[str, Any]] = []
        for epoch in range(self.start_epoch, end_epoch + 1):
            train_loss, opt_steps = self._train_one_epoch(epoch)
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            self.scheduler.step()

            run_val = self._should_validate(epoch)
            val_metrics: Optional[dict[str, float]] = None
            improved = False
            if run_val:
                val_metrics = self.validate_full_3d()
                v_tum = val_metrics["val_tumor_dice"]
                v_small = val_metrics["val_small_tumor_dice"]
                improved = (v_tum > self.best_metric + 1e-6) or (
                    abs(v_tum - self.best_metric) <= 1e-6
                    and v_small > self.best_tiebreaker + 1e-6
                )
                if improved:
                    self.best_metric = v_tum
                    self.best_tiebreaker = v_small
                    save_checkpoint(
                        self.best_ckpt_path,
                        model=self.model,
                        optimizer=self.optimizer,
                        epoch=epoch,
                        best_metric=self.best_metric,
                        config=self.config,
                        seed=self.seed,
                        scheduler=self.scheduler,
                        scaler=self.scaler if self.use_amp else None,
                        extra_state={"best_tiebreaker": self.best_tiebreaker},
                    )

            save_checkpoint(
                self.last_ckpt_path,
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                best_metric=self.best_metric,
                config=self.config,
                seed=self.seed,
                scheduler=self.scheduler,
                scaler=self.scaler if self.use_amp else None,
                extra_state={"best_tiebreaker": self.best_tiebreaker},
            )

            row = {
                "epoch": epoch,
                "lr": current_lr,
                "opt_steps": opt_steps,
                "train_loss": train_loss,
                "val_tumor_dice": (
                    val_metrics["val_tumor_dice"] if val_metrics is not None else ""
                ),
                "val_pancreas_dice": (
                    val_metrics["val_pancreas_dice"] if val_metrics is not None else ""
                ),
                "val_small_tumor_dice": (
                    val_metrics["val_small_tumor_dice"]
                    if val_metrics is not None
                    else ""
                ),
                "best_val_tumor_dice": self.best_metric,
                "best_small_tumor_dice": self.best_tiebreaker,
                "improved": improved,
            }
            self._append_metrics_csv(row)
            history.append(row)

            val_str = (
                f"Tum={val_metrics['val_tumor_dice']:.4f} "
                f"Small={val_metrics['val_small_tumor_dice']:.4f} "
                f"Pan={val_metrics['val_pancreas_dice']:.4f}"
                if val_metrics is not None
                else "skipped"
            )
            self._log(
                f"[{self.config.get('experiment_name', 'stage2')}] Ep {epoch:02d}/{self.epochs:02d} | "
                f"LR={current_lr:.2e} | Steps={opt_steps} | TrainLoss={train_loss:.4f} | "
                f"Val({val_str}) | Best={self.best_metric:.4f}"
                + (" *" if improved else "")
            )

            if self.backup_manager is not None:
                self.backup_manager.backup_epoch_artifacts(
                    output_dir=self.output_dir,
                    improved=improved,
                    splits_path=self.splits_path,
                    log_path=self.log_path,
                )

        return {
            "best_val_tumor_dice": self.best_metric,
            "best_val_small_tumor_dice": self.best_tiebreaker,
            "best_checkpoint": str(self.best_ckpt_path),
            "last_checkpoint": str(self.last_ckpt_path),
            "history": history,
        }
