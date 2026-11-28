"""Segmentation loss functions for 3-class pancreatic CT segmentation.

Designed for models returning raw logits of shape ``(B, C, H, W)`` without
Softmax applied internally.
"""

from typing import Iterable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class MulticlassCrossEntropyLoss(nn.Module):
    """Standard pixel-wise multiclass Cross-Entropy loss on raw logits."""

    def __init__(self, weight: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Cross-Entropy loss in float32 for AMP numerical stability.

        Args:
            logits: Raw logits of shape ``(B, C, H, W)``.
            targets: Integer class labels of shape ``(B, H, W)`` with ``torch.long``.
        """
        with torch.amp.autocast(logits.device.type, enabled=False):
            return self.ce(logits.float(), targets.long())


class ForegroundSoftDiceLoss(nn.Module):
    """Multiclass Soft Dice loss computed exclusively over foreground classes.

    Excludes background (class 0) by default so background voxels do not
    dominate pancreatic and tumor foreground gradients.
    """

    def __init__(
        self,
        foreground_classes: Iterable[int] = (1, 2),
        smooth: float = 1e-5,
        ignore_absent_targets: bool = True,
    ) -> None:
        super().__init__()
        self.foreground_classes = tuple(int(c) for c in foreground_classes)
        if not self.foreground_classes:
            raise ValueError("foreground_classes must contain at least one class index.")
        self.smooth = float(smooth)
        self.ignore_absent_targets = bool(ignore_absent_targets)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute mean foreground Soft Dice loss (1 - Dice) in float32.

        Forces float32 evaluation with autocast disabled so pixel sums across
        full 512x512 batches cannot overflow float16 (65,504), and avoids
        ``logits.sum() * 0.0`` which turns float16 overflow into ``inf * 0 = NaN``
        on background-only batches.
        """
        with torch.amp.autocast(logits.device.type, enabled=False):
            logits_fp32 = logits.float()
            probs = F.softmax(logits_fp32, dim=1)
            targets_long = targets.long()

            dice_losses = []
            for cls_idx in self.foreground_classes:
                if cls_idx >= probs.shape[1]:
                    raise ValueError(
                        f"Foreground class index {cls_idx} exceeds logits channels ({probs.shape[1]})."
                    )
                pred_c = probs[:, cls_idx, :, :]
                target_c = (targets_long == cls_idx).to(dtype=probs.dtype)

                target_sum = target_c.sum()
                if self.ignore_absent_targets and target_sum.item() == 0.0:
                    continue

                intersection = (pred_c * target_c).sum()
                pred_sum = pred_c.sum()
                denom = pred_sum + target_sum + self.smooth
                dice_c = (2.0 * intersection + self.smooth) / denom.clamp_min(1e-8)
                dice_losses.append(1.0 - dice_c)

            if not dice_losses:
                # Differentiable zero tensor without large-tensor sum overflow
                return logits_fp32.mean() * 0.0

            return torch.stack(dice_losses).mean()


class CombinedCEDiceLoss(nn.Module):
    """Weighted combination of Multiclass Cross-Entropy and Foreground Soft Dice loss."""

    def __init__(
        self,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        foreground_classes: Sequence[int] = (1, 2),
        dice_smooth: float = 1e-5,
        ignore_absent_targets: bool = True,
        ce_class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.ce_loss = MulticlassCrossEntropyLoss(weight=ce_class_weights)
        self.dice_loss = ForegroundSoftDiceLoss(
            foreground_classes=foreground_classes,
            smooth=dice_smooth,
            ignore_absent_targets=ignore_absent_targets,
        )

    def compute_components(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(total_loss, ce_loss, dice_loss)`` in float32."""
        with torch.amp.autocast(logits.device.type, enabled=False):
            logits_fp32 = logits.float()
            ce_val = (
                self.ce_loss(logits_fp32, targets)
                if self.ce_weight > 0.0
                else logits_fp32.new_tensor(0.0)
            )
            dice_val = (
                self.dice_loss(logits_fp32, targets)
                if self.dice_weight > 0.0
                else logits_fp32.new_tensor(0.0)
            )
            total = self.ce_weight * ce_val + self.dice_weight * dice_val
            return total, ce_val, dice_val

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute ``ce_weight * CE + dice_weight * ForegroundSoftDice`` in float32."""
        total, _, _ = self.compute_components(logits, targets)
        return total


def build_loss_from_config(config: dict) -> CombinedCEDiceLoss:
    """Instantiate CombinedCEDiceLoss from the project YAML config."""
    loss_cfg = config.get("loss", {})
    return CombinedCEDiceLoss(
        ce_weight=float(loss_cfg.get("ce_weight", 1.0)),
        dice_weight=float(loss_cfg.get("dice_weight", 1.0)),
        foreground_classes=tuple(loss_cfg.get("foreground_classes", [1, 2])),
        dice_smooth=float(loss_cfg.get("dice_smooth", 1e-5)),
        ignore_absent_targets=bool(loss_cfg.get("ignore_absent_targets", True)),
    )
