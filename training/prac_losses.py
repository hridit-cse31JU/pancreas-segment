"""Broadcast-safe float32 loss functions for PRAC-2.5D v3.2.6.

Implements the exact loss primitives and composite losses from Sections 4.1
and 6 of the PRAC-2.5D v3.2.6 Master Plan:
    - masked_mean, soft_dice_loss, focal_tversky
    - Stage1UnionLoss (0.5 * soft_dice + 0.5 * BCEWithLogitsLoss)
    - Flat3ClassLoss (L_flat for M0_hard, M0_avg, M0_avgH, M1, M2)
    - HierarchicalSDFLoss (L_total 5-term loss for M3, M4)
    - build_prac_loss_from_config
"""

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(
    x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Compute float32 mean over voxels selected by broadcastable ``mask``."""
    m = torch.broadcast_to(mask, x.shape).float()
    return (x.float() * m).sum() / m.sum().clamp_min(eps)


def soft_dice_loss(
    p: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, eps: float = 1.0
) -> torch.Tensor:
    """Compute float32 masked Soft Dice loss (1 - Dice)."""
    m = torch.broadcast_to(mask, p.shape).float()
    p_f, y_f = p.float(), y.float()
    return 1.0 - (2.0 * (p_f * y_f * m).sum() + eps) / (
        (p_f * m).sum() + (y_f * m).sum() + eps
    )


def focal_tversky(
    p: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 0.3,
    beta: float = 0.7,
    gamma: float = 1.33,
    eps: float = 1.0,
) -> torch.Tensor:
    """Compute float32 masked Focal Tversky loss."""
    m = torch.broadcast_to(mask, p.shape).float()
    p_f, y_f = p.float(), y.float()
    tp = (p_f * y_f * m).sum()
    fp = (p_f * (1.0 - y_f) * m).sum()
    fn = ((1.0 - p_f) * y_f * m).sum()
    tversky = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    # Clamp base >= 0 so float32 rounding near 1.0 cannot produce (-eps)**gamma -> NaN.
    return (1.0 - tversky).clamp_min(0.0).pow(gamma)


def _normalize_valid_mask(
    valid_z: Optional[torch.Tensor],
    batch_size: int,
    depth: int,
    device: torch.device,
) -> torch.Tensor:
    if valid_z is None:
        return torch.ones((batch_size, depth, 1, 1, 1), dtype=torch.bool, device=device)
    if valid_z.shape != (batch_size, depth):
        raise ValueError(
            f"Expected valid_z shape {(batch_size, depth)}, got {tuple(valid_z.shape)}."
        )
    return valid_z.to(device=device, dtype=torch.bool).reshape(batch_size, depth, 1, 1, 1)


def _normalize_targets_5d(targets: torch.Tensor, batch_size: int, depth: int) -> torch.Tensor:
    if targets.ndim == 5 and targets.shape[2] == 1:
        targets = targets.squeeze(2)
    if targets.ndim != 4 or targets.shape[:2] != (batch_size, depth):
        raise ValueError(
            f"Expected targets shape ({batch_size}, {depth}, H, W), got {tuple(targets.shape)}."
        )
    return targets.long()


class Stage1UnionLoss(nn.Module):
    """Stage-1 coarse Organ-Union loss: 0.5*soft_dice_loss + 0.5*BCEWithLogitsLoss."""

    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5, eps: float = 1.0) -> None:
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.ndim == 3:
            targets = targets.unsqueeze(1)
        if logits.shape != targets.shape:
            raise ValueError(
                f"Stage1UnionLoss shape mismatch: logits {tuple(logits.shape)} vs targets {tuple(targets.shape)}."
            )
        with torch.amp.autocast(logits.device.type, enabled=False):
            logits_f = logits.float()
            targets_f = targets.float()
            probs_f = torch.sigmoid(logits_f)
            ones_mask = torch.ones_like(targets_f)
            dice_val = soft_dice_loss(probs_f, targets_f, ones_mask, eps=self.eps)
            bce_val = F.binary_cross_entropy_with_logits(logits_f, targets_f)
            return self.dice_weight * dice_val + self.bce_weight * bce_val


class Flat3ClassLoss(nn.Module):
    """Flat 3-class Stage-2 loss (M0_hard, M0_avg, M0_avgH, M1, M2):

    ``L_flat = 0.95*masked_mean(CE_3c, M) + 0.50*soft_dice_loss(p_pan, Y_pan, M) + 1.05*ft_t``
    """

    def __init__(
        self,
        ce_weight: float = 0.95,
        pancreas_dice_weight: float = 0.50,
        tumor_tversky_weight: float = 1.05,
        alpha: float = 0.3,
        beta: float = 0.7,
        gamma: float = 1.33,
        eps: float = 1.0,
    ) -> None:
        super().__init__()
        self.ce_weight = float(ce_weight)
        self.pancreas_dice_weight = float(pancreas_dice_weight)
        self.tumor_tversky_weight = float(tumor_tversky_weight)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.eps = float(eps)

    def compute_components(
        self,
        outputs: dict[str, torch.Tensor] | torch.Tensor,
        targets: torch.Tensor,
        valid_z: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs
        B, Z, C, H, W = logits.shape
        if C != 3:
            raise ValueError(f"Flat3ClassLoss expects 3 class channels, got {C}.")

        Y = _normalize_targets_5d(targets, B, Z)
        M = _normalize_valid_mask(valid_z, B, Z, logits.device)

        with torch.amp.autocast(logits.device.type, enabled=False):
            logits_f = logits.float()
            probs = F.softmax(logits_f, dim=2)

            # Sanitize padded slice labels so F.cross_entropy never hits out-of-range indices
            Y_safe = torch.where(M.squeeze(2), Y, 0)
            ce_map = F.cross_entropy(
                logits_f.reshape(B * Z, C, H, W),
                Y_safe.reshape(B * Z, H, W),
                reduction="none",
            ).reshape(B, Z, 1, H, W)

            l_ce = masked_mean(ce_map, M)
            y_pan = (Y_safe == 1).unsqueeze(2).float()
            l_pan_dice = soft_dice_loss(probs[:, :, 1:2], y_pan, M, eps=self.eps)

            y_tumor = (Y_safe == 2).unsqueeze(2).float()
            has_tumor = (y_tumor * torch.broadcast_to(M, y_tumor.shape)).sum() > 0
            if has_tumor:
                l_ft_tum = focal_tversky(
                    probs[:, :, 2:3],
                    y_tumor,
                    M,
                    alpha=self.alpha,
                    beta=self.beta,
                    gamma=self.gamma,
                    eps=self.eps,
                )
            else:
                l_ft_tum = logits_f.new_zeros(())

            total = (
                self.ce_weight * l_ce
                + self.pancreas_dice_weight * l_pan_dice
                + self.tumor_tversky_weight * l_ft_tum
            )
            return {
                "total": total,
                "ce": l_ce,
                "pancreas_dice": l_pan_dice,
                "tumor_focal_tversky": l_ft_tum,
            }

    def forward(
        self,
        outputs: dict[str, torch.Tensor] | torch.Tensor,
        targets: torch.Tensor,
        valid_z: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.compute_components(outputs, targets, valid_z)["total"]


class HierarchicalSDFLoss(nn.Module):
    """Hierarchical 5-term Stage-2 loss (M3, M4):

    ``L_total = 1.0*L_union + 1.5*L_tumor + 1.0*L_cond_masked + 0.4*L_sdf + 0.3*L_edge``
    """

    def __init__(
        self,
        union_weight: float = 1.0,
        tumor_weight: float = 1.5,
        cond_masked_weight: float = 1.0,
        sdf_weight: float = 0.4,
        edge_weight: float = 0.3,
        alpha: float = 0.3,
        beta: float = 0.7,
        gamma: float = 1.33,
        eps: float = 1.0,
        sdf_smooth_l1_beta: float = 0.2,
    ) -> None:
        super().__init__()
        self.union_weight = float(union_weight)
        self.tumor_weight = float(tumor_weight)
        self.cond_masked_weight = float(cond_masked_weight)
        self.sdf_weight = float(sdf_weight)
        self.edge_weight = float(edge_weight)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.sdf_smooth_l1_beta = float(sdf_smooth_l1_beta)

    @staticmethod
    def _ensure_5d_single_channel(
        tensor: torch.Tensor, batch_size: int, depth: int, name: str
    ) -> torch.Tensor:
        if tensor.ndim == 4:
            tensor = tensor.unsqueeze(2)
        if tensor.ndim != 5 or tensor.shape[:3] != (batch_size, depth, 1):
            raise ValueError(
                f"Expected {name} shape ({batch_size}, {depth}, 1, H, W), got {tuple(tensor.shape)}."
            )
        return tensor.float()

    def compute_components(
        self,
        outputs: dict[str, torch.Tensor],
        targets: torch.Tensor,
        s_gt: torch.Tensor,
        y_edge: torch.Tensor,
        valid_z: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        logit_union = outputs["logit_union"]
        logit_cond = outputs["logit_cond"]
        s_hat = outputs["S_hat"]
        logit_edge = outputs["logit_edge"]

        B, Z, _, _, _ = logit_union.shape
        Y = _normalize_targets_5d(targets, B, Z)
        M = _normalize_valid_mask(valid_z, B, Z, logit_union.device)
        s_gt_5d = self._ensure_5d_single_channel(s_gt, B, Z, "s_gt").to(logit_union.device)
        y_edge_5d = self._ensure_5d_single_channel(y_edge, B, Z, "y_edge").to(logit_union.device)

        with torch.amp.autocast(logit_union.device.type, enabled=False):
            logit_union_f = logit_union.float()
            logit_cond_f = logit_cond.float()
            s_hat_f = s_hat.float()
            logit_edge_f = logit_edge.float()

            # Compute sigmoids in float32 outside autocast for AMP precision safety
            p_union_f = torch.sigmoid(logit_union_f)
            p_cond_f = torch.sigmoid(logit_cond_f)

            Y_safe = torch.where(M.squeeze(2), Y, 0)
            y_union = (Y_safe >= 1).unsqueeze(2).float()
            y_tumor = (Y_safe == 2).unsqueeze(2).float()

            # 1. L_union
            l_union = 0.5 * soft_dice_loss(
                p_union_f, y_union, M, eps=self.eps
            ) + 0.5 * masked_mean(
                F.binary_cross_entropy_with_logits(
                    logit_union_f, y_union, reduction="none"
                ),
                M,
            )

            # 2. L_tumor
            p_tum = (p_union_f * p_cond_f).clamp(1e-6, 1.0 - 1e-6)
            bce_tum = masked_mean(
                F.binary_cross_entropy(p_tum, y_tumor, reduction="none"), M
            )
            has_tumor = (y_tumor * torch.broadcast_to(M, y_tumor.shape)).sum() > 0
            ft_tum = (
                focal_tversky(
                    p_tum,
                    y_tumor,
                    M,
                    alpha=self.alpha,
                    beta=self.beta,
                    gamma=self.gamma,
                    eps=self.eps,
                )
                if has_tumor
                else logit_union_f.new_zeros(())
            )
            l_tumor = 0.3 * bce_tum + 0.7 * ft_tum

            # 3. L_cond_masked
            organ_m = y_union * torch.broadcast_to(M, y_union.shape).float()
            if organ_m.sum() > 0:
                bce_c = masked_mean(
                    F.binary_cross_entropy_with_logits(
                        logit_cond_f, y_tumor, reduction="none"
                    ),
                    organ_m,
                )
                pos_s = (
                    ((y_tumor * organ_m).sum(dim=(1, 2, 3, 4)) > 0)
                    .reshape(B, 1, 1, 1, 1)
                    .float()
                )
                ft_c = (
                    focal_tversky(
                        p_cond_f,
                        y_tumor,
                        organ_m * pos_s,
                        alpha=self.alpha,
                        beta=self.beta,
                        gamma=self.gamma,
                        eps=self.eps,
                    )
                    if pos_s.sum() > 0
                    else logit_cond_f.new_zeros(())
                )
                l_cond_masked = 0.4 * bce_c + 0.6 * ft_c
            else:
                l_cond_masked = logit_cond_f.new_zeros(())

            # 4. L_sdf
            w_sdf = 1.0 + 2.0 * torch.exp(-s_gt_5d.abs() / 0.3)
            l_sdf = masked_mean(
                w_sdf
                * F.smooth_l1_loss(
                    s_hat_f,
                    s_gt_5d,
                    beta=self.sdf_smooth_l1_beta,
                    reduction="none",
                ),
                M,
            )

            # 5. L_edge
            m_full = torch.broadcast_to(M, y_edge_5d.shape).float()
            n_pos = (y_edge_5d * m_full).sum()
            n_neg = ((1.0 - y_edge_5d) * m_full).sum()
            pw = (
                torch.clamp(n_neg / (n_pos + 1.0), 1.0, 20.0)
                if n_pos > 0
                else logit_edge_f.new_tensor(1.0)
            )
            l_edge = masked_mean(
                F.binary_cross_entropy_with_logits(
                    logit_edge_f, y_edge_5d, pos_weight=pw, reduction="none"
                ),
                M,
            )

            total = (
                self.union_weight * l_union
                + self.tumor_weight * l_tumor
                + self.cond_masked_weight * l_cond_masked
                + self.sdf_weight * l_sdf
                + self.edge_weight * l_edge
            )
            return {
                "total": total,
                "union": l_union,
                "tumor": l_tumor,
                "cond_masked": l_cond_masked,
                "sdf": l_sdf,
                "edge": l_edge,
            }

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: torch.Tensor,
        s_gt: torch.Tensor,
        y_edge: torch.Tensor,
        valid_z: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.compute_components(outputs, targets, s_gt, y_edge, valid_z)["total"]


def build_prac_loss_from_config(config: dict[str, Any]) -> nn.Module:
    """Instantiate the configured PRAC-2.5D loss module."""
    loss_cfg = config.get("loss", {})
    loss_type = str(loss_cfg.get("type", "flat_3class")).lower()

    eps = float(loss_cfg.get("epsilon", 1.0))
    alpha = float(loss_cfg.get("tversky_alpha", 0.3))
    beta = float(loss_cfg.get("tversky_beta", 0.7))
    gamma = float(loss_cfg.get("tversky_gamma", 1.33))

    if loss_type == "flat_3class":
        fw = loss_cfg.get("flat_weights", {})
        return Flat3ClassLoss(
            ce_weight=float(fw.get("ce", 0.95)),
            pancreas_dice_weight=float(fw.get("pancreas_dice", 0.50)),
            tumor_tversky_weight=float(fw.get("tumor_focal_tversky", 1.05)),
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            eps=eps,
        )
    if loss_type == "hierarchical_5term":
        hw = loss_cfg.get("hierarchical_weights", {})
        return HierarchicalSDFLoss(
            union_weight=float(hw.get("union", 1.0)),
            tumor_weight=float(hw.get("tumor", 1.5)),
            cond_masked_weight=float(hw.get("cond_masked", 1.0)),
            sdf_weight=float(hw.get("sdf", 0.4)),
            edge_weight=float(hw.get("edge", 0.3)),
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            eps=eps,
            sdf_smooth_l1_beta=float(loss_cfg.get("sdf_smooth_l1_beta", 0.2)),
        )
    if loss_type == "stage1_union":
        return Stage1UnionLoss(
            dice_weight=float(loss_cfg.get("dice_weight", 0.5)),
            bce_weight=float(loss_cfg.get("bce_weight", 0.5)),
            eps=eps,
        )
    raise ValueError(
        f"Unsupported PRAC loss type '{loss_type}'. "
        "Expected 'flat_3class', 'hierarchical_5term', or 'stage1_union'."
    )
