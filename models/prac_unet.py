"""Configurable 5-level Stage-2 2.5D U-Net for PRAC-2.5D v3.2.6.

One shared architecture supporting all seven Stage-2 experimental variants
(M0_hard, M0_avg, M0_avgH, M1, M2, M3, M4) exclusively via configuration flags:
    - downsample_type: "maxpool" | "avgpool" | "ipd"
    - use_haar_skip: bool (HaarDWTSkipGate on S1-S3)
    - use_sabzc: bool (SABZC at L4 & L5)
    - head_type: "flat_3class" | "hierarchical_sdf"
    - use_delta_hu_bypass: bool (4th input channel + Cond(33->1) bypass in M4)
"""

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.prac_blocks import (
    HaarDWTSkipGate,
    ResConvBlock,
    SABZC,
    SDFFiLM,
    build_downsample,
)


@dataclass
class PRAC25DConfig:
    """Configuration for the configurable Stage-2 PRAC-2.5D U-Net."""

    in_channels: int = 3
    encoder_channels: tuple[int, int, int, int] = (32, 64, 128, 192)
    bottleneck_channels: int = 256
    groups: int = 8
    downsample_type: str = "ipd"
    use_haar_skip: bool = True
    use_sabzc: bool = True
    sabzc_num_heads: int = 4
    sabzc_dropout: float = 0.1
    sabzc_num_freqs: int = 8
    head_type: str = "hierarchical_sdf"
    num_classes: int = 3
    use_delta_hu_bypass: bool = True
    sdf_film_hidden_channels: int = 16
    sdf_film_groups: int = 4

    def __post_init__(self) -> None:
        self.encoder_channels = tuple(int(c) for c in self.encoder_channels)
        if len(self.encoder_channels) != 4:
            raise ValueError(
                f"encoder_channels must have length 4, got {self.encoder_channels}."
            )
        self.downsample_type = str(self.downsample_type).lower()
        if self.downsample_type not in {"maxpool", "avgpool", "ipd"}:
            raise ValueError(
                f"Unsupported downsample_type '{self.downsample_type}'."
            )
        self.head_type = str(self.head_type).lower()
        if self.head_type not in {"flat_3class", "hierarchical_sdf"}:
            raise ValueError(f"Unsupported head_type '{self.head_type}'.")
        if self.use_delta_hu_bypass:
            if self.head_type != "hierarchical_sdf":
                raise ValueError(
                    "use_delta_hu_bypass=True requires head_type='hierarchical_sdf' (M4 only)."
                )
            if self.in_channels != 4:
                raise ValueError(
                    f"use_delta_hu_bypass=True requires in_channels=4 (M4 only), got {self.in_channels}."
                )
        elif self.in_channels != 3:
            raise ValueError(
                f"Expected in_channels=3 when use_delta_hu_bypass=False, got {self.in_channels}."
            )


class _EncoderStage(nn.Module):
    """2x ResConvBlock followed by configurable 2x spatial downsampling."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        groups: int,
        downsample_type: str,
    ) -> None:
        super().__init__()
        self.conv1 = ResConvBlock(in_ch, out_ch, groups=groups)
        self.conv2 = ResConvBlock(out_ch, out_ch, groups=groups)
        self.down = build_downsample(downsample_type, out_ch)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.conv2(self.conv1(x))
        down = self.down(skip)
        return skip, down


class _DecoderStage(nn.Module):
    """Bilinear 2x upsample + Conv1x1 projection + skip concat + 2x ResConvBlock."""

    def __init__(
        self,
        in_ch: int,
        skip_ch: int,
        out_ch: int,
        groups: int,
    ) -> None:
        super().__init__()
        self.up_proj = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.conv1 = ResConvBlock(out_ch + skip_ch, out_ch, groups=groups)
        self.conv2 = ResConvBlock(out_ch, out_ch, groups=groups)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(
            x, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        up = self.up_proj(up)
        cat = torch.cat([up, skip], dim=1)
        return self.conv2(self.conv1(cat))


class PRAC25DUNet(nn.Module):
    """Configurable 5-level 2.5D U-Net implementing M0_hard through M4."""

    def __init__(self, config: PRAC25DConfig) -> None:
        super().__init__()
        self.config = config
        c1, c2, c3, c4 = config.encoder_channels
        c5 = int(config.bottleneck_channels)
        g = int(config.groups)

        # Encoder levels L1 -> L4
        self.enc1 = _EncoderStage(config.in_channels, c1, g, config.downsample_type)
        self.enc2 = _EncoderStage(c1, c2, g, config.downsample_type)
        self.enc3 = _EncoderStage(c2, c3, g, config.downsample_type)
        self.enc4 = _EncoderStage(c3, c4, g, config.downsample_type)

        # Bottleneck L5 (2x ResConvBlock)
        self.bottleneck = nn.Sequential(
            ResConvBlock(c4, c5, groups=g),
            ResConvBlock(c5, c5, groups=g),
        )

        # Optional Haar DWT skip gates on S1-S3 (M0_avgH, M1-M4)
        self.haar_gates: Optional[nn.ModuleList]
        if config.use_haar_skip:
            self.haar_gates = nn.ModuleList(
                [HaarDWTSkipGate(c1), HaarDWTSkipGate(c2), HaarDWTSkipGate(c3)]
            )
        else:
            self.haar_gates = None

        # Optional Spacing-Aware Bidirectional Z-Context on L4 & L5 (M2-M4)
        self.sabzc_l4: Optional[SABZC]
        self.sabzc_l5: Optional[SABZC]
        if config.use_sabzc:
            self.sabzc_l4 = SABZC(
                c4,
                num_heads=config.sabzc_num_heads,
                dropout=config.sabzc_dropout,
                num_freqs=config.sabzc_num_freqs,
            )
            self.sabzc_l5 = SABZC(
                c5,
                num_heads=config.sabzc_num_heads,
                dropout=config.sabzc_dropout,
                num_freqs=config.sabzc_num_freqs,
            )
        else:
            self.sabzc_l4 = None
            self.sabzc_l5 = None

        # Decoder levels L4 -> L1
        self.dec4 = _DecoderStage(c5, c4, c4, g)
        self.dec3 = _DecoderStage(c4, c3, c3, g)
        self.dec2 = _DecoderStage(c3, c2, c2, g)
        self.dec1 = _DecoderStage(c2, c1, c1, g)

        # Output heads: flat 3-class (M0_hard-M2) or hierarchical SDF-FiLM (M3-M4)
        if config.head_type == "flat_3class":
            self.flat_head = nn.Conv2d(c1, config.num_classes, kernel_size=1)
        else:
            self.union_head = nn.Conv2d(c1, 1, kernel_size=1)
            self.sdf_head = nn.Conv2d(c1, 1, kernel_size=1)
            self.sdf_film = SDFFiLM(
                feat_channels=c1,
                hidden_channels=config.sdf_film_hidden_channels,
                groups=config.sdf_film_groups,
            )
            cond_in_ch = c1 + 1 if config.use_delta_hu_bypass else c1
            self.cond_head = nn.Conv2d(cond_in_ch, 1, kernel_size=1)
            self.edge_head = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        dz: Optional[torch.Tensor] = None,
        valid_z: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Run forward pass over a 16-slice slab ``(B, Z, C_in, H, W)``."""
        if x.ndim != 5:
            raise ValueError(
                f"Expected 5D slab input (B, Z, C, H, W), got shape {tuple(x.shape)}."
            )
        B, Z, C_in, H, W = x.shape
        if C_in != self.config.in_channels:
            raise ValueError(
                f"Expected {self.config.in_channels} input channels, got {C_in}."
            )

        delta_hu_flat: Optional[torch.Tensor] = None
        if self.config.use_delta_hu_bypass:
            delta_hu_flat = x[:, :, 3:4, :, :].reshape(B * Z, 1, H, W)

        x_flat = x.reshape(B * Z, C_in, H, W)

        s1, d1 = self.enc1(x_flat)
        s2, d2 = self.enc2(d1)
        s3, d3 = self.enc3(d2)
        s4, d4 = self.enc4(d3)
        x5 = self.bottleneck(d4)

        if self.haar_gates is not None:
            s1 = self.haar_gates[0](s1)
            s2 = self.haar_gates[1](s2)
            s3 = self.haar_gates[2](s3)

        if self.sabzc_l4 is not None and self.sabzc_l5 is not None:
            if dz is None or valid_z is None:
                raise ValueError(
                    "dz and valid_z are required when use_sabzc=True."
                )
            s4 = self.sabzc_l4(s4, dz, valid_z)
            x5 = self.sabzc_l5(x5, dz, valid_z)

        x_dec = self.dec4(x5, s4)
        x_dec = self.dec3(x_dec, s3)
        x_dec = self.dec2(x_dec, s2)
        f_dec = self.dec1(x_dec, s1)

        if self.config.head_type == "flat_3class":
            logits = self.flat_head(f_dec).reshape(
                B, Z, self.config.num_classes, H, W
            )
            return {"logits": logits}

        logit_union = self.union_head(f_dec)
        p_union = torch.sigmoid(logit_union)
        s_hat = torch.tanh(self.sdf_head(f_dec))
        f_cond = self.sdf_film(f_dec, s_hat)

        if self.config.use_delta_hu_bypass:
            assert delta_hu_flat is not None
            cond_in = torch.cat([f_cond, delta_hu_flat], dim=1)
        else:
            cond_in = f_cond

        logit_cond = self.cond_head(cond_in)
        p_cond = torch.sigmoid(logit_cond)
        p_tumor = p_union * p_cond
        p_parenchyma = p_union * (1.0 - p_cond)
        logit_edge = self.edge_head(f_cond)

        return {
            "logit_union": logit_union.reshape(B, Z, 1, H, W),
            "p_union": p_union.reshape(B, Z, 1, H, W),
            "S_hat": s_hat.reshape(B, Z, 1, H, W),
            "logit_cond": logit_cond.reshape(B, Z, 1, H, W),
            "p_cond": p_cond.reshape(B, Z, 1, H, W),
            "p_tumor": p_tumor.reshape(B, Z, 1, H, W),
            "p_parenchyma": p_parenchyma.reshape(B, Z, 1, H, W),
            "logit_edge": logit_edge.reshape(B, Z, 1, H, W),
        }


def build_stage2_model_from_config(config: dict[str, Any]) -> PRAC25DUNet:
    """Instantiate ``PRAC25DUNet`` from a loaded YAML experiment config dictionary."""
    model_cfg = config.get("model", {})
    prac_cfg = PRAC25DConfig(
        in_channels=int(model_cfg.get("in_channels", 3)),
        encoder_channels=tuple(
            int(c) for c in model_cfg.get("encoder_channels", [32, 64, 128, 192])
        ),
        bottleneck_channels=int(model_cfg.get("bottleneck_channels", 256)),
        groups=int(model_cfg.get("groups", 8)),
        downsample_type=str(model_cfg.get("downsample_type", "ipd")),
        use_haar_skip=bool(model_cfg.get("use_haar_skip", True)),
        use_sabzc=bool(model_cfg.get("use_sabzc", True)),
        sabzc_num_heads=int(model_cfg.get("sabzc_num_heads", 4)),
        sabzc_dropout=float(model_cfg.get("sabzc_dropout", 0.1)),
        sabzc_num_freqs=int(model_cfg.get("sabzc_num_freqs", 8)),
        head_type=str(model_cfg.get("head_type", "hierarchical_sdf")),
        num_classes=int(model_cfg.get("num_classes", 3)),
        use_delta_hu_bypass=bool(model_cfg.get("use_delta_hu_bypass", False)),
        sdf_film_hidden_channels=int(model_cfg.get("sdf_film_hidden_channels", 16)),
        sdf_film_groups=int(model_cfg.get("sdf_film_groups", 4)),
    )
    return PRAC25DUNet(prac_cfg)
