"""Stage-1 2D ResNet18-U-Net Coarse Pancreas Localizer for PRAC-2.5D v3.2.6.

Implements Section 4.1 of the PRAC-2.5D v3.2.6 Master Plan:
    - ImageNet-pretrained ResNet18 encoder tapping e0..e4
    - 5-stage GroupNorm(8) + ReLU decoder D4 -> D0 with bilinear 2x upsampling
    - 1-channel coarse Organ-Union logit output (B, 1, 256, 256)
"""

from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def prepare_stage1_input_tensor(
    ct_windows: torch.Tensor,
    target_size: tuple[int, int] = (256, 256),
) -> torch.Tensor:
    """Resize [W1, W2, W3] slices to (256, 256) and apply ImageNet normalization.

    Args:
        ct_windows: Tensor of shape ``(B, 3, H, W)`` in ``[0.0, 1.0]``.
        target_size: Spatial input size for ResNet18 (default ``(256, 256)``).
    """
    if ct_windows.ndim != 4 or ct_windows.shape[1] != 3:
        raise ValueError(
            f"Expected (B, 3, H, W) tensor, got {tuple(ct_windows.shape)}."
        )
    x = ct_windows.float()
    if x.shape[-2:] != tuple(target_size):
        x = F.interpolate(
            x, size=tuple(target_size), mode="bilinear", align_corners=False
        )
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


class Stage1DecBlock(nn.Module):
    """[Conv3x3(pad=1, bias=False) -> GroupNorm(8) -> ReLU] x 2."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        if out_ch % groups != 0:
            raise ValueError(
                f"out_ch ({out_ch}) must be divisible by groups ({groups})."
            )
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Stage1ResNet18UNet(nn.Module):
    """2D ResNet18-U-Net predicting coarse 1-channel pancreas Organ-Union logits."""

    def __init__(self, pretrained: bool = True, groups: int = 8) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        # Keep exact encoder layers (no unused avgpool / fc head)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        # 5-stage decoder D4 -> D0
        self.dec4 = Stage1DecBlock(512 + 256, 256, groups=groups)
        self.dec3 = Stage1DecBlock(256 + 128, 128, groups=groups)
        self.dec2 = Stage1DecBlock(128 + 64, 64, groups=groups)
        self.dec1 = Stage1DecBlock(64 + 64, 32, groups=groups)
        self.dec0 = Stage1DecBlock(32, 32, groups=groups)
        self.out_conv = nn.Conv2d(32, 1, kernel_size=1)

    def encoder_parameters(self) -> Iterator[nn.Parameter]:
        for mod in (
            self.conv1,
            self.bn1,
            self.layer1,
            self.layer2,
            self.layer3,
            self.layer4,
        ):
            yield from mod.parameters()

    def decoder_parameters(self) -> Iterator[nn.Parameter]:
        for mod in (
            self.dec4,
            self.dec3,
            self.dec2,
            self.dec1,
            self.dec0,
            self.out_conv,
        ):
            yield from mod.parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on ImageNet-normalized ``(B, 3, 256, 256)`` input."""
        e0 = self.relu(self.bn1(self.conv1(x)))  # (B, 64, 128, 128)
        e1 = self.layer1(self.maxpool(e0))        # (B, 64, 64, 64)
        e2 = self.layer2(e1)                      # (B, 128, 32, 32)
        e3 = self.layer3(e2)                      # (B, 256, 16, 16)
        e4 = self.layer4(e3)                      # (B, 512, 8, 8)

        up4 = F.interpolate(
            e4, size=e3.shape[-2:], mode="bilinear", align_corners=False
        )
        d4 = self.dec4(torch.cat([up4, e3], dim=1))

        up3 = F.interpolate(
            d4, size=e2.shape[-2:], mode="bilinear", align_corners=False
        )
        d3 = self.dec3(torch.cat([up3, e2], dim=1))

        up2 = F.interpolate(
            d3, size=e1.shape[-2:], mode="bilinear", align_corners=False
        )
        d2 = self.dec2(torch.cat([up2, e1], dim=1))

        up1 = F.interpolate(
            d2, size=e0.shape[-2:], mode="bilinear", align_corners=False
        )
        d1 = self.dec1(torch.cat([up1, e0], dim=1))

        up0 = F.interpolate(
            d1, scale_factor=2.0, mode="bilinear", align_corners=False
        )
        d0 = self.dec0(up0)
        return self.out_conv(d0)


def build_stage1_model_from_config(config: dict[str, Any]) -> Stage1ResNet18UNet:
    """Instantiate ``Stage1ResNet18UNet`` from YAML config."""
    model_cfg = config.get("model", {})
    return Stage1ResNet18UNet(
        pretrained=bool(model_cfg.get("pretrained", True)),
        groups=int(model_cfg.get("groups", 8)),
    )
