"""Standard 2D U-Net architecture for medical image segmentation.

Implements the conventional encoder-decoder U-Net with skip connections
(Ronneberger et al., 2015) using padding=1 convolutions so output spatial
dimensions match input spatial dimensions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive 3x3 convolutions each followed by a ReLU activation.

    Uses ``padding=1`` so the spatial height and width remain unchanged
    within the block.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Initialize the DoubleConv block.

        Args:
            in_channels: Number of channels in the input feature map.
            out_channels: Number of channels produced by the block.
        """
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply two 3x3 Conv + ReLU layers to ``x``."""
        return self.block(x)


class UNet(nn.Module):
    """Conventional 2D U-Net for pixel-wise semantic segmentation.

    Architecture:
        - 4 encoder stages (DoubleConv + 2x2 MaxPool)
        - 1 bottleneck stage (DoubleConv at 16 * base_channels)
        - 4 decoder stages (2x2 ConvTranspose2d + skip concatenation + DoubleConv)
        - 1x1 output convolution returning raw class logits (no Softmax/Sigmoid)
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 3,
        base_channels: int = 32,
    ) -> None:
        """Initialize the 2D U-Net model.

        Args:
            in_channels: Number of input image channels (default: 1 for CT).
            num_classes: Number of segmentation classes (default: 3:
                background, pancreas, pancreatic mass).
            base_channels: Feature map width of the first encoder stage
                (default: 32). Subsequent stages double up to 16 * base_channels.
        """
        super().__init__()
        if in_channels <= 0 or num_classes <= 0 or base_channels <= 0:
            raise ValueError(
                "in_channels, num_classes, and base_channels must be positive integers."
            )

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        # Shared 2x2 max-pooling layer used after each encoder stage
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder (contracting path)
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)

        # Bottleneck
        self.bottleneck = DoubleConv(c4, c5)

        # Decoder (expanding path)
        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c5, c4)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c4, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c3, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c2, c1)

        # Final 1x1 convolution mapping features to raw class logits
        self.out_conv = nn.Conv2d(c1, num_classes, kernel_size=1)

    @staticmethod
    def _align_and_concat(upsampled: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Pad ``upsampled`` to match ``skip`` spatial size and concatenate channels.

        When input height or width is odd, 2x2 max-pooling floors the dimension
        so 2x2 transposed convolution produces a feature map 1 pixel smaller
        than the corresponding encoder feature map. Zero-padding restores exact
        spatial alignment before concatenation along the channel dimension.
        """
        diff_y = skip.size(2) - upsampled.size(2)
        diff_x = skip.size(3) - upsampled.size(3)

        if diff_y != 0 or diff_x != 0:
            upsampled = F.pad(
                upsampled,
                [
                    diff_x // 2,
                    diff_x - diff_x // 2,
                    diff_y // 2,
                    diff_y - diff_y // 2,
                ],
            )

        return torch.cat([skip, upsampled], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the forward pass of the 2D U-Net.

        Args:
            x: Input tensor of shape ``(batch_size, in_channels, height, width)``.

        Returns:
            Raw segmentation logits of shape
            ``(batch_size, num_classes, height, width)``.
        """
        # Encoder path: save outputs before pooling for skip connections
        skip1 = self.enc1(x)
        skip2 = self.enc2(self.pool(skip1))
        skip3 = self.enc3(self.pool(skip2))
        skip4 = self.enc4(self.pool(skip3))

        # Bottleneck at lowest spatial resolution
        x = self.bottleneck(self.pool(skip4))

        # Decoder path: upsample, align & concatenate skip features, refine
        x = self.dec4(self._align_and_concat(self.up4(x), skip4))
        x = self.dec3(self._align_and_concat(self.up3(x), skip3))
        x = self.dec2(self._align_and_concat(self.up2(x), skip2))
        x = self.dec1(self._align_and_concat(self.up1(x), skip1))

        # Raw logits (Softmax/Sigmoid applied externally during loss/inference)
        return self.out_conv(x)
