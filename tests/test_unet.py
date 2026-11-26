"""Verification tests for the standard 2D U-Net architecture."""

import unittest

import torch

from models import DoubleConv, UNet


class TestUNet(unittest.TestCase):
    """Tests for the conventional 2D U-Net baseline."""

    def setUp(self) -> None:
        self.device = torch.device("cpu")
        self.model = UNet(in_channels=1, num_classes=3, base_channels=32).to(
            self.device
        )
        self.model.eval()

    def test_standard_image_size(self) -> None:
        """Verify forward pass on standard 256x256 grayscale CT input."""
        x = torch.randn(2, 1, 256, 256, device=self.device)
        with torch.no_grad():
            out = self.model(x)

        self.assertEqual(out.shape, (2, 3, 256, 256))
        self.assertEqual(out.shape[1], 3)
        self.assertTrue(torch.isfinite(out).all().item())

    def test_odd_image_dimensions(self) -> None:
        """Verify skip-connection alignment on odd spatial dimensions (255x257)."""
        x = torch.randn(1, 1, 255, 257, device=self.device)
        with torch.no_grad():
            out = self.model(x)

        self.assertEqual(out.shape, (1, 3, 255, 257))
        self.assertEqual(out.shape[1], 3)
        self.assertTrue(torch.isfinite(out).all().item())

    def test_double_conv_preserves_spatial_dims(self) -> None:
        """Verify DoubleConv preserves H and W with padding=1."""
        block = DoubleConv(in_channels=1, out_channels=32).to(self.device)
        block.eval()
        x = torch.randn(2, 1, 65, 67, device=self.device)
        with torch.no_grad():
            out = block(x)

        self.assertEqual(out.shape, (2, 32, 65, 67))
        self.assertTrue(torch.isfinite(out).all().item())

    def test_configurable_parameters(self) -> None:
        """Verify custom in_channels, num_classes, and base_channels."""
        custom_model = UNet(in_channels=2, num_classes=4, base_channels=16).to(
            self.device
        )
        custom_model.eval()
        x = torch.randn(1, 2, 128, 128, device=self.device)
        with torch.no_grad():
            out = custom_model(x)

        self.assertEqual(out.shape, (1, 4, 128, 128))
        self.assertTrue(torch.isfinite(out).all().item())


def count_trainable_parameters(model: torch.nn.Module) -> int:
    """Return the total number of trainable parameters in ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = UNet(in_channels=1, num_classes=3, base_channels=32)
    print(f"Trainable parameters: {count_trainable_parameters(model):,}")
    unittest.main()
