"""Reusable Stage-2 building blocks for PRAC-2.5D v3.2.6.

Implements the exact architectural modules specified in Section 5 of the
PRAC-2.5D v3.2.6 Master Plan:
    - ResConvBlock
    - IPDDownsample (Learnable Subpixel Aggregation, Epoch-0 AvgPool identity)
    - HaarDWTSkipGate (Orthogonal 2x2 Haar DWT gate, Epoch-0 exact identity)
    - SABZC (Spacing-Aware Bidirectional Z-Context for L4 & L5)
    - SDFFiLM (Signed Distance Field FiLM conditioning for M3 & M4)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResConvBlock(nn.Module):
    """Two 3x3 Conv + GroupNorm + SiLU layers with residual projection."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        if out_ch % groups != 0:
            raise ValueError(
                f"out_ch ({out_ch}) must be divisible by groups ({groups})."
            )
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.proj = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.GroupNorm(groups, out_ch),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(
            self.gn2(self.conv2(self.act(self.gn1(self.conv1(x))))) + self.proj(x)
        )


class IPDDownsample(nn.Module):
    """Learnable Subpixel Aggregation downsampling initialized to exact AvgPool2d(2).

    Applies ``PixelUnshuffle(2)`` (C -> 4C) followed by a bias-free grouped 1x1
    convolution (4C -> C, groups=C) initialized to 0.25.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = int(channels)
        self.unshuffle = nn.PixelUnshuffle(2)
        self.conv = nn.Conv2d(
            4 * self.channels,
            self.channels,
            kernel_size=1,
            groups=self.channels,
            bias=False,
        )
        nn.init.constant_(self.conv.weight, 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.unshuffle(x))


def build_downsample(mode: str, channels: int) -> nn.Module:
    """Build a 2x spatial downsampling module from configuration mode."""
    normalized = str(mode).lower()
    if normalized == "maxpool":
        return nn.MaxPool2d(kernel_size=2, stride=2)
    if normalized == "avgpool":
        return nn.AvgPool2d(kernel_size=2, stride=2)
    if normalized == "ipd":
        return IPDDownsample(channels)
    raise ValueError(
        f"Unsupported downsample_type '{mode}'. Expected 'maxpool', 'avgpool', or 'ipd'."
    )


class HaarDWTSkipGate(nn.Module):
    """Exact-identity initialized 2x2 orthogonal Haar DWT high-frequency skip gate.

    Decomposes each skip channel into LL(C) and high-frequency H_cat(3C),
    computes ``scale = 2 * sigmoid(g_raw) in (0, 2)`` from H_cat with the final
    1x1 conv zero-initialized (so ``scale = 1.0`` and ``S_out == S`` at Epoch 0),
    and reconstructs via exact inverse Haar DWT.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = int(channels)

        ll = [[0.5, 0.5], [0.5, 0.5]]
        lh = [[0.5, 0.5], [-0.5, -0.5]]
        hl = [[0.5, -0.5], [0.5, -0.5]]
        hh = [[0.5, -0.5], [-0.5, 0.5]]
        base_bank = torch.tensor([ll, lh, hl, hh], dtype=torch.float32).unsqueeze(1)
        haar_bank = base_bank.repeat(self.channels, 1, 1, 1)
        self.register_buffer("haar_bank", haar_bank)

        hf_ch = 3 * self.channels
        mid_ch = max(1, hf_ch // 4)
        self.gate = nn.Sequential(
            nn.Conv2d(hf_ch, mid_ch, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, hf_ch, kernel_size=1),
        )
        nn.init.zeros_(self.gate[2].weight)
        nn.init.zeros_(self.gate[2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        if h % 2 != 0 or w % 2 != 0:
            raise ValueError(
                f"HaarDWTSkipGate requires even spatial dimensions, got {(h, w)}."
            )
        bank = self.haar_bank.to(device=x.device, dtype=x.dtype)
        coeffs = F.conv2d(x, bank, stride=2, groups=c)
        coeffs_4 = coeffs.reshape(n, c, 4, h // 2, w // 2)

        ll = coeffs_4[:, :, 0, :, :]
        h_cat = coeffs_4[:, :, 1:, :, :].reshape(n, 3 * c, h // 2, w // 2)

        scale = 2.0 * torch.sigmoid(self.gate(h_cat))
        h_gated = (h_cat * scale).reshape(n, c, 3, h // 2, w // 2)

        recombined = torch.cat([ll.unsqueeze(2), h_gated], dim=2).reshape(
            n, 4 * c, h // 2, w // 2
        )
        return F.conv_transpose2d(recombined, bank, stride=2, groups=c)


class SABZC(nn.Module):
    """Spacing-Aware Bidirectional Z-Context (L4: C=192, H=W=24; L5: C=256, H=W=12)."""

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        num_freqs: int = 8,
    ) -> None:
        super().__init__()
        freqs = torch.logspace(math.log10(2.0), math.log10(64.0), num_freqs)
        self.register_buffer("freqs", freqs)
        self.pe_mlp = nn.Sequential(
            nn.Linear(2 * num_freqs, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )
        self.norm1 = nn.LayerNorm(channels)
        self.in_proj = nn.Linear(channels, 2 * channels)
        self.dwconv = nn.Conv1d(
            channels, channels, kernel_size=3, padding=1, groups=channels
        )
        self.out_proj = nn.Linear(channels, channels)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout, batch_first=True
        )
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, 2 * channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * channels, channels),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: torch.Tensor, dz: torch.Tensor, valid_z: torch.Tensor
    ) -> torch.Tensor:
        # x: (B*Z, C, H, W), dz: (B, 1) float mm, valid_z: (B, Z) bool (True=real slice)
        valid_z = valid_z.bool()
        if dz.ndim == 1:
            dz = dz.unsqueeze(-1)

        B, Z = valid_z.shape
        _, C, H, W = x.shape
        N_sp = H * W
        t = x.reshape(B, Z, C, N_sp).permute(0, 3, 1, 2).reshape(B * N_sp, Z, C)

        idx = torch.arange(Z, device=x.device, dtype=x.dtype) - (Z - 1) / 2.0
        z_pos = idx.unsqueeze(0) * dz.to(device=x.device, dtype=x.dtype)
        angles = z_pos.unsqueeze(-1) * (
            2.0 * math.pi / self.freqs.to(device=x.device, dtype=x.dtype)
        )
        pe = self.pe_mlp(torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1))
        t = t + pe.repeat_interleave(N_sp, dim=0)

        vm = valid_z.repeat_interleave(N_sp, dim=0).unsqueeze(-1).to(t.dtype)
        u, v = self.in_proj(self.norm1(t)).chunk(2, dim=-1)
        u = self.dwconv((u * vm).transpose(1, 2)).transpose(1, 2)
        t = t + self.drop1(self.out_proj(u * F.silu(v)))

        kpm = (~valid_z).repeat_interleave(N_sp, dim=0)
        h2 = self.norm2(t)
        attn_out, _ = self.attn(h2, h2, h2, key_padding_mask=kpm, need_weights=False)
        t = t + self.drop2(attn_out)
        t = (t + self.ffn(self.norm3(t))) * vm
        return t.reshape(B, N_sp, Z, C).permute(0, 2, 3, 1).reshape(B * Z, C, H, W)


class SDFFiLM(nn.Module):
    """3D Signed Distance Field FiLM modulation on decoder features (M3-M4)."""

    def __init__(
        self,
        feat_channels: int = 32,
        hidden_channels: int = 16,
        groups: int = 4,
    ) -> None:
        super().__init__()
        if hidden_channels % groups != 0:
            raise ValueError(
                f"hidden_channels ({hidden_channels}) must be divisible by groups ({groups})."
            )
        self.net = nn.Sequential(
            nn.Conv2d(1, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, 2 * feat_channels, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.net[3].weight)
        nn.init.zeros_(self.net[3].bias)

    def forward(self, f_dec: torch.Tensor, s_hat: torch.Tensor) -> torch.Tensor:
        gb = self.net(s_hat)
        gamma_raw, beta = gb.chunk(2, dim=1)
        gamma = 2.0 * torch.tanh(gamma_raw / 2.0)
        return (1.0 + gamma) * f_dec + beta
