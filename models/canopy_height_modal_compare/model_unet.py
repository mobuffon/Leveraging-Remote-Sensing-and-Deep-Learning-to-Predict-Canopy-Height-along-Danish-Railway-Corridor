"""Lightweight U-Net for canopy-height regression (no dropout in conv blocks).

For training with dropout, use ``model_unet_dropout.LightUNetDropout``; checkpoints
are not interchangeable. ``band_focus_utils.load_model_from_checkpoint`` picks the
right class from the payload or state_dict.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3):
        super().__init__()
        p = k // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, k, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DownBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_c, out_c, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    def __init__(self, in_c: int, skip_c: int, out_c: int, k: int = 3):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = ConvBlock(in_c + skip_c, out_c, k)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class LightUNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        base_filters: int = 16,
        depth: int = 4,
        kernel_size: int = 3,
    ):
        super().__init__()
        ch = [min(base_filters * (2**i), 256) for i in range(depth + 1)]

        self.enc0 = ConvBlock(in_channels, ch[0], kernel_size)
        self.downs = nn.ModuleList(
            [DownBlock(ch[i], ch[i + 1], kernel_size) for i in range(depth)]
        )
        self.ups = nn.ModuleList(
            [
                UpBlock(ch[depth - i], ch[depth - i - 1], ch[depth - i - 1], kernel_size)
                for i in range(depth)
            ]
        )
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.enc0(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))

        d = skips[-1]
        for i, up in enumerate(self.ups):
            d = up(d, skips[-(i + 2)])

        return F.relu(self.head(d))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def model_summary(model: LightUNet) -> str:
    """Human-readable summary string for display in notebooks."""
    total, trainable = count_parameters(model)
    in_ch = int(model.enc0.net[0].in_channels)
    lines = [
        f"LightUNet  in_channels={in_ch}",
        f"  total params:     {total:>10,}",
        f"  trainable params: {trainable:>10,}",
        "",
        "  Block breakdown:",
    ]
    for name, module in model.named_children():
        n = sum(p.numel() for p in module.parameters())
        lines.append(f"    {name:12s}  {n:>10,} params")
    return "\n".join(lines)
