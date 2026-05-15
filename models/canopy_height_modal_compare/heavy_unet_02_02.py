"""Heavy U-Net — same API as ``mokr_playground/02_02_HeavyUNnet_Implementation.py``.

File ``heavy_unet_02_02.py``: valid import name (``02_02_*.py`` is not importable as a package module).
When tile tensors already match the label grid (``data_pipeline``), use ``upsample_factor=1``.

For training with dropout, use ``heavy_unet_02_02_dropout.HeavyUNetDropout``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResConvBlock(nn.Module):
    """Conv-BN-ReLU × 3 with residual projection (1×1 conv when channels differ)."""

    def __init__(self, in_c: int, out_c: int, k: int = 3) -> None:
        super().__init__()
        p = k // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, k, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, k, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.residual = nn.Conv2d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.residual(x))


class AttentionGate(nn.Module):
    """Soft attention gate (Oktay et al. 2018).

    Reweights skip-connection features x using gating signal g from the decoder.
    inter_channels = x_c // 2.
    """

    def __init__(self, x_c: int, g_c: int) -> None:
        super().__init__()
        inter = x_c // 2
        self.W_x = nn.Sequential(
            nn.Conv2d(x_c, inter, 1, bias=False),
            nn.BatchNorm2d(inter),
        )
        self.W_g = nn.Sequential(
            nn.Conv2d(g_c, inter, 1, bias=False),
            nn.BatchNorm2d(inter),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return x * self.psi(self.relu(self.W_x(x) + self.W_g(g)))


class DownBlock(nn.Module):
    """MaxPool → ResConvBlock."""

    def __init__(self, in_c: int, out_c: int, k: int = 3) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ResConvBlock(in_c, out_c, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    """Upsample → attention-gate skip → cat → ResConvBlock."""

    def __init__(self, in_c: int, skip_c: int, out_c: int, k: int = 3) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.attn = AttentionGate(x_c=skip_c, g_c=in_c)
        self.conv = ResConvBlock(in_c + skip_c, out_c, k)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, skip.shape[-2:], mode="bilinear", align_corners=False)
        skip = self.attn(skip, x)
        return self.conv(torch.cat([x, skip], dim=1))


class SRBlock(nn.Module):
    """Upsample ×2 (no skip) for super-resolution stages."""

    def __init__(self, in_c: int, out_c: int, k: int = 3) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = ResConvBlock(in_c, out_c, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.up(x))


@dataclass
class HeavyUNetConfig:
    in_channels: int = 10
    base_filters: int = 32
    depth: int = 4
    kernel_size: int = 3


class HeavyUNet(nn.Module):
    """
    Heavy UNet with residual conv blocks (3×), bottleneck, and attention-gated skips.

    Args:
        cfg: HeavyUNetConfig.
        upsample_factor: 1 (10 m), 2 (5 m), or 4 (2.5 m) style SR tail; use ``1`` when
            inputs already match the label resolution.
    """

    def __init__(self, cfg: HeavyUNetConfig, upsample_factor: int = 1) -> None:
        super().__init__()
        k = cfg.kernel_size
        f = cfg.base_filters
        d = cfg.depth

        ch = [f * (2**i) for i in range(d + 1)]
        bn_c = ch[-1] * 2

        self.enc0 = ResConvBlock(cfg.in_channels, ch[0], k)
        self.downs = nn.ModuleList([DownBlock(ch[i], ch[i + 1], k) for i in range(d)])
        self.bottleneck = ResConvBlock(ch[-1], bn_c, k)

        self.ups = nn.ModuleList()
        in_c = bn_c
        for i in range(d + 1):
            skip_c = ch[d - i]
            out_c = skip_c
            self.ups.append(UpBlock(in_c, skip_c, out_c, k))
            in_c = out_c

        self.sr = nn.ModuleList()
        sr_c = ch[0]
        for _ in range({1: 0, 2: 1, 4: 2}[upsample_factor]):
            sr_out = max(sr_c // 2, 16)
            self.sr.append(SRBlock(sr_c, sr_out, k))
            sr_c = sr_out

        self.head = nn.Conv2d(sr_c, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.enc0(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))

        d = self.bottleneck(skips[-1])

        for i, up in enumerate(self.ups):
            d = up(d, skips[-(i + 1)])

        for blk in self.sr:
            d = blk(d)

        return F.relu(self.head(d))


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def heavy_model_summary(model: HeavyUNet) -> str:
    """Human-readable param summary (cf. ``model_unet.model_summary``)."""
    total, trainable = count_parameters(model)
    in_ch = int(model.enc0.net[0].in_channels)
    lines = [
        f"HeavyUNet (02_02)  in_channels={in_ch}",
        f"  total params:     {total:>10,}",
        f"  trainable params: {trainable:>10,}",
        "",
        "  Block breakdown:",
    ]
    for name, module in model.named_children():
        n = sum(p.numel() for p in module.parameters())
        lines.append(f"    {name:12s}  {n:>10,} params")
    return "\n".join(lines)
