"""Swin-B (S2, frozen) + HeavyUNet-style auxiliary encoder (AE + S1) → fused decoder.

Architecture
------------
- **S2 branch (frozen):** Satlas ``Sentinel2_SwinB_SI_MS`` on 9 Satlas-order bands
  returns 4 feature maps at strides ``[4, 8, 16, 32]`` with channels
  ``[128, 256, 512, 1024]`` for a 224² input.
- **Auxiliary branch (trainable):** residual CNN (`ResConvBlock`/`DownBlock` style,
  matching ``heavy_unet_02_02``) on any non-S2 modalities concatenated along
  channels (AE + S1 by default: ``10 + 2 = 12`` channels). Its stem
  downsamples 4× to align with Swin's first feature map, and three subsequent
  ``DownBlock`` stages produce the remaining 3 scales with channels
  ``[128, 256, 512, 1024]``.
- **Fusion:** per-scale ``1×1 Conv(concat[F_swin_i, F_aux_i]) → C_i`` with BN+ReLU.
- **Decoder:** progressive 2× upsample + skip connections (``MosaicSwinDecoder``),
  identical to the S2-only Swin notebook.

Input convention
----------------
The forward takes a single concatenated tensor ``x`` of shape
``(B, n_s2 + n_aux, H, W)`` where the first ``n_s2`` channels are the S2 bands
(for the frozen Swin encoder) and the remaining ``n_aux`` channels feed the
auxiliary CNN. This matches the existing training loops in
``canopy_height_modal_compare.data_pipeline`` and in ``03_swin_canopy_height.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heavy_unet_02_02 import DownBlock, ResConvBlock

SWIN_B_FEATURE_CHANNELS: tuple[int, int, int, int] = (128, 256, 512, 1024)


# ---------------------------------------------------------------------------
# Auxiliary encoder (AE + S1)
# ---------------------------------------------------------------------------


class AuxModalEncoder(nn.Module):
    """Residual CNN encoder producing 4 feature maps aligned with Swin-B.

    For a 224² input the output spatial sizes are ``(56, 28, 14, 7)`` with
    channels ``(C1, C2, C3, C4)`` (default: ``(128, 256, 512, 1024)``).

    Parameters
    ----------
    in_channels: number of auxiliary input channels (AE + S1 by default).
    feature_channels: per-scale channel counts, length 4 (match the Swin stages).
    kernel_size: conv kernel (3 default, same as HeavyUNet).
    """

    def __init__(
        self,
        in_channels: int,
        feature_channels: tuple[int, int, int, int] = SWIN_B_FEATURE_CHANNELS,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        assert len(feature_channels) == 4, "Need exactly 4 feature scales to match Swin-B."
        c1, c2, c3, c4 = feature_channels
        k = kernel_size
        p = k // 2

        stem_mid = max(c1 // 2, 32)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_mid, k, stride=2, padding=p, bias=False),
            nn.BatchNorm2d(stem_mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(stem_mid, c1, k, stride=2, padding=p, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.block1 = ResConvBlock(c1, c1, k)
        self.down1 = DownBlock(c1, c2, k)
        self.down2 = DownBlock(c2, c3, k)
        self.down3 = DownBlock(c3, c4, k)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        f1 = self.block1(x)
        f2 = self.down1(f1)
        f3 = self.down2(f2)
        f4 = self.down3(f3)
        return [f1, f2, f3, f4]


# ---------------------------------------------------------------------------
# Decoder (identical to the S2-only Swin notebook)
# ---------------------------------------------------------------------------


class MosaicSwinDecoder(nn.Module):
    """Progressive 2× upsample with skips at the three finest Swin stages.

    Same structure as the decoder defined inline in
    ``notebooks/marimo/03_swin_canopy_height.py`` — reused here so both the
    S2-only and the multi-modal notebooks share one implementation.

    ``inplace=False`` on activations avoids MPS backward errors ("view size is
    not compatible…") combined with BN+ReLU.
    """

    def __init__(
        self,
        feature_channels: tuple[int, int, int, int] = SWIN_B_FEATURE_CHANNELS,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = feature_channels
        self.dec1 = nn.Sequential(
            nn.Conv2d(c4 + c3, c3, 3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=False),
            nn.Conv2d(c3, c3, 3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=False),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(c3 + c2, c2, 3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=False),
            nn.Conv2d(c2, c2, 3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=False),
        )
        self.dec3 = nn.Sequential(
            nn.Conv2d(c2 + c1, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=False),
            nn.Conv2d(c1, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=False),
        )
        self.dec4 = nn.Sequential(
            nn.Conv2d(c1, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
        )
        self.dec5 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
        )
        self.out_conv = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        f1, f2, f3, f4 = feats
        x = f4
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = torch.cat([x, f3], dim=1).contiguous()
        x = self.dec1(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = torch.cat([x, f2], dim=1).contiguous()
        x = self.dec2(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = torch.cat([x, f1], dim=1).contiguous()
        x = self.dec3(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec4(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec5(x)
        x = self.out_conv(x)
        return F.relu(x)


class MosaicSwinCanopyModel(nn.Module):
    """Marimo ``03_swin_canopy_height.py`` — frozen encoder + ``MosaicSwinDecoder`` only.

    ``forward`` matches the notebook verbatim (no channel split, no fusion).
    """

    def __init__(
        self,
        encoder: nn.Module,
        decoder: Optional[MosaicSwinDecoder] = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder if decoder is not None else MosaicSwinDecoder()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feats = self.encoder(x)
        feats = [f.detach().contiguous() for f in feats]
        return self.decoder(feats)


# ---------------------------------------------------------------------------
# Full multi-modal model
# ---------------------------------------------------------------------------


@dataclass
class SwinMultiModalConfig:
    n_s2: int = 9
    n_aux: int = 12
    feature_channels: tuple[int, int, int, int] = SWIN_B_FEATURE_CHANNELS
    kernel_size: int = 3


class FusionBlock(nn.Module):
    """``concat(F_swin, F_aux)`` → ``1×1 conv`` → BN → ReLU, channels preserved.

    Kept as a tiny module so param counting + state_dict naming stay tidy.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=False),
        )

    def forward(self, f_swin: torch.Tensor, f_aux: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([f_swin, f_aux], dim=1).contiguous())


class SwinMultiModalCanopyModel(nn.Module):
    """Frozen Swin-B (S2) + optional aux CNN → (optional fusion) → decoder → height map.

    When ``n_aux == 0``, matches marimo ``03_swin_canopy_height.py``: Swin features feed the decoder directly.

    Parameters
    ----------
    swin_encoder: Satlas ``Sentinel2_SwinB_SI_MS`` returned by ``satlaspretrain_models``.
        Its parameters should already be ``requires_grad=False`` and it should be
        kept in ``.eval()`` mode (caller's responsibility, matching the S2-only
        notebook convention).
    cfg: :class:`SwinMultiModalConfig`. ``n_s2`` is the number of S2 channels fed
        to Swin (first ``n_s2`` channels of the input tensor); ``n_aux`` is the
        number of auxiliary channels (remaining channels).

    Forward input
    -------------
    ``x`` of shape ``(B, n_s2 + n_aux, H, W)`` with channel order
    ``[S2 (n_s2) | AE (n_ae) + S1 (n_s1)]`` (the split between AE and S1 inside
    ``n_aux`` is up to the caller's data pipeline; the model treats the aux
    block as one channel stack).
    """

    def __init__(
        self,
        swin_encoder: nn.Module,
        cfg: SwinMultiModalConfig = SwinMultiModalConfig(),
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.swin = swin_encoder
        # ``n_aux == 0``: S2-only notebook path (no aux encoder, no fusion modules).
        self.aux: Optional[AuxModalEncoder] = None
        if cfg.n_aux > 0:
            self.aux = AuxModalEncoder(
                in_channels=cfg.n_aux,
                feature_channels=cfg.feature_channels,
                kernel_size=cfg.kernel_size,
            )
        # S2-only: same as marimo ``03_swin_canopy_height.py`` — decoder on Swin feats, no fusion blocks.
        self.fusions: Optional[nn.ModuleList] = None
        if cfg.n_aux > 0:
            self.fusions = nn.ModuleList([FusionBlock(c) for c in cfg.feature_channels])
        self.decoder = MosaicSwinDecoder(feature_channels=cfg.feature_channels)

    def _split_inputs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_s2 = self.cfg.n_s2
        n_aux = self.cfg.n_aux
        expected = n_s2 + n_aux
        if x.shape[1] != expected:
            raise ValueError(
                f"Expected {expected} input channels (n_s2={n_s2} + n_aux={n_aux}), "
                f"got {x.shape[1]}."
            )
        s2 = x[:, :n_s2].contiguous()
        aux = x[:, n_s2:].contiguous()
        return s2, aux

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s2, aux = self._split_inputs(x)
        with torch.no_grad():
            swin_feats = self.swin(s2)
        swin_feats = [f.detach().contiguous() for f in swin_feats]
        if self.aux is None:
            return self.decoder(swin_feats)

        aux_feats = self.aux(aux)
        assert self.fusions is not None
        fused: list[torch.Tensor] = []
        for i, (fs, fa) in enumerate(zip(swin_feats, aux_feats)):
            if fa.shape[-2:] != fs.shape[-2:]:
                fa = F.interpolate(fa, size=fs.shape[-2:], mode="bilinear", align_corners=False)
            fused.append(self.fusions[i](fs, fa))
        return self.decoder(fused)


# ---------------------------------------------------------------------------
# Param accounting helpers
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def swin_multimodal_summary(model: SwinMultiModalCanopyModel) -> str:
    total, trainable = count_parameters(model)
    enc_total = sum(p.numel() for p in model.swin.parameters())
    aux_total = (
        sum(p.numel() for p in model.aux.parameters()) if model.aux is not None else 0
    )
    fus_total = (
        sum(p.numel() for p in model.fusions.parameters()) if model.fusions is not None else 0
    )
    dec_total = sum(p.numel() for p in model.decoder.parameters())
    lines = [
        f"SwinMultiModalCanopyModel  n_s2={model.cfg.n_s2}  n_aux={model.cfg.n_aux}",
        f"  total params:      {total:>12,}",
        f"  trainable params:  {trainable:>12,}",
        "",
        f"  swin encoder:      {enc_total:>12,}  (frozen)",
        f"  aux encoder:       {aux_total:>12,}  (trainable)",
        f"  fusion blocks:     {fus_total:>12,}  (trainable)",
        f"  decoder:           {dec_total:>12,}  (trainable)",
    ]
    return "\n".join(lines)
