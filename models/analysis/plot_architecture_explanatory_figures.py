#!/usr/bin/env python3
"""Simplified architecture figures for the thesis (readable blocks, no operator clutter).

Derived from the same module structure TorchView graphs summarize (``LightUNet``, ``HeavyUNet``,
``SwinMultiModalCanopyModel``), but redrawn for explanation: numbered stages, CNN vs Swin labels.

Outputs PNGs under ``data_loading/eda_run/figures/`` by default.

Example::

    conda run -n canopy-height python models/analysis/plot_architecture_explanatory_figures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def _rounded_box(
    ax,
    xy,
    w,
    h,
    text,
    *,
    fc,
    ec="#333",
    fontsize=10,
    title=None,
    subtitle=None,
    lw=1.5,
):
    x, y = xy
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        zorder=2,
    )
    ax.add_patch(p)
    yy = y + h / 2
    if title:
        ax.text(x + w / 2, yy + 0.06 * h, title, ha="center", va="center", fontsize=fontsize + 2, fontweight="bold")
        yy -= 0.12 * h
    ax.text(x + w / 2, yy, text, ha="center", va="center", fontsize=fontsize, wrap=True)
    if subtitle:
        ax.text(x + w / 2, y + 0.08 * h, subtitle, ha="center", va="bottom", fontsize=fontsize - 1, style="italic", color="#444")


def _arrow(ax, x1, y1, x2, y2):
    a = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.8,
        color="#222",
        zorder=1,
    )
    ax.add_patch(a)


def _legend_panel(ax, x0, y0, items: list[tuple[str, str]]):
    """Small color key: (label, color hex)."""
    n = len(items)
    h = min(0.28, 0.06 + 0.038 * n)
    w = 0.44
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0.01",
            facecolor="#fafafa",
            edgecolor="#999",
            linewidth=0.8,
            zorder=3,
        )
    )
    ax.text(x0 + 0.02, y0 + h - 0.03, "Legend", fontsize=9, fontweight="bold", va="top")
    dy = 0.045
    yy = y0 + h - 0.065
    for lab, col in items:
        ax.add_patch(Rectangle((x0 + 0.02, yy - 0.012), 0.028, 0.024, facecolor=col, edgecolor="#666", linewidth=0.5))
        ax.text(x0 + 0.055, yy, lab, fontsize=8, va="center")
        yy -= dy


def figure_light_unet(out: Path) -> None:
    """TorchView order: input → ConvBlock → 4×DownBlock → 4×UpBlock → Conv2d head."""
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fc_cnn = "#c5dff5"
    fc_io = "#fff3cd"

    _legend_panel(
        ax,
        0.02,
        0.72,
        [
            ("Trainable CNN (encoder–decoder U-Net)", fc_cnn),
            ("Input / output channels", fc_io),
        ],
    )

    ax.text(
        0.5,
        0.96,
        "Light U-Net — regular CNN architecture (single stream)",
        ha="center",
        fontsize=13,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.88,
        "Input resolution 100×100 px per 1 km tile at 10 m (12 channels: AE + S1). "
        "All blocks below are trainable convolutional U-Net stages — no transformer backbone.",
        ha="center",
        fontsize=9,
        color="#333",
    )

    # Three numbered stages per user request
    _rounded_box(
        ax,
        (0.05, 0.38),
        0.18,
        0.28,
        "Modalities stacked\n(AE + SAR channels)",
        fc=fc_io,
        ec="#856404",
        title="1",
        subtitle="Input",
    )
    _rounded_box(
        ax,
        (0.30, 0.38),
        0.28,
        0.28,
        "ConvBlock\n+ 4 × DownBlock\n(spatial ↓ to bottleneck)",
        fc=fc_cnn,
        ec="#1f77b4",
        title="2",
        subtitle="Encoder (CNN)",
    )
    _rounded_box(
        ax,
        (0.64, 0.38),
        0.30,
        0.28,
        "4 × UpBlock\n(skip connections)\n+ 1×1 conv + ReLU\n→ canopy height",
        fc=fc_cnn,
        ec="#1f77b4",
        title="3",
        subtitle="Decoder + output",
    )

    _arrow(ax, 0.23, 0.52, 0.30, 0.52)
    _arrow(ax, 0.58, 0.52, 0.64, 0.52)

    ax.text(
        0.5,
        0.12,
        "Flow matches TorchView depth-1 graph: ConvBlock → DownBlocks → UpBlocks → head.",
        ha="center",
        fontsize=8,
        color="#666",
    )

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_heavy_unet(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.0, 5.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fc_cnn = "#c5dff5"
    fc_io = "#fff3cd"
    fc_bottle = "#e2efd9"

    _legend_panel(
        ax,
        0.02,
        0.74,
        [
            ("Trainable CNN (residual + attention U-Net)", fc_cnn),
            ("Bottleneck", fc_bottle),
            ("Input", fc_io),
        ],
    )

    ax.text(
        0.5,
        0.96,
        "Heavy U-Net — regular CNN architecture (deeper + gated skips)",
        ha="center",
        fontsize=13,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.88,
        "Same 100×100 native grid as Light U-Net. Residual blocks, wider pyramid, "
        "attention-gated skip connections (Oktay et al.). Optional SR tail omitted at native resolution.",
        ha="center",
        fontsize=9,
        color="#333",
    )

    _rounded_box(
        ax,
        (0.04, 0.36),
        0.16,
        0.30,
        "12-channel input\n(AE + S1)",
        fc=fc_io,
        ec="#856404",
        title="1",
        subtitle="Input",
    )
    _rounded_box(
        ax,
        (0.24, 0.36),
        0.30,
        0.30,
        "ResConv encoder\n+ DownBlocks\n+ bottleneck ResConv",
        fc=fc_bottle,
        ec="#2e7d32",
        title="2",
        subtitle="Encoder + bottleneck (CNN)",
    )
    _rounded_box(
        ax,
        (0.58, 0.36),
        0.36,
        0.30,
        "UpBlocks with\nattention-gated skips\n+ 1×1 + ReLU\n→ height map",
        fc=fc_cnn,
        ec="#1f77b4",
        title="3",
        subtitle="Decoder + output (CNN)",
    )

    _arrow(ax, 0.20, 0.51, 0.24, 0.51)
    _arrow(ax, 0.54, 0.51, 0.58, 0.51)

    ax.text(
        0.5,
        0.12,
        "No Swin/transformer: purely convolutional. Same three-stage reading as Light U-Net with a heavier encoder.",
        ha="center",
        fontsize=8,
        color="#666",
    )

    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_swin_multimodal(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 6.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fc_swin = "#e8d5f2"
    fc_cnn_aux = "#c5dff5"
    fc_fusion = "#ffe4c4"
    fc_dec = "#d4edda"
    fc_in = "#fff3cd"

    _legend_panel(
        ax,
        0.02,
        0.78,
        [
            ("Swin transformer backbone (frozen, pretrained)", fc_swin),
            ("Trainable CNN (auxiliary encoder)", fc_cnn_aux),
            ("Fusion (1×1 per scale)", fc_fusion),
            ("Decoder head (CNN)", fc_dec),
        ],
    )

    ax.text(
        0.5,
        0.97,
        "Swin multimodal — transformer branch + CNN branch",
        ha="center",
        fontsize=13,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.915,
        "TorchView shows channel split: S2 (9 ch) → frozen Satlas Swin-B; AE+S1 (12 ch) → trainable residual CNN. "
        "Example spatial size 224×224 for the Satlas encoder (mosaic / notebook convention).",
        ha="center",
        fontsize=9,
        color="#333",
    )

    # Input
    _rounded_box(
        ax,
        (0.06, 0.62),
        0.20,
        0.18,
        "Full tensor\n21 ch (S2+AE+S1)",
        fc=fc_in,
        ec="#856404",
        title="1",
        subtitle="Input",
    )

    # Two branches
    _rounded_box(
        ax,
        (0.34, 0.72),
        0.26,
        0.22,
        "Satlas Sentinel2_SwinB_SI_MS\n4 pyramid levels\n(weights frozen)",
        fc=fc_swin,
        ec="#6f42c1",
        title="2A",
        subtitle="Swin encoder (NOT regular CNN)",
    )
    _rounded_box(
        ax,
        (0.34, 0.38),
        0.26,
        0.22,
        "AuxModalEncoder\nstem + ResConv +\nDownBlocks → 4 scales",
        fc=fc_cnn_aux,
        ec="#1f77b4",
        title="2B",
        subtitle="Regular CNN encoder (trainable)",
    )

    _arrow(ax, 0.26, 0.68, 0.34, 0.80)
    _arrow(ax, 0.26, 0.68, 0.34, 0.48)

    # Fusion + decoder
    _rounded_box(
        ax,
        (0.66, 0.48),
        0.28,
        0.24,
        "FusionBlock × 4\nconcat(Swin, Aux)\n→ 1×1 + BN + ReLU\nper scale",
        fc=fc_fusion,
        ec="#fd7e14",
        title="3",
        subtitle="Fusion (CNN)",
    )
    _rounded_box(
        ax,
        (0.66, 0.18),
        0.28,
        0.22,
        "MosaicSwinDecoder\nupsample + skip fusion\n→ 1×1 → ReLU(height)",
        fc=fc_dec,
        ec="#198754",
        title="4",
        subtitle="Decoder (CNN head)",
    )

    _arrow(ax, 0.60, 0.83, 0.66, 0.68)
    _arrow(ax, 0.60, 0.48, 0.66, 0.60)
    _arrow(ax, 0.80, 0.48, 0.80, 0.40)
    _arrow(ax, 0.80, 0.18, 0.80, 0.15)

    ax.text(
        0.5,
        0.06,
        "Summary: only the Swin path is a transformer; auxiliary path and decoder are convolutional. "
        "Swin parameters are not updated during training.",
        ha="center",
        fontsize=8,
        color="#666",
    )

    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "data_loading" / "eda_run" / "figures",
    )
    args = ap.parse_args()
    d = args.out_dir.resolve()
    d.mkdir(parents=True, exist_ok=True)

    figure_light_unet(d / "25_arch_light_unet_explained.png")
    figure_heavy_unet(d / "26_arch_heavy_unet_explained.png")
    figure_swin_multimodal(d / "27_arch_swin_multimodal_explained.png")

    print("Wrote:")
    for name in ("25_arch_light_unet_explained.png", "26_arch_heavy_unet_explained.png", "27_arch_swin_multimodal_explained.png"):
        print(f"  {d / name}")


if __name__ == "__main__":
    main()
