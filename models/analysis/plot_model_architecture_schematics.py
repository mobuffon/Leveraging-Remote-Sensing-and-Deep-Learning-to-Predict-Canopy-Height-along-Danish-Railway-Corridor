#!/usr/bin/env python3
"""Render schematic architecture diagrams for thesis figures.

Outputs PNG(s) for Light UNet, Heavy UNet, and Swin multimodal (AE+S1 auxiliary),
matching ``models/canopy_height_modal_compare`` implementations.

Usage::

    conda run -n canopy-height python models/analysis/plot_model_architecture_schematics.py \\
        --out-dir data_loading/eda_run/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402


def _box(ax, xy, w, h, text, fc="#e8f4fc", ec="#1f77b4", fontsize=8):
    x, y = xy
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.2,
        edgecolor=ec,
        facecolor=fc,
        zorder=2,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, wrap=True)


def _arrow(ax, x1, y1, x2, y2, color="#333"):
    a = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.2,
        color=color,
        zorder=1,
    )
    ax.add_patch(a)


def plot_light_unet(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_title("Light U-Net — canopy height (AE + S1 fusion)", fontsize=11, fontweight="bold")

    _box(ax, (0.3, 2.0), 1.4, 1.0, "Input\n12 ch\n(AE+S1)", fc="#fff8e6")
    _box(ax, (2.0, 2.0), 4.8, 1.0, "Encoder\nConvBlock + DownBlocks\n(depth 4, skips out)", fc="#e8f4fc")
    _box(ax, (7.1, 2.0), 3.4, 1.0, "Decoder\nUpBlock + concatenated\nskip connections", fc="#e8f4fc")
    _box(ax, (10.85, 2.0), 1.45, 1.0, "1×1 +\nReLU →\nheight", fc="#fce4ec")

    ax.text(
        7.0,
        4.2,
        "Standard encoder–decoder U-Net; modalities fused by channel concatenation at input.",
        ha="center",
        fontsize=9,
        style="italic",
    )
    ax.text(
        7.0,
        0.55,
        "Channel width capped per level (base_filters × 2^i, max 256).",
        ha="center",
        fontsize=8,
        color="#444",
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_heavy_unet(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.0, 5.0))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 5.5)
    ax.axis("off")
    ax.set_title(
        "Heavy U-Net — residual blocks, attention skips, optional SR tail",
        fontsize=11,
        fontweight="bold",
    )

    _box(ax, (0.2, 2.2), 1.35, 1.0, "Input\n12 ch\n(AE+S1)", fc="#fff8e6")
    _box(ax, (1.85, 2.2), 3.25, 1.0, "Encoder\nResConvBlock + DownBlocks\n+ bottleneck ResConv", fc="#e3f2fd")
    _box(ax, (5.35, 2.2), 2.85, 1.0, "Decoder\nUpBlocks +\nattention-gated skips", fc="#e3f2fd")
    _box(ax, (8.45, 2.2), 2.1, 1.0, "SR tail\n(optional ↑ to\n5 m / 2.5 m)", fc="#fff3e0")
    _box(ax, (10.85, 2.2), 1.35, 1.0, "1×1 +\nReLU", fc="#fce4ec")

    ax.text(7.0, 4.35, "Skip connections modulated by attention gates (Oktay et al.).", ha="center", fontsize=9, style="italic")

    ax.text(
        7.2,
        1.15,
        "Higher capacity than Light U-Net; channel widths grow with depth to the bottleneck.",
        ha="center",
        fontsize=8,
        color="#444",
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_swin_multimodal(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.0, 6.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title(
        "Swin multimodal — frozen Satlas Swin-B (S2) + trainable aux encoder (AE+S1)",
        fontsize=11,
        fontweight="bold",
    )

    _box(ax, (0.4, 5.0), 1.6, 0.85, "Full stack\n21 ch", fc="#fff8e6")
    _box(ax, (0.35, 3.15), 1.35, 0.75, "S2\n9 ch", fc="#e3f2fd")
    _box(ax, (0.35, 1.85), 1.35, 0.75, "AE+S1\n12 ch", fc="#e8f5e9")

    _arrow(ax, 1.1, 4.95, 1.1, 4.05)
    _arrow(ax, 1.1, 4.95, 1.1, 3.95)
    ax.plot([1.1, 1.1], [4.5, 3.9], color="#888", lw=1)
    ax.text(0.2, 4.35, "split", fontsize=7, rotation=90, va="center")

    _box(ax, (2.4, 3.05), 2.2, 1.1, "Frozen Swin-B\n(Sentinel2_SwinB)\n4 scales · strides\n4,8,16,32", fc="#bbdefb")
    _box(ax, (2.4, 1.55), 2.2, 1.1, "AuxModalEncoder\nstem + ResConv +\nDownBlocks\n→ 4 scales", fc="#c8e6c9")

    _box(ax, (5.4, 2.25), 2.5, 1.35, "Per-scale fusion\nconcat + 1×1 Conv\nBN + ReLU\n(channels 128→1024)", fc="#ffe0b2")

    _box(ax, (8.55, 2.15), 2.65, 1.55, "MosaicSwinDecoder\nbilinear ↑ + concat\nskips → … → 1×1\nReLU(height)", fc="#f3e5f5")

    _arrow(ax, 3.5, 5.5, 3.5, 4.25)
    _arrow(ax, 4.6, 3.55, 5.35, 2.9)
    _arrow(ax, 4.6, 2.05, 5.35, 2.9)

    _arrow(ax, 7.95, 2.95, 8.45, 2.95)
    _arrow(ax, 11.25, 2.95, 11.9, 2.95)
    _box(ax, (11.95, 2.65), 1.5, 0.85, "Canopy\nheight map", fc="#ffecb3")

    ax.text(
        7.0,
        0.55,
        "S2-only path: omit aux + fusion (n_aux=0); multimodal uses AE+S1 aligned to Swin feature pyramid.",
        ha="center",
        fontsize=8,
        color="#444",
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_combined(out_path: Path) -> None:
    fig = plt.figure(figsize=(14.0, 12.0))

    # Panel A — Light
    ax1 = fig.add_axes([0.06, 0.68, 0.88, 0.26])
    ax1.set_xlim(0, 14)
    ax1.set_ylim(0, 5)
    ax1.axis("off")
    ax1.set_title("A  Light U-Net", fontsize=12, fontweight="bold", loc="left")
    _box(ax1, (0.3, 2.0), 1.4, 1.0, "Input\n12 ch\n(AE+S1)", fc="#fff8e6")
    _box(ax1, (2.0, 2.0), 4.5, 1.0, "Encoder (ConvBlock + DownBlocks, depth 4)", fc="#e8f4fc")
    _box(ax1, (6.8, 2.0), 3.2, 1.0, "Decoder (UpBlock + skips)", fc="#e8f4fc")
    _box(ax1, (10.3, 2.0), 1.6, 1.0, "1×1 + ReLU\nheight", fc="#fce4ec")
    ax1.text(7.0, 4.3, "Single encoder–decoder; modality channels concatenated at input.", ha="center", fontsize=9)

    # Panel B — Heavy
    ax2 = fig.add_axes([0.06, 0.36, 0.88, 0.26])
    ax2.set_xlim(0, 14)
    ax2.set_ylim(0, 5.5)
    ax2.axis("off")
    ax2.set_title("B  Heavy U-Net", fontsize=12, fontweight="bold", loc="left")
    _box(ax2, (0.2, 2.2), 1.3, 1.0, "Input\n12 ch", fc="#fff8e6")
    _box(ax2, (1.75, 2.2), 2.8, 1.0, "ResConv encoder +\nDownBlocks + bottleneck", fc="#e3f2fd")
    _box(ax2, (4.85, 2.2), 3.0, 1.0, "Decoder: UpBlocks +\nattention-gated skips", fc="#e3f2fd")
    _box(ax2, (8.15, 2.2), 2.0, 1.0, "Optional SR tail\n(↑ resolution)", fc="#fff3e0")
    _box(ax2, (10.45, 2.2), 1.35, 1.0, "1×1 + ReLU", fc="#fce4ec")
    ax2.text(7.0, 4.4, "Stronger capacity + gated fusion of skip features vs. Light U-Net.", ha="center", fontsize=9)

    # Panel C — Swin MM
    ax3 = fig.add_axes([0.06, 0.04, 0.88, 0.28])
    ax3.set_xlim(0, 14)
    ax3.set_ylim(0, 6.5)
    ax3.axis("off")
    ax3.set_title("C  Swin multimodal (S2 + AE + S1)", fontsize=12, fontweight="bold", loc="left")
    _box(ax3, (0.25, 3.8), 1.5, 0.9, "Input\n21 ch\nstack", fc="#fff8e6")
    _box(ax3, (0.2, 2.35), 1.35, 0.75, "S2 →", fc="#bbdefb")
    _box(ax3, (0.2, 1.05), 1.35, 0.75, "AE+S1 →", fc="#c8e6c9")
    _box(ax3, (2.15, 2.25), 2.5, 1.35, "Frozen Swin-B\n4 pyramid levels", fc="#90caf9")
    _box(ax3, (2.15, 0.65), 2.5, 1.15, "Trainable AuxModalEncoder\nmatched pyramid", fc="#a5d6a7")
    _box(ax3, (5.15, 1.35), 2.8, 1.65, "FusionBlock × 4 scales\n(concat + 1×1)", fc="#ffcc80")
    _box(ax3, (8.35, 1.45), 3.0, 1.55, "MosaicSwinDecoder → ReLU(height)", fc="#e1bee7")
    _box(ax3, (11.65, 2.0), 1.55, 0.95, "Output\nmap", fc="#ffecb3")
    ax3.text(7.0, 5.85, "Optical S2 via pretrained transformer; AE & SAR fused per scale before decoding.", ha="center", fontsize=9)

    fig.suptitle("Model architectures (canopy height prediction)", fontsize=13, fontweight="bold", y=0.98)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data_loading" / "eda_run" / "figures",
    )
    args = ap.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_light_unet(out_dir / "21_arch_light_unet_schematic.png")
    plot_heavy_unet(out_dir / "22_arch_heavy_unet_schematic.png")
    plot_swin_multimodal(out_dir / "23_arch_swin_multimodal_schematic.png")
    plot_combined(out_dir / "24_arch_all_models_overview.png")

    print("Wrote:")
    for name in (
        "21_arch_light_unet_schematic.png",
        "22_arch_heavy_unet_schematic.png",
        "23_arch_swin_multimodal_schematic.png",
        "24_arch_all_models_overview.png",
    ):
        print(f"  {out_dir / name}")


if __name__ == "__main__":
    main()
