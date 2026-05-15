#!/usr/bin/env python3
"""Export TorchView computation graphs (TorchView: PyTorch counterpart to VisualKeras-style layered graphs).

Prerequisites (conda env ``canopy-height``)::

    conda install -y graphviz      # provides ``dot`` — Graphviz Python bindings alone are not enough
    pip install torchview

The curated list `Tools-to-Design-or-Visualize-Architecture-of-Neural-Network`_ includes **Netron**
and **Graphviz**; TorchView uses Graphviz under the hood.

.. _Tools-to-Design-or-Visualize-Architecture-of-Neural-Network:
   https://github.com/ashishpatel26/Tools-to-Design-or-Visualize-Architecture-of-Neural-Network

Writes ``*.dot`` text and rendered ``*.png`` under ``--out-dir`` (default: thesis EDA figures).

TorchView ``depth`` controls how far nested submodules are expanded (not U-Net depth).
**Lower values** → fewer operator-level nodes → easier to read; **higher values** → every
Conv/BN/etc. Use integer depths only (``0.5`` etc. can error). ``--depth 0`` is the
coarsest overview; **default ``1``** matches the earlier readable schematic (top-level blocks).

Dummy spatial sizes: **Light/Heavy** use **100×100** (native 10 m stack per 1 km tile in
``data_pipeline``). **Swin multimodal** defaults to **224×224** (Satlas Swin-B / mosaic convention).

Example::

    conda run -n canopy-height python models/analysis/export_architecture_torchview.py --all
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "models"
sys.path.insert(0, str(MODELS))


def _ensure_dot_on_path() -> None:
    """TorchView calls Graphviz which needs the ``dot`` binary on PATH."""
    bin_dir = Path(sys.prefix) / "bin"
    if bin_dir.is_dir():
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def _dot_to_png(dot_path: Path, png_path: Path) -> None:
    subprocess.run(
        ["dot", "-Tpng", str(dot_path), "-o", str(png_path)],
        check=True,
        capture_output=True,
        text=True,
    )


def export_light_heavy(out_dir: Path, *, spatial: int = 100, tv_depth: int = 1) -> None:
    import torch
    from torchview import draw_graph

    from canopy_height_modal_compare.heavy_unet_02_02 import HeavyUNet, HeavyUNetConfig
    from canopy_height_modal_compare.model_unet import LightUNet

    x = torch.randn(1, 12, spatial, spatial)

    out_dir.mkdir(parents=True, exist_ok=True)

    light = LightUNet(in_channels=12, base_filters=32, depth=4)
    stem = "light_unet_torchview"
    draw_graph(
        light,
        input_data=x,
        graph_name="LightUNet",
        expand_nested=False,
        depth=tv_depth,
        save_graph=True,
        filename=stem,
        directory=str(out_dir),
    )

    heavy = HeavyUNet(
        HeavyUNetConfig(in_channels=12, base_filters=32, depth=4),
        upsample_factor=1,
    )
    stem_h = "heavy_unet_torchview"
    draw_graph(
        heavy,
        input_data=x,
        graph_name="HeavyUNet",
        expand_nested=False,
        depth=tv_depth,
        save_graph=True,
        filename=stem_h,
        directory=str(out_dir),
    )


def export_swin_multimodal(out_dir: Path, *, spatial: int = 224, tv_depth: int = 1) -> None:
    import torch
    from torchview import draw_graph

    import satlaspretrain_models as spm

    from canopy_height_modal_compare.swin_multimodal import SwinMultiModalCanopyModel, SwinMultiModalConfig

    enc = spm.Weights().get_pretrained_model("Sentinel2_SwinB_SI_MS", device="cpu")
    for p in enc.parameters():
        p.requires_grad = False
    mm = SwinMultiModalCanopyModel(enc, SwinMultiModalConfig(n_s2=9, n_aux=12))
    x = torch.randn(1, 21, spatial, spatial)
    stem = "swin_multimodal_torchview"
    draw_graph(
        mm,
        input_data=x,
        graph_name="SwinMultiModal",
        expand_nested=False,
        depth=tv_depth,
        save_graph=True,
        filename=stem,
        directory=str(out_dir),
    )


def main() -> None:
    _ensure_dot_on_path()

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "data_loading" / "eda_run" / "figures" / "torchview_export",
    )
    ap.add_argument(
        "--spatial-unet",
        type=int,
        default=100,
        metavar="N",
        help="H=W dummy tensor for Light/Heavy (native 10 m tile grid is 100²)",
    )
    ap.add_argument(
        "--spatial-swin",
        type=int,
        default=224,
        metavar="N",
        help="H=W dummy tensor for Swin multimodal (Satlas / typical mosaic pipeline)",
    )
    ap.add_argument(
        "--depth",
        type=int,
        default=1,
        metavar="N",
        help="TorchView nesting depth (0=coarsest; 1=top-level modules; higher=more ops). Use integers only.",
    )
    ap.add_argument("--light-heavy-only", action="store_true")
    ap.add_argument("--swin-only", action="store_true")
    ap.add_argument("--all", action="store_true", help="Light, Heavy, and Swin multimodal")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()

    run_light_heavy = args.all or args.light_heavy_only or not args.swin_only
    run_swin = args.all or args.swin_only

    if run_light_heavy:
        export_light_heavy(out_dir, spatial=args.spatial_unet, tv_depth=args.depth)
        print(
            f"Wrote Light + Heavy TorchView outputs under {out_dir} "
            f"(depth={args.depth}, spatial={args.spatial_unet}²)"
        )

    if run_swin:
        export_swin_multimodal(out_dir, spatial=args.spatial_swin, tv_depth=args.depth)
        print(
            f"Wrote Swin multimodal TorchView outputs under {out_dir} "
            f"(depth={args.depth}, spatial={args.spatial_swin}²)"
        )

    # Fallback: TorchView writes extensionless Graphviz source; render PNG if missing.
    for p in sorted(out_dir.glob("*")):
        if not p.is_file() or p.suffix:
            continue
        if p.name.endswith(".png"):
            continue
        png = p.with_suffix(".png")
        if png.exists():
            continue
        head = p.read_text(encoding="utf-8", errors="ignore")[:200].lstrip()
        if head.startswith("strict digraph"):
            try:
                _dot_to_png(p, png)
                print(f"Rendered {png.name} (fallback)")
            except subprocess.CalledProcessError as e:
                print(f"dot failed for {p.name}: {e.stderr}", file=sys.stderr)


if __name__ == "__main__":
    main()
