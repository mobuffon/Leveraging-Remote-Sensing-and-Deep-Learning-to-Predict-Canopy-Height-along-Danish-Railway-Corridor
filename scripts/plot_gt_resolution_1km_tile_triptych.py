#!/usr/bin/env python3
"""Render one 1 km × 1 km GT tile at 10 m, 5 m, and 2.5 m resolution with a shared height colorbar."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def reconstruct_gt_tile(gt_df: pd.DataFrame, source_file: str, grid_size: int) -> np.ndarray:
    g = gt_df[gt_df["source_file"] == source_file].sort_values(["row_index", "col_index"])
    h = int(g["row_index"].max()) + 1
    w = int(g["col_index"].max()) + 1
    if h != grid_size or w != grid_size:
        raise ValueError(f"GT grid ({h},{w}) != expected {grid_size}×{grid_size}")
    return g["canopy_height_m"].values.reshape(h, w).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--gt-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "gt_1km",
        help="Directory containing GT_1km_<block>_<suffix>.parquet",
    )
    p.add_argument("--block", type=str, default="612_68", help="Block id, e.g. 612_68")
    p.add_argument(
        "--source-file",
        type=str,
        default="612_68_6120_680",
        help="Tile key inside the block (matches parquet source_file)",
    )
    p.add_argument("--out", type=Path, default=None, help="Output PNG path")
    p.add_argument("--dpi", type=int, default=220)
    p.add_argument("--vmin", type=float, default=0.0)
    p.add_argument("--vmax", type=float, default=25.0)
    args = p.parse_args()

    gt_dir: Path = args.gt_dir
    block: str = args.block
    sf: str = args.source_file

    specs = [
        ("10m", 100, "10 m GT", "100×100"),
        ("5m", 200, "5 m GT", "200×200"),
        ("2_5m", 400, "2.5 m GT", "400×400"),
    ]

    arrs: list[np.ndarray] = []
    for suffix, grid_size, _, _ in specs:
        path = gt_dir / f"GT_1km_{block}_{suffix}.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
        df = pd.read_parquet(path, columns=["source_file", "row_index", "col_index", "canopy_height_m"])
        arrs.append(reconstruct_gt_tile(df, sf, grid_size=grid_size))

    extent = (0.0, 1000.0, 0.0, 1000.0)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15.0, 5.6),
        sharey=True,
        facecolor="white",
        gridspec_kw={"wspace": 0.22},
    )
    fig.subplots_adjust(left=0.07, right=0.84, bottom=0.16, top=0.78)

    ims = []
    for ax, arr, (_, _, title, shape_lbl) in zip(axes, arrs, specs):
        im = ax.imshow(
            np.ma.masked_invalid(arr),
            origin="upper",
            extent=extent,
            cmap="YlGn",
            vmin=args.vmin,
            vmax=args.vmax,
            interpolation="nearest",
            aspect="equal",
        )
        ims.append(im)
        ax.set_title(f"{title}\n({shape_lbl} px per 1 km tile)", fontsize=12, pad=10)
        ax.set_xlabel("Easting within tile (m)")
        ax.set_xlim(0.0, 1000.0)
        ax.set_ylim(0.0, 1000.0)
        ax.tick_params(axis="both", labelsize=9)
        ax.grid(True, alpha=0.22, linestyle="--", linewidth=0.6)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Northing within tile (m)")

    cax = fig.add_axes([0.88, 0.22, 0.022, 0.52])
    cbar = fig.colorbar(ims[-1], cax=cax)
    cbar.set_label("Canopy height (m)", fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    fig.suptitle(
        f"Same 1 km × 1 km tile — block {block}, tile {sf}",
        fontsize=13,
        y=0.94,
    )

    out = args.out
    if out is None:
        out = Path(__file__).resolve().parents[1] / "figures" / f"gt_resolutions_1km_{sf}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", pad_inches=0.4, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
