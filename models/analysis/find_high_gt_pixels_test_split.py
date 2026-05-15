#!/usr/bin/env python3
"""Locate ground-truth pixels above a height threshold on the temporal **test** split.

The test split matches training / ``testset_residuals_by_resolution``: blocks are restricted
to those whose chosen AlphaEarth inventory year equals ``embed_year`` (see
``build_all_tiles(..., only_ae_year=embed_year)``). Each row is one **1 km tile**
(``block``, ``tile_row``, ``tile_col``) with GT loaded the same way as training.

Example (from repo root, conda env ``canopy-height``)::

    conda run -n canopy-height python models/analysis/find_high_gt_pixels_test_split.py --threshold-m 35

    conda run -n canopy-height python models/analysis/find_high_gt_pixels_test_split.py \\
        --gt-suffix 5m --threshold-m 35 --show-coords 5

Map-ready positions use **pixel centres** in **EPSG:25832** (ETRS89 / UTM zone 32N) and
**WGS84** via ``pyproj``; ``--no-map-coords`` disables lon/lat / Google Maps lines.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
_MODELS = REPO_ROOT / "models"
if str(_MODELS) not in sys.path:
    sys.path.insert(0, str(_MODELS))

from canopy_height_modal_compare.data_pipeline import build_all_tiles  # noqa: E402


def block_extent_utm32n(block_id: str) -> tuple[float, float, float, float]:
    """10×10 km DHM block in EPSG:25832 (matches AlphaEarth / S1 download notebooks).

    ``block_id`` is ``N_E`` with N = northing index, E = easting index (km grid):
    south-west corner (left, bottom) = (E×10 km, N×10 km), then +10 km east/north.
    """
    a, b = map(int, block_id.split("_"))
    left = float(b * 10_000)
    bottom = float(a * 10_000)
    right = left + 10_000.0
    top = bottom + 10_000.0
    return left, bottom, right, top


def gt_pixel_center_utm32n(
    block_id: str,
    tile_row: int,
    tile_col: int,
    gt_row: int,
    gt_col: int,
    gt_grid: int,
) -> tuple[float, float]:
    """Centre of GT cell in metres (easting, northing) for EPSG:25832.

    Within each 1 km tile, ``row`` increases southward and ``col`` eastward; pixel spacing
    is ``1000 / gt_grid`` metres (10 m for ``gt_grid=100``).
    """
    left, _bottom, _right, top = block_extent_utm32n(block_id)
    res_m = 1000.0 / float(gt_grid)
    tile_left = left + float(tile_col) * 1000.0
    tile_top = top - float(tile_row) * 1000.0
    easting = tile_left + (float(gt_col) + 0.5) * res_m
    northing = tile_top - (float(gt_row) + 0.5) * res_m
    return easting, northing


def try_utm32n_to_wgs84(e: float, n: float) -> tuple[float, float] | None:
    try:
        from pyproj import Transformer
    except ImportError:
        return None
    t = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    lon, lat = t.transform(e, n)
    return float(lon), float(lat)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--embed-year", type=int, default=2024, help="AE year = test year (default: 2024)")
    p.add_argument(
        "--gt-suffix",
        default="10m",
        choices=("10m", "5m", "2_5m"),
        help="GT parquet suffix / label grid (default: 10m)",
    )
    p.add_argument("--threshold-m", type=float, default=35.0, help="Report pixels with GT strictly above this (m)")
    p.add_argument("--max-tiles-per-block", type=int, default=100, help="Match training tile cap per block")
    p.add_argument("--seed", type=int, default=0, help="Block subsampling seed (match training)")
    p.add_argument(
        "--ae-unit-range",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="AE affine to [0,1] when building tiles (default: true)",
    )
    p.add_argument(
        "--variants",
        nargs="+",
        default=["ae_s1"],
        help='Variants for block discovery (must include "ae" for same test pool as AE runs)',
    )
    p.add_argument(
        "--show-coords",
        type=int,
        default=12,
        metavar="K",
        help="Max (row,col) samples per tile to print (0 = summary only; default: 12)",
    )
    p.add_argument(
        "--map-coords",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print EPSG:25832 centre + WGS84 + Google Maps link per pixel (default: on)",
    )
    args = p.parse_args()

    data = REPO_ROOT / "data"
    tiles, _ = build_all_tiles(
        s2_dir=str(data / "s2_1km"),
        s1_dir=str(data / "s1_1km"),
        gt_dir=str(data / "gt_1km"),
        ae_dir=str(data / "ae_embeddings_10px"),
        gt_suffix=args.gt_suffix,
        ae_bands=["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"],
        embed_year=args.embed_year,
        variants=list(args.variants),
        max_tiles_per_block=args.max_tiles_per_block,
        seed=args.seed,
        ae_unit_range=bool(args.ae_unit_range),
        only_ae_year=args.embed_year,
    )

    tiles_sorted = sorted(
        tiles,
        key=lambda t: (str(t["block"]), int(t["tile_row"]), int(t["tile_col"])),
    )

    t = float(args.threshold_m)
    total_pixels = 0
    total_above = 0
    tiles_with_any = 0

    print(
        f"Test split: only_ae_year={args.embed_year}, gt_suffix={args.gt_suffix!r}, "
        f"{len(tiles_sorted)} tile(s), threshold GT > {t} m\n"
    )

    for tile in tiles_sorted:
        gt = np.asarray(tile["gt"], dtype=np.float64)
        mask = gt > t
        n_pix = int(gt.size)
        n_hi = int(mask.sum())
        total_pixels += n_pix
        total_above += n_hi
        if n_hi == 0:
            continue
        tiles_with_any += 1
        mx = float(np.max(gt))
        row, col = int(tile["tile_row"]), int(tile["tile_col"])
        blk = str(tile["block"])
        ggrid = int(tile.get("gt_grid", gt.shape[0]))

        print(f"— block {blk}  tile ({row},{col})  GT grid {ggrid}×{ggrid}  max_GT={mx:.2f} m  count>{t}m={n_hi} ({100 * n_hi / n_pix:.4f}%)")

        if args.show_coords > 0:
            ys, xs = np.where(mask)
            order = np.argsort(gt[mask])[::-1]
            top = order[: args.show_coords]
            samples = [(int(ys[i]), int(xs[i]), float(gt[ys[i], xs[i]])) for i in top]
            for rr, cc, hv in samples:
                line = f"    pixel (gt_row={rr}, gt_col={cc})  canopy_height_m={hv:.3f}"
                if args.map_coords:
                    e32, n32 = gt_pixel_center_utm32n(blk, row, col, rr, cc, ggrid)
                    line += f"  |  ETRS89 UTM32N E={e32:.2f} m, N={n32:.2f} m"
                    wgs = try_utm32n_to_wgs84(e32, n32)
                    if wgs is not None:
                        lo, la = wgs
                        line += f"  |  WGS84 lon={lo:.7f}, lat={la:.7f}"
                        line += f"\n      maps: https://www.google.com/maps?q={la:.7f},{lo:.7f}"
                    else:
                        line += "  (install pyproj for WGS84 / map link)"
                print(line)
            if n_hi > args.show_coords:
                print(f"    … {n_hi - args.show_coords} more pixel(s) in this tile")

    print()
    if total_above == 0:
        print(f"No pixels with GT > {t} m on this test split ({len(tiles_sorted)} tiles, {total_pixels:,} pixels).")
    else:
        print(
            f"Summary: {tiles_with_any} / {len(tiles_sorted)} tile(s) contain GT > {t} m; "
            f"{total_above:,} / {total_pixels:,} pixels ({100 * total_above / total_pixels:.4f}%)"
        )


if __name__ == "__main__":
    main()
