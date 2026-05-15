#!/usr/bin/env python3
"""Download AlphaEarth ANNUAL embeddings — *next strong group* bands (12 ch).

Bands match *(next strong group)* in ``.cursor/DATA_CONTEXT.md``. Saves under
``data/<out-subdir>/`` (parallel to canonical ``ae_embeddings_10px``) for
experiments with ``AE_DIR`` + ``n_ae=12``.

The **Gee / filename year per block** is read from canonical NPZs via
:class:`_discover_ae_file_map` (same rule as training). With ``embed_year``
preference **2024** (``--embed-year-pref``), train+val blocks resolve to **2021**
inventories and temporal-test blocks use **2024**.

``--blocks``: ``all`` (default), ``trainval``, or ``test``.

Example::

    conda run -n canopy-height python data_loading/download_alphaearth_next_strong_testset.py --skip-auth
"""

from __future__ import annotations

import argparse
import gc
import io
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import ee
import numpy as np
import pandas as pd
import rasterio
import requests

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "models") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "models"))

from canopy_height_modal_compare.data_pipeline import _discover_ae_file_map  # noqa: E402

# `.cursor/DATA_CONTEXT.md` — next strong group after the current top-10 subset
NEXT_STRONG_GROUP_BANDS: list[str] = [
    "A56",
    "A37",
    "A03",
    "A13",
    "A39",
    "A05",
    "A00",
    "A50",
    "A17",
    "A38",
    "A48",
    "A53",
]


def resolve_block_inventory_pairs(
    canonical_ae_dir: Path,
    *,
    embed_year_pref: int,
    subset: str,
) -> list[tuple[str, int]]:
    """Return sorted ``(block_id, inventory_year)`` from canonical AE filenames."""
    ae_map = _discover_ae_file_map(str(canonical_ae_dir), int(embed_year_pref))
    out: list[tuple[str, int]] = []
    for bid in sorted(ae_map, key=lambda b: tuple(int(x) for x in b.split("_"))):
        y = int(ae_map[bid]["year"])
        if subset == "test" and y != int(embed_year_pref):
            continue
        if subset == "trainval" and y == int(embed_year_pref):
            continue
        out.append((bid, y))
    return out


@dataclass
class DownloadConfig:
    embed_scale_m: float = 10.0
    gee_crs: str = "EPSG:25832"
    patch_px: int = 10
    save_dtype: str = "float16"
    band_chunk_size: int = 5
    data_root: Path = Path("data")
    out_subdir_name: str = "ae_embeddings_10px_next_strong_testset"
    gt_subdir_name: str = "gt_1km"

    embed_bands: List[str] = field(default_factory=lambda: list(NEXT_STRONG_GROUP_BANDS))


def block_extent_utm(block_id: str) -> tuple[float, float, float, float]:
    a, b = map(int, block_id.split("_"))
    left = b * 10_000
    bottom = a * 10_000
    right = left + 10_000
    top = bottom + 10_000
    return float(left), float(bottom), float(right), float(top)


def block_geometry_gee_from_edges(
    left: float, bottom: float, right: float, top: float
) -> ee.Geometry:
    return ee.Geometry.Rectangle([left, bottom, right, top], proj="EPSG:25832", geodesic=False)


def block_geometry_gee(block_id: str) -> ee.Geometry:
    left, bottom, right, top = block_extent_utm(block_id)
    return ee.Geometry.Rectangle([left, bottom, right, top], proj="EPSG:25832", geodesic=False)


def grid_from_block_formula(cfg: DownloadConfig, block_id: str) -> dict:
    left, bottom, right, top = block_extent_utm(block_id)
    res = cfg.embed_scale_m
    return {
        "left": left,
        "bottom": bottom,
        "right": right,
        "top": top,
        "resolution_m": float(res),
        "width": int(round((right - left) / res)),
        "height": int(round((top - bottom) / res)),
        "source": "block_formula",
    }


def grid_from_gt_reference(cfg: DownloadConfig, block_id: str) -> dict | None:
    gt_path = cfg.data_root / cfg.gt_subdir_name / f"GT_1km_{block_id}_10m.parquet"
    if not gt_path.exists():
        return None
    g = pd.read_parquet(gt_path, columns=["x_utm", "y_utm", "resolution_m"])
    res = float(g["resolution_m"].iloc[0])
    x_min = float(g["x_utm"].min())
    x_max = float(g["x_utm"].max())
    y_min = float(g["y_utm"].min())
    y_max = float(g["y_utm"].max())
    left = x_min - res / 2.0
    right = x_max + res / 2.0
    bottom = y_min - res / 2.0
    top = y_max + res / 2.0
    width = int(round((right - left) / res))
    height = int(round((top - bottom) / res))
    return {
        "left": float(left),
        "bottom": float(bottom),
        "right": float(right),
        "top": float(top),
        "resolution_m": float(res),
        "width": width,
        "height": height,
        "source": "gt_1km_reference",
    }


def get_export_grid(cfg: DownloadConfig, block_id: str) -> dict:
    ref = grid_from_gt_reference(cfg, block_id)
    if ref is not None:
        return ref
    return grid_from_block_formula(cfg, block_id)


def build_embedding_annual(
    block_id: str, embed_year: int, embed_bands: List[str]
) -> ee.Image:
    geom = block_geometry_gee(block_id)
    start = ee.Date.fromYMD(embed_year, 1, 1)
    end = start.advance(1, "year")
    ic = (
        ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
        .filterBounds(geom)
        .filter(ee.Filter.date(start, end))
    )
    img = ic.mosaic().clip(geom).select(embed_bands)
    return img


def download_embeddings_block(
    cfg: DownloadConfig, emb_dir: Path, block_id: str, inventory_year: int
) -> Path:
    n_embed = len(cfg.embed_bands)
    bands = cfg.embed_bands
    out_path = emb_dir / f"AEEmb_{block_id}_y{inventory_year}_patch{cfg.patch_px}.npz"

    if out_path.exists():
        try:
            z = np.load(out_path)
            patches = z["patches"]
            if patches.shape[:2] == (100, 100) and patches.shape[2:] == (
                n_embed,
                cfg.patch_px,
                cfg.patch_px,
            ):
                print(f"  ✓ cached: {out_path.name}  patches={patches.shape}")
                return out_path
        except Exception:
            pass

    grid = get_export_grid(cfg, block_id)
    left = grid["left"]
    bottom = grid["bottom"]
    right = grid["right"]
    top = grid["top"]
    res = grid["resolution_m"]
    width = grid["width"]
    height = grid["height"]
    geom = block_geometry_gee_from_edges(left, bottom, right, top)

    print(f"  ↓ downloading {block_id} (year {inventory_year}) in band chunks …")
    arr_chunks = []
    for i in range(0, n_embed, cfg.band_chunk_size):
        band_subset = bands[i : i + cfg.band_chunk_size]
        img = build_embedding_annual(block_id, inventory_year, bands).select(band_subset)
        url = img.getDownloadURL(
            {
                "bands": band_subset,
                "region": geom,
                "crs": cfg.gee_crs,
                "crsTransform": [res, 0, left, 0, -res, top],
                "dimensions": f"{width}x{height}",
                "format": "GEO_TIFF",
            }
        )
        print(
            f"    bands {i}:{i + len(band_subset)} -> {band_subset[0]}..{band_subset[-1]}",
            end=" ",
            flush=True,
        )
        r = requests.get(url, timeout=600)
        r.raise_for_status()
        with rasterio.open(io.BytesIO(r.content)) as src:
            arr_i = src.read().astype(np.float32)
        expected_i = (len(band_subset), height, width)
        if arr_i.shape != expected_i:
            raise RuntimeError(f"Unexpected chunk shape {arr_i.shape} (expected {expected_i})")
        print("✓")
        arr_chunks.append(arr_i)

    arr = np.concatenate(arr_chunks, axis=0)
    expected = (n_embed, height, width)
    if arr.shape != expected:
        raise RuntimeError(f"Unexpected embedding block shape {arr.shape} (expected {expected})")

    if (height % cfg.patch_px) != 0 or (width % cfg.patch_px) != 0:
        raise RuntimeError(f"Grid {(height, width)} not divisible by patch_px={cfg.patch_px}")

    n_h = height // cfg.patch_px
    n_w = width // cfg.patch_px
    arr_rs = arr.reshape(n_embed, n_h, cfg.patch_px, n_w, cfg.patch_px)
    patches = arr_rs.transpose(1, 3, 0, 2, 4)

    if cfg.save_dtype == "float16":
        patches = patches.astype(np.float16)

    np.savez(
        out_path,
        patches=patches,
        block_id=block_id,
        embed_year=np.int64(inventory_year),
        left=left,
        bottom=bottom,
        right=right,
        top=top,
        crs=cfg.gee_crs,
        resolution_m=res,
        grid_source=grid["source"],
        patch_px=cfg.patch_px,
        embed_bands=np.array(bands),
        experiment_tag="DATA_CONTEXT_next_strong_group",
    )

    print(f"✓ saved: {out_path.name} patches={patches.shape} dtype={patches.dtype}")

    del arr, arr_chunks, patches
    gc.collect()
    return out_path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--repo-root",
        type=Path,
        default=root,
        help="Repository root (default: parent of data_loading/).",
    )
    p.add_argument(
        "--blocks",
        choices=("all", "trainval", "test"),
        default="all",
        help="tile blocks to export (discovery via canonical ae dir)",
    )
    p.add_argument(
        "--canonical-ae-dir",
        type=Path,
        default=Path("data/ae_embeddings_10px"),
        help="Path relative to repo root for existing AE NPZs (year discovery)",
    )
    p.add_argument(
        "--embed-year-pref",
        type=int,
        default=2024,
        help="preferred inventory year passed to AE discovery (= v2_embed_year)",
    )
    p.add_argument(
        "--out-subdir",
        default="ae_embeddings_10px_next_strong_testset",
        help="Subdirectory under data/ for NPZ outputs",
    )
    p.add_argument("--skip-auth", action="store_true", help="Skip ee.Authenticate() (reuse existing token)")
    p.add_argument("--gee-project", default="", help="Optional EE project id for ee.Initialize(project=)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    repo_root: Path = args.repo_root.resolve()
    data_root = repo_root / "data"
    canonical_ae = (repo_root / args.canonical_ae_dir).resolve()
    emb_dir = data_root / args.out_subdir
    emb_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = data_root / "gt_1km"

    block_pairs = resolve_block_inventory_pairs(
        canonical_ae, embed_year_pref=int(args.embed_year_pref), subset=str(args.blocks)
    )
    if not block_pairs:
        print("ERROR: no blocks match --blocks / canonical dir.")
        print(f" canonical_ae_dir={canonical_ae} exists={canonical_ae.is_dir()}")
        return 1

    cfg = DownloadConfig(
        data_root=data_root,
        out_subdir_name=str(args.out_subdir),
    )

    if not args.skip_auth:
        ee.Authenticate()

    try:
        if args.gee_project:
            ee.Initialize(project=str(args.gee_project))
        else:
            ee.Initialize()
    except Exception:
        ee.Initialize()

    years_hist: dict[int, int] = {}
    for _, y in block_pairs:
        years_hist[y] = years_hist.get(y, 0) + 1

    print("AlphaEarth NEXT_STRONG_GROUP")
    print(f"  repo_root          : {repo_root}")
    print(f"  canonical_ae_dir   : {canonical_ae}")
    print(f"  embed_year_pref    : {int(args.embed_year_pref)}")
    print(f"  --blocks           : {args.blocks}")
    print(f"  out_dir            : {emb_dir}")
    print(f"  n_blocks           : {len(block_pairs)}")
    print(f"  inventory_years    : {dict(sorted(years_hist.items()))}")
    print(f"  embed_bands ({len(cfg.embed_bands)}): {cfg.embed_bands}")
    print(f"  gt dir exists      : {gt_dir.is_dir()}")

    for i, (bid, inv_yr) in enumerate(block_pairs, 1):
        print("=" * 60)
        print(f"BLOCK {i}/{len(block_pairs)}: {bid} (inventory_year={inv_yr})")
        download_embeddings_block(cfg, emb_dir, bid, inv_yr)

    print("\nDone. To train/evaluate with these files:")
    print(f"  - Point ae_dir / AE_DIR here: {emb_dir}")
    print(f"  - Set AE_BANDS to these {len(cfg.embed_bands)} names in order:")
    print(f"    {cfg.embed_bands}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
