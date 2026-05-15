"""
Phase 2a: Sentinel-2 Corridor Composite
=========================================
Extract S2 bands for the corridor bounding box from existing block .npy files,
optionally composite multiple scenes (summer/winter), and save as a GeoTIFF
ready for TreeSatAI inference.

For V1 testing we reuse already-downloaded S2 blocks (data/s2_patches/).
A full STAC pull path is provided but not required if blocks already exist.

Usage:
    python -m src.corridor.sentinel
    python -m src.corridor.sentinel --mode existing
    python -m src.corridor.sentinel --mode stac --date-start 2023-06-01 --date-end 2023-08-31
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds

REPO_ROOT = Path(__file__).resolve().parents[2]

from .config import DEFAULT_LINE_NAME, corridor_paths  # noqa: E402

DEFAULT_S2_PATCHES_DIR = REPO_ROOT / "data" / "s2_patches"

# Default date windows for STAC seasonal composites
SEASON_DATE_RANGES: dict[str, tuple[str, str]] = {
    "summer": ("2023-06-01", "2023-08-31"),
    "winter": ("2022-12-01", "2023-02-28"),
}

# TreeSatAI expects 12 spectral bands (all S2 L2A bands except SCL)
# Band order from our .npy files:
# 0:coastal 1:blue 2:green 3:red 4:rededge1 5:rededge2 6:rededge3
# 7:nir 8:nir08 9:nir09 10:swir16 11:swir22  12:scl (excluded)
S2_SPECTRAL_BANDS = list(range(12))  # indices 0–11, skip SCL at 12
S2_BAND_NAMES = [
    "coastal", "blue", "green", "red",
    "rededge1", "rededge2", "rededge3", "nir",
    "nir08", "nir09", "swir16", "swir22",
]


# ── Corridor bbox ──────────────────────────────────────────────────────────────

def corridor_bbox(corridor_parquet: Path) -> tuple[float, float, float, float]:
    """Return (left, bottom, right, top) in EPSG:25832 from corridor_gt.parquet."""
    import pandas as pd
    df = pd.read_parquet(corridor_parquet, columns=["x_utm", "y_utm"])
    return (
        float(df["x_utm"].min()),
        float(df["y_utm"].min()),
        float(df["x_utm"].max()),
        float(df["y_utm"].max()),
    )


def block_id_from_bounds(left: float, bottom: float) -> str:
    """Infer block_id from UTM coordinates using the project grid convention."""
    north = int(bottom // 10_000)
    east = int(left // 10_000)
    return f"{north}_{east}"


# ── Load from existing .npy blocks ────────────────────────────────────────────

def load_existing_blocks(
    s2_patches_dir: Path,
    left: float,
    bottom: float,
    right: float,
    top: float,
    resolution_m: float = 10.0,
) -> tuple[np.ndarray, dict]:
    """
    Load S2 bands from existing .npy block files covering the corridor bbox.
    Crops to the exact corridor bbox and returns a (12, H, W) array.
    """
    from shapely.geometry import box

    corridor_box = box(left, bottom, right, top)

    # Find all blocks that overlap
    block_arrays = []
    for npy_path in sorted(s2_patches_dir.glob("S2_*[!meta].npy")):
        meta_path = npy_path.parent / npy_path.name.replace(".npy", "_meta.npz")
        if not meta_path.exists():
            continue

        meta = dict(np.load(meta_path, allow_pickle=True))
        bl = float(meta["left"])
        bb = float(meta["bottom"])
        br = float(meta["right"])
        bt = float(meta["top"])

        block_box = box(bl, bb, br, bt)
        if not block_box.intersects(corridor_box):
            continue

        print(f"  Using block {meta['block_id']} (scene: {meta['scene_id']}, date: {meta['scene_date']})")
        data = np.load(npy_path)  # (13, H, W)
        spectral = data[S2_SPECTRAL_BANDS]  # (12, H, W)

        block_arrays.append({
            "data": spectral,
            "left": bl, "bottom": bb, "right": br, "top": bt,
            "meta": meta,
        })

    if not block_arrays:
        raise RuntimeError(
            f"No S2 .npy blocks found covering corridor bbox "
            f"({left:.0f}, {bottom:.0f}, {right:.0f}, {top:.0f}). "
            f"Run the S2 download notebook first or use --mode stac."
        )

    # Mosaic blocks into one array covering the full corridor + padding
    all_left = min(b["left"] for b in block_arrays)
    all_bottom = min(b["bottom"] for b in block_arrays)
    all_right = max(b["right"] for b in block_arrays)
    all_top = max(b["top"] for b in block_arrays)

    mosaic_w = round((all_right - all_left) / resolution_m)
    mosaic_h = round((all_top - all_bottom) / resolution_m)
    mosaic = np.zeros((12, mosaic_h, mosaic_w), dtype=np.float32)

    for b in block_arrays:
        col_off = round((b["left"] - all_left) / resolution_m)
        row_off = round((all_top - b["top"]) / resolution_m)
        bh, bw = b["data"].shape[1], b["data"].shape[2]
        mosaic[:, row_off:row_off + bh, col_off:col_off + bw] = b["data"]

    # Crop to corridor bbox (with 1-pixel padding)
    pad = resolution_m
    crop_left = max(left - pad, all_left)
    crop_top = min(top + pad, all_top)
    crop_right = min(right + pad, all_right)
    crop_bottom = max(bottom - pad, all_bottom)

    col0 = round((crop_left - all_left) / resolution_m)
    row0 = round((all_top - crop_top) / resolution_m)
    col1 = round((crop_right - all_left) / resolution_m)
    row1 = round((all_top - crop_bottom) / resolution_m)

    cropped = mosaic[:, row0:row1, col0:col1]

    out_meta = {
        "left": crop_left,
        "bottom": crop_bottom,
        "right": crop_right,
        "top": crop_top,
        "resolution_m": resolution_m,
        "crs": "EPSG:25832",
        "scene_dates": [str(b["meta"]["scene_date"]) for b in block_arrays],
        "composite_type": "single_date",
    }
    return cropped, out_meta


# ── STAC pull (future / full compositing path) ─────────────────────────────────

def pull_stac_composite(
    left: float,
    bottom: float,
    right: float,
    top: float,
    date_start: str,
    date_end: str,
    max_cloud_pct: int = 20,
    output_tif: Path | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Pull S2 L2A scenes from Element84 STAC and composite to a seasonal mean.
    Requires: pystac-client, odc-stac, rasterio.
    """
    from pyproj import Transformer
    from pystac_client import Client

    STAC_URL = "https://earth-search.aws.element84.com/v1"
    S2_COLLECTION = "sentinel-2-l2a"
    BAND_ASSETS = [
        "coastal", "blue", "green", "red",
        "rededge1", "rededge2", "rededge3", "nir",
        "nir08", "nir09", "swir16", "swir22",
    ]

    # Convert bbox to WGS84 for STAC search
    to_wgs84 = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    lon_min, lat_min = to_wgs84.transform(left, bottom)
    lon_max, lat_max = to_wgs84.transform(right, top)
    bbox_wgs84 = [lon_min, lat_min, lon_max, lat_max]

    print(f"  Searching STAC: {date_start} → {date_end}, cloud < {max_cloud_pct}%")
    client = Client.open(STAC_URL)
    search = client.search(
        collections=[S2_COLLECTION],
        bbox=bbox_wgs84,
        datetime=f"{date_start}/{date_end}",
        query={"eo:cloud_cover": {"lt": max_cloud_pct}},
        max_items=20,
    )
    items = list(search.items())
    if not items:
        raise RuntimeError(f"No S2 scenes found for bbox and date range {date_start}–{date_end}")

    print(f"  Found {len(items)} scenes — compositing to mean …")

    import odc.stac
    ds = odc.stac.load(
        items,
        bands=BAND_ASSETS,
        crs="EPSG:25832",
        resolution=10,
        bbox=bbox_wgs84,
        groupby="solar_day",
    )

    # Mean composite
    composite = ds.mean(dim="time").compute()
    data = np.stack([composite[b].values for b in BAND_ASSETS]).astype(np.float32)

    meta = {
        "left": left, "bottom": bottom, "right": right, "top": top,
        "resolution_m": 10.0,
        "crs": "EPSG:25832",
        "scene_dates": [item.datetime.strftime("%Y-%m-%d") for item in items],
        "composite_type": f"mean_{date_start}_{date_end}",
    }
    return data, meta


# ── Save GeoTIFF ──────────────────────────────────────────────────────────────

def save_geotiff(data: np.ndarray, meta: dict, output_tif: Path) -> None:
    """Save (12, H, W) array as a GeoTIFF in EPSG:25832."""
    n_bands, h, w = data.shape
    res = meta["resolution_m"]
    transform = from_bounds(
        meta["left"], meta["bottom"], meta["right"], meta["top"], w, h
    )
    output_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        output_tif,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=n_bands,
        dtype=data.dtype,
        crs=meta["crs"],
        transform=transform,
        compress="lzw",
    ) as dst:
        for i, band_name in enumerate(S2_BAND_NAMES):
            dst.write(data[i], i + 1)
            dst.update_tags(i + 1, name=band_name)

    print(f"  Saved GeoTIFF: {output_tif}  shape={data.shape}")
    print(f"  Composite type: {meta['composite_type']}")
    print(f"  Scene dates: {meta['scene_dates']}")


# ── Main ──────────────────────────────────────────────────────────────────────

def pull_corridor_s2(
    corridor_parquet: str | Path | None = None,
    s2_patches_dir: str | Path = DEFAULT_S2_PATCHES_DIR,
    output_tif: str | Path | None = None,
    line_name: str = DEFAULT_LINE_NAME,
    mode: str = "existing",  # "existing" | "stac"
    season: str = "none",    # "none" | "summer" | "winter"
    date_start: str | None = None,
    date_end: str | None = None,
) -> tuple[np.ndarray, dict]:
    paths = corridor_paths(line_name, REPO_ROOT)
    if corridor_parquet is None:
        corridor_parquet = paths["gt_parquet"]
    if output_tif is None:
        if season == "summer":
            output_tif = paths["s2_summer_tif"]
        elif season == "winter":
            output_tif = paths["s2_winter_tif"]
        else:
            output_tif = paths["s2_tif"]
    # Apply default date ranges for known seasons
    if season in SEASON_DATE_RANGES:
        default_start, default_end = SEASON_DATE_RANGES[season]
        if date_start is None:
            date_start = default_start
        if date_end is None:
            date_end = default_end
    else:
        if date_start is None:
            date_start = "2023-06-01"
        if date_end is None:
            date_end = "2023-08-31"
    corridor_parquet = Path(corridor_parquet)
    output_tif = Path(output_tif)

    print(f"\n{'='*60}")
    season_label = f", season={season}" if season != "none" else ""
    print(f"VegRisk — S2 Corridor Composite  (mode={mode}{season_label})")
    print(f"{'='*60}\n")

    left, bottom, right, top = corridor_bbox(corridor_parquet)
    print(f"Corridor bbox (EPSG:25832):")
    print(f"  x: {left:.0f} → {right:.0f}  ({right-left:.0f} m)")
    print(f"  y: {bottom:.0f} → {top:.0f}  ({top-bottom:.0f} m)\n")

    if mode == "existing":
        print("Loading from existing S2 block files …")
        data, meta = load_existing_blocks(Path(s2_patches_dir), left, bottom, right, top)
    elif mode == "stac":
        print("Pulling from Element84 STAC …")
        data, meta = pull_stac_composite(left, bottom, right, top, date_start, date_end)
    else:
        raise ValueError(f"mode must be 'existing' or 'stac', got {mode!r}")

    save_geotiff(data, meta, output_tif)
    print(f"\nDone.")
    return data, meta


# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--line-name", default=DEFAULT_LINE_NAME)
    p.add_argument("--corridor-parquet", default=None, help="Override input path")
    p.add_argument("--s2-patches-dir", default=str(DEFAULT_S2_PATCHES_DIR))
    p.add_argument("--output-tif", default=None, help="Override output path")
    p.add_argument("--mode", default="existing", choices=["existing", "stac"])
    p.add_argument(
        "--season", default="none", choices=["none", "summer", "winter"],
        help="Season to pull via STAC. Determines output filename and default date range. "
             "Ignored when --mode existing.",
    )
    p.add_argument("--date-start", default=None,
                   help="Override start date (YYYY-MM-DD). Defaults to season preset.")
    p.add_argument("--date-end", default=None,
                   help="Override end date (YYYY-MM-DD). Defaults to season preset.")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    pull_corridor_s2(
        corridor_parquet=args.corridor_parquet,
        s2_patches_dir=args.s2_patches_dir,
        output_tif=args.output_tif,
        line_name=args.line_name,
        mode=args.mode,
        season=args.season,
        date_start=args.date_start,
        date_end=args.date_end,
    )
