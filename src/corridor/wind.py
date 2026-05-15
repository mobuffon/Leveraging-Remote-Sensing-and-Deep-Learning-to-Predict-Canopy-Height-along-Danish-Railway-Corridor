"""
Phase 2c: Wind Climate
======================
Download ERA5 monthly-mean 10m wind data for the corridor bounding box,
compute a long-run mean wind speed climatology, and enrich corridor_gt.parquet
with wind_speed_ms and wind_scalar columns.

    wind_scalar = local_wind_speed / corridor_mean_wind_speed
        > 1.0  →  windier than corridor average → amplifies gap factor
        < 1.0  →  more sheltered               → dampens gap factor

Usage:
    python -m src.corridor.wind                        # full pipeline
    python -m src.corridor.wind --skip-download        # reuse existing ERA5 .nc
    python -m src.corridor.wind --years 2018 2019 2020 2021 2022 2023
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

REPO_ROOT = Path(__file__).resolve().parents[2]

from .config import DEFAULT_LINE_NAME, corridor_paths  # noqa: E402

# 10-year climatology — balances stationarity vs. recent climate
DEFAULT_YEARS = list(range(2014, 2024))

# Degrees of padding added to the corridor bbox for the ERA5 request
BBOX_PADDING_DEG = 1.0


# ── Corridor bbox ──────────────────────────────────────────────────────────────

def corridor_bbox_wgs84(parquet: Path) -> tuple[float, float, float, float]:
    """Return (lon_min, lat_min, lon_max, lat_max) in WGS84 from corridor_gt.parquet."""
    df = pd.read_parquet(parquet, columns=["x_utm", "y_utm"])
    to_wgs84 = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    lon_min, lat_min = to_wgs84.transform(float(df["x_utm"].min()), float(df["y_utm"].min()))
    lon_max, lat_max = to_wgs84.transform(float(df["x_utm"].max()), float(df["y_utm"].max()))
    return lon_min, lat_min, lon_max, lat_max


# ── ERA5 download ─────────────────────────────────────────────────────────────

def download_era5_wind(
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
    years: list[int],
    output_nc: Path,
) -> Path:
    """
    Download ERA5 monthly-mean 10m wind components (u10, v10) via CDS API.

    Requires ~/.cdsapirc with valid CDS credentials.
    Only downloads if the output file does not already exist.
    """
    import cdsapi

    output_nc.parent.mkdir(parents=True, exist_ok=True)

    if output_nc.exists():
        print(f"  ERA5 NetCDF already exists: {output_nc.name} — skipping download")
        return output_nc

    pad = BBOX_PADDING_DEG
    # CDS area format: [North, West, South, East]
    area = [
        round(lat_max + pad, 2),
        round(lon_min - pad, 2),
        round(lat_min - pad, 2),
        round(lon_max + pad, 2),
    ]

    print(f"  Requesting ERA5 monthly-mean 10m wind")
    print(f"  Area [N={area[0]}, W={area[1]}, S={area[2]}, E={area[3]}]")
    print(f"  Years: {years[0]}–{years[-1]}  ({len(years)} years × 12 months = {len(years)*12} time steps)")
    print(f"  This request is queued on the CDS server — may take a few minutes …")

    c = cdsapi.Client()
    c.retrieve(
        "reanalysis-era5-single-levels-monthly-means",
        {
            "product_type": ["monthly_averaged_reanalysis"],
            "variable": [
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
            ],
            "year": [str(y) for y in years],
            "month": [f"{m:02d}" for m in range(1, 13)],
            "time": ["00:00"],
            "area": area,
            "data_format": "netcdf",
            "download_format": "unarchived",
        },
        str(output_nc),
    )
    print(f"  Downloaded → {output_nc}")
    return output_nc


# ── Climatology ───────────────────────────────────────────────────────────────

def compute_wind_climatology(nc_path: Path, output_tif: Path) -> Path:
    """
    Read ERA5 NetCDF, compute long-run mean wind speed (m/s), save as GeoTIFF.

    wind_speed = sqrt(u10² + v10²), then averaged over all months.
    Output is in EPSG:4326 so it can be sampled at UTM points via pyproj.
    """
    import rasterio
    import xarray as xr
    from rasterio.transform import from_bounds

    print(f"  Reading {nc_path.name} …")
    ds = xr.open_dataset(nc_path)

    # ── Locate u10 / v10 variables (names vary slightly across CDS API versions)
    def _find_var(ds, candidates):
        for name in ds.data_vars:
            if any(c in name.lower() for c in candidates):
                return name
        raise RuntimeError(
            f"Cannot find wind variable among {list(ds.data_vars)}. "
            f"Expected one containing: {candidates}"
        )

    u_var = _find_var(ds, ["u10", "u_component"])
    v_var = _find_var(ds, ["v10", "v_component"])
    print(f"  Variables found: u={u_var!r}, v={v_var!r}")

    # ── Wind speed magnitude → mean over all time steps
    ws = np.sqrt(ds[u_var] ** 2 + ds[v_var] ** 2)

    time_dim = next((d for d in ws.dims if "time" in d.lower()), ws.dims[0])
    ws_mean = ws.mean(dim=time_dim).values.astype(np.float32)  # (lat, lon)

    # ── Coordinate arrays
    lats = ds["latitude"].values.astype(float)
    lons = ds["longitude"].values.astype(float)

    # ERA5 delivers latitudes north-first (descending); flip to south-first for
    # rasterio (origin = bottom-left)
    if lats[0] > lats[-1]:
        ws_mean = ws_mean[::-1, :]
        lat_min_val, lat_max_val = float(lats[-1]), float(lats[0])
    else:
        lat_min_val, lat_max_val = float(lats[0]), float(lats[-1])

    lon_min_val, lon_max_val = float(lons[0]), float(lons[-1])

    h, w = ws_mean.shape
    print(f"  Grid: {h} lat × {w} lon")
    print(f"  Wind speed (m/s): min={ws_mean.min():.2f}  mean={ws_mean.mean():.2f}  max={ws_mean.max():.2f}")

    transform = from_bounds(lon_min_val, lat_min_val, lon_max_val, lat_max_val, w, h)

    output_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        output_tif, "w",
        driver="GTiff",
        height=h, width=w,
        count=1,
        dtype=ws_mean.dtype,
        crs="EPSG:4326",
        transform=transform,
        compress="lzw",
    ) as dst:
        dst.write(ws_mean, 1)
        dst.update_tags(1, description="ERA5 long-run mean 10m wind speed (m/s)")

    ds.close()
    print(f"  Saved wind climatology → {output_tif}")
    return output_tif


# ── Point sampling ────────────────────────────────────────────────────────────

def sample_wind_at_points(
    wind_tif: Path,
    xs_utm: np.ndarray,
    ys_utm: np.ndarray,
) -> np.ndarray:
    """
    Bilinearly sample mean wind speed at UTM corridor points from the ERA5 GeoTIFF.

    ERA5 is in EPSG:4326; corridor points are in EPSG:25832.
    Returns float32 array of wind speeds (m/s), one per point.
    """
    import rasterio
    from scipy.interpolate import RegularGridInterpolator

    # Reproject points to WGS84
    to_wgs84 = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    lons, lats = to_wgs84.transform(xs_utm.astype(float), ys_utm.astype(float))

    with rasterio.open(wind_tif) as src:
        data = src.read(1).astype(np.float64)  # (H, W)
        tf = src.transform
        h, w = data.shape

    # Pixel-centre coordinates of the raster (ascending lat because we flipped on write)
    raster_lons = np.array([tf.c + (j + 0.5) * tf.a for j in range(w)])
    raster_lats = np.array([tf.f + (i + 0.5) * tf.e for i in range(h)])

    # Ensure strictly ascending for RegularGridInterpolator
    if raster_lats[0] > raster_lats[-1]:
        raster_lats = raster_lats[::-1]
        data = data[::-1, :]

    fallback = float(np.nanmean(data))
    interp = RegularGridInterpolator(
        (raster_lats, raster_lons),
        data,
        method="linear",
        bounds_error=False,
        fill_value=fallback,   # corridor points very close to raster edge → use mean
    )

    wind_speeds = interp(np.column_stack([lats, lons]))
    return wind_speeds.astype(np.float32)


# ── Enrich corridor_gt.parquet ────────────────────────────────────────────────

def add_wind_to_corridor(
    gt_parquet: Path | None = None,
    wind_tif: Path | None = None,
    output_parquet: Path | None = None,
) -> pd.DataFrame:
    """
    Sample ERA5 wind climatology at each corridor point, compute wind_scalar,
    and enrich corridor_gt.parquet.

    Added columns:
        wind_speed_ms  (float32) — local ERA5 mean 10m wind speed
        wind_scalar    (float32) — wind_speed_ms / corridor_mean_wind_speed
                                   clipped to [WIND_SCALAR_MIN, WIND_SCALAR_MAX]
    """
    from .config import WIND_SCALAR_MAX, WIND_SCALAR_MIN

    print(f"\n{'='*60}")
    print("VegRisk — Wind Climate Sampling")
    print(f"{'='*60}\n")

    df = pd.read_parquet(gt_parquet)
    print(f"Loaded {len(df):,} points from {gt_parquet.name}")

    print(f"\nSampling wind from {wind_tif.name} …")
    xs = df["x_utm"].to_numpy()
    ys = df["y_utm"].to_numpy()
    wind_speeds = sample_wind_at_points(wind_tif, xs, ys)

    corridor_mean = float(np.mean(wind_speeds))
    print(f"  Corridor mean wind speed : {corridor_mean:.2f} m/s")
    print(f"  Range                    : {wind_speeds.min():.2f} – {wind_speeds.max():.2f} m/s")

    wind_scalar = np.clip(
        wind_speeds / corridor_mean,
        WIND_SCALAR_MIN,
        WIND_SCALAR_MAX,
    ).astype(np.float32)

    print(f"  wind_scalar range        : {wind_scalar.min():.3f} – {wind_scalar.max():.3f}")

    df = df.copy()
    df["wind_speed_ms"] = wind_speeds.round(3)
    df["wind_scalar"] = wind_scalar.round(4)

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)
    print(f"\nSaved → {output_parquet}  ({len(df):,} rows)")
    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def pull_wind_climate(
    gt_parquet: str | Path | None = None,
    wind_dir: str | Path | None = None,
    output_parquet: str | Path | None = None,
    line_name: str = DEFAULT_LINE_NAME,
    years: list[int] = DEFAULT_YEARS,
    skip_download: bool = False,
) -> pd.DataFrame:
    """
    Full pipeline:
        1. Derive corridor bbox → 2. Download ERA5 → 3. Compute climatology
        → 4. Sample & enrich corridor_gt.parquet

    Parameters
    ----------
    gt_parquet     : path to corridor_gt.parquet (input + output)
    wind_dir       : directory for ERA5 .nc and wind mean GeoTIFF
    output_parquet : where to write the enriched parquet (default: overwrites gt_parquet)
    years          : list of years to include in the climatology
    skip_download  : if True and ERA5 .nc exists, skip the CDS download step
    """
    paths = corridor_paths(line_name, REPO_ROOT)
    if gt_parquet is None:
        gt_parquet = paths["gt_parquet"]
    if wind_dir is None:
        wind_dir = paths["wind_dir"]
    if output_parquet is None:
        output_parquet = paths["gt_parquet"]   # enrich in-place
    gt_parquet = Path(gt_parquet)
    wind_dir = Path(wind_dir)
    output_parquet = Path(output_parquet)
    era5_nc = wind_dir / "era5_corridor_wind.nc"
    wind_tif = wind_dir / "era5_wind_mean.tif"

    print(f"\n{'='*60}")
    print(f"VegRisk — Wind Climate Pipeline")
    print(f"  Climatology years : {years[0]}–{years[-1]}")
    print(f"  Wind dir          : {wind_dir}")
    print(f"{'='*60}\n")

    # 1. Corridor bbox
    print("[1/4] Reading corridor bbox …")
    lon_min, lat_min, lon_max, lat_max = corridor_bbox_wgs84(gt_parquet)
    print(f"  WGS84: lon {lon_min:.3f}°–{lon_max:.3f}°E  lat {lat_min:.3f}°–{lat_max:.3f}°N")

    # 2. ERA5 download
    if skip_download and era5_nc.exists():
        print(f"\n[2/4] Skipping download — using {era5_nc.name}")
    else:
        print("\n[2/4] Downloading ERA5 wind …")
        download_era5_wind(lon_min, lat_min, lon_max, lat_max, years, era5_nc)

    # 3. Climatology GeoTIFF
    print("\n[3/4] Computing wind speed climatology …")
    compute_wind_climatology(era5_nc, wind_tif)

    # 4. Enrich corridor_gt.parquet
    print("\n[4/4] Sampling wind and enriching corridor_gt.parquet …")
    df = add_wind_to_corridor(gt_parquet, wind_tif, output_parquet)

    print(f"\nDone. Re-run risk_factors.py and grid.py to propagate wind calibration.")
    return df


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download ERA5 wind climatology and enrich corridor_gt.parquet."
    )
    p.add_argument("--line-name", default=DEFAULT_LINE_NAME)
    p.add_argument("--gt-parquet", default=None, help="Override input path")
    p.add_argument("--wind-dir", default=None, help="Override wind data directory")
    p.add_argument("--output", default=None, help="Override output path")
    p.add_argument(
        "--years", nargs="+", type=int, default=DEFAULT_YEARS,
        help="Years to include in the ERA5 climatology (default: 2014–2023)",
    )
    p.add_argument(
        "--skip-download", action="store_true",
        help="Skip the CDS download if era5_corridor_wind.nc already exists",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    pull_wind_climate(
        gt_parquet=args.gt_parquet,
        wind_dir=args.wind_dir,
        output_parquet=args.output,
        line_name=args.line_name,
        years=args.years,
        skip_download=args.skip_download,
    )
