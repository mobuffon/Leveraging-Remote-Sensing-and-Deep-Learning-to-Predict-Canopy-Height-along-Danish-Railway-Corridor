"""
Prepare CHM ground truth patches and matching Sentinel‑2 patches.

Pipeline (single 10×10 km block):
1. Read all DSM/DTM 1 km tiles in the configured folders.
2. Build a DSM/DTM mosaic and compute CHM = max(DSM − DTM, 0).
3. Derive a single LiDAR acquisition date from the filesystem *creation time*
   of one DSM tile (macOS: st_birthtime; fallback: st_mtime).
4. Extract 4 non‑overlapping 2.24×2.24 km windows from the 10×10 km CHM
   (corners of the mosaic).
5. For each window:
   - Downsample CHM to 10 m (224×224), 5 m (448×448), 2.5 m (896×896)
   - Save GeoTIFFs in gt_height_10m / gt_height_5m / gt_height_2_5m
     with filenames that encode block, window indices, and DATE.
6. For the same 4 locations, use Sentinel2Catalog to fetch Sentinel‑2 patches
   around the LiDAR date and save them as NPZ with 12 bands
   (C,H,W) = (12, 224, 224), using the same base name as the CHM GT.

Run this script from the project root:
    python -m src.data_prep.prepare_chm_s2_patches
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.merge import merge
from rasterio.windows import Window, bounds as window_bounds

from src.ml_framework.sentinel2_catalog import Sentinel2Catalog


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Input DSM/DTM folders (1 km tiles)
DSM_ROOT_DIR = PROJECT_ROOT / "data" / "raw" / "test" / "DSM_614_65_TIF_UTM32-ETRS89"
DTM_ROOT_DIR = PROJECT_ROOT / "data" / "raw" / "test" / "DTM_614_65_TIF_UTM32-ETRS89"

# Output CHM GT directories
OUT_GT_10M_DIR = PROJECT_ROOT / "data" / "gt_height_10m"
OUT_GT_5M_DIR = PROJECT_ROOT / "data" / "gt_height_5m"
OUT_GT_2_5M_DIR = PROJECT_ROOT / "data" / "gt_height_2_5m"

# Output Sentinel‑2 NPZ directory
S2_OUT_DIR = PROJECT_ROOT / "data" / "s2_patches_224_ml"

for d in [OUT_GT_10M_DIR, OUT_GT_5M_DIR, OUT_GT_2_5M_DIR, S2_OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)


@dataclass
class PatchMeta:
    idx: int
    row_off: int
    col_off: int
    bounds_utm: Tuple[float, float, float, float]  # left, bottom, right, top in EPSG:25832


def get_creation_datetime(path: Path) -> datetime:
    """
    Return file creation time as datetime in UTC.

    On macOS, st_birthtime is the real creation time.
    On other systems, we fall back to st_mtime.
    """
    st = path.stat()
    ts = getattr(st, "st_birthtime", None)
    if ts is None:
        ts = st.st_mtime
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def derive_block_id(dsm_root: Path) -> str:
    """
    Extract a short block identifier from the DSM folder name.

    Example: DSM_614_65_TIF_UTM32-ETRS89 -> 614_65
    """
    parts = dsm_root.name.split("_")
    if len(parts) >= 3:
        return f"{parts[1]}_{parts[2]}"
    return dsm_root.name


def build_mosaic(root_dir: Path, prefix: str) -> Tuple[np.ndarray, rasterio.Affine, CRS, float | None]:
    """Merge all {prefix}_1km_*.tif into a single mosaic."""
    tif_paths = sorted(root_dir.glob(f"{prefix}_1km_*.tif"))
    if not tif_paths:
        raise FileNotFoundError(f"No {prefix}_1km_*.tif found in {root_dir}")

    srcs = [rasterio.open(p) for p in tif_paths]
    mosaic, transform = merge(srcs)
    crs = srcs[0].crs
    nodata = srcs[0].nodata
    for s in srcs:
        s.close()
    # mosaic has shape (1, H, W)
    return mosaic[0], transform, CRS.from_wkt(crs.to_wkt()), nodata


def build_chm_mosaic() -> tuple[np.ndarray, rasterio.Affine, CRS, np.ndarray]:
    """Build CHM mosaic and validity mask from DSM/DTM tiles."""
    print("Building DSM mosaic...")
    dsm_mosaic, dsm_transform, mosaic_crs, dsm_nodata = build_mosaic(DSM_ROOT_DIR, "DSM")
    print("Building DTM mosaic...")
    dtm_mosaic, dtm_transform, _, dtm_nodata = build_mosaic(DTM_ROOT_DIR, "DTM")

    if dsm_transform != dtm_transform or dsm_mosaic.shape != dtm_mosaic.shape:
        raise ValueError("DSM and DTM mosaics must share the same grid.")

    valid = np.ones_like(dsm_mosaic, dtype=bool)
    if dsm_nodata is not None:
        valid &= dsm_mosaic != dsm_nodata
    if dtm_nodata is not None:
        valid &= dtm_mosaic != dtm_nodata
    valid &= np.isfinite(dsm_mosaic) & np.isfinite(dtm_mosaic)

    chm = dsm_mosaic.astype(np.float32) - dtm_mosaic.astype(np.float32)
    chm = np.clip(chm, 0, None)
    chm[~valid] = 0.0

    print("CHM mosaic shape (H, W):", chm.shape)
    return chm, dsm_transform, mosaic_crs, valid


def compute_patch_windows(
    chm: np.ndarray,
    transform: rasterio.Affine,
    side_m: float = 2240.0,
) -> List[PatchMeta]:
    """Compute 4 corner windows of size side_m × side_m in the CHM mosaic."""
    res_x, res_y = transform.a, -transform.e  # positive
    win_w = int(round(side_m / res_x))
    win_h = int(round(side_m / res_y))

    H, W = chm.shape
    print("Pixel size (m):", res_x, res_y)
    print("Window (pixels):", win_h, "x", win_w)

    if win_h > H or win_w > W:
        raise ValueError("2.24 km window is larger than the mosaic extent.")

    windows_rc = [
        (0, 0),
        (0, W - win_w),
        (H - win_h, 0),
        (H - win_h, W - win_w),
    ]

    metas: List[PatchMeta] = []
    for idx, (row_off, col_off) in enumerate(windows_rc):
        row_off = int(row_off)
        col_off = int(col_off)
        window = Window(col_off=col_off, row_off=row_off, width=win_w, height=win_h)
        left, bottom, right, top = window_bounds(window, transform)
        metas.append(
            PatchMeta(
                idx=idx,
                row_off=row_off,
                col_off=col_off,
                bounds_utm=(left, bottom, right, top),
            )
        )
        print(f"Location {idx}: window origin (row, col)=({row_off}, {col_off})")
    return metas


def save_chm_gt_patches(
    chm: np.ndarray,
    valid: np.ndarray,
    transform: rasterio.Affine,
    crs: CRS,
    metas: Iterable[PatchMeta],
    block_id: str,
    gt_date: datetime,
) -> None:
    """Save CHM GT GeoTIFFs at 10 m, 5 m, 2.5 m for each 2.24 km window."""
    date_token = gt_date.strftime("%Y%m%d")

    for meta in metas:
        row_off, col_off = meta.row_off, meta.col_off
        left, bottom, right, top = meta.bounds_utm

        window = Window(col_off=col_off, row_off=row_off,
                        width=int(round((right - left) / transform.a)),
                        height=int(round((top - bottom) / -transform.e)))

        chm_patch = chm[row_off:row_off + window.height, col_off:col_off + window.width].astype(np.float32)

        # Downsample using rasterio's reproject via a temporary in-memory dataset
        # 10 m (224×224), 5 m (448×448), 2.5 m (896×896)
        sizes = {
            "10m_224": (224, 224),
            "5m_448": (448, 448),
            "2_5m_896": (896, 896),
        }

        from rasterio.warp import reproject, Resampling

        src_transform = transform * rasterio.Affine.translation(col_off, row_off)
        for key, (out_h, out_w) in sizes.items():
            dst = np.zeros((out_h, out_w), dtype=np.float32)
            dst_res = (float(right - left) / out_w, float(top - bottom) / out_h)
            dst_transform = rasterio.transform.from_origin(left, top, dst_res[0], dst_res[1])

            reproject(
                source=chm_patch,
                destination=dst,
                src_transform=src_transform,
                src_crs=crs,
                dst_transform=dst_transform,
                dst_crs=crs,
                resampling=Resampling.bilinear,
            )

            base_name = f"CHM_{block_id}_r{row_off}_c{col_off}_d{date_token}_10x10km_loc{meta.idx}"
            if key.startswith("10m"):
                out_path = OUT_GT_10M_DIR / f"{base_name}_10m_224.tif"
            elif key.startswith("5m"):
                out_path = OUT_GT_5M_DIR / f"{base_name}_5m_448.tif"
            else:
                out_path = OUT_GT_2_5M_DIR / f"{base_name}_2_5m_896.tif"

            profile = {
                "driver": "GTiff",
                "height": dst.shape[0],
                "width": dst.shape[1],
                "count": 1,
                "dtype": dst.dtype,
                "crs": crs,
                "transform": dst_transform,
                "nodata": 0.0,
                "compress": "lzw",
            }
            with rasterio.open(out_path, "w", **profile) as dst_ds:
                dst_ds.write(dst, 1)

            print(f"  [GT] Saved {out_path}")


def save_s2_npz_patches(
    metas: Iterable[PatchMeta],
    block_id: str,
    gt_date: datetime,
    crs: CRS,
) -> None:
    """Use Sentinel2Catalog to fetch Sentinel‑2 patches and save NPZ files."""
    # Transformer from UTM32 / EPSG:25832 to WGS84
    utm_to_wgs84 = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)

    catalog = Sentinel2Catalog(
        cache_dir=S2_OUT_DIR,
        bands=None,  # use default 12 Sentinel‑2 bands
        cloud_threshold=20.0,
        source="sentinel2",
    )

    patch_size_m = 2240.0  # 2.24 km
    tolerance_days = 60

    for meta in metas:
        left, bottom, right, top = meta.bounds_utm
        # Center of window in UTM
        cx = (left + right) / 2.0
        cy = (bottom + top) / 2.0
        lon, lat = utm_to_wgs84.transform(cx, cy)

        date_token = gt_date.strftime("%Y%m%d")
        base_name = f"CHM_{block_id}_r{meta.row_off}_c{meta.col_off}_d{date_token}_10x10km_loc{meta.idx}"
        out_npz = S2_OUT_DIR / f"{base_name}_S2_12bands_224.npz"

        if out_npz.exists():
            print(f"  [S2] skip {out_npz.name} (exists)")
            continue

        print(f"  [S2] Fetching patch for {base_name} at (lat, lon)=({lat:.6f}, {lon:.6f})")
        patch = catalog.get_patch(
            lat=lat,
            lon=lon,
            date=gt_date,
            size_m=patch_size_m,
            tolerance_days=tolerance_days,
            force_download=False,
        )
        if patch is None:
            print(f"  [S2] No suitable Sentinel‑2 image for {base_name}")
            continue

        data = patch.data.astype(np.float32)
        np.savez_compressed(
            out_npz,
            data=data,
            bands=np.array(patch.bands),
            timestamp=patch.timestamp.isoformat(),
            cloud_cover=np.array(patch.cloud_cover, dtype=np.float32),
            centroid_lat=np.array(patch.centroid_lat, dtype=np.float32),
            centroid_lon=np.array(patch.centroid_lon, dtype=np.float32),
            size_m=np.array(patch.size_m, dtype=np.float32),
        )
        print(f"  [S2] Saved {out_npz}")


def main() -> None:
    if not DSM_ROOT_DIR.exists() or not DTM_ROOT_DIR.exists():
        raise FileNotFoundError(f"DSM/DTM root dirs not found: {DSM_ROOT_DIR}, {DTM_ROOT_DIR}")

    # 1) Derive GT date from filesystem creation time of one DSM tile
    example_dsm = next(DSM_ROOT_DIR.glob("DSM_1km_*.tif"), None)
    if example_dsm is None:
        raise FileNotFoundError(f"No DSM_1km_*.tif found in {DSM_ROOT_DIR}")
    gt_date = get_creation_datetime(example_dsm)
    print("LiDAR acquisition date (from file creation time):", gt_date.isoformat())

    block_id = derive_block_id(DSM_ROOT_DIR)
    print("Block id:", block_id)

    # 2) Build CHM mosaic
    chm, transform, crs, valid = build_chm_mosaic()

    # 3) Compute 4 2.24×2.24 km windows
    metas = compute_patch_windows(chm, transform, side_m=2240.0)

    # 4) Save CHM GT patches at 10 m / 5 m / 2.5 m
    save_chm_gt_patches(chm, valid, transform, crs, metas, block_id, gt_date)

    # 5) Save Sentinel‑2 NPZ patches with matching base names
    save_s2_npz_patches(metas, block_id, gt_date, crs)

    print("Done. CHM GT and Sentinel‑2 patches prepared.")


if __name__ == "__main__":
    # Ensure project root is on sys.path for src imports when running as a script
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    main()

