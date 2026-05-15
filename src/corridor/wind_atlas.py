"""
Phase 0: Global Wind Atlas (GWA3) Weibull Parameter Download + Corridor Sampling
==================================================================================
Downloads GWA3 Weibull A (scale, m/s) and k (shape) at 50 m height for Denmark,
samples them at corridor point coordinates, and projects A down to canopy height
using the power-law height correction from Mikkelsen (2007) / Gardiner (2006).

Height projection (Mikkelsen 2007, Eq 3.1):
    A_h = A_50m × (h / 50) ^ γ      γ = 0.20 (roughness class 2, agricultural)

This gives the Weibull scale parameter at the actual canopy height of each tree,
which is the input needed for the Stormfald exceedance probability (Phase 2).

GWA3 source:
    Global Wind Atlas v3 — DTU Wind Energy / Energistyrelsen (2023)
    Derived from MERRA-2 reanalysis (1980–2016), WRF downscaling, 250 m grid.
    Equivalent to the EMD/Risø Danish Wind Resource Map (200 m) used in Mikkelsen
    (2007), but 25 years newer and at a slightly finer resolution.

Output columns added to corridor_gt.parquet:
    weibull_A_50m   — GWA3 Weibull scale parameter at 50 m (m/s)
    weibull_k       — GWA3 Weibull shape parameter (dimensionless)
    weibull_A_h     — A projected to canopy height via power law (m/s)

Usage:
    python -m src.corridor.wind_atlas --line-name "Lunderskov-Esbjerg-banen"
    python -m src.corridor.wind_atlas --all-lines
    python -m src.corridor.wind_atlas --skip-download  # reuse cached GeoTIFFs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

REPO_ROOT = Path(__file__).resolve().parents[2]

from .config import (  # noqa: E402
    DEFAULT_LINE_NAME,
    STORMFALD_MIN_HEIGHT_M,
    corridor_paths,
)

# ── Constants ──────────────────────────────────────────────────────────────────

# GWA3 reference height for Weibull parameters
GWA3_REF_HEIGHT_M: float = 50.0

# Wind gradient exponent γ (Mikkelsen 2007, Eq 3.1 / European Wind Atlas)
# Class 2 (agricultural/mixed) — appropriate for Danish railway corridors
# crossing open farmland. Documented default; adjust per-line if needed.
ROUGHNESS_GAMMA: float = 0.20

# GWA3 GeoTIFFs are shared across all lines (cover all of Denmark).
# Stored once in data/wind/gwa3/ rather than duplicated per-line slug.
GWA3_DIR: Path = REPO_ROOT / "app" / "data" / "wind" / "gwa3"
GWA3_A_FILE: Path = GWA3_DIR / "gwa3_weibull_A_50m.tif"
GWA3_K_FILE: Path = GWA3_DIR / "gwa3_weibull_k_50m.tif"

# GWA3 country download API — Denmark (DNK), Weibull parameters at 50 m
_GWA3_BASE = "https://globalwindatlas.info/api/gis/country/DNK"
GWA3_URLS: dict[str, str] = {
    "A": f"{_GWA3_BASE}/combined-Weibull-A/50",
    "k": f"{_GWA3_BASE}/combined-Weibull-k/50",
}

# Lines to process when --all-lines is passed.
# Scope re-extended on 2026-05-09 to the full Frederikshavn–Aalborg–Hobro
# corridor backbone within the 16-tile northern-Jutland GT bbox.  See
# STORMFALD_REVIEW_ISSUES_260509.md and SUMMARY_260510.md §1 for context.
ALL_LINES = [
    "Vendsysselbanen",
    "Østjyske Længdebane",
]


# ── Download ───────────────────────────────────────────────────────────────────

def download_gwa3(skip_if_exists: bool = True) -> tuple[Path, Path]:
    """
    Download GWA3 Weibull A and k GeoTIFFs for Denmark.

    Files are stored in data/wind/gwa3/ and shared across all corridor lines.
    Returns (A_tif_path, k_tif_path).
    """
    import requests

    GWA3_DIR.mkdir(parents=True, exist_ok=True)

    targets = {"A": GWA3_A_FILE, "k": GWA3_K_FILE}

    for param, dest in targets.items():
        if skip_if_exists and dest.exists():
            print(f"  [GWA3] {dest.name} already exists — skipping download")
            continue

        url = GWA3_URLS[param]
        print(f"  [GWA3] Downloading Weibull {param} from:\n         {url}")

        try:
            resp = requests.get(
                url,
                headers={
                    "Accept": "image/tiff,application/octet-stream,*/*",
                    "User-Agent": "VegRisk/1.0 (corridor wind atlas pipeline)",
                },
                timeout=120,
                stream=True,
            )
            resp.raise_for_status()

            # Verify we got a GeoTIFF (content-type or magic bytes)
            content_type = resp.headers.get("Content-Type", "")
            chunk0 = b""
            with open(dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 20):  # 1 MB chunks
                    if not chunk0:
                        chunk0 = chunk[:4]
                    f.write(chunk)

            # GeoTIFF magic: II (little-endian TIFF) or MM (big-endian)
            if chunk0[:2] not in (b"II", b"MM"):
                dest.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Response is not a GeoTIFF (first bytes: {chunk0[:8]!r}). "
                    f"Content-Type was: {content_type!r}"
                )

            size_mb = dest.stat().st_size / 1e6
            print(f"  [GWA3] Saved {dest.name} ({size_mb:.1f} MB)")

        except requests.RequestException as e:
            dest.unlink(missing_ok=True)
            _download_fallback_instructions(param, dest, str(e))
            raise SystemExit(1) from e
        except RuntimeError as e:
            _download_fallback_instructions(param, dest, str(e))
            raise SystemExit(1) from e

    return GWA3_A_FILE, GWA3_K_FILE


def _download_fallback_instructions(param: str, dest: Path, error: str) -> None:
    print(f"\n  [GWA3] Download failed for Weibull {param}: {error}")
    print(f"""
  Manual download instructions:
  ─────────────────────────────
  1. Go to: https://globalwindatlas.info/en/download/gis-files
  2. Select country: Denmark (DNK)
  3. Select layer:   Weibull {param} — 50 m
  4. Download the GeoTIFF and save it to:
       {dest}

  Alternatively, download both files from DTU Figshare (no login required):
  https://data.dtu.dk/articles/dataset/Global_Wind_Atlas_v3/9420803
  Look for files named: gwa3_DNK_*-Weibull-{param}_50m.tif (or similar)
  Save both to: {GWA3_DIR}/
    """)


# ── Raster sampling ────────────────────────────────────────────────────────────

def sample_raster_at_points(
    tif_path: Path,
    xs_utm: np.ndarray,
    ys_utm: np.ndarray,
) -> np.ndarray:
    """
    Bilinearly sample a GeoTIFF (EPSG:4326) at UTM-32N corridor point coordinates.

    Reuses the RegularGridInterpolator approach from wind.py for consistency.
    Returns float32 array, one value per point.
    """
    import rasterio
    from scipy.interpolate import RegularGridInterpolator

    to_wgs84 = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    lons, lats = to_wgs84.transform(xs_utm.astype(float), ys_utm.astype(float))

    with rasterio.open(tif_path) as src:
        data = src.read(1).astype(np.float64)
        tf = src.transform
        h, w = data.shape
        nodata = src.nodata

    if nodata is not None:
        data[data == nodata] = np.nan

    raster_lons = np.array([tf.c + (j + 0.5) * tf.a for j in range(w)])
    raster_lats = np.array([tf.f + (i + 0.5) * tf.e for i in range(h)])

    if raster_lats[0] > raster_lats[-1]:
        raster_lats = raster_lats[::-1]
        data = data[::-1, :]

    fallback = float(np.nanmean(data))
    interp = RegularGridInterpolator(
        (raster_lats, raster_lons),
        data,
        method="linear",
        bounds_error=False,
        fill_value=fallback,
    )

    values = interp(np.column_stack([lats, lons]))
    return values.astype(np.float32)


# ── Height projection ──────────────────────────────────────────────────────────

def project_weibull_A_to_height(
    A_ref: np.ndarray,
    h_canopy: np.ndarray,
    h_ref: float = GWA3_REF_HEIGHT_M,
    gamma: float = ROUGHNESS_GAMMA,
) -> np.ndarray:
    """
    Project Weibull scale parameter A from reference height to canopy height.

    Mikkelsen (2007) Eq 3.1 / Gardiner (2006):
        A_h = A_ref × (h_canopy / h_ref) ^ gamma

    gamma = 0.20 (roughness class 2, agricultural) — default for Danish
    railway corridors crossing open farmland. Documented in config constants.

    Trees below 1 m are clamped to 1 m to avoid division issues.
    """
    h = np.clip(np.asarray(h_canopy, dtype=np.float64), 1.0, None)
    return (np.asarray(A_ref, dtype=np.float64) * (h / h_ref) ** gamma).astype(np.float32)


# ── Enrich corridor_gt.parquet ────────────────────────────────────────────────

def add_weibull_to_corridor(
    line_name: str = DEFAULT_LINE_NAME,
    gt_parquet: Path | None = None,
    a_tif: Path = GWA3_A_FILE,
    k_tif: Path = GWA3_K_FILE,
) -> pd.DataFrame:
    """
    Sample GWA3 Weibull parameters at corridor points and write back to
    corridor_gt.parquet.

    Added columns:
        weibull_A_50m  — GWA3 scale parameter at 50 m reference height (m/s)
        weibull_k      — GWA3 shape parameter (dimensionless)
        weibull_A_h    — A projected to canopy height via power law (m/s)
    """
    paths = corridor_paths(line_name, REPO_ROOT)
    if gt_parquet is None:
        gt_parquet = paths["gt_parquet"]
    gt_parquet = Path(gt_parquet)

    print(f"\n{'='*60}")
    print(f"VegRisk — GWA3 Weibull Sampling")
    print(f"  Line       : {line_name}")
    print(f"  Input      : {gt_parquet.name}")
    print(f"  GWA3 A     : {a_tif.name}")
    print(f"  GWA3 k     : {k_tif.name}")
    print(f"  Projection : A_h = A_50m × (h/50)^{ROUGHNESS_GAMMA}  (Class 2, agricultural)")
    print(f"{'='*60}\n")

    df = pd.read_parquet(gt_parquet)
    print(f"Loaded {len(df):,} points")

    # Gate widens to (GT_height ≥ 15) OR (predicted_height ≥ 15) when the
    # predicted column is available — so cells that flip into Branch 2 only
    # under the dashboard's "Model Predicted" toggle still get a real Weibull
    # sample, instead of falling through to a silent fillna later.  See
    # PIPELINE_ISSUES_260504 §C5.
    h_all = df["canopy_height_m"].to_numpy()
    if "height_predicted" in df.columns:
        h_pred_all = df["height_predicted"].fillna(0.0).to_numpy()
        b2_mask = (h_all >= STORMFALD_MIN_HEIGHT_M) | (h_pred_all >= STORMFALD_MIN_HEIGHT_M)
        gate_desc = (
            f"Branch 2 gate (GT_h ≥ {STORMFALD_MIN_HEIGHT_M:.0f} m OR "
            f"predicted_h ≥ {STORMFALD_MIN_HEIGHT_M:.0f} m)"
        )
    else:
        b2_mask = h_all >= STORMFALD_MIN_HEIGHT_M
        gate_desc = f"Branch 2 gate (GT_h ≥ {STORMFALD_MIN_HEIGHT_M:.0f} m)"
    n_total = len(df)
    n_b2 = int(b2_mask.sum())
    print(f"{gate_desc}: {n_b2:,} / {n_total:,} cells ({n_b2/max(n_total,1)*100:.2f}%)")

    A_50m_full = np.full(n_total, np.nan, dtype=np.float64)
    k_full     = np.full(n_total, np.nan, dtype=np.float64)
    A_h_full   = np.full(n_total, np.nan, dtype=np.float64)

    if n_b2 > 0:
        xs = df.loc[b2_mask, "x_utm"].to_numpy()
        ys = df.loc[b2_mask, "y_utm"].to_numpy()

        print("Sampling Weibull A (50 m) …")
        A_50m = sample_raster_at_points(a_tif, xs, ys)
        print(f"  A_50m: {A_50m.min():.2f} – {A_50m.max():.2f} m/s  (mean {A_50m.mean():.2f})")

        print("Sampling Weibull k …")
        k_vals = sample_raster_at_points(k_tif, xs, ys)
        print(f"  k:     {k_vals.min():.3f} – {k_vals.max():.3f}  (mean {k_vals.mean():.3f})")

        print("Projecting A to canopy height …")
        h_b2 = h_all[b2_mask]
        A_h = project_weibull_A_to_height(A_50m, h_b2)
        print(f"  A_h:   {A_h.min():.2f} – {A_h.max():.2f} m/s  (mean {A_h.mean():.2f})")

        A_50m_full[b2_mask] = A_50m
        k_full[b2_mask]     = k_vals
        A_h_full[b2_mask]   = A_h

    # Drop existing columns if re-running
    for col in ("weibull_A_50m", "weibull_k", "weibull_A_h"):
        if col in df.columns:
            df = df.drop(columns=[col])

    df["weibull_A_50m"] = np.round(A_50m_full, 3)
    df["weibull_k"]     = np.round(k_full, 4)
    df["weibull_A_h"]   = np.round(A_h_full, 3)

    df.to_parquet(gt_parquet, index=False)
    print(f"\nSaved → {gt_parquet}  "
          f"(added weibull_A_50m, weibull_k, weibull_A_h — Branch 2 only; NaN for h < {STORMFALD_MIN_HEIGHT_M:.0f} m)")
    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def run(
    line_name: str = DEFAULT_LINE_NAME,
    all_lines: bool = False,
    skip_download: bool = False,
) -> None:
    print(f"\n{'='*60}")
    print("VegRisk — Wind Atlas Pipeline (Phase 0)")
    print(f"{'='*60}\n")

    # Step 1: Download GWA3 GeoTIFFs (once, shared across all lines)
    print("[1/2] Downloading GWA3 Weibull rasters for Denmark …")
    a_tif, k_tif = download_gwa3(skip_if_exists=skip_download)

    # Step 2: Sample at corridor points for each line
    lines = ALL_LINES if all_lines else [line_name]
    print(f"\n[2/2] Sampling at corridor points for {len(lines)} line(s) …")
    for ln in lines:
        add_weibull_to_corridor(line_name=ln, a_tif=a_tif, k_tif=k_tif)

    print("\nDone. Re-run risk_factors.py and grid.py to propagate Weibull parameters.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download GWA3 Weibull wind parameters and sample at corridor points."
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--line-name", default=DEFAULT_LINE_NAME)
    g.add_argument("--all-lines", action="store_true",
                   help="Process all three active corridor lines")
    p.add_argument(
        "--skip-download", action="store_true",
        help="Reuse cached GeoTIFFs if they already exist in data/wind/gwa3/",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(
        line_name=args.line_name,
        all_lines=args.all_lines,
        skip_download=args.skip_download,
    )
