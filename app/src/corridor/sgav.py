"""
Phase 2d: SGAV Species Validation
===================================
Download Digitalt Skovkort (SGAV) forest polygons from Miljøstyrelsen's WFS,
spatially join them to corridor grid cells, and produce a confusion matrix
comparing TreeSatAI predicted genus against SGAV registered species group.

The SGAV WFS endpoint is publicly accessible — no authentication required.

Output files (written to data/sgav/{slug}/):
    sgav_polygons.parquet       — raw SGAV polygons clipped to corridor bbox
    corridor_grid_*m_sgav.parquet — grid parquet enriched with sgav_genus + sgav_match

Usage:
    python -m src.corridor.sgav                          # all four lines, 10m grid
    python -m src.corridor.sgav --line-name "Vestbanen"
    python -m src.corridor.sgav --resolution 5
    python -m src.corridor.sgav --skip-download          # reuse existing sgav_polygons.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

from .config import DEFAULT_LINE_NAME, TREESAT_TO_RISK_GROUP, corridor_paths, line_to_slug  # noqa: E402

# ── WFS endpoint ──────────────────────────────────────────────────────────────

SGAV_WFS_URL = (
    "https://wfs2-miljoegis.mim.dk/skove/ows"
    "?service=WFS&version=2.0.0&request=GetFeature"
    "&typeName=skove:skov_v4_oversigt_2021"
    "&outputFormat=application/json"
    "&srsName=EPSG:25832"
)

# ── SGAV træart → genus mapping ───────────────────────────────────────────────
# Source: Digitalt Skovkort field dictionary (SGAV 2021).
# Keys are the `TRAEART` values in the WFS; values match TREESAT_TO_RISK_GROUP keys.

SGAV_TRAEART_TO_GENUS: dict[str, str] = {
    # Conifers
    "Rødgran":            "Picea",
    "Sitkagran":          "Picea",
    "Nordmannsgran":      "Picea",
    "Ædelgran":           "Picea",
    "Skovfyr":            "Pinus",
    "Bjergfyr":           "Pinus",
    "Strandfyr":          "Pinus",
    "Contortafyr":        "Pinus",
    "Douglasgran":        "Pseudotsuga",
    "Lærk":               "Larix",
    "Europæisk lærk":     "Larix",
    "Japansk lærk":       "Larix",
    "Hybrid lærk":        "Larix",
    # Broadleaf
    "Bøg":                "Fagus",
    "Eg":                 "Quercus",
    "Vintereg":           "Quercus",
    "Stilkeg":            "Quercus",
    "Birk":               "Betula",
    "Dunbirk":            "Betula",
    "Vortebirk":          "Betula",
    "Poppel":             "Populus",
    "Bævreasp":           "Populus",
    "El":                 "Alnus",
    "Rødel":              "Alnus",
    "Ask":                "Fraxinus",
    "Ahorn":              "Acer",
    "Spidsløn":           "Acer",
    "Robinie":            "Robinia",
    # Fallbacks
    "Løvtræ":             "other_broadleaf",
    "Nåletræ":            "unknown",
    "Blandet skov":       "unknown",
    "Ukendt":             "unknown",
}

ALL_LINES = [
    "Østjyske Længdebane",
    "Den Jyske Midtbane",
    "Vestbanen",
    "København-Køge-Ringsted-banen",
]


# ── WFS download ──────────────────────────────────────────────────────────────

def download_sgav(
    bbox_utm: tuple[float, float, float, float],
    output_parquet: Path,
    padding_m: float = 500.0,
) -> "geopandas.GeoDataFrame":
    """
    Download SGAV polygons intersecting the corridor bbox via WFS.

    Parameters
    ----------
    bbox_utm    : (xmin, ymin, xmax, ymax) in EPSG:25832
    output_parquet : where to save the result
    padding_m   : extra metres added around the corridor bbox

    Returns GeoDataFrame with columns: geometry, traeart, sgav_genus
    """
    import geopandas as gpd
    import requests

    xmin, ymin, xmax, ymax = bbox_utm
    bbox_str = f"{xmin - padding_m},{ymin - padding_m},{xmax + padding_m},{ymax + padding_m},urn:ogc:def:crs:EPSG::25832"

    url = SGAV_WFS_URL + f"&bbox={bbox_str}"
    print(f"  Requesting SGAV WFS …")
    print(f"  bbox (UTM32): {xmin:.0f},{ymin:.0f} → {xmax:.0f},{ymax:.0f}")

    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    data = resp.json()

    n_features = len(data.get("features", []))
    print(f"  Received {n_features} features")

    if n_features == 0:
        print("  WARNING: no SGAV polygons found for this corridor bbox")
        gdf = gpd.GeoDataFrame(
            columns=["geometry", "traeart", "sgav_genus"],
            geometry="geometry",
            crs="EPSG:25832",
        )
    else:
        gdf = gpd.GeoDataFrame.from_features(data["features"], crs="EPSG:25832")

        # Normalise the træart field — WFS field name varies slightly
        traeart_col = _find_column(gdf, ["traeart", "TRAEART", "trae_art", "TRAE_ART", "skovtype", "SKOVTYPE"])
        if traeart_col:
            gdf = gdf.rename(columns={traeart_col: "traeart"})
        else:
            print(f"  WARNING: no træart column found. Available: {list(gdf.columns)}")
            gdf["traeart"] = "Ukendt"

        gdf["traeart"] = gdf["traeart"].fillna("Ukendt").astype(str)
        gdf["sgav_genus"] = gdf["traeart"].map(SGAV_TRAEART_TO_GENUS).fillna("unknown")

        # Keep only geometry + the two derived columns
        gdf = gdf[["geometry", "traeart", "sgav_genus"]].copy()

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(output_parquet, index=False)
    print(f"  Saved → {output_parquet}  ({len(gdf)} polygons)")
    return gdf


def _find_column(gdf: "geopandas.GeoDataFrame", candidates: list[str]) -> str | None:
    for col in candidates:
        if col in gdf.columns:
            return col
    return None


# ── Corridor bbox from grid parquet ───────────────────────────────────────────

def corridor_bbox_utm(grid_parquet: Path) -> tuple[float, float, float, float]:
    df = pd.read_parquet(grid_parquet, columns=["x_utm", "y_utm"])
    return (
        float(df["x_utm"].min()),
        float(df["y_utm"].min()),
        float(df["x_utm"].max()),
        float(df["y_utm"].max()),
    )


# ── Spatial join ──────────────────────────────────────────────────────────────

def join_sgav_to_grid(
    grid_parquet: Path,
    sgav_parquet: Path,
    output_parquet: Path,
) -> pd.DataFrame:
    """
    Point-in-polygon join: for each grid cell find the SGAV polygon it falls in.

    Adds columns:
        sgav_traeart  (str)  — raw SGAV species label
        sgav_genus    (str)  — mapped to same genus namespace as predicted_genus
        sgav_match    (bool) — True when sgav_genus == predicted_genus (tree cells only)
    """
    import geopandas as gpd
    from shapely.geometry import Point

    df = pd.read_parquet(grid_parquet)
    sgav = gpd.read_parquet(sgav_parquet)

    print(f"  Grid cells : {len(df):,}")
    print(f"  SGAV polygons: {len(sgav):,}")

    if sgav.empty:
        df["sgav_traeart"] = pd.NA
        df["sgav_genus"] = pd.NA
        df["sgav_match"] = pd.NA
        df.to_parquet(output_parquet, index=False)
        print(f"  No SGAV polygons — saved grid unchanged → {output_parquet}")
        return df

    # Build GeoDataFrame from grid points
    grid_gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["x_utm"], df["y_utm"]),
        crs="EPSG:25832",
    )

    joined = gpd.sjoin(
        grid_gdf,
        sgav[["geometry", "traeart", "sgav_genus"]],
        how="left",
        predicate="within",
    )

    # sjoin can produce duplicates if a point overlaps multiple polygons — keep first match
    joined = joined[~joined.index.duplicated(keep="first")]

    df = df.copy()
    df["sgav_traeart"] = joined["traeart"].values
    df["sgav_genus"] = joined["sgav_genus"].values

    # sgav_match: only meaningful for tree cells with a valid SGAV hit
    has_pred = df.get("predicted_genus", pd.Series(dtype=str)).notna()
    has_sgav = df["sgav_genus"].notna() & (df["sgav_genus"] != "unknown")
    df["sgav_match"] = pd.NA
    mask = has_pred & has_sgav
    df.loc[mask, "sgav_match"] = (
        df.loc[mask, "predicted_genus"] == df.loc[mask, "sgav_genus"]
    )

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)

    n_matched = int(has_sgav.sum())
    print(f"  Cells with SGAV hit : {n_matched:,}  ({100*n_matched/len(df):.1f}%)")
    print(f"  Saved → {output_parquet}")
    return df


# ── Confusion matrix ──────────────────────────────────────────────────────────

def print_confusion_matrix(df: pd.DataFrame) -> None:
    """Print predicted vs SGAV genus confusion matrix for tree cells with a valid SGAV hit."""
    mask = (
        df.get("predicted_genus", pd.Series(dtype=str)).notna()
        & df["sgav_genus"].notna()
        & (df["sgav_genus"] != "unknown")
        & (df.get("canopy_height_m", pd.Series(0.0)) >= 3.0)
    )
    sub = df[mask]

    if sub.empty:
        print("  No matched tree cells — cannot build confusion matrix.")
        return

    from sklearn.metrics import classification_report, confusion_matrix

    labels = sorted(set(sub["predicted_genus"]) | set(sub["sgav_genus"]))
    cm = confusion_matrix(sub["sgav_genus"], sub["predicted_genus"], labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    print(f"\n  Confusion matrix  (rows=SGAV truth, cols=predicted)  n={len(sub):,}")
    print(cm_df.to_string())

    print(f"\n  Per-class report:")
    print(
        classification_report(
            sub["sgav_genus"],
            sub["predicted_genus"],
            labels=labels,
            zero_division=0,
        )
    )


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_sgav_validation(
    line_name: str = DEFAULT_LINE_NAME,
    resolution: int = 10,
    skip_download: bool = False,
) -> pd.DataFrame:
    """
    Full pipeline for one railway line:
        1. Read corridor bbox from grid parquet
        2. Download SGAV polygons (or reuse cached)
        3. Spatial join → enriched grid parquet
        4. Print confusion matrix
    """
    paths = corridor_paths(line_name, REPO_ROOT)
    slug = line_to_slug(line_name)

    grid_parquet = paths["corridor_dir"] / f"corridor_grid_{resolution}m.parquet"
    sgav_dir = REPO_ROOT / "app" / "data" / "sgav" / slug
    sgav_parquet = sgav_dir / "sgav_polygons.parquet"
    output_parquet = paths["corridor_dir"] / f"corridor_grid_{resolution}m_sgav.parquet"

    print(f"\n{'='*60}")
    print(f"VegRisk — SGAV Validation  |  {line_name}  |  {resolution}m grid")
    print(f"{'='*60}\n")

    if not grid_parquet.exists():
        print(f"  ERROR: grid parquet not found: {grid_parquet}")
        print(f"  Run grid.py first.")
        return pd.DataFrame()

    # 1. SGAV download
    if skip_download and sgav_parquet.exists():
        print(f"[1/3] Reusing cached SGAV polygons: {sgav_parquet}")
        import geopandas as gpd
        sgav_gdf = gpd.read_parquet(sgav_parquet)
    else:
        print("[1/3] Downloading SGAV polygons …")
        bbox = corridor_bbox_utm(grid_parquet)
        sgav_gdf = download_sgav(bbox, sgav_parquet)

    # 2. Spatial join
    print("\n[2/3] Joining SGAV to grid …")
    df = join_sgav_to_grid(grid_parquet, sgav_parquet, output_parquet)

    # 3. Confusion matrix
    print("\n[3/3] Confusion matrix …")
    print_confusion_matrix(df)

    return df


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download SGAV forest polygons and validate species predictions."
    )
    p.add_argument("--line-name", default=DEFAULT_LINE_NAME)
    p.add_argument("--all-lines", action="store_true", help="Run for all 4 lines")
    p.add_argument("--resolution", type=int, default=10, choices=[10, 5],
                   help="Grid resolution in metres (default: 10)")
    p.add_argument("--skip-download", action="store_true",
                   help="Reuse existing sgav_polygons.parquet")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    lines = ALL_LINES if args.all_lines else [args.line_name]
    for line in lines:
        run_sgav_validation(
            line_name=line,
            resolution=args.resolution,
            skip_download=args.skip_download,
        )
