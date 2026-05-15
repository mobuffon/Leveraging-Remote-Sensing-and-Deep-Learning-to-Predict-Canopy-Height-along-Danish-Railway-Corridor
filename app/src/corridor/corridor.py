"""
Phase 1: Corridor Extraction
============================
Extract all GT CHM points falling within a buffer of a target railway line,
add dist_to_track, and save as corridor_gt.parquet.

Usage:
    python -m src.corridor.corridor
    python -m src.corridor.corridor --buffer-m 100 --line-name "København-Køge-Ringsted-banen"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point
from shapely.ops import nearest_points, unary_union

# ── Defaults ──────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[2]

from .config import DEFAULT_LINE_NAME, SUPPLEMENTARY_TRACKS, corridor_paths, line_to_slug  # noqa: E402
from .buildings import fetch_building_footprints  # noqa: E402

DEFAULT_RAILWAY_GEOJSON = (
    REPO_ROOT
    / "app"
    / "data"
    / "hotosm_dnk_railways_lines_geojson"
    / "hotosm_dnk_railways_lines_geojson.geojson"
)
# Northern-Jutland GT tiles live in DEPRECATED_predictions_v2/data/gt_1km/
# after the 2026-05 repo restructure.  Same 16 tiles cover every named
# railway line in the Frederikshavn–Aalborg–Hobro corridor.  Override per
# run with --chm-dir if you ever want to point at a different tile root.
DEFAULT_CHM_DIR = (
    REPO_ROOT / "DEPRECATED" / "DEPRECATED_predictions_v2" / "data" / "gt_1km"
)
DEFAULT_BUFFER_M = 100.0
DEFAULT_RESOLUTION = "10m"  # 10m | 5m | 2.5m


# ── Railway loading ────────────────────────────────────────────────────────────

def load_railway_lines(geojson_path: Path, line_name: str | None = None) -> gpd.GeoDataFrame:
    """Load railway lines, reproject to EPSG:25832, optionally filter by name.

    Also appends any supplementary track segments defined in SUPPLEMENTARY_TRACKS
    (e.g. shared track sections tagged under a different OSM line name).
    """
    from shapely.geometry import box as shapely_box

    gdf = gpd.read_file(geojson_path)

    if line_name:
        filtered = gdf[gdf["name"] == line_name]
        if filtered.empty:
            raise ValueError(
                f"No features found with name={line_name!r}. "
                f"Available names: {sorted(gdf['name'].dropna().unique())[:10]}"
            )
        gdf = filtered

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf = gdf.to_crs("EPSG:25832")
    gdf = gdf[gdf.geometry.is_valid & ~gdf.geometry.is_empty].copy()
    print(f"  Railway: {len(gdf)} segments loaded (name={line_name!r})")

    # Append supplementary track segments (shared track under a different OSM name)
    for extra_name, x_min, y_min, x_max, y_max in SUPPLEMENTARY_TRACKS.get(line_name or "", []):
        full = gpd.read_file(geojson_path)
        if full.crs is None:
            full = full.set_crs("EPSG:4326")
        full = full.to_crs("EPSG:25832")
        bbox = shapely_box(x_min, y_min, x_max, y_max)
        extra = full[
            (full["name"] == extra_name) &
            full.geometry.intersects(bbox)
        ].copy()
        extra = extra[extra.geometry.is_valid & ~extra.geometry.is_empty]
        print(f"  + {len(extra)} supplementary segments from '{extra_name}' (bbox-filtered)")
        gdf = gpd.GeoDataFrame(
            pd.concat([gdf, extra], ignore_index=True), crs="EPSG:25832"
        )

    # Load manually-digitised gap-fill geometry if present.
    # Convention: app/data/track_supplements/<slug>_gap_fill.geojson
    # (sits alongside the other pipeline data inputs under app/data/, which
    # is gitignored — so gap-fill files are local-only and need to be
    # synced via S3 / shared-drive if the corridor is rebuilt elsewhere).
    if line_name:
        slug = line_to_slug(line_name)
        supplement_path = REPO_ROOT / "app" / "data" / "track_supplements" / f"{slug}_gap_fill.geojson"
        if supplement_path.exists():
            supp = gpd.read_file(supplement_path)
            if supp.crs is None:
                supp = supp.set_crs("EPSG:4326")
            supp = supp.to_crs("EPSG:25832")
            supp = supp[supp.geometry.is_valid & ~supp.geometry.is_empty].copy()
            print(f"  + {len(supp)} gap-fill segment(s) from {supplement_path.name}")
            gdf = gpd.GeoDataFrame(
                pd.concat([gdf, supp], ignore_index=True), crs="EPSG:25832"
            )

    return gdf


def bridge_track_gaps(track_union, max_gap_m: float = 8000.0):
    """
    Connect OSM topology gaps with straight-line bridges.

    Railway data often has parallel tracks: both tracks end at the same gap
    boundary, so naive dangling-endpoint detection fails (each endpoint is
    "close" to the other track's endpoint). This function groups endpoints
    into spatial clusters (≤ 200m apart), then bridges adjacent clusters
    that are separated by a large gap.
    """
    from shapely.geometry import LineString, Point
    from shapely.ops import linemerge

    merged = linemerge(track_union)
    components = list(merged.geoms) if merged.geom_type == "MultiLineString" else [merged]

    # Collect all terminal endpoints
    endpoints = []  # {'pt': Point, 'comp': int, 'x': float}
    for i, g in enumerate(components):
        for coord in [list(g.coords)[0], list(g.coords)[-1]]:
            endpoints.append({"pt": Point(coord), "x": coord[0], "comp": i})

    # Sort endpoints by x and group into clusters of nearby endpoints (≤ 200m).
    # Parallel track endpoints at the same gap boundary all fall in one cluster.
    endpoints.sort(key=lambda e: e["x"])
    CLUSTER_DIST = 200.0
    clusters = []
    for ep in endpoints:
        if clusters and ep["x"] - clusters[-1]["x_max"] <= CLUSTER_DIST:
            clusters[-1]["pts"].append(ep["pt"])
            clusters[-1]["comps"].add(ep["comp"])
            clusters[-1]["x_max"] = ep["x"]
        else:
            clusters.append({
                "pts": [ep["pt"]],
                "comps": {ep["comp"]},
                "x_min": ep["x"],
                "x_max": ep["x"],
            })

    # Bridge adjacent clusters separated by a gap > CLUSTER_DIST
    bridges = []
    bridged_cluster_pairs = set()
    # Sort clusters by x_min to find neighbours
    clusters.sort(key=lambda c: c["x_min"])
    for i in range(len(clusters) - 1):
        left = clusters[i]
        right = clusters[i + 1]
        gap = right["x_min"] - left["x_max"]
        if gap <= CLUSTER_DIST or gap > max_gap_m:
            continue
        if left["comps"] & right["comps"]:
            continue  # shared component = interior endpoint, not a real gap
        pair_key = (i, i + 1)
        if pair_key in bridged_cluster_pairs:
            continue

        # Connect the nearest point from each cluster
        best_d, best_a, best_b = float("inf"), None, None
        for pa in left["pts"]:
            for pb in right["pts"]:
                d = pa.distance(pb)
                if d < best_d:
                    best_d, best_a, best_b = d, pa, pb
        if best_a and best_b:
            bridges.append(LineString([best_a.coords[0], best_b.coords[0]]))
            bridged_cluster_pairs.add(pair_key)

    if bridges:
        bridge_dists = [b.length for b in bridges]
        print(f"  Bridged {len(bridges)} OSM track gap(s): {[f'{d:.0f}m' for d in sorted(bridge_dists)]}")
        orig = list(track_union.geoms) if track_union.geom_type == "MultiLineString" else [track_union]
        return unary_union(orig + bridges)
    return track_union


def build_corridor_union(railway_gdf: gpd.GeoDataFrame, buffer_m: float):
    """Merge all railway segments into a single LineString union and buffer it."""
    track_union = unary_union(railway_gdf.geometry)
    corridor_polygon = track_union.buffer(buffer_m)
    return track_union, corridor_polygon


# ── CHM loading ────────────────────────────────────────────────────────────────

def discover_chm_parquets(chm_dir: Path, resolution: str) -> list[Path]:
    suffix_map = {"10m": "10m", "5m": "5m", "2.5m": "2_5m"}
    suffix = suffix_map[resolution]
    files = sorted(chm_dir.glob(f"GT_1km_*_{suffix}.parquet"))
    print(f"  CHM: found {len(files)} parquet file(s) at resolution={resolution}")
    return files


def load_chm_within_bounds(
    parquet_files: list[Path],
    corridor_polygon,
) -> pd.DataFrame:
    """
    Load CHM parquets, discard blocks whose bounding box doesn't intersect the
    corridor, then point-filter the survivors.
    """
    from shapely.geometry import box

    corridor_bounds = corridor_polygon.bounds  # (minx, miny, maxx, maxy)

    dfs = []
    for path in parquet_files:
        df = pd.read_parquet(path, columns=["x_utm", "y_utm", "canopy_height_m", "resolution_m", "source_file"])

        # Coarse bbox filter
        block_box = box(df["x_utm"].min(), df["y_utm"].min(), df["x_utm"].max(), df["y_utm"].max())
        if not block_box.intersects(corridor_polygon):
            continue

        print(f"    Loading {path.name} ({len(df):,} rows) …", end=" ")

        # Point-in-polygon filter using vectorised bounds first, then shapely
        cx_min, cy_min, cx_max, cy_max = corridor_bounds
        mask = (
            (df["x_utm"] >= cx_min) & (df["x_utm"] <= cx_max)
            & (df["y_utm"] >= cy_min) & (df["y_utm"] <= cy_max)
        )
        candidates = df[mask].copy()

        if candidates.empty:
            print("no candidates in bbox")
            continue

        # Precise point-in-polygon
        pts = gpd.GeoSeries(
            [Point(x, y) for x, y in zip(candidates["x_utm"], candidates["y_utm"])],
            crs="EPSG:25832",
        )
        inside = pts.within(corridor_polygon)
        result = candidates[inside.values].copy()
        print(f"{len(result):,} points inside corridor")
        if not result.empty:
            dfs.append(result)

    if not dfs:
        raise RuntimeError("No CHM points found inside the corridor buffer. Check that your CHM blocks cover the selected railway line.")

    return pd.concat(dfs, ignore_index=True)


# ── Distance to track ──────────────────────────────────────────────────────────

def add_dist_to_track(df: pd.DataFrame, track_union) -> pd.DataFrame:
    """Add dist_to_track_m column (perpendicular distance to nearest track point)."""
    print(f"  Computing dist_to_track for {len(df):,} points …")
    pts = [Point(x, y) for x, y in zip(df["x_utm"], df["y_utm"])]
    dists = np.array([track_union.distance(p) for p in pts])
    df = df.copy()
    df["dist_to_track_m"] = dists.round(2)
    return df


# ── Main extraction function ───────────────────────────────────────────────────

def extract_corridor(
    railway_geojson: str | Path = DEFAULT_RAILWAY_GEOJSON,
    chm_dir: str | Path = DEFAULT_CHM_DIR,
    buffer_m: float = DEFAULT_BUFFER_M,
    line_name: str | None = DEFAULT_LINE_NAME,
    resolution: str = DEFAULT_RESOLUTION,
    output: str | Path | None = None,
    skip_building_mask: bool = False,
    force_refresh_buildings: bool = False,
) -> pd.DataFrame:
    """
    Extract CHM points within buffer_m of the target railway line.

    Returns a DataFrame with columns:
        x_utm, y_utm, canopy_height_m, resolution_m, source_file,
        dist_to_track_m, line_name
    Saves to output parquet.
    """
    railway_geojson = Path(railway_geojson)
    chm_dir = Path(chm_dir)
    if output is None:
        output = corridor_paths(line_name or "unknown", REPO_ROOT)["gt_parquet"]
    output = Path(output)

    print(f"\n{'='*60}")
    print(f"VegRisk — Corridor Extraction")
    print(f"  Line:       {line_name}")
    print(f"  Buffer:     {buffer_m} m")
    print(f"  Resolution: {resolution}")
    print(f"{'='*60}\n")

    # 1. Load + reproject railway
    print("[1/5] Loading railway lines …")
    railway_gdf = load_railway_lines(railway_geojson, line_name)
    track_union, corridor_polygon = build_corridor_union(railway_gdf, buffer_m)

    # 2. Discover CHM parquets
    print("\n[2/5] Discovering CHM parquets …")
    parquet_files = discover_chm_parquets(chm_dir, resolution)

    # 3. Load CHM points inside corridor
    print("\n[3/5] Filtering CHM points inside corridor …")
    df = load_chm_within_bounds(parquet_files, corridor_polygon)
    df["line_name"] = line_name or "all"

    # 4. Compute dist_to_track
    print("\n[4/5] Computing distance to track centerline …")
    df = add_dist_to_track(df, track_union)

    # 5. Mask building footprints
    if skip_building_mask:
        print("\n[5/5] Building mask skipped (--skip-building-mask)")
    else:
        print("\n[5/5] Masking building footprints …")
        paths = corridor_paths(line_name or "unknown", REPO_ROOT)
        buildings_gdf = fetch_building_footprints(
            corridor_polygon,
            cache_path=paths["building_footprints"],
            force_refresh=force_refresh_buildings,
        )
        if not buildings_gdf.empty:
            import geopandas as gpd
            pts_gdf = gpd.GeoDataFrame(
                df,
                geometry=gpd.points_from_xy(df["x_utm"], df["y_utm"]),
                crs="EPSG:25832",
            )
            joined = pts_gdf.sjoin(
                buildings_gdf[["geometry"]],
                how="left",
                predicate="within",
            )
            # sjoin can produce duplicate rows when a point is within multiple
            # building polygons; keep only the first match per original index
            joined = joined[~joined.index.duplicated(keep="first")]
            building_mask = joined["index_right"].notna().values
            n_before = len(df)
            df = df[~building_mask].copy()
            n_removed = n_before - len(df)
            print(f"  Removed {n_removed:,} points ({n_removed/n_before*100:.2f}%) inside building footprints")

    # Save
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output, index=False)

    print(f"\nDone. {len(df):,} points saved → {output}")
    print(f"  canopy_height_m: min={df['canopy_height_m'].min():.1f}  max={df['canopy_height_m'].max():.1f}  mean={df['canopy_height_m'].mean():.2f}")
    print(f"  dist_to_track_m: min={df['dist_to_track_m'].min():.1f}  max={df['dist_to_track_m'].max():.1f}")
    return df


# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(description="Extract CHM corridor points along a railway line.")
    p.add_argument("--geojson", default=str(DEFAULT_RAILWAY_GEOJSON))
    p.add_argument("--chm-dir", default=str(DEFAULT_CHM_DIR))
    p.add_argument("--buffer-m", type=float, default=DEFAULT_BUFFER_M)
    p.add_argument("--line-name", default=DEFAULT_LINE_NAME)
    p.add_argument("--resolution", default=DEFAULT_RESOLUTION, choices=["10m", "5m", "2.5m"])
    p.add_argument("--output", default=None, help="Override output path (default: derived from --line-name)")
    p.add_argument("--skip-building-mask", action="store_true", help="Skip building footprint masking")
    p.add_argument("--force-refresh-buildings", action="store_true", help="Re-fetch building footprints even if cached")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    extract_corridor(
        railway_geojson=args.geojson,
        chm_dir=args.chm_dir,
        buffer_m=args.buffer_m,
        line_name=args.line_name,
        resolution=args.resolution,
        output=args.output,
        skip_building_mask=args.skip_building_mask,
        force_refresh_buildings=args.force_refresh_buildings,
    )
