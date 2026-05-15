"""
Phase 4: Grid Aggregation
==========================
Aggregate point-level risk scores to a regular grid at each target resolution
and add a track_dist_m (along-track position) column for profile charts.

Usage:
    python -m src.corridor.grid
    python -m src.corridor.grid --resolutions 10 --corridor-width 40
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point
from shapely.ops import nearest_points

REPO_ROOT = Path(__file__).resolve().parents[2]

from .config import DEFAULT_LINE_NAME, corridor_paths  # noqa: E402

DEFAULT_RESOLUTIONS = [10, 5, 2.5]  # metres
DEFAULT_CORRIDOR_WIDTH = 100.0    # full ±50 m either side of track


# ── Along-track position ───────────────────────────────────────────────────────

def add_track_distance(df: pd.DataFrame, railway_geojson: Path, line_name: str) -> pd.DataFrame:
    """
    Add track_dist_m — cumulative distance along the railway centerline
    from the line's start point to the nearest point on the track.
    """
    import geopandas as gpd
    from shapely.ops import unary_union

    gdf = gpd.read_file(railway_geojson)
    gdf = gdf[gdf["name"] == line_name]
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf = gdf.to_crs("EPSG:25832")
    track = unary_union(gdf.geometry)

    # Project each point onto the track and get the linear distance from track start
    print(f"  Computing along-track positions for {len(df):,} points …")
    pts = [Point(x, y) for x, y in zip(df["x_utm"], df["y_utm"])]
    track_dists = np.array([track.project(p) for p in pts])
    df = df.copy()
    df["track_dist_m"] = track_dists.round(1)
    return df


# ── Grid aggregation ──────────────────────────────────────────────────────────

def build_corridor_grid(
    df: pd.DataFrame,
    resolution_m: float,
    corridor_width_m: float,
) -> pd.DataFrame:
    """
    Snap points to a regular grid, trim to corridor_width_m, and aggregate.

    Aggregation rules (conservative for infrastructure risk):
        height                   → max  (worst-case canopy in the cell dominates)
        return_period_*          → min  (shortest return period dominates)
        breakage / overturn      → max
        stormfald_risk           → max
        stormfald_class          → mode
        potential_risk           → max  (any flagged source point flags the cell)
        score_mode, mikkelsen_*  → mode
    """
    # Trim to corridor width
    half = corridor_width_m / 2.0
    df = df[df["dist_to_track_m"] <= half].copy()

    if df.empty:
        raise ValueError(f"No points within corridor_width={corridor_width_m} m")

    # Snap to grid
    df["cell_x"] = (np.floor(df["x_utm"] / resolution_m) * resolution_m + resolution_m / 2).astype(int)
    df["cell_y"] = (np.floor(df["y_utm"] / resolution_m) * resolution_m + resolution_m / 2).astype(int)

    def mode(s):
        m = s.dropna().mode()
        return m.iloc[0] if len(m) > 0 else np.nan

    agg_spec = dict(
        height=("canopy_height_m", "max"),
        dist_to_track_m=("dist_to_track_m", "mean"),
        track_dist_m=("track_dist_m", "mean"),
        n_points=("canopy_height_m", "count"),
    )
    # Propagate ERA5 wind columns when present (added by wind.py)
    for _col in ("wind_speed_ms", "wind_scalar"):
        if _col in df.columns:
            agg_spec[_col] = (_col, "mean")

    # Propagate predicted height when present (added by predict_height.py)
    if "height_predicted" in df.columns:
        agg_spec["height_predicted"] = ("height_predicted", "max")

    # Propagate Stormfald columns when present (added by stormfald.py)
    # Aggregation rationale: most-at-risk tree dominates the cell.
    # Branch-1 cells write NaN for the Stormfald columns; min/max/mean ignore
    # those NaNs by default, so a grid cell containing a mix of Branch 1 + 2
    # source points still aggregates correctly to the Branch 2 statistics.
    _storm_aggs = {
        "weibull_A_50m":          "mean",
        "weibull_k":              "mean",
        "weibull_A_h":            "mean",
        "dbh_m":                  "max",
        "uh_break":               "mean",
        "return_period_break_yr": "min",
        "breakage_score":         "max",
        # Phase 3 (overturning) columns:
        "mikkelsen_soil":         mode,
        "drainage":               mode,
        "stem_weight_kg":         "max",
        "uh_over":                "mean",
        "return_period_turn_yr":  "min",
        "overturn_score":         "max",
        # Combined (min of break/turn return periods):
        "return_period_yr":       "min",   # shortest return period = most at risk
        "stormfald_risk":         "max",   # worst-case tree dominates
        "stormfald_class":        mode,
        # Proximity model (binary flag, score-mode tag):
        "potential_risk":         "max",   # any sub-point flagged → grid cell flagged
        "score_mode":             mode,
    }
    for _col, _fn in _storm_aggs.items():
        if _col in df.columns:
            agg_spec[_col] = (_col, _fn)

    agg = df.groupby(["cell_x", "cell_y"]).agg(**agg_spec).reset_index()

    # Carry line_name through (scalar — same value for all rows)
    if "line_name" in df.columns:
        agg["line_name"] = df["line_name"].iloc[0]

    agg["resolution_m"] = resolution_m
    return agg.sort_values("track_dist_m").reset_index(drop=True)


# ── Upsampling ────────────────────────────────────────────────────────────────

def upsample_corridor_points(
    df: pd.DataFrame,
    source_res_m: float,
    target_res_m: float,
) -> pd.DataFrame:
    """
    Bilinearly upsample corridor point data from source_res_m to target_res_m.

    Strategy: expand each occupied source cell into zoom² sub-cells (where
    zoom = source_res / target_res).  This generates exactly n_cells × zoom²
    points — no full-bbox meshgrid, no KDTree.

    Continuous fields (canopy_height_m, dist_to_track_m, track_dist_m) are
    bilinearly interpolated via a sparse raster.  Categorical / coarse columns
    (wind, soil, score_mode) are propagated by repeating the parent cell value.
    Stormfald + proximity outputs are recomputed at sub-pixel resolution from
    the interpolated heights.
    """
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import distance_transform_edt

    from .risk_factors import reach_factor as _reach_factor

    src = float(source_res_m)
    tgt = float(target_res_m)
    n   = int(round(src / tgt))          # sub-cells per side (2 or 4)
    n2  = n * n                           # total sub-cells per source cell

    # ── 1. Snap originals to source cell centres ───────────────────────────────
    x_snapped = np.floor(df["x_utm"].values / src) * src + src / 2
    y_snapped = np.floor(df["y_utm"].values / src) * src + src / 2

    x_min = x_snapped.min();  x_max = x_snapped.max()
    y_min = y_snapped.min();  y_max = y_snapped.max()

    x_centers = np.arange(x_min, x_max + src * 0.1, src)
    y_centers = np.arange(y_min, y_max + src * 0.1, src)
    nx = len(x_centers);  ny = len(y_centers)

    col_idx  = np.round((x_snapped - x_min) / src).astype(int).clip(0, nx - 1)
    row_idx  = np.round((y_snapped - y_min) / src).astype(int).clip(0, ny - 1)
    flat_idx = row_idx * nx + col_idx

    # ── 2. Aggregate per source cell ───────────────────────────────────────────
    agg_cols = {"canopy_height_m": "max", "dist_to_track_m": "mean"}
    if "track_dist_m" in df.columns:
        agg_cols["track_dist_m"] = "mean"
    nn_cols = [c for c in ("wind_speed_ms", "wind_scalar", "line_name",
                            "height_predicted",
                            "weibull_A_50m", "weibull_k",
                            "mikkelsen_soil", "drainage",
                            "geus_soil_code", "geus_lithology",
                            "score_mode")
               if c in df.columns]
    for c in nn_cols:
        agg_cols[c] = "first"

    base = pd.DataFrame({"_flat": flat_idx, "x_cell": x_snapped, "y_cell": y_snapped})
    for c in agg_cols:
        base[c] = df[c].values

    agg_spec = {"x_cell": ("x_cell", "first"), "y_cell": ("y_cell", "first")}
    for c, f in agg_cols.items():
        agg_spec[c] = (c, f)
    cells = base.groupby("_flat").agg(**agg_spec).reset_index(drop=True)

    # ── 3. Build sparse rasters and bilinear interpolators ────────────────────
    c_col = np.round((cells["x_cell"].values - x_min) / src).astype(int).clip(0, nx - 1)
    c_row = np.round((cells["y_cell"].values - y_min) / src).astype(int).clip(0, ny - 1)

    def _interp(vals: np.ndarray) -> RegularGridInterpolator:
        raster = np.full((ny, nx), np.nan)
        raster[c_row, c_col] = vals
        nan_mask = np.isnan(raster)
        if nan_mask.any():
            _, nn_i = distance_transform_edt(nan_mask, return_indices=True)
            filled = raster[nn_i[0], nn_i[1]]
        else:
            filled = raster
        return RegularGridInterpolator(
            (y_centers, x_centers), filled,
            method="linear", bounds_error=False, fill_value=None,
        )

    interp_h = _interp(cells["canopy_height_m"].values)
    interp_d = _interp(cells["dist_to_track_m"].values)
    interp_t = _interp(cells["track_dist_m"].values) if "track_dist_m" in cells.columns else None

    # ── 4. Generate sub-point positions from occupied cells only ──────────────
    # Sub-cell centre offsets within each source cell
    offsets = (np.arange(n) + 0.5) * tgt - src / 2   # e.g. [-2.5, 2.5] for n=2, src=10
    dx, dy  = np.meshgrid(offsets, offsets)
    dx_flat = dx.ravel()   # n² offsets
    dy_flat = dy.ravel()

    x_new = np.repeat(cells["x_cell"].values, n2) + np.tile(dx_flat, len(cells))
    y_new = np.repeat(cells["y_cell"].values, n2) + np.tile(dy_flat, len(cells))
    query = np.column_stack([y_new, x_new])

    # ── 5. Interpolate continuous fields at sub-point positions ───────────────
    h_new  = interp_h(query).clip(0)
    d_new  = interp_d(query).clip(0)
    td_new = interp_t(query) if interp_t is not None else None

    # ── 6. Build output — categorical values repeated for each sub-point ──────
    out = pd.DataFrame({"x_utm": x_new, "y_utm": y_new})
    out["canopy_height_m"] = h_new
    out["dist_to_track_m"] = d_new
    if td_new is not None:
        out["track_dist_m"] = td_new
    for col in nn_cols:
        out[col] = np.repeat(cells[col].values, n2)

    # ── 7. Recompute Stormfald risk at sub-pixel resolution (Branch 2 only) ──
    # The 15 m gate (config.STORMFALD_MIN_HEIGHT_M) splits cells into:
    #   Branch 2 (h ≥ 15 m) — full Stormfald chain recomputed at sub-pixel res
    #   Branch 1 (h < 15 m) — only `potential_risk = (h ≥ d)` is set
    if {"weibull_A_50m", "weibull_k"}.issubset(out.columns):
        from .config import STORMFALD_MIN_HEIGHT_M
        from .stormfald import (
            breakage_score_from_T,
            classify_stormfald_risk,
            compute_potential_risk,
            compute_return_period,
            compute_uh_break,
            compute_uh_over,
            dbh_from_height,
            stormfald_branch_mask,
            SCORE_MODE_PROXIMITY,
            SCORE_MODE_STORMFALD,
        )
        from .wind_atlas import (
            GWA3_REF_HEIGHT_M,
            ROUGHNESS_GAMMA,
            project_weibull_A_to_height,
        )

        h_up    = out["canopy_height_m"].values
        dist_up = out["dist_to_track_m"].values
        n_up    = len(out)
        b2_up   = stormfald_branch_mask(h_up)

        # Branch 1 + Branch 2 share the geometric proximity flag
        out["potential_risk"] = compute_potential_risk(h_up, dist_up)
        out["score_mode"] = np.where(b2_up, SCORE_MODE_STORMFALD, SCORE_MODE_PROXIMITY)

        # Allocate full-length Stormfald columns; fill Branch 2 indices only
        def _fill():
            return np.full(n_up, np.nan, dtype=np.float64)
        A_h_full     = _fill()
        dbh_full     = _fill()
        uh_break_full = _fill()
        T_break_full = _fill()
        bs_full      = _fill()
        SW_full      = _fill()
        uh_over_full = _fill()
        T_turn_full  = _fill()
        os_full      = _fill()
        T_comb_full  = _fill()
        sf_risk_full = _fill()
        sf_class_full = np.array([None] * n_up, dtype=object)

        if b2_up.any():
            h_b2    = h_up[b2_up]
            dist_b2 = dist_up[b2_up]
            A_50m_b2 = out.loc[b2_up, "weibull_A_50m"].values
            k_b2     = out.loc[b2_up, "weibull_k"].values

            # Phase 0
            A_h_b2 = project_weibull_A_to_height(
                A_50m_b2, h_b2, h_ref=GWA3_REF_HEIGHT_M, gamma=ROUGHNESS_GAMMA,
            )
            # Phase 1
            dbh_b2      = dbh_from_height(h_b2)
            uh_break_b2 = compute_uh_break(h_b2)
            # Phase 2
            T_break_b2  = compute_return_period(uh_break_b2, A_h_b2, k_b2, h_b2,
                                                min_h=STORMFALD_MIN_HEIGHT_M)
            bs_b2       = breakage_score_from_T(T_break_b2)
            # Phase 3 (only if soil columns are present and not all NaN)
            has_soil = (
                {"mikkelsen_soil", "drainage"}.issubset(out.columns)
                and out.loc[b2_up, "mikkelsen_soil"].notna().any()
            )
            if has_soil:
                soil_b2  = out.loc[b2_up, "mikkelsen_soil"].fillna(1).astype(int).values
                drain_b2 = out.loc[b2_up, "drainage"].fillna(1).astype(int).values
                uh_over_b2, SW_b2 = compute_uh_over(h_b2, dbh_b2, soil_b2, drain_b2)
                T_turn_b2 = compute_return_period(uh_over_b2, A_h_b2, k_b2, h_b2,
                                                  min_h=STORMFALD_MIN_HEIGHT_M)
                os_b2 = breakage_score_from_T(T_turn_b2)
                T_combined_b2 = np.minimum(T_break_b2, T_turn_b2).astype(np.float32)
                risk_score_b2 = np.maximum(bs_b2, os_b2).astype(np.float32)
                SW_full[b2_up]      = SW_b2
                uh_over_full[b2_up] = uh_over_b2
                T_turn_full[b2_up]  = T_turn_b2
                os_full[b2_up]      = os_b2
            else:
                T_combined_b2 = T_break_b2
                risk_score_b2 = bs_b2

            rf_b2 = _reach_factor(dist_b2, h_b2).astype(np.float32)
            sf_b2 = np.clip(rf_b2 * risk_score_b2, 0.0, 1.0).astype(np.float32)
            sf_class_b2 = classify_stormfald_risk(sf_b2)

            A_h_full[b2_up]     = A_h_b2
            dbh_full[b2_up]     = dbh_b2
            uh_break_full[b2_up] = uh_break_b2
            T_break_full[b2_up] = T_break_b2
            bs_full[b2_up]      = bs_b2
            T_comb_full[b2_up]  = T_combined_b2
            sf_risk_full[b2_up] = sf_b2
            sf_class_full[b2_up] = np.array(sf_class_b2, dtype=object)

        out["weibull_A_h"]            = np.round(A_h_full, 3)
        out["dbh_m"]                  = np.round(dbh_full, 4)
        out["uh_break"]               = np.round(uh_break_full, 2)
        out["return_period_break_yr"] = np.round(T_break_full, 1)
        out["breakage_score"]         = np.round(bs_full, 4)
        out["stem_weight_kg"]         = np.round(SW_full, 1)
        out["uh_over"]                = np.round(uh_over_full, 2)
        out["return_period_turn_yr"]  = np.round(T_turn_full, 1)
        out["overturn_score"]         = np.round(os_full, 4)
        out["return_period_yr"]       = np.round(T_comb_full, 1)
        out["stormfald_risk"]         = np.round(sf_risk_full, 4)
        out["stormfald_class"]        = sf_class_full

    return out


# ── Main ──────────────────────────────────────────────────────────────────────

def build_grids(
    input_parquet: str | Path | None = None,
    output_dir: str | Path | None = None,
    line_name: str = DEFAULT_LINE_NAME,
    resolutions: list[float] = DEFAULT_RESOLUTIONS,
    corridor_width_m: float = DEFAULT_CORRIDOR_WIDTH,
    railway_geojson: str | Path | None = None,
) -> dict[float, pd.DataFrame]:
    paths = corridor_paths(line_name, REPO_ROOT)
    if input_parquet is None:
        # Stormfald-only pipeline reads from corridor_gt.parquet (the legacy
        # corridor_risk.parquet is no longer written by the active pipeline).
        input_parquet = paths["gt_parquet"]
    if output_dir is None:
        output_dir = paths["corridor_dir"]
    input_parquet = Path(input_parquet)
    output_dir = Path(output_dir)

    if railway_geojson is None:
        railway_geojson = (
            REPO_ROOT
            / "app"
            / "data"
            / "hotosm_dnk_railways_lines_geojson"
            / "hotosm_dnk_railways_lines_geojson.geojson"
        )
    railway_geojson = Path(railway_geojson)

    print(f"\n{'='*60}")
    print(f"VegRisk — Grid Aggregation")
    print(f"  Resolutions: {resolutions} m")
    print(f"  Corridor width: {corridor_width_m} m")
    print(f"{'='*60}\n")

    df = pd.read_parquet(input_parquet)
    print(f"Loaded {len(df):,} points from {input_parquet.name}")

    line_name = df["line_name"].iloc[0]
    df = add_track_distance(df, railway_geojson, line_name)

    # Detect source resolution (from CHM metadata or infer from point spacing)
    if "resolution_m" in df.columns:
        source_res_m = float(df["resolution_m"].mode().iloc[0])
    else:
        source_res_m = 10.0
    print(f"Source resolution: {source_res_m:g} m")

    results = {}
    for res in resolutions:
        if res < source_res_m:
            print(f"\nUpsampling {source_res_m:g}m → {res:g}m …")
            df_res = upsample_corridor_points(df, source_res_m, res)
            print(f"  {len(df):,} → {len(df_res):,} points")
        else:
            df_res = df

        print(f"\nAggregating at {res} m resolution …")
        grid = build_corridor_grid(df_res, resolution_m=res, corridor_width_m=corridor_width_m)

        counts = grid.get("stormfald_class", pd.Series(dtype=object)).value_counts(dropna=True)
        print(f"  Grid cells: {len(grid):,}")
        for cls in ["very_high", "high", "medium", "low"]:
            n = int(counts.get(cls, 0))
            print(f"    {cls:10s}: {n:5,}  ({n/max(len(grid),1)*100:.1f}%)")
        if "potential_risk" in grid.columns:
            n_prox = int(grid["potential_risk"].fillna(False).astype(bool).sum())
            print(f"    potential_risk (Branch 1): {n_prox:5,}  "
                  f"({n_prox/max(len(grid),1)*100:.1f}%)")

        suffix = f"{res:g}".replace(".", "_")
        out_path = output_dir / f"corridor_grid_{suffix}m.parquet"
        grid.to_parquet(out_path, index=False)
        print(f"  Saved → {out_path}")
        results[res] = grid

    return results


# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--line-name", default=DEFAULT_LINE_NAME)
    p.add_argument("--input", default=None, help="Override input path")
    p.add_argument("--output-dir", default=None, help="Override output directory")
    p.add_argument("--resolutions", nargs="+", type=float, default=DEFAULT_RESOLUTIONS)
    p.add_argument("--corridor-width", type=float, default=DEFAULT_CORRIDOR_WIDTH)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_grids(
        input_parquet=args.input,
        output_dir=args.output_dir,
        line_name=args.line_name,
        resolutions=args.resolutions,
        corridor_width_m=args.corridor_width,
    )
