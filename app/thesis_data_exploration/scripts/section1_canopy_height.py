"""Section 1 — canopy height (analyses 1-5).

1. Histogram of canopy_height_m per line, vertical line at 15 m.
2. Branch share table at 10 / 5 / 2.5 m for each line.
3. Tall-tree tail (h ≥ 25 m): count, dist-to-track distribution, top GT tiles.
4. CHM building-mask audit: before/after histogram tail per line.
5. Østjyske gap-fill audit: height distribution of cells inside vs outside the
   2.19 km manually-digitised LineString.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from _common import (
    APP_ROOT, LINES, FIG_DIR, TBL_DIR,
    BRANCH_THRESHOLD, corridor_gt_path, corridor_grid_path,
    init_style, savefig,
)

init_style()


# ── Analysis 1 ───────────────────────────────────────────────────────────────
def fig_height_histograms() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, (slug, name, color) in zip(axes, LINES):
        df = pd.read_parquet(corridor_gt_path(slug), columns=["canopy_height_m"])
        h = df["canopy_height_m"].dropna().values
        ax.hist(h, bins=np.arange(0, 35.5, 0.5), color=color, alpha=0.85,
                edgecolor="none")
        ax.axvline(BRANCH_THRESHOLD, color="black", lw=1.0, ls="--",
                   label=f"Branch split (h = {BRANCH_THRESHOLD:.0f} m)")
        ax.set_title(f"{name} — n = {len(h):,}")
        ax.set_xlabel("canopy_height_m (LiDAR, point-level)")
        ax.set_ylabel("Count")
        ax.legend(loc="upper right")
        ax.set_xlim(0, 35)
    fig.suptitle("Analysis 1 — Canopy-height distribution, per line", y=1.02)
    fig.tight_layout()
    savefig("a01_height_histogram_per_line", fig)


# ── Analysis 2 ───────────────────────────────────────────────────────────────
def table_branch_share() -> None:
    rows = []
    for slug, name, _ in LINES:
        for res in (10, 5, 2.5):
            df = pd.read_parquet(corridor_grid_path(slug, res),
                                 columns=["height"])
            n_tot = int(len(df))
            n_b2 = int((df["height"] >= BRANCH_THRESHOLD).sum())
            rows.append({
                "line": name, "resolution_m": res,
                "n_cells_total": n_tot,
                "n_cells_branch2": n_b2,
                "branch2_pct": round(100 * n_b2 / n_tot, 3),
            })
    out = pd.DataFrame(rows)
    out.to_csv(TBL_DIR / "a02_branch2_share.csv", index=False)

    # Bar chart per line × resolution
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.35
    x = np.arange(3)
    for i, (slug, name, color) in enumerate(LINES):
        sub = out[out["line"] == name].sort_values("resolution_m",
                                                    ascending=False)
        ax.bar(x + (i - 0.5) * width, sub["branch2_pct"], width,
               color=color, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(["10 m", "5 m", "2.5 m"])
    ax.set_ylabel("Branch-2 cell share (%)")
    ax.set_title("Analysis 2 — Share of corridor cells in Branch 2 (h ≥ 15 m)")
    ax.legend()
    savefig("a02_branch2_share", fig)


# ── Analysis 3 ───────────────────────────────────────────────────────────────
def analysis_tall_trees() -> None:
    """Count, dist distribution, and source-tile concentration of h ≥ 25 m."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    rows = []
    for ax, (slug, name, color) in zip(axes, LINES):
        df = pd.read_parquet(corridor_gt_path(slug),
                             columns=["canopy_height_m", "dist_to_track_m",
                                      "source_file"])
        tall = df[df["canopy_height_m"] >= 25.0]
        ax.hist(tall["dist_to_track_m"].dropna(), bins=20, color=color,
                alpha=0.85, edgecolor="none")
        ax.set_title(f"{name} — h ≥ 25 m  (n = {len(tall):,})")
        ax.set_xlabel("dist_to_track_m")
        ax.set_ylabel("Count")
        top_tiles = (tall["source_file"].value_counts().head(5)
                     .rename_axis("source_file").reset_index(name="n"))
        top_tiles.insert(0, "line", name)
        rows.append(top_tiles)
    fig.suptitle("Analysis 3 — Tall-tree tail (h ≥ 25 m): dist-to-track distribution",
                 y=1.02)
    fig.tight_layout()
    savefig("a03_tall_trees_dist", fig)

    if rows:
        top = pd.concat(rows, ignore_index=True)
        top.to_csv(TBL_DIR / "a03_tall_trees_top_tiles.csv", index=False)

    # Summary count table
    rows2 = []
    for slug, name, _ in LINES:
        df = pd.read_parquet(corridor_gt_path(slug),
                             columns=["canopy_height_m"])
        rows2.append({
            "line": name,
            "n_points_total": int(len(df)),
            "n_points_h_ge_25m": int((df["canopy_height_m"] >= 25).sum()),
            "share_pct": round(100 * (df["canopy_height_m"] >= 25).mean(), 3),
        })
    pd.DataFrame(rows2).to_csv(TBL_DIR / "a03_tall_trees_count.csv", index=False)


# ── Analysis 4 ───────────────────────────────────────────────────────────────
def analysis_building_mask() -> None:
    """Before/after histogram tail — the mask's effect on the 5–12 m roof band.

    Reconstruct "pre-mask" by combining the kept (post-mask) GT points with the
    points that fell inside building footprints. We approximate "pre-mask" by
    intersecting GT points with the cached building_footprints.geojson — this is
    only an approximation because the live pipeline filters at point-load time,
    but the geometry is the same.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    rows = []
    bins = np.arange(0, 30.5, 0.5)

    for ax, (slug, name, color) in zip(axes, LINES):
        gt = pd.read_parquet(corridor_gt_path(slug),
                             columns=["x_utm", "y_utm", "canopy_height_m"])
        bld_path = APP_ROOT / "data" / "corridor" / slug / "building_footprints.geojson"
        if not bld_path.exists():
            ax.set_title(f"{name} — no building_footprints.geojson")
            continue

        bld = gpd.read_file(bld_path).to_crs(25832)
        bld["geometry"] = bld.geometry.buffer(0.5)

        # Sample a subset for speed — the histogram shape is preserved
        sample = gt.sample(n=min(40_000, len(gt)), random_state=0).copy()
        sample_gdf = gpd.GeoDataFrame(
            sample,
            geometry=gpd.points_from_xy(sample["x_utm"], sample["y_utm"]),
            crs=25832,
        )
        joined = gpd.sjoin(sample_gdf, bld[["geometry"]], predicate="within",
                           how="left")
        flags = joined["index_right"].notna().to_numpy()
        # drop duplicate sjoin matches by sample index
        flags = pd.Series(flags, index=joined.index).groupby(level=0).any().reindex(sample.index).fillna(False).to_numpy()
        inside_h = sample["canopy_height_m"].values[flags]
        # Show histogram of *post-mask kept* heights and overlaid the "removed"
        ax.hist(sample["canopy_height_m"].values, bins=bins, color=color,
                alpha=0.45, edgecolor="none", label=f"Kept points (sample)")
        ax.hist(inside_h, bins=bins, color="black", alpha=0.55,
                edgecolor="none", label=f"Inside building footprint (n_sample={len(inside_h):,})")
        ax.axvspan(5, 12, color="red", alpha=0.07,
                   label="Typical roof-ridge band (5–12 m)")
        ax.set_title(f"{name}")
        ax.set_xlabel("canopy_height_m")
        ax.set_ylabel("Count (40k sample)")
        ax.legend(loc="upper right", fontsize=7.5)
        rows.append({
            "line": name,
            "n_gt_points_total": int(len(gt)),
            "sample_n": int(len(sample)),
            "sample_inside_building": int(flags.sum()),
            "sample_inside_pct": round(100 * flags.mean(), 3),
            "sample_inside_h_median": float(np.nanmedian(inside_h))
                if len(inside_h) else float("nan"),
        })
    fig.suptitle("Analysis 4 — Building-mask audit: kept vs. would-be-removed points",
                 y=1.02)
    fig.tight_layout()
    savefig("a04_building_mask_audit", fig)
    pd.DataFrame(rows).to_csv(TBL_DIR / "a04_building_mask_audit.csv", index=False)


# ── Analysis 5 ───────────────────────────────────────────────────────────────
def analysis_gap_fill_oestjyske() -> None:
    """Height distribution of cells inside vs outside the 2.19 km gap-fill."""
    slug, name, color = "oestjyske_laengdebane", "Østjyske Længdebane", "#d62728"
    gap_path = APP_ROOT / "data" / "track_supplements" / f"{slug}_gap_fill.geojson"
    if not gap_path.exists():
        print(f"[a05] gap-fill geojson missing for {slug}")
        return

    grid = pd.read_parquet(corridor_grid_path(slug, 2.5),
                           columns=["cell_x", "cell_y", "height"])
    gap = gpd.read_file(gap_path).to_crs(25832)
    # Buffer the gap-fill LineString by 100 m to match the corridor buffer
    gap_buf_gdf = gpd.GeoDataFrame(geometry=[gap.geometry.unary_union.buffer(100)],
                                   crs=25832)

    grid_gdf = gpd.GeoDataFrame(
        grid,
        geometry=gpd.points_from_xy(grid["cell_x"] + 1.25, grid["cell_y"] + 1.25),
        crs=25832,
    )
    joined = gpd.sjoin(grid_gdf, gap_buf_gdf, predicate="within", how="left")
    in_gap = joined["index_right"].notna().groupby(level=0).any().reindex(
        grid.index).fillna(False).to_numpy()

    inside_h = grid["height"].values[in_gap]
    outside_h = grid["height"].values[~in_gap]

    fig, ax = plt.subplots(figsize=(8, 4.4))
    bins = np.arange(0, 30.5, 0.5)
    ax.hist(outside_h, bins=bins, color="#888888", alpha=0.45, edgecolor="none",
            density=True, label=f"Rest of corridor (n={(~in_gap).sum():,})")
    ax.hist(inside_h, bins=bins, color=color, alpha=0.85, edgecolor="none",
            density=True, label=f"Gap-fill buffer (n={in_gap.sum():,})")
    ax.axvline(BRANCH_THRESHOLD, color="black", lw=1.0, ls="--",
               label=f"Branch split (h = {BRANCH_THRESHOLD:.0f} m)")
    ax.set_title("Analysis 5 — Østjyske 2.19 km gap-fill: height distribution\n"
                 "(2.5 m grid, density-normalised)")
    ax.set_xlabel("height (LiDAR GT)")
    ax.set_ylabel("Density")
    ax.legend()
    savefig("a05_gap_fill_height_dist", fig)

    pd.DataFrame([{
        "n_cells_in_gap_fill_buffer": int(in_gap.sum()),
        "n_cells_outside": int((~in_gap).sum()),
        "in_gap_h_median": float(np.nanmedian(inside_h)) if len(inside_h) else float("nan"),
        "in_gap_h_p95": float(np.nanpercentile(inside_h, 95)) if len(inside_h) else float("nan"),
        "in_gap_branch2_share_pct": (
            round(100 * (inside_h >= BRANCH_THRESHOLD).mean(), 3)
            if len(inside_h) else float("nan")
        ),
        "outside_branch2_share_pct": round(
            100 * (outside_h >= BRANCH_THRESHOLD).mean(), 3),
    }]).to_csv(TBL_DIR / "a05_gap_fill_summary.csv", index=False)


def main() -> None:
    fig_height_histograms()
    table_branch_share()
    analysis_tall_trees()
    analysis_building_mask()
    analysis_gap_fill_oestjyske()
    print("Section 1 — done.")


if __name__ == "__main__":
    main()
