"""Section 2 — distance-to-track geometry (analyses 6-9).

6.  Histogram of dist_to_track_m for full corridor and for Branch 2 only.
7.  Reach geometry h / dist_to_track_m bucket counts for Branch 2.
8.  Scatter of h vs dist_to_track_m (Branch 2 only), with the 1:1 line.
9.  OSM track-topology audit table per line.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from _common import (
    APP_ROOT, LINES, FIG_DIR, TBL_DIR,
    BRANCH_THRESHOLD, corridor_gt_path, init_style, savefig,
)

init_style()


# ── Analysis 6 ───────────────────────────────────────────────────────────────
def fig_dist_histograms() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    bins = np.arange(0, 102, 2)
    for col, (slug, name, color) in enumerate(LINES):
        df = pd.read_parquet(corridor_gt_path(slug),
                             columns=["canopy_height_m", "dist_to_track_m"])
        all_d = df["dist_to_track_m"].dropna()
        b2_d = df.loc[df["canopy_height_m"] >= BRANCH_THRESHOLD,
                      "dist_to_track_m"].dropna()
        ax_all = axes[0, col]
        ax_b2 = axes[1, col]
        ax_all.hist(all_d, bins=bins, color=color, alpha=0.85,
                    edgecolor="none")
        ax_all.set_title(f"{name} — full corridor  (n={len(all_d):,})")
        ax_all.set_xlabel("dist_to_track_m")
        ax_all.set_ylabel("Count")

        ax_b2.hist(b2_d, bins=bins, color=color, alpha=0.85, edgecolor="none")
        ax_b2.set_title(f"{name} — Branch 2 only  (n={len(b2_d):,})")
        ax_b2.set_xlabel("dist_to_track_m")
        ax_b2.set_ylabel("Count")
    fig.suptitle("Distance-to-track distribution", y=1.01)
    fig.tight_layout()
    savefig("a06_dist_to_track_histogram", fig)


# ── Analysis 7 ───────────────────────────────────────────────────────────────
def table_reach_buckets() -> None:
    rows = []
    edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, float("inf")]
    labels = ["[0, 0.2)", "[0.2, 0.4)", "[0.4, 0.6)", "[0.6, 0.8)",
              "[0.8, 1.0)", ">= 1.0"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (slug, name, color) in zip(axes, LINES):
        df = pd.read_parquet(corridor_gt_path(slug),
                             columns=["canopy_height_m", "dist_to_track_m"])
        b2 = df[(df["canopy_height_m"] >= BRANCH_THRESHOLD)
                & (df["dist_to_track_m"] > 0)].copy()
        b2["ratio"] = b2["canopy_height_m"] / b2["dist_to_track_m"]
        counts = pd.cut(b2["ratio"], edges, right=False,
                        labels=labels).value_counts().reindex(labels).fillna(0).astype(int)
        n_total = int(counts.sum())
        ax.bar(np.arange(len(labels)), counts.values, color=color, alpha=0.85)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_title(f"{name} — Branch 2 (n={n_total:,})")
        ax.set_ylabel("Count")
        ax.set_xlabel("h / dist_to_track_m")
        for x, c in enumerate(counts.values):
            if c > 0:
                ax.text(x, c, f"{c:,}", ha="center", va="bottom", fontsize=8)
        for label, cnt in zip(labels, counts.values):
            rows.append({"line": name, "bucket": label,
                         "n_cells": int(cnt),
                         "share_pct": round(100 * cnt / n_total, 3) if n_total else 0.0})
    fig.suptitle("Analysis 7 — Reach geometry h / dist_to_track_m  (Branch 2 only)",
                 y=1.02)
    fig.tight_layout()
    savefig("a07_reach_buckets", fig)
    pd.DataFrame(rows).to_csv(TBL_DIR / "a07_reach_buckets.csv", index=False)


# ── Analysis 8 ───────────────────────────────────────────────────────────────
def fig_h_vs_dist_scatter() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (slug, name, color) in zip(axes, LINES):
        df = pd.read_parquet(corridor_gt_path(slug),
                             columns=["canopy_height_m", "dist_to_track_m"])
        b2 = df[df["canopy_height_m"] >= BRANCH_THRESHOLD]
        ax.scatter(b2["dist_to_track_m"], b2["canopy_height_m"],
                   s=4, alpha=0.45, color=color, edgecolor="none")
        lim = max(b2["dist_to_track_m"].max(), b2["canopy_height_m"].max()) * 1.05
        ax.plot([0, lim], [0, lim], color="black", lw=1.0, ls="--",
                label="1:1  (h = dist)")
        ax.set_xlim(0, 100)
        ax.set_ylim(BRANCH_THRESHOLD - 2, max(35, b2["canopy_height_m"].max() * 1.05))
        ax.set_title(f"{name} — Branch 2  (n={len(b2):,})")
        ax.set_xlabel("dist_to_track_m")
        ax.set_ylabel("canopy_height_m")
        in_reach = int((b2["canopy_height_m"] >= b2["dist_to_track_m"]).sum())
        ax.text(0.97, 0.05,
                f"in-reach (h ≥ dist): {in_reach:,} / {len(b2):,}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, bbox=dict(boxstyle="round", fc="white", alpha=0.8))
        ax.legend(loc="upper right")
    fig.suptitle("Analysis 8 — h vs dist_to_track_m  (Branch 2, point-level)",
                 y=1.02)
    fig.tight_layout()
    savefig("a08_h_vs_dist_scatter", fig)


# ── Analysis 9 ───────────────────────────────────────────────────────────────
def table_osm_topology() -> None:
    osm_path = APP_ROOT / "data" / "hotosm_dnk_railways_lines_geojson" / \
        "hotosm_dnk_railways_lines_geojson.geojson"
    gdf = gpd.read_file(osm_path).to_crs(25832)
    rows = []
    for slug, name, _ in LINES:
        line_mask = gdf["name"].fillna("").str.lower().str.contains(name.lower())
        line_segs = gdf[line_mask]
        if len(line_segs) == 0:
            # fall back: name may be normalized differently
            line_segs = gdf[gdf["name"].fillna("").str.contains(name.split()[0])]
        seg_lengths = line_segs.geometry.length
        # Endpoints of each segment — find largest gap between consecutive endpoints
        # Simplify: use total length, count, and number of distinct names
        gap_fill = APP_ROOT / "data" / "track_supplements" / f"{slug}_gap_fill.geojson"
        gap_fill_km = 0.0
        if gap_fill.exists():
            gap_fill_km = float(gpd.read_file(gap_fill).to_crs(25832)
                                .geometry.length.sum() / 1000.0)
        rows.append({
            "line": name,
            "osm_segments_matched": int(len(line_segs)),
            "osm_total_length_km": round(float(seg_lengths.sum() / 1000.0), 3),
            "osm_segment_median_m": round(float(seg_lengths.median()), 1),
            "osm_segment_max_m": round(float(seg_lengths.max()), 1) if len(seg_lengths) else 0.0,
            "manual_gap_fill_km": round(gap_fill_km, 3),
            "manual_gap_fill_file": (
                f"app/data/track_supplements/{slug}_gap_fill.geojson"
                if gap_fill.exists() else "—"
            ),
        })
    pd.DataFrame(rows).to_csv(TBL_DIR / "a09_osm_topology_audit.csv", index=False)


def main() -> None:
    fig_dist_histograms()
    table_reach_buckets()
    fig_h_vs_dist_scatter()
    table_osm_topology()
    print("Section 2 — done.")


if __name__ == "__main__":
    main()
