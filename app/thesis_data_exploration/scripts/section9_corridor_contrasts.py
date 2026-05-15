"""Section 9 — per-corridor input contrasts (analyses 33-34).

33. Side-by-side input cards: total cells, Branch-2 share, dominant soil class,
    dist_to_track distribution, weibull_k distribution per line.
34. Land-cover narrative scaffold (Copernicus CLC is out-of-scope per the
    exploration doc, but we still produce a comparison table with the data
    sources and a placeholder note).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _common import (
    LINES, FIG_DIR, TBL_DIR, BRANCH_THRESHOLD,
    corridor_gt_path, MIKKELSEN_SOIL_LABEL,
    init_style, savefig,
)

init_style()


# ── Analysis 33 ──────────────────────────────────────────────────────────────
def table_side_by_side_input_cards() -> None:
    cards = []
    for slug, name, _ in LINES:
        df = pd.read_parquet(corridor_gt_path(slug))
        n_total = len(df)
        n_b2 = int((df["canopy_height_m"] >= BRANCH_THRESHOLD).sum())
        # Dominant soil class among gated cells
        soils = df["mikkelsen_soil"].dropna()
        if len(soils):
            top_soil = int(soils.astype(int).mode().iloc[0])
            top_soil_share = round(100 * (soils.astype(int) == top_soil).mean(), 2)
        else:
            top_soil = -1
            top_soil_share = 0.0
        # dist quantiles
        dist = df["dist_to_track_m"].dropna()
        wk = df["weibull_k"].dropna()
        cards.append({
            "metric": "Total GT points",
            name: int(n_total),
        })
        # build incrementally below
    # Easier: collect per-metric rows
    metric_rows = []

    def metric_row(metric_name, vals):
        return {"metric": metric_name, **{name: vals[name] for _, name, _ in LINES}}

    # Compute each per line
    metrics = {n: {} for _, n, _ in LINES}
    for slug, name, _ in LINES:
        df = pd.read_parquet(corridor_gt_path(slug))
        metrics[name]["Total GT points"] = f"{len(df):,}"
        metrics[name]["Branch-2 points (h ≥ 15 m)"] = f"{int((df['canopy_height_m'] >= BRANCH_THRESHOLD).sum()):,}"
        metrics[name]["Branch-2 share (%)"] = f"{100 * (df['canopy_height_m'] >= BRANCH_THRESHOLD).mean():.3f}"
        soils = df["mikkelsen_soil"].dropna()
        if len(soils):
            top_soil = int(soils.astype(int).mode().iloc[0])
            ts_share = 100 * (soils.astype(int) == top_soil).mean()
            metrics[name]["Dominant soil"] = (
                f"{MIKKELSEN_SOIL_LABEL[top_soil]} ({ts_share:.1f} %)"
            )
        else:
            metrics[name]["Dominant soil"] = "—"
        d = df["dist_to_track_m"].dropna()
        metrics[name]["dist_to_track median (m)"] = f"{d.median():.2f}"
        metrics[name]["dist_to_track p95 (m)"] = f"{d.quantile(0.95):.2f}"
        wk = df["weibull_k"].dropna()
        metrics[name]["weibull_k median"] = f"{wk.median():.3f}" if len(wk) else "—"
        wA = df["weibull_A_50m"].dropna()
        metrics[name]["weibull_A_50m median (m/s)"] = f"{wA.median():.3f}" if len(wA) else "—"
        ph = df["height_predicted"].dropna()
        metrics[name]["GT max h (m)"] = f"{df['canopy_height_m'].max():.2f}"
        metrics[name]["pred max h (m)"] = f"{ph.max():.2f}" if len(ph) else "—"

    keys = list(next(iter(metrics.values())).keys())
    out = []
    for k in keys:
        out.append({"metric": k, **{n: metrics[n][k] for _, n, _ in LINES}})
    pd.DataFrame(out).to_csv(TBL_DIR / "a33_side_by_side_input_cards.csv",
                              index=False)

    # Multi-panel visual side-by-side
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = ["canopy_height_m", "dist_to_track_m", "weibull_k"]
    titles = ["Canopy height (m)", "dist_to_track (m)", "weibull_k (–)"]
    for ax, col, ttl in zip(axes, panels, titles):
        for slug, name, color in LINES:
            df = pd.read_parquet(corridor_gt_path(slug), columns=[col])
            vals = df[col].dropna()
            ax.hist(vals, bins=40, color=color, alpha=0.5, edgecolor="none",
                    density=True, label=name)
        ax.set_title(ttl)
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend(fontsize=7.5)
    fig.suptitle("Analysis 33 — Side-by-side per-line input distributions",
                 y=1.04)
    fig.tight_layout()
    savefig("a33_side_by_side_inputs", fig)


# ── Analysis 34 ──────────────────────────────────────────────────────────────
def table_land_cover_scaffold() -> None:
    text = """# Analysis 34 — Land-cover narrative scaffold

The thesis exploration document deliberately leaves the Copernicus CLC land-
cover analysis as a scaffold rather than a finished figure. The qualitative
narrative — "Vendsysselbanen passes through coastal forest, Østjyske through
agricultural patchwork" — is repeated elsewhere in the project but a quantitative
confirmation needs a Copernicus CLC raster (or HRL Forest layer) intersected
with the 100 m corridor buffer per line.

This analysis produces the comparison-table scaffold and identifies the exact
data product to fetch. The corridor pipeline does *not* currently fetch this
layer, so the result is left as a sketch.

| Layer                         | Provider     | Native resolution | Coverage     | License        |
|-------------------------------|--------------|-------------------|--------------|----------------|
| Copernicus CLC 2018           | EEA          | 100 m / vector    | EEA-39       | Open           |
| Copernicus HRL Forest 2018    | EEA          | 10 m              | EEA-39       | Open           |
| Basemap04 (GeoDanmark)        | SDFE         | vector            | Denmark      | Open (DAGI)    |
| HRL Imperviousness 2018       | EEA          | 10 m              | EEA-39       | Open           |

Analysis steps for the future implementation (out of scope for this thesis
iteration but documented for replicability):

1. Buffer the per-line track LineString by 100 m in EPSG:25832.
2. Zonal-statistics the chosen CLC/HRL Forest raster within each buffer.
3. Report % forest, % agricultural, % artificial per line.
4. Stratify by 1 km along-track to surface clusters of forest.
"""
    (TBL_DIR / "a34_land_cover_scaffold.md").write_text(text)


def main() -> None:
    table_side_by_side_input_cards()
    table_land_cover_scaffold()
    print("Section 9 — done.")


if __name__ == "__main__":
    main()
