"""Section 5 — drainage (analyses 21-22).

21. Quantify the would-be C_reg spread if a drainage layer were available, for
    each Mikkelsen class present in the corridor.
22. Comparison table of three drainage-proxy options.
"""
from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from _common import (
    LINES, FIG_DIR, TBL_DIR, BRANCH_THRESHOLD,
    corridor_gt_path, C_REG_NORWAY_SPRUCE, MIKKELSEN_SOIL_LABEL,
    init_style, savefig,
)

init_style()


# ── Analysis 21 ──────────────────────────────────────────────────────────────
def table_creg_drainage_sensitivity() -> None:
    """For each Mikkelsen class present, compute the C_reg drop from average
    (drainage=1) to poor (drainage=2) drainage in absolute and relative terms.
    """
    rows = []
    for cls in (1, 3, 5, 6):  # classes present in the corridor
        c1 = C_REG_NORWAY_SPRUCE[(cls, 1)]
        c2 = C_REG_NORWAY_SPRUCE[(cls, 2)]
        rows.append({
            "mikkelsen_class": cls,
            "label": MIKKELSEN_SOIL_LABEL[cls],
            "C_reg_drainage_1_Nm_per_kg": c1,
            "C_reg_drainage_2_Nm_per_kg": c2,
            "abs_drop_Nm_per_kg": c1 - c2,
            "rel_drop_pct": round(100 * (c1 - c2) / c1, 2),
        })
    out = pd.DataFrame(rows)
    out.to_csv(TBL_DIR / "a21_creg_drainage_sensitivity.csv", index=False)

    # Weighted sensitivity over the actual corridor cell composition
    weighted_rows = []
    for slug, name, _ in LINES:
        df = pd.read_parquet(corridor_gt_path(slug),
                             columns=["mikkelsen_soil"])
        df = df.dropna(subset=["mikkelsen_soil"])
        composition = df["mikkelsen_soil"].astype(int).value_counts(normalize=True)
        n_cells = int(df["mikkelsen_soil"].notna().sum())
        weighted_drop = 0.0
        weighted_abs = 0.0
        for cls, share in composition.items():
            if cls in (1, 3, 5, 6):
                c1 = C_REG_NORWAY_SPRUCE[(cls, 1)]
                c2 = C_REG_NORWAY_SPRUCE[(cls, 2)]
                weighted_drop += share * (c1 - c2) / c1
                weighted_abs += share * (c1 - c2)
        weighted_rows.append({
            "line": name,
            "n_gated_cells": n_cells,
            "weighted_creg_drop_pct": round(100 * weighted_drop, 3),
            "weighted_creg_drop_abs": round(weighted_abs, 3),
        })
    pd.DataFrame(weighted_rows).to_csv(
        TBL_DIR / "a21_creg_drainage_weighted_corridor.csv", index=False)

    # Bar chart of absolute / relative drop per class
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    labels = [r["label"] for r in rows]
    x = np.arange(len(rows))
    axes[0].bar(x, [r["abs_drop_Nm_per_kg"] for r in rows], color="#7570b3")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=20,
                                                    ha="right")
    axes[0].set_ylabel("C_reg drop (N·m / kg)")
    axes[0].set_title("Absolute drop: drainage 1 → 2")
    axes[1].bar(x, [r["rel_drop_pct"] for r in rows], color="#1b9e77")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=20,
                                                    ha="right")
    axes[1].set_ylabel("Relative drop (%)")
    axes[1].set_title("Relative drop")
    fig.suptitle("Analysis 21 — C_reg sensitivity to drainage state\n"
                 "(Norway spruce lookup; classes present in the corridor)",
                 y=1.02)
    fig.tight_layout()
    savefig("a21_creg_drainage_sensitivity", fig)


# ── Analysis 22 ──────────────────────────────────────────────────────────────
def table_drainage_proxy_options() -> None:
    rows = [
        {
            "proxy": "DEM-derived TWI (Topographic Wetness Index)",
            "source": "DHM/Terræn 0.4 m + e.g. WhiteboxTools",
            "native_resolution_m": "0.4 (input DEM) → 10 m corridor grid",
            "coverage": "all of Denmark",
            "license": "Open (DAGI)",
            "pros": ("captures relative topographic position; widely used in "
                     "forest hydrology"),
            "cons": ("does not encode subsurface; calibration vs gleyed-soil "
                     "ground truth required"),
        },
        {
            "proxy": "Proximity to gleyed GEUS lithology codes",
            "source": "GEUS Jordartskort v7.1",
            "native_resolution_m": "1:25,000 polygons",
            "coverage": "all of Denmark",
            "license": "CC-BY-4.0",
            "pros": ("zero new data; consistent with existing soil layer; can "
                     "fuse with Mikkelsen 5/6 boundaries"),
            "cons": ("indirect — geomorphic gleying is not the same as poor "
                     "current drainage; ditched fields confound the signal"),
        },
        {
            "proxy": "Copernicus HRL Permanent Wet Areas",
            "source": "Copernicus Land Monitoring Service HRL Wetlands 2018",
            "native_resolution_m": "10 m (binary)",
            "coverage": "EEA-39, incl. Denmark",
            "license": "Open (Copernicus)",
            "pros": ("native 10 m; remotely sensed (Sentinel-1/2); aligns with "
                     "v2 canopy-height grid"),
            "cons": ("binary; misses seasonally waterlogged sites; sparse "
                     "inside forest canopies due to SAR/optical occlusion"),
        },
    ]
    pd.DataFrame(rows).to_csv(TBL_DIR / "a22_drainage_proxy_options.csv",
                              index=False)


def main() -> None:
    table_creg_drainage_sensitivity()
    table_drainage_proxy_options()
    print("Section 5 — done.")


if __name__ == "__main__":
    main()
