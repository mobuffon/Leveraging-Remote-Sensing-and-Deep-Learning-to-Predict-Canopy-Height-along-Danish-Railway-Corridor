"""Section 6 — tree allometry, input-side calibration (analyses 23-25).

23. Mikkelsen Table 3.1 fit-residual plot (measured H/D pairs + post-fit curve +
    pre-fit curve + residual panel).
24. Per-cell dbh uncertainty band for Branch-2 cells, based on Table-3.1 fit
    residuals.
25. Single-species constraint statement (markdown note).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.corridor.stormfald_calibrate_dbh import (
    MEASURED_PAIRS, OLD_A, OLD_B, fit_loglog, predict,
)

from _common import (
    LINES, FIG_DIR, TBL_DIR, BRANCH_THRESHOLD,
    corridor_gt_path, init_style, savefig,
)

init_style()


# ── Analysis 23 ──────────────────────────────────────────────────────────────
def fig_table_31_fit_residuals() -> None:
    h = np.array([p[2] for p in MEASURED_PAIRS])
    d = np.array([p[3] for p in MEASURED_PAIRS])
    a_new, b_new = fit_loglog(h, d)
    h_grid = np.linspace(8, 28, 200)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5),
                             gridspec_kw={"width_ratios": [1.4, 1.0]})
    # Left panel: data + both fits
    ax = axes[0]
    ax.scatter(h, d, s=42, color="#222222", zorder=3,
               label=f"Mikkelsen Table 3.1 measured (n={len(h)})")
    ax.plot(h_grid, predict(h_grid, OLD_A, OLD_B),
            color="#888888", lw=1.4, ls="--",
            label=f"Pre-refit  dbh = {OLD_A} · h^{OLD_B}")
    ax.plot(h_grid, predict(h_grid, a_new, b_new),
            color="#d62728", lw=1.6,
            label=f"Post-refit  dbh = {a_new:.4f} · h^{b_new:.4f}")
    ax.set_xlabel("h_m (canopy height)")
    ax.set_ylabel("dbh_cm")
    ax.set_title("Allometric fit — Mikkelsen 2007 Table 3.1")
    ax.legend(fontsize=8.5)

    # Right panel: residuals (pre vs post)
    ax2 = axes[1]
    res_pre = (predict(h, OLD_A, OLD_B) - d) / d * 100
    res_post = (predict(h, a_new, b_new) - d) / d * 100
    x = np.arange(len(h))
    ax2.bar(x - 0.20, res_pre, width=0.4, color="#888888",
            label=f"Pre-refit  (|err| mean = {np.mean(np.abs(res_pre)):.2f} %)")
    ax2.bar(x + 0.20, res_post, width=0.4, color="#d62728",
            label=f"Post-refit  (|err| mean = {np.mean(np.abs(res_post)):.2f} %)")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([p[0] for p in MEASURED_PAIRS], rotation=70, fontsize=7)
    ax2.set_ylabel("Residual (% of measured)")
    ax2.set_title("Per-stand residuals")
    ax2.legend(fontsize=8.5)
    fig.suptitle("Analysis 23 — dbh allometric fit against Mikkelsen Table 3.1",
                 y=1.03)
    fig.tight_layout()
    savefig("a23_table_31_fit_residuals", fig)

    pd.DataFrame([
        {"compartment": p[0], "age_yr": p[1], "h_m": p[2], "d_cm_measured": p[3],
         "d_cm_pre_refit": round(predict(np.array([p[2]]), OLD_A, OLD_B)[0], 3),
         "d_cm_post_refit": round(predict(np.array([p[2]]), a_new, b_new)[0], 3),
         "pre_err_pct": round((predict(np.array([p[2]]), OLD_A, OLD_B)[0] - p[3]) / p[3] * 100, 2),
         "post_err_pct": round((predict(np.array([p[2]]), a_new, b_new)[0] - p[3]) / p[3] * 100, 2),
         } for p in MEASURED_PAIRS
    ]).to_csv(TBL_DIR / "a23_table_31_residuals.csv", index=False)


# ── Analysis 24 ──────────────────────────────────────────────────────────────
def fig_per_cell_dbh_uncertainty() -> None:
    """Plot the per-cell dbh ± fit residual band for Branch-2 cells.

    For each cell with h ≥ 15 m, we already have dbh_m in the parquet (computed
    from the production allometric). We attach ±3.32 % (mean |err|) and ±7.69 %
    (max |err|) bands as the input-side uncertainty.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    rows = []
    MEAN_ERR_PCT = 3.32
    MAX_ERR_PCT = 7.69
    for ax, (slug, name, color) in zip(axes, LINES):
        df = pd.read_parquet(corridor_gt_path(slug),
                             columns=["canopy_height_m", "dbh_m"])
        b2 = df.dropna(subset=["dbh_m"])
        b2 = b2[b2["canopy_height_m"] >= BRANCH_THRESHOLD]
        h = b2["canopy_height_m"].values
        dbh_cm = b2["dbh_m"].values * 100  # m -> cm
        ax.scatter(h, dbh_cm, s=4, alpha=0.4, color=color, edgecolor="none",
                   label=f"Branch 2 cells (n={len(b2):,})")
        # ± band lines using fit residuals
        h_grid = np.linspace(15, max(35, h.max() + 1), 100)
        # Use the post-fit predicted curve as the band centre
        from src.corridor.stormfald_calibrate_dbh import MEASURED_PAIRS as MP
        h_m = np.array([p[2] for p in MP]); d_m = np.array([p[3] for p in MP])
        a, b = fit_loglog(h_m, d_m)
        pred = predict(h_grid, a, b)
        ax.plot(h_grid, pred, color="black", lw=1.2, label="fit centre")
        ax.fill_between(h_grid, pred * (1 - MEAN_ERR_PCT/100),
                        pred * (1 + MEAN_ERR_PCT/100),
                        color="black", alpha=0.18,
                        label=f"± mean |err| = {MEAN_ERR_PCT} %")
        ax.fill_between(h_grid, pred * (1 - MAX_ERR_PCT/100),
                        pred * (1 + MAX_ERR_PCT/100),
                        color="black", alpha=0.08,
                        label=f"± max |err| = {MAX_ERR_PCT} %")
        ax.set_xlim(15, max(35, h.max() + 1))
        ax.set_xlabel("canopy_height_m")
        ax.set_ylabel("dbh (cm)")
        ax.set_title(f"{name}  (n={len(b2):,})")
        ax.legend(fontsize=8, loc="upper left")
        rows.append({
            "line": name,
            "n_b2_cells": int(len(b2)),
            "dbh_cm_mean": round(float(dbh_cm.mean()), 3),
            "dbh_cm_p95": round(float(np.percentile(dbh_cm, 95)), 3),
            "dbh_cm_uncertainty_mean_band_cm": round(
                float(MEAN_ERR_PCT / 100 * dbh_cm.mean()), 3),
            "dbh_cm_uncertainty_max_band_cm": round(
                float(MAX_ERR_PCT / 100 * dbh_cm.mean()), 3),
        })
    fig.suptitle("Analysis 24 — Per-cell dbh and fit-residual uncertainty band",
                 y=1.02)
    fig.tight_layout()
    savefig("a24_per_cell_dbh_uncertainty", fig)
    pd.DataFrame(rows).to_csv(TBL_DIR / "a24_per_cell_dbh_uncertainty.csv",
                              index=False)


# ── Analysis 25 ──────────────────────────────────────────────────────────────
def note_single_species_constraint() -> None:
    text = """# Analysis 25 — Single-species constraint (input-side note)

All STORMFALD_PARAMS constants used in the per-cell physics are Norway-spruce-
specific:

| Parameter            | Value          | Source                                |
|----------------------|----------------|---------------------------------------|
| Modulus of Rupture   | 40 MPa         | ForestGALES Norway-spruce lower bound |
| Stem form factor     | 0.42           | Magnussen 1983 (Norway spruce)        |
| Stem density         | 700 kg/m³      | Green-wood density, Norway spruce     |
| Allometric (a, b)    | (0.528, 1.268) | Mikkelsen Table 3.1 — *Norway spruce* |
| C_reg lookup         | per-soil×drainage | Nicoll & Gardiner 2003 / Hale 2015 — Norway spruce |

The corridor contains a mixed-species canopy but no per-cell species layer is
currently fed into the pipeline. Mikkelsen 2007 explicitly restricted his test
to monoculture Norway spruce (PDF p. 32). Broadleaves typically have higher
modulus of rupture (oak ≈ 95 MPa vs spruce 40 MPa), so per-cell `uh_break` is
likely underestimated on broadleaf-dominated cells by ≈ 50 %. The net direction
of the bias on the corridor depends on the species mix, which is unknown at the
cell level. This is tracked as A4 in `SUMMARY_260510.md` §11.1; the fix path is
to wire TreeSatAI species classification per cell, then fork STORMFALD_PARAMS
and C_REG_NORWAY_SPRUCE into per-species dicts.

This single-species constraint is an *input-side* limitation: the model
parameters are species-conditional, but the species input is missing.
"""
    (TBL_DIR / "a25_single_species_constraint.md").write_text(text)


def main() -> None:
    fig_table_31_fit_residuals()
    fig_per_cell_dbh_uncertainty()
    note_single_species_constraint()
    print("Section 6 — done.")


if __name__ == "__main__":
    main()
