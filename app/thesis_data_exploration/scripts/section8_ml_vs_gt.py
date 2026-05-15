"""Section 8 — ML-predicted vs LiDAR ground-truth canopy height (29-32).

29. GT vs predicted scatter — six panels (one per model × resolution).
30. Per-model residual statistics by GT height band.
31. Branch-flip audit (GT vs predicted Branch-2 set) per line + combined.
32. Model-disagreement zones at 10 m — where three 10 m models disagree by
    > 3 m, what does GT say?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _common import (
    APP_ROOT, LINES, FIG_DIR, TBL_DIR, MODELS,
    BRANCH_THRESHOLD, corridor_grid_path, prediction_grid_path,
    init_style, savefig,
)

init_style()

GT_RES_TO_PARQUETS = {
    10:  [(slug, 10) for slug, _, _ in LINES],
    5:   [(slug, 5) for slug, _, _ in LINES],
    2.5: [(slug, 2.5) for slug, _, _ in LINES],
}


def _load_gt_combined(res: float) -> pd.DataFrame:
    """Concatenate per-line corridor grids at a given resolution."""
    parts = []
    for slug, _ in GT_RES_TO_PARQUETS[res]:
        df = pd.read_parquet(corridor_grid_path(slug, res),
                             columns=["cell_x", "cell_y", "height",
                                      "line_name"])
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def _join_gt_pred(model: str, res: float) -> pd.DataFrame:
    gt = _load_gt_combined(res)
    pred = pd.read_parquet(prediction_grid_path(model, res),
                           columns=["cell_x", "cell_y", "height_predicted"])
    return gt.merge(pred, on=["cell_x", "cell_y"], how="inner")


# ── Analysis 29 ──────────────────────────────────────────────────────────────
def fig_gt_vs_pred_scatter() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.5))
    axes_flat = axes.flatten()
    for ax, (model, res) in zip(axes_flat, MODELS):
        joined = _join_gt_pred(model, res)
        # Random subsample for visual clarity
        if len(joined) > 80_000:
            joined = joined.sample(n=80_000, random_state=0)
        gt = joined["height"].values
        pred = joined["height_predicted"].values
        ax.scatter(gt, pred, s=2, alpha=0.20, color="#1f77b4", edgecolor="none")
        lim = max(np.nanmax(gt), np.nanmax(pred)) * 1.05
        ax.plot([0, lim], [0, lim], color="red", lw=1.0, ls="--", label="1:1")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        # bias / RMSE annotation
        mask = np.isfinite(gt) & np.isfinite(pred)
        diff = pred[mask] - gt[mask]
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        bias = float(np.mean(diff))
        ax.set_title(f"{model}\n{res} m  (n={mask.sum():,};  "
                     f"bias={bias:+.2f} m, RMSE={rmse:.2f} m)",
                     fontsize=9)
        ax.set_xlabel("GT height (m)")
        ax.set_ylabel("predicted height (m)")
        ax.legend(loc="upper left", fontsize=7.5)
    fig.suptitle("Analysis 29 — GT vs predicted canopy height (cell-level joins)",
                 y=1.01)
    fig.tight_layout()
    savefig("a29_gt_vs_pred_scatter", fig)


# ── Analysis 30 ──────────────────────────────────────────────────────────────
def table_residual_stats_by_band() -> None:
    bands = [(-1, 5), (5, 15), (15, 200)]
    band_labels = ["h<5 m", "5–15 m", "h≥15 m"]
    rows = []
    for model, res in MODELS:
        joined = _join_gt_pred(model, res)
        gt = joined["height"].values
        pred = joined["height_predicted"].values
        diff = pred - gt
        for (lo, hi), lab in zip(bands, band_labels):
            mask = (gt >= lo) & (gt < hi) & np.isfinite(diff)
            n = int(mask.sum())
            if n == 0:
                continue
            rows.append({
                "model": model,
                "resolution_m": res,
                "gt_band": lab,
                "n_cells": n,
                "bias_mean_m": round(float(np.mean(diff[mask])), 3),
                "bias_median_m": round(float(np.median(diff[mask])), 3),
                "mae_m": round(float(np.mean(np.abs(diff[mask]))), 3),
                "rmse_m": round(float(np.sqrt(np.mean(diff[mask] ** 2))), 3),
                "std_m": round(float(np.std(diff[mask])), 3),
            })
    pd.DataFrame(rows).to_csv(TBL_DIR / "a30_residual_stats_by_band.csv",
                              index=False)


# ── Analysis 31 ──────────────────────────────────────────────────────────────
def table_branch_flip_audit() -> None:
    rows = []
    for model, res in MODELS:
        joined = _join_gt_pred(model, res)
        gt_b2 = joined["height"] >= BRANCH_THRESHOLD
        pred_b2 = joined["height_predicted"] >= BRANCH_THRESHOLD
        gt_only = int(((gt_b2) & (~pred_b2)).sum())   # GT thinks B2, pred doesn't
        pred_only = int(((~gt_b2) & (pred_b2)).sum()) # pred flips into B2
        agree = int(((gt_b2) & (pred_b2)).sum())
        # Combined + per-line
        for label in ["Combined"] + [n for _, n, _ in LINES]:
            if label == "Combined":
                sub = joined
            else:
                sub = joined[joined["line_name"] == label]
            gt_b2_s = sub["height"] >= BRANCH_THRESHOLD
            pred_b2_s = sub["height_predicted"] >= BRANCH_THRESHOLD
            flips_to_pred = int(((~gt_b2_s) & (pred_b2_s)).sum())
            flips_to_gt = int(((gt_b2_s) & (~pred_b2_s)).sum())
            agree_b2 = int(((gt_b2_s) & (pred_b2_s)).sum())
            rows.append({
                "model": model,
                "resolution_m": res,
                "subset": label,
                "n_cells": int(len(sub)),
                "agree_branch2": agree_b2,
                "flips_pred_into_b2": flips_to_pred,
                "flips_pred_out_of_b2": flips_to_gt,
                "flip_share_pct": round(100 * (flips_to_pred + flips_to_gt)
                                        / len(sub), 4) if len(sub) else 0.0,
            })
    pd.DataFrame(rows).to_csv(TBL_DIR / "a31_branch_flip_audit.csv",
                              index=False)


# ── Analysis 31b — flipped-cell soil composition (combined corridor) ─────────
def table_branch_flip_soil_composition() -> None:
    """For each model at 10 m, what's the soil composition of cells that
    *only* flip into Branch 2 under predicted height?"""
    rows = []
    # Build a combined "soil per cell at 10 m" lookup from the per-line grids
    grids = []
    for slug, name, _ in LINES:
        g = pd.read_parquet(corridor_grid_path(slug, 10),
                            columns=["cell_x", "cell_y",
                                     "mikkelsen_soil", "height"])
        g["line"] = name
        grids.append(g)
    grid10 = pd.concat(grids, ignore_index=True)

    for model, res in MODELS:
        if res != 10:
            continue
        pred = pd.read_parquet(prediction_grid_path(model, 10),
                               columns=["cell_x", "cell_y", "height_predicted"])
        joined = grid10.merge(pred, on=["cell_x", "cell_y"], how="inner")
        flip_in = joined[(joined["height"] < BRANCH_THRESHOLD)
                         & (joined["height_predicted"] >= BRANCH_THRESHOLD)]
        comp = flip_in["mikkelsen_soil"].dropna().astype(int).value_counts()
        total = int(comp.sum())
        for cls, n in comp.items():
            from _common import MIKKELSEN_SOIL_LABEL
            rows.append({
                "model": model,
                "subset": "flip_into_b2_via_predicted",
                "mikkelsen_class": int(cls),
                "label": MIKKELSEN_SOIL_LABEL.get(int(cls), "?"),
                "n_cells": int(n),
                "share_pct": round(100 * n / total, 3) if total else 0.0,
            })
    pd.DataFrame(rows).to_csv(TBL_DIR / "a31_branch_flip_soil.csv",
                              index=False)


# ── Analysis 32 ──────────────────────────────────────────────────────────────
def fig_model_disagreement_zones() -> None:
    """Cells where three 10 m models disagree on predicted height by > 3 m."""
    # Merge the three 10 m predictions on (cell_x, cell_y)
    models_10m = [m for m, r in MODELS if r == 10]
    merged = None
    for m in models_10m:
        df = pd.read_parquet(prediction_grid_path(m, 10),
                             columns=["cell_x", "cell_y", "height_predicted"]
                             ).rename(columns={"height_predicted": m})
        merged = df if merged is None else merged.merge(df, on=["cell_x", "cell_y"], how="outer")
    # GT from the combined corridor grid at 10 m
    gt = _load_gt_combined(10)
    merged = merged.merge(gt, on=["cell_x", "cell_y"], how="left")
    if not models_10m or merged is None or len(merged) == 0:
        return

    cols = models_10m
    spread = merged[cols].max(axis=1) - merged[cols].min(axis=1)
    disagree = merged[spread > 3.0]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    # Left: distribution of GT heights where models disagree by > 3 m
    axes[0].hist(disagree["height"].dropna(), bins=np.arange(0, 35, 0.5),
                 color="#9467bd", alpha=0.85, edgecolor="none")
    axes[0].axvline(BRANCH_THRESHOLD, color="black", lw=1.0, ls="--",
                    label=f"Branch split ({BRANCH_THRESHOLD:.0f} m)")
    axes[0].set_xlabel("GT height (m)")
    axes[0].set_ylabel("Count")
    axes[0].set_title(f"GT height where 10 m model spread > 3 m "
                      f"(n={len(disagree):,})")
    axes[0].legend()
    # Right: model spread distribution
    axes[1].hist(spread.dropna(), bins=np.arange(0, 25, 0.25),
                 color="#bcbd22", alpha=0.85, edgecolor="none")
    axes[1].axvline(3.0, color="red", lw=1.0, ls="--",
                    label="3 m disagreement threshold")
    axes[1].set_xlabel("max − min predicted height (m), 10 m models")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"10 m model spread distribution\n"
                      f"(n_all={len(spread):,};  > 3 m: {int((spread > 3.0).sum()):,})")
    axes[1].legend()
    fig.suptitle("Analysis 32 — Model-disagreement zones at 10 m", y=1.02)
    fig.tight_layout()
    savefig("a32_model_disagreement_zones", fig)

    # Summary table
    pd.DataFrame([{
        "n_total_cells": int(len(merged)),
        "n_disagreement_gt_3m": int((spread > 3.0).sum()),
        "disagreement_share_pct": round(100 * (spread > 3.0).mean(), 3),
        "median_spread_m": round(float(spread.median()), 3),
        "p95_spread_m": round(float(spread.quantile(0.95)), 3),
        "max_spread_m": round(float(spread.max()), 3),
        "n_disagreement_and_gt_b2": int(((spread > 3.0)
                                         & (merged["height"]
                                            >= BRANCH_THRESHOLD)).sum()),
        "n_disagreement_and_gt_branch1": int(((spread > 3.0)
                                              & (merged["height"]
                                                 < BRANCH_THRESHOLD)).sum()),
    }]).to_csv(TBL_DIR / "a32_model_disagreement_summary.csv", index=False)


def main() -> None:
    fig_gt_vs_pred_scatter()
    table_residual_stats_by_band()
    table_branch_flip_audit()
    table_branch_flip_soil_composition()
    fig_model_disagreement_zones()
    print("Section 8 — done.")


if __name__ == "__main__":
    main()
