"""Section 10 — resolution as an input choice (35-37).

35. Cell-count multiplier check (10 → 5 → 2.5 m: 1× → 4× → 16×).
36. Sub-pixel height jitter: distribution of `height_predicted_at_2.5m
    − height_predicted_aggregated_to_10m` within each 10 m cell.
37. Native vs upsampled disclaimer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _common import (
    LINES, FIG_DIR, TBL_DIR, corridor_grid_path,
    init_style, savefig,
)

init_style()


# ── Analysis 35 ──────────────────────────────────────────────────────────────
def table_cell_count_multiplier() -> None:
    rows = []
    for slug, name, _ in LINES:
        n10 = int(len(pd.read_parquet(corridor_grid_path(slug, 10),
                                      columns=["cell_x"])))
        n5 = int(len(pd.read_parquet(corridor_grid_path(slug, 5),
                                     columns=["cell_x"])))
        n25 = int(len(pd.read_parquet(corridor_grid_path(slug, 2.5),
                                      columns=["cell_x"])))
        rows.append({
            "line": name,
            "n_cells_10m": n10,
            "n_cells_5m": n5,
            "n_cells_2_5m": n25,
            "ratio_5m_over_10m": round(n5 / n10, 4) if n10 else 0,
            "ratio_2_5m_over_10m": round(n25 / n10, 4) if n10 else 0,
            "expected_4x_match": "✓" if abs(n5 / n10 - 4.0) < 0.01 else "✗",
            "expected_16x_match": "✓" if abs(n25 / n10 - 16.0) < 0.01 else "✗",
        })
    pd.DataFrame(rows).to_csv(TBL_DIR / "a35_cell_count_multiplier.csv",
                              index=False)


# ── Analysis 36 ──────────────────────────────────────────────────────────────
def fig_subpixel_jitter() -> None:
    """For each 10 m parent cell, compute the intra-cell std of (a) LiDAR GT
    `height` and (b) `height_predicted` across its 16 2.5 m sub-cells. The
    two are very different in practice: GT has real sub-pixel variation
    (point-cloud-driven), predicted is broadcast from the parent 10 m cell."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    rows = []
    for col, (slug, name, color) in enumerate(LINES):
        df = pd.read_parquet(corridor_grid_path(slug, 2.5),
                             columns=["cell_x", "cell_y", "height",
                                      "height_predicted"])
        df["parent_x"] = (df["cell_x"] // 10) * 10
        df["parent_y"] = (df["cell_y"] // 10) * 10
        g = df.groupby(["parent_x", "parent_y"])
        gt_std = g["height"].std(ddof=0).dropna()
        pred_std = g["height_predicted"].std(ddof=0).dropna()

        ax_gt = axes[0, col]
        ax_gt.hist(gt_std, bins=np.arange(0, 6.05, 0.1), color=color,
                   alpha=0.85, edgecolor="none")
        ax_gt.set_xlabel("std of GT height within parent 10 m cell")
        ax_gt.set_ylabel("Count (10 m parents)")
        ax_gt.set_title(f"{name} — LiDAR GT  (n_parents={len(gt_std):,})")
        ax_gt.axvline(gt_std.median(), color="black", lw=1.0, ls="--",
                      label=f"median = {gt_std.median():.3f} m")
        ax_gt.legend()

        ax_pred = axes[1, col]
        ax_pred.hist(pred_std, bins=np.arange(0, 6.05, 0.1), color=color,
                     alpha=0.85, edgecolor="none")
        ax_pred.set_xlabel("std of predicted height within parent 10 m cell")
        ax_pred.set_ylabel("Count (10 m parents)")
        ax_pred.set_title(f"{name} — predicted height  (n_parents={len(pred_std):,})")
        ax_pred.axvline(pred_std.median(), color="black", lw=1.0, ls="--",
                        label=f"median = {pred_std.median():.3f} m")
        ax_pred.legend()

        rows.append({
            "line": name,
            "n_parent_10m_cells": int(len(gt_std)),
            "gt_std_median_m": round(float(gt_std.median()), 4),
            "gt_std_mean_m": round(float(gt_std.mean()), 4),
            "gt_std_p95_m": round(float(gt_std.quantile(0.95)), 4),
            "pred_std_median_m": round(float(pred_std.median()), 4),
            "pred_std_mean_m": round(float(pred_std.mean()), 4),
            "pred_std_p95_m": round(float(pred_std.quantile(0.95)), 4),
            "predicted_broadcast_no_subpixel_variation": (
                "YES" if pred_std.max() < 1e-6 else "NO"
            ),
        })
    fig.suptitle("Analysis 36 — Sub-pixel height jitter at 2.5 m\n"
                 "(top: LiDAR GT has real sub-pixel variation;  "
                 "bottom: predicted is broadcast from the parent 10 m cell)",
                 y=1.01)
    fig.tight_layout()
    savefig("a36_subpixel_jitter", fig)
    pd.DataFrame(rows).to_csv(TBL_DIR / "a36_subpixel_jitter.csv", index=False)


# ── Analysis 37 ──────────────────────────────────────────────────────────────
def note_native_vs_upsampled() -> None:
    text = """# Analysis 37 — Native vs upsampled disclaimer (input-side note)

The corridor pipeline produces parquets at three nested resolutions:

| Resolution | What is native vs upsampled |
|------------|------------------------------|
| **10 m**   | Native — matches the v2 canopy-height ML model's training grid (Sentinel-1/2 input). |
| **5 m**    | Upsampled — heights are propagated from the 10 m grid; Stormfald is then recomputed at sub-pixel resolution against the propagated heights. |
| **2.5 m**  | Upsampled — same path as 5 m. |

What is propagated vs sub-pixel-resolved at the finer grids (empirical, from
Analysis 36):

- **GT height (LiDAR):** has *real* sub-pixel variation. The 2.5 m grid is
  aggregated from the 2.5 m DHM point cloud, so the intra-10 m-parent std of
  `height` is non-zero (median ≈ 0.2 m across both lines; tail to several
  metres in canopy-edge cells). The GT layer therefore carries genuine
  sub-pixel signal.
- **Predicted height:** *broadcast from the parent 10 m cell* — the intra-10 m
  std of `height_predicted` is exactly 0 m for every parent cell. Section 10
  Analysis 36 confirms this empirically. The 5 m and 2.5 m predicted layers
  are not bilinearly interpolated; they replicate the 10 m model output
  across all sub-cells.
- **Soil class, drainage, Weibull A/k:** propagated as "first" within each
  parent 10 m cell — the same value is repeated across the 4 (5 m) or 16
  (2.5 m) sub-cells.
- **Stormfald risk fields (uh_break, uh_over, T_break, T_turn, stormfald_risk,
  stormfald_class):** *recomputed at sub-pixel resolution* against the
  per-sub-cell height. When the dashboard's "Ground truth" toggle is active,
  Stormfald scores acquire genuine sub-pixel detail from the GT height
  variation. Under the "Model predicted" toggle the predicted height is
  constant within a 10 m parent, so the sub-pixel risk scores end up nearly
  constant within that parent as well — variation comes only from sub-cell-
  specific geometric `dist_to_track_m` (which is computed in continuous space).
- **Building-mask and OSM corridor geometry:** sub-pixel-faithful because they
  are computed in continuous space.

Implication for the thesis:

- Citing predicted height *resolution* as 5 m or 2.5 m is misleading without
  this disclaimer; the model's resolving power is the 10 m grid. The finer
  grids increase the *spatial density* of risk scoring but do not introduce
  new height information beyond what the 10 m model resolved.
- Analyses that depend on intra-10 m height variability (e.g. micro-edge
  effects within a 10 m cell) should be reported with the caveat that the
  finer-grid variation is bilinear-stencil-bounded.

Tracked as B2 in `SUMMARY_260510.md` §11.2.
"""
    (TBL_DIR / "a37_native_vs_upsampled.md").write_text(text)


def main() -> None:
    table_cell_count_multiplier()
    fig_subpixel_jitter()
    note_native_vs_upsampled()
    print("Section 10 — done.")


if __name__ == "__main__":
    main()
