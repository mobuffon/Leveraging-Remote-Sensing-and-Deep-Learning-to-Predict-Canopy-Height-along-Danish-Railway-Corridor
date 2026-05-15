#!/usr/bin/env python3
"""Create train-vs-test CHM distribution + per-block tail-percentage figure.

Panel A:
- Overlaid CHM density curves for train/test, masked to canopy height >= 1.5 m.
- Annotates KS statistic computed from the masked histogram distributions.

Panel B:
- Per-block bar chart for percent of open-land pixels above 15 m and 20 m,
  re-based to denominator (open-land pixels with CHM >= 1.5 m).
- Bars are colored by train/test split.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402


def _mask_hist_at_threshold(
    left: np.ndarray,
    right: np.ndarray,
    counts: np.ndarray,
    threshold_m: float,
) -> np.ndarray:
    """Keep only mass above threshold, proportionally for partially overlapping bins."""
    widths = np.maximum(right - left, 1e-12)
    overlap = np.maximum(0.0, right - np.maximum(left, threshold_m))
    frac = np.clip(overlap / widths, 0.0, 1.0)
    return counts * frac


def _densities_from_hist(
    left: np.ndarray,
    right: np.ndarray,
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    widths = np.maximum(right - left, 1e-12)
    total = float(np.sum(counts))
    if total <= 0:
        return np.zeros_like(counts, dtype=float), widths
    density = counts / (total * widths)
    return density, widths


def _ks_from_binned_counts(train_counts: np.ndarray, test_counts: np.ndarray) -> float:
    """KS D statistic from aligned histogram bins via empirical CDF max distance."""
    tr_total = float(np.sum(train_counts))
    te_total = float(np.sum(test_counts))
    if tr_total <= 0 or te_total <= 0:
        return float("nan")
    cdf_tr = np.cumsum(train_counts) / tr_total
    cdf_te = np.cumsum(test_counts) / te_total
    return float(np.max(np.abs(cdf_tr - cdf_te)))


def build_figure(
    histogram_csv: Path,
    block_stats_csv: Path,
    out_path: Path,
    threshold_m: float = 1.5,
) -> None:
    hist_df = pd.read_csv(histogram_csv)
    blk_df = pd.read_csv(block_stats_csv)

    left = hist_df["bin_left_m"].to_numpy(dtype=float)
    right = hist_df["bin_right_m"].to_numpy(dtype=float)
    edges = np.r_[left[0], right]

    train_counts = hist_df["train_pixel_count_in_bin"].to_numpy(dtype=float)
    test_counts = hist_df["test_pixel_count_in_bin"].to_numpy(dtype=float)

    train_masked = _mask_hist_at_threshold(left, right, train_counts, threshold_m)
    test_masked = _mask_hist_at_threshold(left, right, test_counts, threshold_m)

    d_train, _ = _densities_from_hist(left, right, train_masked)
    d_test, _ = _densities_from_hist(left, right, test_masked)
    ks_d = _ks_from_binned_counts(train_masked, test_masked)

    # Convert percentages to denominator n_open_land_chm_ge_1p5_m (>= threshold subset).
    n_open = blk_df["n_open_land_excl_buildings"].to_numpy(dtype=float)
    n_ge15 = np.maximum(blk_df["n_open_land_chm_ge_1p5_m"].to_numpy(dtype=float), 1.0)
    gt15_n = (blk_df["pct_open_pixels_gt_15m"].to_numpy(dtype=float) / 100.0) * n_open
    gt20_n = (blk_df["pct_open_pixels_gt_20m"].to_numpy(dtype=float) / 100.0) * n_open
    blk_df["pct_gt15_of_ge1p5"] = 100.0 * gt15_n / n_ge15
    blk_df["pct_gt20_of_ge1p5"] = 100.0 * gt20_n / n_ge15

    split_rank = {"train": 0, "test": 1}
    blk_df["_split_rank"] = blk_df["split_ae_year"].map(split_rank).fillna(9)
    blk_df = blk_df.sort_values(["_split_rank", "block_id"]).reset_index(drop=True)

    x = np.arange(len(blk_df), dtype=float)
    width = 0.38
    split_colors = {"train": "#1f77b4", "test": "#ff7f0e"}
    bar_colors = [split_colors.get(s, "#7f7f7f") for s in blk_df["split_ae_year"]]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(16, 11), gridspec_kw={"height_ratios": [1.0, 1.25]}
    )

    ax1.stairs(d_train, edges, color="#1f77b4", linewidth=2.0, label="Train (h >= 1.5 m)")
    ax1.stairs(d_test, edges, color="#ff7f0e", linewidth=2.0, label="Test (h >= 1.5 m)")
    ax1.set_xlim(1.5, min(40.0, float(np.nanmax(right))))
    ax1.set_xlabel("Canopy height (m)")
    ax1.set_ylabel("Density")
    ax1.set_title("CHM height distribution (masked at >= 1.5 m)")
    ax1.grid(alpha=0.25, linestyle="--", linewidth=0.6)
    ax1.legend(loc="upper right")
    ax1.text(
        0.98,
        0.95,
        f"KS D = {ks_d:.4f}",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=11,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85},
    )

    ax2.bar(
        x - width / 2,
        blk_df["pct_gt15_of_ge1p5"].to_numpy(dtype=float),
        width=width,
        color=bar_colors,
        alpha=0.95,
        label="> 15 m (of h >= 1.5 m)",
    )
    ax2.bar(
        x + width / 2,
        blk_df["pct_gt20_of_ge1p5"].to_numpy(dtype=float),
        width=width,
        color=bar_colors,
        alpha=0.55,
        hatch="//",
        label="> 20 m (of h >= 1.5 m)",
    )
    ax2.set_ylabel("Percent of pixels (%)")
    ax2.set_title("Per-block tall-canopy share by split")
    ax2.set_xticks(x)
    ax2.set_xticklabels(blk_df["block_id"].tolist(), rotation=90, fontsize=8)
    ax2.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6)

    # Legend: split colors + threshold style.
    split_handles = [
        plt.Line2D([0], [0], color="#1f77b4", lw=8, label="Train blocks"),
        plt.Line2D([0], [0], color="#ff7f0e", lw=8, label="Test blocks"),
    ]
    thresh_handles, _ = ax2.get_legend_handles_labels()
    ax2.legend(handles=split_handles + thresh_handles, loc="upper right", ncol=2, fontsize=9)

    fig.suptitle("Train/Test CHM distribution comparison and per-block tail share", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def build_percent_only_figure(
    histogram_csv: Path,
    out_path: Path,
    threshold_m: float = 1.5,
) -> None:
    """Single-panel train/test distribution as percent per bin."""
    hist_df = pd.read_csv(histogram_csv)
    left = hist_df["bin_left_m"].to_numpy(dtype=float)
    right = hist_df["bin_right_m"].to_numpy(dtype=float)
    centers = hist_df["bin_center_m"].to_numpy(dtype=float)
    widths = np.maximum(right - left, 1e-12)

    train_counts = hist_df["train_pixel_count_in_bin"].to_numpy(dtype=float)
    test_counts = hist_df["test_pixel_count_in_bin"].to_numpy(dtype=float)

    train_masked = _mask_hist_at_threshold(left, right, train_counts, threshold_m)
    test_masked = _mask_hist_at_threshold(left, right, test_counts, threshold_m)

    tr_total = float(np.sum(train_masked))
    te_total = float(np.sum(test_masked))
    tr_pct = 100.0 * train_masked / tr_total if tr_total > 0 else np.zeros_like(train_masked)
    te_pct = 100.0 * test_masked / te_total if te_total > 0 else np.zeros_like(test_masked)
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.bar(
        centers - widths * 0.2,
        tr_pct,
        width=widths * 0.4,
        color="#1f77b4",
        alpha=0.55,
        label="Train",
        align="center",
    )
    ax.bar(
        centers + widths * 0.2,
        te_pct,
        width=widths * 0.4,
        color="#ff7f0e",
        alpha=0.55,
        label="Test",
        align="center",
    )
    ax.set_xlim(1.5, min(40.0, float(np.nanmax(right))))
    ax.set_xlabel("Canopy height (m)")
    ax.set_ylabel("Percent of split pixels per bin (%)")
    ax.set_title("Train vs test CHM distribution (masked at h >= 1.5 m)")
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def build_block_canopy_map_figure(
    block_stats_csv: Path,
    out_path: Path,
) -> None:
    """Map-like block grid: color by %>15m and marker by train/test split."""
    blk_df = pd.read_csv(block_stats_csv)
    if blk_df.empty:
        raise ValueError(f"No rows in block stats CSV: {block_stats_csv}")

    ne = blk_df["block_id"].str.split("_", expand=True).astype(int)
    blk_df["n_idx"] = ne[0]
    blk_df["e_idx"] = ne[1]
    blk_df["x_km"] = blk_df["e_idx"] * 10.0 + 5.0
    blk_df["y_km"] = blk_df["n_idx"] * 10.0 + 5.0

    vmin = float(np.nanmin(blk_df["pct_open_pixels_gt_15m"]))
    vmax = float(np.nanmax(blk_df["pct_open_pixels_gt_15m"]))

    fig, ax = plt.subplots(figsize=(10.5, 7.8))
    cmap = plt.cm.YlGn
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    # Draw each block as a 10x10 km square colored by tall-canopy share.
    for _, row in blk_df.iterrows():
        x0 = row["e_idx"] * 10.0
        y0 = row["n_idx"] * 10.0
        color = cmap(norm(float(row["pct_open_pixels_gt_15m"])))
        ax.add_patch(
            Rectangle(
                (x0, y0),
                10.0,
                10.0,
                facecolor=color,
                edgecolor="#333333",
                linewidth=0.7,
                alpha=0.95,
            )
        )

    train = blk_df[blk_df["split_ae_year"] == "train"]
    test = blk_df[blk_df["split_ae_year"] == "test"]

    if not train.empty:
        ax.scatter(
            train["x_km"],
            train["y_km"],
            marker="o",
            s=60,
            facecolors="none",
            edgecolors="#1f77b4",
            linewidths=1.8,
            label="Training blocks",
        )
    if not test.empty:
        ax.scatter(
            test["x_km"],
            test["y_km"],
            marker="^",
            s=70,
            facecolors="none",
            edgecolors="#d62728",
            linewidths=1.8,
            label="Test blocks",
        )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Pixels > 15 m (%)")

    ax.set_xlabel("Easting (km, EPSG:25832)")
    ax.set_ylabel("Northing (km, EPSG:25832)")
    ax.set_title("Dataset blocks colored by tall-canopy fraction (>15 m)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.18, linestyle="--", linewidth=0.6)

    x_min = float(np.min(blk_df["e_idx"])) * 10.0
    x_max = float(np.max(blk_df["e_idx"]) + 1) * 10.0
    y_min = float(np.min(blk_df["n_idx"])) * 10.0
    y_max = float(np.max(blk_df["n_idx"]) + 1) * 10.0
    pad = 4.0
    ax.set_xlim(x_min - pad, x_max + pad)
    ax.set_ylim(y_min - pad, y_max + pad)
    ax.legend(loc="upper left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--histogram-csv",
        type=Path,
        default=repo / "data_loading" / "eda_run" / "exports" / "gt_height_histogram_train_test_bins.csv",
    )
    ap.add_argument(
        "--block-stats-csv",
        type=Path,
        default=repo / "data_loading" / "eda_run" / "exports" / "block_mean_height_open_land.csv",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=repo / "data_loading" / "eda_run" / "figures" / "19_train_test_chm_dist_ks_and_block_tails.png",
    )
    ap.add_argument(
        "--out-percent-only",
        type=Path,
        default=repo / "data_loading" / "eda_run" / "figures" / "19b_train_test_chm_distribution_percent_only.png",
    )
    ap.add_argument(
        "--out-block-map",
        type=Path,
        default=repo / "data_loading" / "eda_run" / "figures" / "20_block_canopy_fraction_map_train_test.png",
    )
    ap.add_argument("--threshold-m", type=float, default=1.5)
    args = ap.parse_args()

    build_figure(
        histogram_csv=args.histogram_csv.resolve(),
        block_stats_csv=args.block_stats_csv.resolve(),
        out_path=args.out.resolve(),
        threshold_m=float(args.threshold_m),
    )
    build_percent_only_figure(
        histogram_csv=args.histogram_csv.resolve(),
        out_path=args.out_percent_only.resolve(),
        threshold_m=float(args.threshold_m),
    )
    build_block_canopy_map_figure(
        block_stats_csv=args.block_stats_csv.resolve(),
        out_path=args.out_block_map.resolve(),
    )
    print(f"Wrote figure: {args.out.resolve()}")
    print(f"Wrote figure: {args.out_percent_only.resolve()}")
    print(f"Wrote figure: {args.out_block_map.resolve()}")


if __name__ == "__main__":
    main()
