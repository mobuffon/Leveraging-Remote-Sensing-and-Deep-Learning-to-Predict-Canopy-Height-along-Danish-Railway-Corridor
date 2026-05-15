"""Section 3 — wind climate (analyses 10-15).

10. Histograms of weibull_A_50m and weibull_k overlaid with Mikkelsen calibration
    line (k≈1.85) and GWA3 northern-Jutland mode (k≈2.45).
11. A_h vs canopy_height_m scatter (Branch 2 only).
12. 25 m vs 50 m projection-path comparison for A_h.
13. Spatial map of weibull_k (hex-bin) across the corridor bbox.
14. Roughness-class γ sensitivity: γ=0.20 (Class 2) vs γ=0.30 (Class 3).
15. Wind-source comparison table (no compute — literature reference).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _common import (
    APP_ROOT, LINES, FIG_DIR, TBL_DIR,
    BRANCH_THRESHOLD, corridor_gt_path, init_style, savefig,
)

init_style()

MIKKELSEN_K = 1.85
GWA3_NJ_K = 2.45


# ── Analysis 10 ──────────────────────────────────────────────────────────────
def fig_weibull_A_k_histograms() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for col, (slug, name, color) in enumerate(LINES):
        df = pd.read_parquet(corridor_gt_path(slug),
                             columns=["weibull_A_50m", "weibull_k",
                                      "canopy_height_m"])
        # Use only gated cells (Weibull is only sampled for Branch 2)
        gated = df.dropna(subset=["weibull_A_50m", "weibull_k"])

        ax_A = axes[0, col]
        ax_A.hist(gated["weibull_A_50m"], bins=40, color=color, alpha=0.85,
                  edgecolor="none")
        ax_A.set_title(f"{name} — Weibull A @ 50 m  (n={len(gated):,})")
        ax_A.set_xlabel("weibull_A_50m (m/s)")
        ax_A.set_ylabel("Count")

        ax_k = axes[1, col]
        ax_k.hist(gated["weibull_k"], bins=40, color=color, alpha=0.85,
                  edgecolor="none")
        ax_k.axvline(MIKKELSEN_K, color="black", lw=1.2, ls="--",
                     label=f"Mikkelsen calibration k ≈ {MIKKELSEN_K}")
        ax_k.axvline(GWA3_NJ_K, color="red", lw=1.2, ls=":",
                     label=f"GWA3 N-Jutland mode k ≈ {GWA3_NJ_K}")
        ax_k.set_title(f"{name} — Weibull k")
        ax_k.set_xlabel("weibull_k (–)")
        ax_k.set_ylabel("Count")
        ax_k.legend(fontsize=8)
    fig.suptitle("Weibull A and k distributions (gated cells)",
                 y=1.01)
    fig.tight_layout()
    savefig("a10_weibull_A_k_histograms", fig)


# ── Analysis 11 ──────────────────────────────────────────────────────────────
def fig_A_h_vs_height() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (slug, name, color) in zip(axes, LINES):
        df = pd.read_parquet(corridor_gt_path(slug),
                             columns=["weibull_A_h", "canopy_height_m"])
        gated = df.dropna(subset=["weibull_A_h"])
        b2 = gated[gated["canopy_height_m"] >= BRANCH_THRESHOLD]
        ax.scatter(b2["canopy_height_m"], b2["weibull_A_h"],
                   s=4, alpha=0.4, color=color, edgecolor="none")
        ax.set_xlabel("canopy_height_m")
        ax.set_ylabel("weibull_A_h (projected to canopy)")
        ax.set_title(f"{name}  (n={len(b2):,})")
    fig.suptitle("Per-cell projected Weibull A_h vs canopy height",
                 y=1.02)
    fig.tight_layout()
    savefig("a11_A_h_vs_height", fig)


# ── Analysis 12 ──────────────────────────────────────────────────────────────
def fig_projection_path_comparison() -> None:
    """Compare A_h computed from 25 m (Mikkelsen path) vs from 50 m (pipeline)."""
    GAMMA = 0.20
    H_REF_PIPE = 50.0
    H_REF_MIK = 25.0

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    rows = []
    for ax, (slug, name, color) in zip(axes, LINES):
        df = pd.read_parquet(corridor_gt_path(slug),
                             columns=["weibull_A_50m", "canopy_height_m"])
        b2 = df.dropna(subset=["weibull_A_50m"])
        b2 = b2[b2["canopy_height_m"] >= BRANCH_THRESHOLD]
        if len(b2) == 0:
            continue
        h = b2["canopy_height_m"].values
        A50 = b2["weibull_A_50m"].values
        # Pipeline: A_h = A50 * (h/50)^γ
        A_h_pipe = A50 * (h / H_REF_PIPE) ** GAMMA
        # Mikkelsen path: first project A50 → A25 (downward) using the same
        # γ — equivalent to A_25 = A50 * (25/50)^γ — then project up/down to h.
        A_25 = A50 * (H_REF_MIK / H_REF_PIPE) ** GAMMA
        A_h_mik = A_25 * (h / H_REF_MIK) ** GAMMA
        delta = A_h_pipe - A_h_mik
        ax.hist(delta, bins=40, color=color, alpha=0.85, edgecolor="none")
        ax.set_xlabel("A_h(pipeline, 50 m → h)  −  A_h(Mikkelsen, 25 m → h)  [m/s]")
        ax.set_ylabel("Count")
        ax.set_title(f"{name}  (n={len(b2):,})")
        rows.append({
            "line": name,
            "n_b2_cells": int(len(b2)),
            "delta_mean_ms": round(float(np.nanmean(delta)), 4),
            "delta_median_ms": round(float(np.nanmedian(delta)), 4),
            "delta_max_abs_ms": round(float(np.nanmax(np.abs(delta))), 4),
        })
    fig.suptitle("Analysis 12 — A_h shift between 50 m and 25 m projection paths\n"
                 "(both use γ = 0.20)",
                 y=1.01)
    fig.tight_layout()
    savefig("a12_projection_path_comparison", fig)
    pd.DataFrame(rows).to_csv(TBL_DIR / "a12_projection_path_comparison.csv",
                              index=False)


# ── Analysis 13 ──────────────────────────────────────────────────────────────
def fig_k_spatial_map() -> None:
    """Hex-bin of weibull_k across the combined corridor footprint."""
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    dfs = []
    for slug, name, _ in LINES:
        df = pd.read_parquet(corridor_gt_path(slug),
                             columns=["x_utm", "y_utm", "weibull_k"])
        df = df.dropna(subset=["weibull_k"])
        df["line"] = name
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    hb = ax.hexbin(combined["x_utm"], combined["y_utm"],
                   C=combined["weibull_k"], reduce_C_function=np.mean,
                   gridsize=80, cmap="viridis")
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("mean weibull_k (–)")
    ax.set_xlabel("x_utm (EPSG:25832)")
    ax.set_ylabel("y_utm (EPSG:25832)")
    ax.set_title("Analysis 13 — Spatial pattern of GWA3 weibull_k\n"
                 "(combined corridor, hex-binned)")
    ax.set_aspect("equal")
    savefig("a13_k_spatial_map", fig)

    # Per-line k summary statistics
    rows = []
    for name, sub in combined.groupby("line", sort=False):
        rows.append({
            "line": name,
            "n_cells_gated": int(len(sub)),
            "k_min": round(float(sub["weibull_k"].min()), 3),
            "k_p05": round(float(sub["weibull_k"].quantile(0.05)), 3),
            "k_median": round(float(sub["weibull_k"].median()), 3),
            "k_p95": round(float(sub["weibull_k"].quantile(0.95)), 3),
            "k_max": round(float(sub["weibull_k"].max()), 3),
            "k_std": round(float(sub["weibull_k"].std()), 4),
        })
    pd.DataFrame(rows).to_csv(TBL_DIR / "a13_k_summary_by_line.csv",
                              index=False)


# ── Analysis 14 ──────────────────────────────────────────────────────────────
def fig_roughness_sensitivity() -> None:
    """γ = 0.20 (class 2 agricultural) vs γ = 0.30 (class 3 forested)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    rows = []
    for ax, (slug, name, color) in zip(axes, LINES):
        df = pd.read_parquet(corridor_gt_path(slug),
                             columns=["weibull_A_50m", "canopy_height_m"])
        b2 = df.dropna(subset=["weibull_A_50m"])
        b2 = b2[b2["canopy_height_m"] >= BRANCH_THRESHOLD]
        if len(b2) == 0:
            continue
        h = b2["canopy_height_m"].values
        A50 = b2["weibull_A_50m"].values
        A_h_020 = A50 * (h / 50.0) ** 0.20
        A_h_030 = A50 * (h / 50.0) ** 0.30
        delta = A_h_030 - A_h_020
        ax.hist(delta, bins=40, color=color, alpha=0.85, edgecolor="none")
        ax.set_xlabel("A_h(γ=0.30) − A_h(γ=0.20)  [m/s]")
        ax.set_ylabel("Count")
        ax.set_title(f"{name}  (Branch 2, n={len(b2):,})")
        rows.append({
            "line": name,
            "n_b2_cells": int(len(b2)),
            "delta_mean_ms": round(float(np.nanmean(delta)), 4),
            "delta_median_ms": round(float(np.nanmedian(delta)), 4),
            "delta_p95_ms": round(float(np.nanpercentile(delta, 95)), 4),
            "delta_min_ms": round(float(np.nanmin(delta)), 4),
        })
    fig.suptitle("Analysis 14 — Roughness-class γ sensitivity on A_h\n"
                 "(γ=0.30 forested vs γ=0.20 agricultural, both at h_ref=50 m)",
                 y=1.01)
    fig.tight_layout()
    savefig("a14_roughness_gamma_sensitivity", fig)
    pd.DataFrame(rows).to_csv(TBL_DIR / "a14_roughness_gamma_sensitivity.csv",
                              index=False)


# ── Analysis 15 ──────────────────────────────────────────────────────────────
def table_wind_source_comparison() -> None:
    rows = [
        {
            "product": "GWA3 (Global Wind Atlas v3)",
            "provider": "DTU Wind / World Bank ESMAP",
            "resolution_native": "~250 m",
            "reference_height_m": 50,
            "period": "1986–2018 ERA5 downscaled",
            "k_range_n_jutland": "≈ 2.30–2.55 (modal ≈ 2.45)",
            "validation_DK": "global product; not station-validated for DK",
            "license": "CC-BY-4.0",
            "in_use": "✓ (this thesis)",
        },
        {
            "product": "NEWA (New European Wind Atlas)",
            "provider": "DTU Wind / consortium",
            "resolution_native": "3 km mesoscale + 50 m microscale",
            "reference_height_m": 50,
            "period": "1989–2018",
            "k_range_n_jutland": "≈ 2.00–2.20 (typically lower than GWA3)",
            "validation_DK": "validated against 291 European mast/lidar sites",
            "license": "CC-BY-4.0",
            "in_use": "candidate replacement (§11 B1)",
        },
        {
            "product": "DMI long-term station Weibull",
            "provider": "Danish Meteorological Institute",
            "resolution_native": "point",
            "reference_height_m": 10,
            "period": "≥ 30 yr at climate stations",
            "k_range_n_jutland": "≈ 1.7–2.0 at coastal/inland N-Jutland stations",
            "validation_DK": "is the validation reference",
            "license": "open / on request",
            "in_use": "candidate (§11 B1)",
        },
        {
            "product": "Mikkelsen 2007 calibration set",
            "provider": "Mikkelsen 2007 thesis",
            "resolution_native": "point",
            "reference_height_m": 25,
            "period": "1934–2005 storm history (Table 5.1)",
            "k_range_n_jutland": "k ≈ 1.79–1.86 across Giesegaard/Ostrup stands",
            "validation_DK": "37 stands at Giesegaard + Ostrup",
            "license": "literature",
            "in_use": "calibration reference",
        },
    ]
    pd.DataFrame(rows).to_csv(TBL_DIR / "a15_wind_source_comparison.csv",
                              index=False)


def main() -> None:
    fig_weibull_A_k_histograms()
    fig_A_h_vs_height()
    fig_projection_path_comparison()
    fig_k_spatial_map()
    fig_roughness_sensitivity()
    table_wind_source_comparison()
    print("Section 3 — done.")


if __name__ == "__main__":
    main()
