"""
Risk-scoring evaluation pipeline (Stormfald GT vs ML-predicted heights)
=======================================================================
For each (model_id, resolution) pair, this script runs *every* metric and
plot listed in `app/RISK_EVAL_BRAINSTORM_260506.md` — Tiers A through H —
catches per-tier exceptions, and writes:

    app/risk_eval/<line_slug>/leaderboard.parquet
    app/risk_eval/<line_slug>/leaderboard.csv
    data/corridor/<line>/risk_eval/<model_id>/<res>/figs/*.png
    data/corridor/<line>/risk_eval/<model_id>/<res>/tables/*.csv
    data/corridor/<line>/risk_eval/<model_id>/<res>/report.md

Multi-model items (H2 Pareto, H3 pairwise model κ, H4 per-class win-rate,
G5 McNemar) are no-ops with a single model and activate when more model IDs
are passed via `--model-id`.

Usage:
    python -u -m src.corridor.risk_eval                       # default model + line
    python -u -m src.corridor.risk_eval --model-id swin_v1 \
                                        --model-id swin_v2    # multi-model leaderboard
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import stats as _scipy_stats
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    roc_curve,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

from .config import (  # noqa: E402
    DEFAULT_LINE_NAME,
    STORMFALD_MIN_HEIGHT_M,
    corridor_paths,
    line_to_slug,
)
from .stormfald import (  # noqa: E402
    breakage_score_from_T,
    classify_stormfald_risk,
    compute_potential_risk,
    compute_return_period,
    compute_uh_break,
    compute_uh_over,
    dbh_from_height,
    stormfald_branch_mask,
)
from .wind_atlas import (  # noqa: E402
    GWA3_REF_HEIGHT_M,
    ROUGHNESS_GAMMA,
    project_weibull_A_to_height,
)
from .risk_factors import reach_factor  # noqa: E402

# ── Constants ─────────────────────────────────────────────────────────────
TIER_ORDER = ["low", "medium", "high", "very_high"]
TIER_INT   = {c: i for i, c in enumerate(TIER_ORDER)}
ALL_RESOLUTIONS = (10.0, 5.0, 2.5)
DEFAULT_MODEL_ID = "swin_multimodal_ae_s1_10m_20260416_212959"
DEFAULT_PREDICTIONS_ROOT = REPO_ROOT / "app" / "predictions"
SOIL_LABELS = {1: "Brown earth", 3: "Podzol", 5: "BE/Gley", 6: "Peaty gley"}


def _res_slug(resolution_m: float) -> str:
    return "10m" if resolution_m == 10.0 else "5m" if resolution_m == 5.0 else "2_5m"


def discover_predictions_path(model_id: str, resolution_m: float,
                              predictions_root: Path) -> Path | None:
    """Find a per-model consolidated predictions parquet, if one exists.

    Convention: ``<predictions_root>/<model_id>/corridor_grid_<res_slug>.parquet``
    with at least the columns ``cell_x``, ``cell_y``, ``height_predicted``.
    Returns None if no file exists — caller falls back to in-grid heights.
    """
    candidate = predictions_root / model_id / f"corridor_grid_{_res_slug(resolution_m)}.parquet"
    return candidate if candidate.exists() else None


def auto_discover_model_ids(predictions_root: Path) -> list[str]:
    """Return every model_id under predictions_root that has at least one
    consolidated parquet (corridor_grid_<res_slug>.parquet).  Skips dirs
    starting with ``_`` (treated as archive / scratch)."""
    if not predictions_root.exists():
        return []
    out = []
    for d in sorted(predictions_root.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        if any(d.glob("corridor_grid_*.parquet")):
            out.append(d.name)
    return out


# ─────────────────────────────────────────────────────────────────────────
# 0. Stormfald recompute on an arbitrary height column
# ─────────────────────────────────────────────────────────────────────────
def recompute_stormfald(df: pd.DataFrame, height_col: str) -> dict[str, np.ndarray]:
    """Re-run Phases 1+2+3 with df[height_col] as the canopy height.

    Returns aligned 1-D arrays with NaN for Branch 1 cells.  Mirrors the
    dashboard's "Model predicted" recompute path in `app.marimo.py`.
    """
    h    = df[height_col].fillna(0.0).to_numpy(dtype=np.float64)
    dist = df["dist_to_track_m"].to_numpy(dtype=np.float64)
    n    = len(df)
    b2   = stormfald_branch_mask(h)

    def _na(): return np.full(n, np.nan, dtype=np.float64)
    out = {
        "h": h, "dist": dist, "b2": b2,
        "potential_risk": compute_potential_risk(h, dist),
        "weibull_A_h": _na(), "dbh_m": _na(), "uh_break": _na(),
        "T_break": _na(), "breakage_score": _na(),
        "uh_over": _na(),  "T_turn": _na(),  "overturn_score": _na(),
        "T_yr": _na(),     "stormfald_risk": _na(),
        "stormfald_class": np.array([None] * n, dtype=object),
        "reach_factor":   _na(),
    }
    if not b2.any():
        return out

    h2   = h[b2]
    d2   = dist[b2]
    A50  = df.loc[b2, "weibull_A_50m"].to_numpy(dtype=np.float64)
    kw   = df.loc[b2, "weibull_k"].to_numpy(dtype=np.float64)
    soil = df.loc[b2, "mikkelsen_soil"].fillna(1).astype(int).to_numpy()
    drn  = df.loc[b2, "drainage"].fillna(1).astype(int).to_numpy()

    A_h  = project_weibull_A_to_height(A50, h2, h_ref=GWA3_REF_HEIGHT_M, gamma=ROUGHNESS_GAMMA)
    dbh  = dbh_from_height(h2)
    uhb  = compute_uh_break(h2)
    Tb   = compute_return_period(uhb, A_h, kw, h2, min_h=STORMFALD_MIN_HEIGHT_M)
    bs   = breakage_score_from_T(Tb)
    uho, _sw = compute_uh_over(h2, dbh, soil, drn)
    Tt   = compute_return_period(uho, A_h, kw, h2, min_h=STORMFALD_MIN_HEIGHT_M)
    os_  = breakage_score_from_T(Tt)
    Tc   = np.minimum(Tb, Tt)
    rf   = reach_factor(d2, h2).astype(np.float64)
    risk = (rf * np.maximum(bs, os_)).clip(0.0, 1.0)
    cls  = classify_stormfald_risk(risk)

    out["weibull_A_h"][b2]    = A_h
    out["dbh_m"][b2]          = dbh
    out["uh_break"][b2]       = uhb
    out["T_break"][b2]        = Tb
    out["breakage_score"][b2] = bs
    out["uh_over"][b2]        = uho
    out["T_turn"][b2]         = Tt
    out["overturn_score"][b2] = os_
    out["T_yr"][b2]           = Tc
    out["stormfald_risk"][b2] = risk
    out["stormfald_class"][b2] = np.array(cls, dtype=object)
    out["reach_factor"][b2]   = rf
    return out


def build_comparison(grid_path: Path,
                     predictions_path: Path | None = None) -> pd.DataFrame:
    """Load a grid parquet and add aligned `_gt` / `_pred` columns.

    If ``predictions_path`` is given, read that parquet (must contain
    ``cell_x``, ``cell_y``, ``height_predicted``) and overwrite the grid's
    ``height_predicted`` column with it.  This is the multi-model entry
    point: each candidate model gets its own consolidated predictions
    parquet keyed on the same cell grid.
    """
    df = pd.read_parquet(grid_path)
    if predictions_path is not None:
        ext = pd.read_parquet(predictions_path)
        required = {"cell_x", "cell_y", "height_predicted"}
        missing = required - set(ext.columns)
        if missing:
            raise ValueError(f"{predictions_path} missing columns {missing}")
        # Drop the in-grid (baseline) heights and merge in the alternative.
        df = df.drop(columns=["height_predicted"], errors="ignore").merge(
            ext[["cell_x", "cell_y", "height_predicted"]],
            on=["cell_x", "cell_y"], how="left", validate="one_to_one",
        )
        miss_n = int(df["height_predicted"].isna().sum())
        if miss_n:
            print(f"  WARN: {miss_n:,} cells unmatched in {predictions_path.name}; "
                  "they fall to Branch 1 in the predicted-side recompute.")
    if "height_predicted" not in df.columns:
        raise ValueError(f"{grid_path} has no `height_predicted` column")

    # Wrap the parquet's stored (GT-driven) Stormfald outputs as `_gt`.
    df = df.rename(columns={
        "stormfald_class":        "stormfald_class_gt",
        "stormfald_risk":         "stormfald_risk_gt",
        "return_period_yr":       "T_yr_gt",
        "return_period_break_yr": "T_break_gt",
        "return_period_turn_yr":  "T_turn_gt",
        "uh_break":               "uh_break_gt",
        "uh_over":                "uh_over_gt",
        "breakage_score":         "breakage_score_gt",
        "overturn_score":         "overturn_score_gt",
        "potential_risk":         "potential_risk_gt",
    }).copy()
    df["h_gt"] = df["height"].astype(float)
    df["b2_gt"] = stormfald_branch_mask(df["h_gt"].to_numpy())
    df["reach_factor_gt"] = reach_factor(df["dist_to_track_m"].to_numpy(),
                                         df["h_gt"].to_numpy()).astype(float)

    # Predicted-side: re-run Stormfald on `height_predicted`.
    pred = recompute_stormfald(df, height_col="height_predicted")
    df["h_pred"]               = pred["h"]
    df["b2_pred"]              = pred["b2"]
    df["potential_risk_pred"]  = pred["potential_risk"]
    df["uh_break_pred"]        = pred["uh_break"]
    df["uh_over_pred"]         = pred["uh_over"]
    df["T_break_pred"]         = pred["T_break"]
    df["T_turn_pred"]          = pred["T_turn"]
    df["T_yr_pred"]            = pred["T_yr"]
    df["breakage_score_pred"]  = pred["breakage_score"]
    df["overturn_score_pred"]  = pred["overturn_score"]
    df["stormfald_risk_pred"]  = pred["stormfald_risk"]
    df["stormfald_class_pred"] = pred["stormfald_class"]
    df["reach_factor_pred"]    = pred["reach_factor"]

    df["both_b2"] = df["b2_gt"] & df["b2_pred"]
    return df


def _plot_confusion(cm_df: pd.DataFrame, title: str, out_path: Path) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    fig, ax = plt.subplots(figsize=(max(4, len(cm_df.columns)), max(3, len(cm_df))))
    vals = cm_df.values.astype(float)
    im = ax.imshow(vals, cmap="Blues")
    ax.set_xticks(range(len(cm_df.columns)))
    ax.set_yticks(range(len(cm_df)))
    ax.set_xticklabels(cm_df.columns, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(cm_df.index, fontsize=8)
    thresh = vals.max() / 2
    for i in range(len(cm_df)):
        for j in range(len(cm_df.columns)):
            ax.text(j, i, int(vals[i, j]), ha="center", va="center",
                    fontsize=8, color="white" if vals[i, j] > thresh else "black")
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("Ground truth", fontsize=9)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────
# Tier A — confusion matrices
# ─────────────────────────────────────────────────────────────────────────
def tier_A(df: pd.DataFrame, out_tables: Path, out_figs: Path) -> dict:
    res = {}

    # --- A1: 4×4 on stormfald_class, both-B2 ---
    sub = df[df["both_b2"]].copy()
    res["A1_n_both_b2"] = int(len(sub))
    if len(sub):
        cm = confusion_matrix(sub["stormfald_class_gt"].astype(str),
                              sub["stormfald_class_pred"].astype(str),
                              labels=TIER_ORDER)
        cm1_df = pd.DataFrame(cm,
                     index=[f"GT_{c}" for c in TIER_ORDER],
                     columns=[f"P_{c}" for c in TIER_ORDER])
        cm1_df.to_csv(out_tables / "A1_confusion_4x4.csv")
        _plot_confusion(cm1_df, "A1: Risk class (4×4, both Branch-2)", out_figs / "A1_confusion_4x4.png")
        res["A1_overall_accuracy"] = float(np.trace(cm) / max(cm.sum(), 1))

    # --- A2: binary at-risk (T ≤ 18 y) ---
    if len(sub):
        at_gt   = (sub["T_yr_gt"]   <= 18).astype(int)
        at_pred = (sub["T_yr_pred"] <= 18).astype(int)
        cm2 = confusion_matrix(at_gt, at_pred, labels=[0, 1])
        cm2_df = pd.DataFrame(cm2,
                     index=["not_at_risk_gt", "at_risk_gt"],
                     columns=["not_at_risk_pred", "at_risk_pred"])
        cm2_df.to_csv(out_tables / "A2_binary_at_risk.csv")
        _plot_confusion(cm2_df, "A2: Binary at-risk (T ≤ 18 y)", out_figs / "A2_binary_at_risk.png")
        if cm2.size == 4:
            tn, fp, fn, tp = cm2.ravel()
            res.update({
                "A2_recall":      float(tp / max(tp + fn, 1)),
                "A2_specificity": float(tn / max(tn + fp, 1)),
                "A2_precision":   float(tp / max(tp + fp, 1)),
                "A2_f1":          float(f1_score(at_gt, at_pred, zero_division=0)),
            })

    # --- A3: needs-clearance binary ({high, very_high} vs rest) ---
    if len(sub):
        nc_gt   = sub["stormfald_class_gt"].isin(["high", "very_high"]).astype(int)
        nc_pred = sub["stormfald_class_pred"].isin(["high", "very_high"]).astype(int)
        cm3 = confusion_matrix(nc_gt, nc_pred, labels=[0, 1])
        cm3_df = pd.DataFrame(cm3,
                     index=["below_gt", "above_gt"],
                     columns=["below_pred", "above_pred"])
        cm3_df.to_csv(out_tables / "A3_needs_clearance.csv")
        _plot_confusion(cm3_df, "A3: Needs clearance (high/very_high)", out_figs / "A3_needs_clearance.png")
        if cm3.size == 4:
            tn3, fp3, fn3, tp3 = cm3.ravel()
            res.update({
                "A3_recall":      float(tp3 / max(tp3 + fn3, 1)),
                "A3_specificity": float(tn3 / max(tn3 + fp3, 1)),
                "A3_f1":          float(f1_score(nc_gt, nc_pred, zero_division=0)),
            })

    # --- A4: branch-routing 3-way (B1 / B2_unreach / B2_reach) ---
    def _route(b2, rf):
        rf = np.where(np.isnan(rf), 0.0, rf)
        return np.where(b2,
                        np.where(rf > 0, "B2_reach", "B2_unreach"),
                        "B1")
    rt_gt   = _route(df["b2_gt"].to_numpy(),   df["reach_factor_gt"].to_numpy())
    rt_pred = _route(df["b2_pred"].to_numpy(), df["reach_factor_pred"].to_numpy())
    labels_r = ["B1", "B2_unreach", "B2_reach"]
    cm4 = confusion_matrix(rt_gt, rt_pred, labels=labels_r)
    cm4_df = pd.DataFrame(cm4,
                 index=[f"GT_{l}" for l in labels_r],
                 columns=[f"P_{l}" for l in labels_r])
    cm4_df.to_csv(out_tables / "A4_branch_routing.csv")
    _plot_confusion(cm4_df, "A4: Branch routing (3-way)", out_figs / "A4_branch_routing.png")
    res["A4_routing_accuracy"] = float((rt_gt == rt_pred).mean())

    # --- A5: 5×5 with explicit Branch-1 row/column ---
    cls_gt = pd.Series(df["stormfald_class_gt"].to_numpy())
    cls_pr = pd.Series(df["stormfald_class_pred"].to_numpy())
    lg = np.where(df["b2_gt"].to_numpy(),
                  cls_gt.fillna("low").astype(str).to_numpy(),
                  "Branch1")
    lp = np.where(df["b2_pred"].to_numpy(),
                  cls_pr.fillna("low").astype(str).to_numpy(),
                  "Branch1")
    labels5 = ["Branch1"] + TIER_ORDER
    cm5 = confusion_matrix(lg, lp, labels=labels5)
    cm5_df = pd.DataFrame(cm5,
                 index=[f"GT_{l}" for l in labels5],
                 columns=[f"P_{l}" for l in labels5])
    cm5_df.to_csv(out_tables / "A5_confusion_5x5.csv")
    _plot_confusion(cm5_df, "A5: Full 5×5 (incl. Branch-1)", out_figs / "A5_confusion_5x5.png")
    res["A5_overall_accuracy"]  = float(np.trace(cm5) / max(cm5.sum(), 1))
    # Directional flip counts (Q4 decision):
    #   GT B2 → pred B1 = "missed tall tree" — the operationally serious flip
    #   pred B2 → GT B1 = model over-predicts a tall tree
    n_miss_tall = int((df["b2_gt"] & ~df["b2_pred"]).sum())
    n_over_tall = int((~df["b2_gt"] & df["b2_pred"]).sum())
    res["A5_n_flip_gt_b2_pred_b1"] = n_miss_tall
    res["A5_n_flip_pred_b2_gt_b1"] = n_over_tall
    res["A5_n_branch_flip"]        = n_miss_tall + n_over_tall
    return res


# ─────────────────────────────────────────────────────────────────────────
# Tier B — ordinal agreement metrics
# ─────────────────────────────────────────────────────────────────────────
def tier_B(df: pd.DataFrame) -> dict:
    sub = df[df["both_b2"]].copy()
    if len(sub) == 0:
        return {}
    yt = sub["stormfald_class_gt"].astype(str).to_numpy()
    yp = sub["stormfald_class_pred"].astype(str).to_numpy()
    yt_int = sub["stormfald_class_gt"].map(TIER_INT).astype(float).to_numpy()
    yp_int = sub["stormfald_class_pred"].map(TIER_INT).astype(float).to_numpy()
    res = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res["B1_kappa_quadratic"]   = float(cohen_kappa_score(yt, yp, weights="quadratic", labels=TIER_ORDER))
        res["B2_kappa_linear"]      = float(cohen_kappa_score(yt, yp, weights="linear",    labels=TIER_ORDER))
        res["B3_balanced_accuracy"] = float(balanced_accuracy_score(yt, yp))
        res["B4_macro_f1"]          = float(f1_score(yt, yp, average="macro",
                                                     labels=TIER_ORDER, zero_division=0))
        res["B4_weighted_f1"]       = float(f1_score(yt, yp, average="weighted",
                                                     labels=TIER_ORDER, zero_division=0))
        if len(np.unique(yt_int)) > 1 and len(np.unique(yp_int)) > 1:
            sp = _scipy_stats.spearmanr(yt_int, yp_int)
            kt = _scipy_stats.kendalltau(yt_int, yp_int)
            res["B5_spearman"] = float(getattr(sp, "correlation", sp[0]))
            res["B5_kendall"]  = float(getattr(kt, "correlation", kt[0]))
    return res


# ─────────────────────────────────────────────────────────────────────────
# Tier C — continuous risk metrics + plots
# ─────────────────────────────────────────────────────────────────────────
def tier_C(df: pd.DataFrame, out_figs: Path) -> dict:
    sub = df[df["both_b2"]].copy()
    res = {}
    if len(sub) == 0:
        return res
    y    = sub["stormfald_risk_gt"].to_numpy(dtype=float)
    yhat = sub["stormfald_risk_pred"].to_numpy(dtype=float)
    m = ~(np.isnan(y) | np.isnan(yhat))
    y, yhat = y[m], yhat[m]
    if len(y) == 0:
        return res

    res["C2_rmse_risk"] = float(np.sqrt(np.mean((yhat - y) ** 2)))
    res["C2_mae_risk"]  = float(np.mean(np.abs(yhat - y)))
    res["C2_bias_risk"] = float(np.mean(yhat - y))
    res["C3_r2"]        = float(r2_score(y, yhat)) if len(y) > 1 else float("nan")
    pr = _scipy_stats.pearsonr(y, yhat)
    res["C3_pearson_r"] = float(getattr(pr, "statistic", pr[0]))

    # C1 — scatter
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y, yhat, s=2, alpha=0.3, rasterized=True)
    ax.plot([0, 1], [0, 1], color="red", lw=1, ls="--")
    ax.set_xlabel("stormfald_risk (GT)"); ax.set_ylabel("stormfald_risk (pred)")
    ax.set_title(f"C1 — risk_pred vs risk_gt   (n={len(y):,})\n"
                 f"RMSE={res['C2_rmse_risk']:.4f}  Pearson r={res['C3_pearson_r']:.3f}")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    fig.savefig(out_figs / "C1_scatter_risk.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # C4 — residuals by GT class
    sub_m = sub.loc[sub.index[m]] if hasattr(sub.index, "__getitem__") else sub
    sub_m = sub.iloc[np.where(m)[0]].assign(resid=yhat - y)
    fig, ax = plt.subplots(figsize=(7, 4))
    data = [sub_m.loc[sub_m["stormfald_class_gt"] == c, "resid"].to_numpy() for c in TIER_ORDER]
    present = [(c, d) for c, d in zip(TIER_ORDER, data) if len(d) > 0]
    if present:
        ax.boxplot([p[1] for p in present], tick_labels=[p[0] for p in present], showfliers=False)
        ax.axhline(0, color="grey", lw=1, ls=":")
    ax.set_xlabel("GT class"); ax.set_ylabel("residual (pred − GT)")
    ax.set_title("C4 — Risk residuals by GT class")
    fig.savefig(out_figs / "C4_residuals_by_gt_class.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # C5 — reliability diagram (bin GT into deciles, plot mean predicted)
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(y, bins) - 1, 0, len(bins) - 2)
    centres, mp = [], []
    for i in range(len(bins) - 1):
        sel = idx == i
        if sel.sum() > 0:
            centres.append((bins[i] + bins[i + 1]) / 2)
            mp.append(yhat[sel].mean())
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
    if centres:
        ax.plot(centres, mp, "o-", color="#ff6b35")
    ax.set_xlabel("GT risk (binned)"); ax.set_ylabel("Mean predicted risk")
    ax.set_title("C5 — Reliability diagram")
    fig.savefig(out_figs / "C5_reliability.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # C6 — log10 |T_pred / T_gt|
    Tg = sub.iloc[np.where(m)[0]]["T_yr_gt"].to_numpy()
    Tp = sub.iloc[np.where(m)[0]]["T_yr_pred"].to_numpy()
    okT = (Tg > 0) & (Tp > 0) & np.isfinite(Tg) & np.isfinite(Tp)
    if okT.any():
        log_ratio = np.log10(Tp[okT] / Tg[okT])
        res["C6_log10_T_ratio_mae"] = float(np.mean(np.abs(log_ratio)))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(log_ratio, bins=50, color="#3498db", alpha=0.7)
        ax.axvline(0, color="grey", lw=1, ls=":")
        ax.set_xlabel("log10(T_pred / T_gt)"); ax.set_ylabel("Cells")
        ax.set_title(f"C6 — Return-period log-ratio (median={np.median(log_ratio):.2f})")
        fig.savefig(out_figs / "C6_log10_T_ratio.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    return res


# ─────────────────────────────────────────────────────────────────────────
# Tier D — physics-component diagnostics
# ─────────────────────────────────────────────────────────────────────────
def tier_D(df: pd.DataFrame, out_figs: Path, out_tables: Path) -> dict:
    res = {}
    dh = (df["h_pred"] - df["h_gt"]).to_numpy(dtype=float)
    bg = df["b2_gt"].to_numpy(); bp = df["b2_pred"].to_numpy()
    cats = np.where(bg & bp, "B2_both",
            np.where(~bg & ~bp, "B1_both",
              np.where(bg & ~bp, "GT_B2_only", "Pred_B2_only")))

    res["D1_h_rmse_all"] = float(np.sqrt(np.nanmean(dh ** 2)))
    res["D1_h_mae_all"]  = float(np.nanmean(np.abs(dh)))
    res["D1_h_bias_all"] = float(np.nanmean(dh))

    fig, ax = plt.subplots(figsize=(8, 4))
    for c, color in zip(["B2_both", "B1_both", "GT_B2_only", "Pred_B2_only"],
                        ["#ff6b35", "#7f8c8d", "#3498db", "#27ae60"]):
        d = dh[(cats == c) & np.isfinite(dh)]
        if d.size:
            ax.hist(d, bins=60, alpha=0.5, label=f"{c} (n={d.size:,})", color=color)
    ax.axvline(0, color="black", lw=1, ls=":")
    ax.set_xlabel("h_pred − h_gt (m)"); ax.set_ylabel("Cells"); ax.legend()
    ax.set_title("D1 — Height-delta histogram by branch state")
    fig.savefig(out_figs / "D1_height_delta.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    sub = df[df["both_b2"]].copy()
    if not len(sub):
        return res

    # D2 — uh scatter
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, kind in zip(axes, ["break", "over"]):
        yg = sub[f"uh_{kind}_gt"].to_numpy(dtype=float)
        yp = sub[f"uh_{kind}_pred"].to_numpy(dtype=float)
        m  = ~(np.isnan(yg) | np.isnan(yp))
        if m.any():
            ax.scatter(yg[m], yp[m], s=2, alpha=0.3, rasterized=True)
            lo = float(np.nanmin([yg[m].min(), yp[m].min()]))
            hi = float(np.nanmax([yg[m].max(), yp[m].max()]))
            ax.plot([lo, hi], [lo, hi], color="red", ls="--", lw=1)
        ax.set_xlabel(f"uh_{kind} GT (m/s)"); ax.set_ylabel(f"uh_{kind} pred (m/s)")
        ax.set_title(f"D2 — uh_{kind}")
    fig.tight_layout()
    fig.savefig(out_figs / "D2_uh_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # D3 — T scatter log-log
    Tg = sub["T_yr_gt"].to_numpy(dtype=float)
    Tp = sub["T_yr_pred"].to_numpy(dtype=float)
    m = (Tg > 0) & (Tp > 0) & np.isfinite(Tg) & np.isfinite(Tp)
    if m.any():
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(Tg[m], Tp[m], s=2, alpha=0.3, rasterized=True)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.plot([0.01, 1000], [0.01, 1000], color="red", ls="--", lw=1)
        ax.axvline(18, color="grey", ls=":", lw=1)
        ax.axhline(18, color="grey", ls=":", lw=1)
        ax.set_xlabel("T_yr GT"); ax.set_ylabel("T_yr pred")
        ax.set_title("D3 — Return-period scatter (log-log)")
        fig.savefig(out_figs / "D3_T_scatter.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # D4 — flip-attribution table
    flips = sub[sub["stormfald_class_gt"].astype(str) !=
                sub["stormfald_class_pred"].astype(str)].copy()
    if len(flips):
        rg = flips["reach_factor_gt"].fillna(0).to_numpy()
        rp = flips["reach_factor_pred"].fillna(0).to_numpy()
        bg_ = flips["breakage_score_gt"].fillna(0).to_numpy()
        og_ = flips["overturn_score_gt"].fillna(0).to_numpy()
        bp_ = flips["breakage_score_pred"].fillna(0).to_numpy()
        op_ = flips["overturn_score_pred"].fillna(0).to_numpy()
        gt_dom = np.where(bg_ > og_, "break", "over")
        pd_dom = np.where(bp_ > op_, "break", "over")
        cause = np.where((rg == 0) ^ (rp == 0), "reach_flip",
                  np.where(gt_dom != pd_dom, "dominant_pathway_flip",
                           "near_threshold_shift"))
        flips["cause"] = cause
        tbl = (flips.groupby(["stormfald_class_gt", "stormfald_class_pred", "cause"],
                             observed=True)
               .size().rename("n").reset_index())
        tbl.to_csv(out_tables / "D4_flip_attribution.csv", index=False)
        res["D4_n_flips"]   = int(len(flips))
        res["D4_pct_flips"] = float(len(flips) / len(sub) * 100)
        res["D4_cause_share"] = {
            c: int((cause == c).sum())
            for c in ("reach_flip", "dominant_pathway_flip", "near_threshold_shift")
        }
    return res


# ─────────────────────────────────────────────────────────────────────────
# Tier E — weighting strategies
# ─────────────────────────────────────────────────────────────────────────
def tier_E(df: pd.DataFrame) -> dict:
    sub = df[df["both_b2"]].copy()
    if len(sub) == 0:
        return {}
    yt = sub["stormfald_class_gt"].astype(str).to_numpy()
    yp = sub["stormfald_class_pred"].astype(str).to_numpy()
    res = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # E1 — equal weighting (baseline)
        res["E1_equal_kappa_quadratic"]   = float(cohen_kappa_score(yt, yp, weights="quadratic", labels=TIER_ORDER))
        res["E1_equal_balanced_accuracy"] = float(balanced_accuracy_score(yt, yp))

        # E2 — distance-weighted (closer to track = heavier)
        w_dist = 1.0 / np.clip(sub["dist_to_track_m"].to_numpy(dtype=float), 1.0, None)
        res["E2_dist_kappa_quadratic"]   = float(cohen_kappa_score(yt, yp, weights="quadratic", labels=TIER_ORDER, sample_weight=w_dist))
        res["E2_dist_balanced_accuracy"] = float(balanced_accuracy_score(yt, yp, sample_weight=w_dist))

        # E3 — reachable-only
        rmask = ((sub["reach_factor_gt"] > 0) & (sub["reach_factor_pred"] > 0)).to_numpy()
        if rmask.sum() > 1:
            res["E3_reach_only_kappa_quadratic"]   = float(cohen_kappa_score(yt[rmask], yp[rmask], weights="quadratic", labels=TIER_ORDER))
            res["E3_reach_only_balanced_accuracy"] = float(balanced_accuracy_score(yt[rmask], yp[rmask]))
            res["E3_reach_only_n"] = int(rmask.sum())

        # E4 — cost-weighted (placeholder — needs Banedanmark FN/FP cost numbers)
        res["E4_cost_weighted"] = "skipped: needs Banedanmark FN/FP cost numbers"

        # E5 — height-weighted
        w_h = np.clip(sub["h_gt"].to_numpy(dtype=float), 0.1, None)
        res["E5_height_kappa_quadratic"]   = float(cohen_kappa_score(yt, yp, weights="quadratic", labels=TIER_ORDER, sample_weight=w_h))
        res["E5_height_balanced_accuracy"] = float(balanced_accuracy_score(yt, yp, sample_weight=w_h))
    return res


# ─────────────────────────────────────────────────────────────────────────
# Tier F — spatial / structural diagnostics
# ─────────────────────────────────────────────────────────────────────────
def tier_F(df: pd.DataFrame, out_figs: Path, out_tables: Path) -> dict:
    res = {}
    sub = df[df["both_b2"]].copy()
    if len(sub) == 0:
        return res
    sub = sub.assign(resid=sub["stormfald_risk_pred"] - sub["stormfald_risk_gt"])

    # F1 — per-soil residuals
    if "mikkelsen_soil" in sub.columns:
        sub["soil_label"] = sub["mikkelsen_soil"].map(SOIL_LABELS).fillna("?")
        f1 = sub.groupby("soil_label")["resid"].agg(["count", "mean", "std"]).reset_index()
        f1.to_csv(out_tables / "F1_per_soil_residuals.csv", index=False)
        soils = list(SOIL_LABELS.values())
        present = [(s, sub.loc[sub["soil_label"] == s, "resid"].to_numpy()) for s in soils]
        present = [p for p in present if len(p[1]) > 0]
        if present:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.boxplot([p[1] for p in present], tick_labels=[p[0] for p in present], showfliers=False)
            ax.axhline(0, color="grey", lw=1, ls=":")
            ax.set_ylabel("residual"); ax.set_title("F1 — Risk residuals per soil class")
            fig.savefig(out_figs / "F1_per_soil_residuals.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    # F2 — per-distance-band residuals
    sub["band"] = pd.cut(sub["dist_to_track_m"],
                         bins=[0, 17, 33, 50, 1e6],
                         labels=["0-17m", "17-33m", "33-50m", "50m+"],
                         include_lowest=True)
    f2 = sub.groupby("band", observed=True)["resid"].agg(["count", "mean", "std"]).reset_index()
    f2.to_csv(out_tables / "F2_per_distance_band.csv", index=False)
    bands = ["0-17m", "17-33m", "33-50m", "50m+"]
    present2 = [(b, sub.loc[sub["band"].astype(str) == b, "resid"].to_numpy()) for b in bands]
    present2 = [p for p in present2 if len(p[1]) > 0]
    if present2:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.boxplot([p[1] for p in present2], tick_labels=[p[0] for p in present2], showfliers=False)
        ax.axhline(0, color="grey", lw=1, ls=":")
        ax.set_ylabel("residual"); ax.set_title("F2 — Risk residuals per distance band")
        fig.savefig(out_figs / "F2_per_distance_band.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # F3 — per-height-bin residuals
    sub["h_bin"] = pd.cut(sub["h_gt"],
                          bins=[15, 20, 25, 30, 50],
                          labels=["15-20m", "20-25m", "25-30m", "30m+"],
                          include_lowest=True)
    f3 = sub.groupby("h_bin", observed=True)["resid"].agg(["count", "mean", "std"]).reset_index()
    f3.to_csv(out_tables / "F3_per_height_bin.csv", index=False)
    hbins = ["15-20m", "20-25m", "25-30m", "30m+"]
    present3 = [(b, sub.loc[sub["h_bin"].astype(str) == b, "resid"].to_numpy()) for b in hbins]
    present3 = [p for p in present3 if len(p[1]) > 0]
    if present3:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.boxplot([p[1] for p in present3], tick_labels=[p[0] for p in present3], showfliers=False)
        ax.axhline(0, color="grey", lw=1, ls=":")
        ax.set_ylabel("residual"); ax.set_title("F3 — Risk residuals per height bin")
        fig.savefig(out_figs / "F3_per_height_bin.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # F4 — along-track residual + autocorrelation
    if "track_dist_m" in sub.columns:
        sub_st = sub.sort_values("track_dist_m")
        sub_st["bin_km"] = (sub_st["track_dist_m"] // 100) * 0.1
        agg = sub_st.groupby("bin_km")["resid"].agg(["mean", "count"]).reset_index()
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(agg["bin_km"], agg["mean"], lw=0.8)
        ax.axhline(0, color="grey", lw=1, ls=":")
        ax.set_xlabel("Track distance (km)"); ax.set_ylabel("Mean residual")
        ax.set_title("F4 — Mean risk residual along track (100 m bins)")
        fig.savefig(out_figs / "F4_along_track_residual.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        x = agg["mean"].fillna(0).to_numpy()
        if len(x) > 10:
            lags = np.arange(0, min(50, len(x) // 4))
            acf = []
            for lag in lags:
                if lag == 0:
                    acf.append(1.0)
                elif len(x) - lag > 1:
                    a, b = x[:-lag], x[lag:]
                    if a.std() > 0 and b.std() > 0:
                        acf.append(float(np.corrcoef(a, b)[0, 1]))
                    else:
                        acf.append(0.0)
            res["F4_acf_lag1"]  = float(acf[1]) if len(acf) > 1 else float("nan")
            res["F4_acf_lag10"] = float(acf[10]) if len(acf) > 10 else float("nan")

    # F5 — top-K hot-spot agreement
    K = 100
    if len(sub) > K:
        topK_gt   = set(sub.sort_values("stormfald_risk_gt",   ascending=False).head(K).index)
        topK_pred = set(sub.sort_values("stormfald_risk_pred", ascending=False).head(K).index)
        inter = len(topK_gt & topK_pred)
        union = len(topK_gt | topK_pred)
        res[f"F5_top{K}_iou"]    = float(inter / max(union, 1))
        res[f"F5_top{K}_recall"] = float(inter / max(len(topK_gt), 1))
    return res


# ─────────────────────────────────────────────────────────────────────────
# Tier G — thresholds & uncertainty
# ─────────────────────────────────────────────────────────────────────────
def tier_G(df: pd.DataFrame, out_figs: Path) -> dict:
    res = {}
    sub = df[df["both_b2"]].copy()
    if len(sub) == 0:
        return res

    # G1 / G2 — ROC + PR for binary at-risk decision
    at_gt = (sub["T_yr_gt"] <= 18).astype(int).to_numpy()
    score = sub["stormfald_risk_pred"].fillna(0.0).to_numpy()
    if 0 < at_gt.sum() < len(at_gt):
        try:
            res["G1_roc_auc_at_risk_T18"] = float(roc_auc_score(at_gt, score))
            fpr, tpr, _ = roc_curve(at_gt, score)
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot(fpr, tpr); ax.plot([0, 1], [0, 1], "--", color="grey")
            ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
            ax.set_title(f"G1 — ROC at-risk (T≤18) — AUC={res['G1_roc_auc_at_risk_T18']:.3f}")
            fig.savefig(out_figs / "G1_roc_at_risk.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        except Exception as e:
            res["G1_error"] = repr(e)
        try:
            prec, rec, _ = precision_recall_curve(at_gt, score)
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot(rec, prec)
            ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
            ax.set_title("G2 — Precision-recall (at-risk T≤18)")
            fig.savefig(out_figs / "G2_pr_at_risk.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        except Exception as e:
            res["G2_error"] = repr(e)
    else:
        res["G1_skipped"] = "single-class GT (all at-risk or none)"

    # G3 — class-boundary sensitivity sweep
    rgt = sub["stormfald_risk_gt"].to_numpy(dtype=float)
    rpr = sub["stormfald_risk_pred"].to_numpy(dtype=float)
    sweep = []
    base = (0.15, 0.35, 0.55)
    for shift in (-0.05, -0.02, 0.0, 0.02, 0.05):
        cuts = tuple(b + shift for b in base)
        def _cls(arr, c=cuts):
            o = np.full(arr.shape, "low", dtype=object)
            o[arr >= c[0]] = "medium"
            o[arr >= c[1]] = "high"
            o[arr >= c[2]] = "very_high"
            return o
        cg = _cls(rgt); cp = _cls(rpr)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                k = float(cohen_kappa_score(cg, cp, weights="quadratic", labels=TIER_ORDER))
        except Exception:
            k = float("nan")
        sweep.append({"shift": shift, "thresholds": list(cuts), "kappa_quadratic": k})
    res["G3_threshold_sweep"] = sweep

    # G4 — block-jackknife uncertainty for quadratic kappa.  At small block
    # counts (10 m grid has only ~14 along-track blocks with both-B2 cells)
    # the bootstrap CI explodes to [0, 1] because resamples of 14 items have
    # too few unique outcomes.  Jackknife is the canonical fix: drop one
    # block at a time, recompute κ on the remaining n-1 blocks, then derive
    # SE from the leave-one-out spread.  Deterministic, runs in O(n_blocks)
    # rather than 200 resamples, and stable down to ~5 blocks.
    if "track_dist_m" in sub.columns:
        try:
            blocks = (sub["track_dist_m"] // 1000).astype(int).to_numpy()
            uniq = np.unique(blocks)
            res["G4_n_blocks"] = int(len(uniq))
            if len(uniq) >= 5:
                yt = sub["stormfald_class_gt"].astype(str).to_numpy()
                yp = sub["stormfald_class_pred"].astype(str).to_numpy()
                ks = []
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for b in uniq:
                        keep = blocks != b
                        if keep.sum() < 4:
                            continue
                        try:
                            ks.append(float(cohen_kappa_score(
                                yt[keep], yp[keep],
                                weights="quadratic", labels=TIER_ORDER)))
                        except Exception:
                            pass
                if len(ks) >= 3:
                    n = len(ks)
                    k_arr = np.asarray(ks, dtype=float)
                    k_bar = float(np.mean(k_arr))
                    # Block-jackknife SE: ((n-1)/n · Σ(k_i − k̄)²) ^ ½
                    se = float(np.sqrt((n - 1) / n * np.sum((k_arr - k_bar) ** 2)))
                    # Use t critical at df = n − 1 (more honest than 1.96 at small n)
                    t_crit = float(_scipy_stats.t.ppf(0.975, df=n - 1))
                    point_kappa = res.get("G4_kappa_jackknife_point",
                                          float(cohen_kappa_score(yt, yp, weights="quadratic",
                                                                   labels=TIER_ORDER)))
                    res["G4_kappa_jackknife_point"] = point_kappa
                    res["G4_kappa_jackknife_mean"]  = k_bar
                    res["G4_kappa_jackknife_se"]    = se
                    res["G4_kappa_jackknife_ci_lo"] = max(-1.0, point_kappa - t_crit * se)
                    res["G4_kappa_jackknife_ci_hi"] = min( 1.0, point_kappa + t_crit * se)
                    res["G4_n_jackknife_samples"]   = n
            else:
                res["G4_skipped"] = f"only {len(uniq)} blocks (need ≥ 5)"
        except Exception as e:
            res["G4_error"] = repr(e)

    # G5 — McNemar between models (multi-model only) — handled in `run_all`
    res["G5_mcnemar"] = "deferred to multi-model leaderboard step"
    return res


# ─────────────────────────────────────────────────────────────────────────
# Tier H — leaderboard structure + multi-model items
# ─────────────────────────────────────────────────────────────────────────
def assemble_leaderboard_row(model_id: str, resolution_m: float,
                             metrics: dict, n_total: int, n_b2_both: int) -> dict:
    """Flatten the full metric dict into one parquet-friendly row."""
    row = {"model_id": model_id, "resolution_m": resolution_m,
           "n_total": n_total, "n_b2_both": n_b2_both}
    for k, v in metrics.items():
        if isinstance(v, (dict, list, tuple)):
            row[k] = json.dumps(v, default=str)
        else:
            row[k] = v
    return row


def tier_H_multi_model(rows_df: pd.DataFrame, out_root: Path) -> None:
    """H2 / H3 / H4 only fire when ≥ 2 models share a resolution."""
    if rows_df["model_id"].nunique() < 2:
        print("  H2/H3/H4: skipped — only 1 model in leaderboard")
        return
    out = out_root / "multi_model"
    out.mkdir(parents=True, exist_ok=True)

    # H2 — Pareto front per resolution on (B1_kappa_quadratic, C2_rmse_risk)
    for res_m, grp in rows_df.groupby("resolution_m"):
        if len(grp) < 2:
            continue
        x = grp["C2_rmse_risk"].astype(float).to_numpy()
        y = grp["B1_kappa_quadratic"].astype(float).to_numpy()
        ids = grp["model_id"].to_numpy()
        # Pareto: low x, high y
        is_pareto = np.ones(len(grp), dtype=bool)
        for i in range(len(grp)):
            for j in range(len(grp)):
                if i != j and x[j] <= x[i] and y[j] >= y[i] and (x[j] < x[i] or y[j] > y[i]):
                    is_pareto[i] = False; break
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(x, y, c=["green" if p else "grey" for p in is_pareto], s=60)
        for xi, yi, mid in zip(x, y, ids):
            ax.annotate(mid, (xi, yi), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("C2 RMSE (risk)"); ax.set_ylabel("B1 quadratic κ")
        ax.set_title(f"H2 — Pareto front @ {res_m} m  (green = non-dominated)")
        fig.savefig(out / f"H2_pareto_{res_m}m.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # H3 — pairwise model κ via per-cell caches written by run_for_resolution.
    h3_rows = []
    out_root_actual = out.parent  # tier_H_multi_model is called with out=<root>/multi_model
    for res_m, grp in rows_df.groupby("resolution_m"):
        mids = grp["model_id"].tolist()
        if len(mids) < 2:
            continue
        # Load each model's per-cell cache for this resolution.
        per_cell: dict[str, pd.DataFrame] = {}
        for mid in mids:
            cache = out_root_actual / mid / f"{res_m}m" / "per_cell.parquet"
            if cache.exists():
                per_cell[mid] = pd.read_parquet(cache)
        if len(per_cell) < 2:
            continue
        for i, a in enumerate(per_cell):
            for b in list(per_cell)[i + 1:]:
                merged = (per_cell[a]
                          .merge(per_cell[b], on=["cell_x", "cell_y"],
                                 suffixes=("_a", "_b"), how="inner"))
                # Both models must put the cell in Branch 2 for a class κ.
                both = merged[merged["b2_pred_a"].astype(bool) &
                              merged["b2_pred_b"].astype(bool)]
                n = int(len(both))
                k = float("nan")
                if n >= 4:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            k = float(cohen_kappa_score(
                                both["stormfald_class_pred_a"].astype(str),
                                both["stormfald_class_pred_b"].astype(str),
                                weights="quadratic", labels=TIER_ORDER,
                            ))
                    except Exception:
                        pass
                h3_rows.append({"resolution_m": res_m, "model_a": a, "model_b": b,
                                "n_both_b2": n, "kappa_quadratic": k})
    if h3_rows:
        pd.DataFrame(h3_rows).to_csv(out / "H3_pairwise_model_kappa.csv", index=False)

    # H4 — per-class win-rate
    h4_rows = []
    for res_m, grp in rows_df.groupby("resolution_m"):
        if len(grp) < 2:
            continue
        # winner per metric (lower-is-better for RMSE, higher for κ etc.)
        for metric, lower_better in [
            ("B1_kappa_quadratic", False),
            ("B3_balanced_accuracy", False),
            ("C2_rmse_risk", True),
            ("F5_top100_iou", False),
        ]:
            if metric not in grp.columns:
                continue
            v = grp[metric].astype(float)
            if v.dropna().empty:
                continue
            winner = grp.loc[v.idxmin() if lower_better else v.idxmax(), "model_id"]
            h4_rows.append({"resolution_m": res_m, "metric": metric, "winner": winner,
                            "value": float(v.min() if lower_better else v.max())})
    if h4_rows:
        pd.DataFrame(h4_rows).to_csv(out / "H4_winners.csv", index=False)


# ─────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────
def run_for_resolution(grid_path: Path, model_id: str, resolution_m: float,
                       out_root: Path,
                       predictions_path: Path | None = None) -> dict:
    print(f"\n=== {model_id} @ {resolution_m} m ===")
    print(f"  grid:        {grid_path.name}")
    if predictions_path is not None:
        print(f"  predictions: {predictions_path}")
    else:
        print("  predictions: in-grid `height_predicted` (baseline)")
    df = build_comparison(grid_path, predictions_path=predictions_path)
    n_total   = int(len(df))
    n_b2_both = int(df["both_b2"].sum())
    print(f"  cells:       {n_total:,} total / {n_b2_both:,} both-B2")

    res_dir = out_root / model_id / f"{resolution_m}m"
    figs = res_dir / "figs"; tables = res_dir / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    metrics: dict = {}
    for tier_name, fn in [
        ("A", lambda: tier_A(df, tables, figs)),
        ("B", lambda: tier_B(df)),
        ("C", lambda: tier_C(df, figs)),
        ("D", lambda: tier_D(df, figs, tables)),
        ("E", lambda: tier_E(df)),
        ("F", lambda: tier_F(df, figs, tables)),
        ("G", lambda: tier_G(df, figs)),
    ]:
        try:
            print(f"  Tier {tier_name}…", end="", flush=True)
            r = fn() or {}
            metrics.update(r)
            print(f" ok ({len(r)} keys)")
        except Exception as e:
            print(f" FAILED: {e!r}")
            metrics[f"_tier_{tier_name}_error"] = repr(e)

    # markdown report
    md = [f"# Risk-eval — {model_id} @ {resolution_m} m",
          f"_n_total = {n_total:,}, n_b2_both = {n_b2_both:,}_", ""]
    for k in sorted(metrics):
        md.append(f"- **{k}** — {metrics[k]}")
    (res_dir / "report.md").write_text("\n".join(md))
    print(f"  report → {res_dir/'report.md'}")

    # Per-cell cache for downstream pairwise model κ (H3).  Light schema —
    # just enough to inner-join across model runs at the same resolution.
    cache_cols = ["cell_x", "cell_y", "b2_pred",
                  "stormfald_class_pred", "stormfald_risk_pred"]
    df[cache_cols].to_parquet(res_dir / "per_cell.parquet", index=False)

    return assemble_leaderboard_row(model_id, resolution_m, metrics, n_total, n_b2_both)


def run_all(line_name: str, model_ids: list[str],
            predictions_root: Path = DEFAULT_PREDICTIONS_ROOT) -> Path:
    paths = corridor_paths(line_name, REPO_ROOT)
    corridor_dir = paths["corridor_dir"]
    # Per-line subdirectory so multiple lines can be evaluated without
    # clobbering each other's leaderboards (added 2026-05-10 alongside the
    # multi-line scope extension).
    slug = corridor_dir.name
    out_root = REPO_ROOT / "app" / "risk_eval" / slug
    out_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for mid in model_ids:
        for res_m in ALL_RESOLUTIONS:
            grid_path = corridor_dir / f"corridor_grid_{_res_slug(res_m)}.parquet"
            if not grid_path.exists():
                print(f"  skip: {grid_path.name} missing")
                continue
            ext = discover_predictions_path(mid, res_m, predictions_root)
            if ext is None:
                print(f"  skip: {mid} @ {res_m} m — no consolidated parquet "
                      f"under {predictions_root}/{mid}/.  Run "
                      f"`python -m src.corridor.risk_eval_consolidate` first.")
                continue
            rows.append(run_for_resolution(grid_path, mid, res_m, out_root,
                                           predictions_path=ext))

    if not rows:
        print("no leaderboard rows produced")
        return out_root

    df_lb = pd.DataFrame(rows)
    df_lb.to_parquet(out_root / "leaderboard.parquet", index=False)
    df_lb.to_csv(out_root / "leaderboard.csv", index=False)
    print(f"\nleaderboard → {out_root/'leaderboard.parquet'}  "
          f"({len(df_lb)} rows, {len(df_lb.columns)} cols)")

    tier_H_multi_model(df_lb, out_root)
    return out_root


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Risk-scoring evaluation pipeline")
    p.add_argument("--line-name", default=DEFAULT_LINE_NAME)
    p.add_argument("--model-id", action="append", default=None,
                   help="Model id (repeat for multi-model leaderboard). "
                        f"Default: {DEFAULT_MODEL_ID}")
    p.add_argument("--predictions-root", default=str(DEFAULT_PREDICTIONS_ROOT),
                   help="Root dir under which per-model consolidated predictions "
                        "parquets live as <root>/<model_id>/corridor_grid_<res>.parquet. "
                        "Falls back to in-grid `height_predicted` if no file is found.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    pred_root = Path(args.predictions_root)
    if args.model_id:
        mids = args.model_id
    else:
        mids = auto_discover_model_ids(pred_root)
        print(f"auto-discovered models: {mids}")
    out = run_all(args.line_name, mids, predictions_root=pred_root)
    print(f"\nDone — outputs at {out}")


if __name__ == "__main__":
    main()
