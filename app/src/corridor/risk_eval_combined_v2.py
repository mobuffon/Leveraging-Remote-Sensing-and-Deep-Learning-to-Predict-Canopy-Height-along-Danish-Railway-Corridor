"""Combined-corridor risk-eval v2 — adds the 5-class metrics flagged in
``app/risk_eval/MVB_Eval_Adjustments.md``.

This module evaluates every active model on the **union of all configured
lines' corridor cells** (Vendsysselbanen + Østjyske Længdebane) and emits
per-model CSVs + confusion-matrix tables/heatmaps + a summary table that
is the direct input for the thesis's "tab:risk-metrics-summary".

Where the existing ``risk_eval_combined.py`` produces the full tier-A/B/
C/D/E/F/G/H metric set per (model, resolution), this script adds the
metrics MVB flagged as missing:

  - **κ_5cls**: quadratic Cohen's κ on 5-class labels (Branch1 + four risk
    classes), computed across **all** corridor cells (not just both-B2).
  - **mF1_5cls**: macro-F1 across the same 5 classes, all cells.
  - **F1_low / F1_medium / F1_high / F1_very_high**: per-class F1 from the
    same 5-class scheme.
  - **B2 precision** ("branch-flip precision"): of the cells the model
    flags as Branch-2, what fraction is actually GT Branch-2?
  - **5×5 row-normalised confusion matrices** (the existing pipeline saves
    raw counts only).

Existing tier metrics (κ_B2, mF1_B2, ROC-AUC, R², Pearson r, top-100
recall, A5 flip counts, jackknife CI) are pulled through unchanged from
the comparison frame so each per-model CSV is self-contained.

Usage
-----
::

    python -u -m src.corridor.risk_eval_combined_v2                 # all 6 models, all native resolutions
    python -u -m src.corridor.risk_eval_combined_v2 --model-id v2_heavy_ae_s1_10m

Outputs (all under ``app/risk_eval/combined_eval_v2/``)
-------------------------------------------------------
::

    summary.csv                        — 8-column MVB §1 summary table (one row per model+resolution)
    summary.md                         — same as markdown
    README.md                          — pointer to MVB doc + regen recipe
    per_model/
        <model_id>_<res>m_metrics.csv  — full v2 metric set per (model, resolution)
    confusion_matrices/
        cm_count_<model>_<res>m.csv    — raw 5×5 counts + per-row n
        cm_pct_<model>_<res>m.csv      — row-normalised 5×5 percentages + per-row n
        cm_pct_<model>_<res>m.png      — heatmap visualisation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

from .config import corridor_paths  # noqa: E402
from .risk_eval import (  # noqa: E402
    ALL_RESOLUTIONS,
    DEFAULT_PREDICTIONS_ROOT,
    _res_slug,
    auto_discover_model_ids,
    build_comparison,
    discover_predictions_path,
)
from .risk_eval_combined import DEFAULT_LINES, stage_combined_grid  # noqa: E402

# ── Constants ────────────────────────────────────────────────────────────────

# 5-class label order (canonical, matches Tier A5 in risk_eval.py)
LABELS_5: list[str] = ["Branch1", "low", "medium", "high", "very_high"]

# Output root
OUT_ROOT: Path = REPO_ROOT / "app" / "risk_eval" / "combined_eval_v2"


# ── 5-class label construction ───────────────────────────────────────────────

def build_5class_labels(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Build (lg, lp) 5-class label vectors from a comparison frame.

    Branch-1 cells (h < 15 m) are labelled ``"Branch1"``; Branch-2 cells
    take the corresponding ``stormfald_class``.  GT and pred are constructed
    independently — branch-flip cells (one side B1, the other B2) emerge
    as off-diagonal entries in the resulting 5×5 confusion matrix.

    Mirrors the construction in risk_eval.tier_A line 344–351 so the
    Cohen κ / per-class F1 numbers agree with the existing A5 confusion
    matrix exactly.
    """
    cls_gt = pd.Series(df["stormfald_class_gt"].to_numpy())
    cls_pr = pd.Series(df["stormfald_class_pred"].to_numpy())
    lg = np.where(df["b2_gt"].to_numpy(),
                  cls_gt.fillna("low").astype(str).to_numpy(),
                  "Branch1")
    lp = np.where(df["b2_pred"].to_numpy(),
                  cls_pr.fillna("low").astype(str).to_numpy(),
                  "Branch1")
    return lg, lp


# ── Confusion matrix helpers ─────────────────────────────────────────────────

def _confusion_5x5(lg: np.ndarray, lp: np.ndarray) -> np.ndarray:
    """Plain 5×5 count matrix, label order = LABELS_5."""
    from sklearn.metrics import confusion_matrix
    return confusion_matrix(lg, lp, labels=LABELS_5)


def _row_normalise_pct(cm: np.ndarray) -> np.ndarray:
    """Each row → percentage of GT cells in that class predicted as each pred class."""
    row_n = cm.sum(axis=1, keepdims=True).clip(min=1)
    return cm / row_n * 100.0


def _save_confusion_csvs(cm: np.ndarray, model_id: str, resolution_m: float,
                         out_dir: Path) -> None:
    """Write count + row-normalised CSVs (with row_n column) to disk."""
    res_slug = _res_slug(resolution_m)
    cm_pct = _row_normalise_pct(cm)
    row_n = cm.sum(axis=1)

    idx = [f"GT_{l}" for l in LABELS_5]
    cols = [f"P_{l}" for l in LABELS_5]

    df_count = pd.DataFrame(cm, index=idx, columns=cols)
    df_count["row_n"] = row_n
    df_count.to_csv(out_dir / f"cm_count_{model_id}_{res_slug}.csv")

    df_pct = pd.DataFrame(cm_pct, index=idx, columns=cols).round(2)
    df_pct["row_n"] = row_n
    df_pct.to_csv(out_dir / f"cm_pct_{model_id}_{res_slug}.csv")


def _plot_confusion_heatmap(cm: np.ndarray, model_id: str, resolution_m: float,
                             out_path: Path) -> None:
    """Row-normalised 5×5 heatmap, with annotation = `pct% (n)` per cell."""
    cm_pct = _row_normalise_pct(cm)
    row_n = cm.sum(axis=1)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100, aspect="equal")
    ax.set_xticks(range(len(LABELS_5)))
    ax.set_yticks(range(len(LABELS_5)))
    ax.set_xticklabels([f"P {l}" for l in LABELS_5], rotation=30, ha="right")
    ax.set_yticklabels([f"GT {l}\n(n={row_n[i]:,})" for i, l in enumerate(LABELS_5)])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title(f"{model_id} @ {resolution_m} m  —  5-class confusion (row-normalised %)")

    # Annotate cells: % then count in parens
    for i in range(len(LABELS_5)):
        for j in range(len(LABELS_5)):
            pct = cm_pct[i, j]
            cnt = cm[i, j]
            colour = "white" if pct > 50 else "black"
            ax.text(j, i, f"{pct:.1f}%\n({cnt:,})", ha="center", va="center",
                    fontsize=8, color=colour)

    plt.colorbar(im, ax=ax, label="% of GT row")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Per-(model, resolution) metric pack ──────────────────────────────────────

def compute_v2_metrics(df: pd.DataFrame, model_id: str, resolution_m: float,
                        cm_dir: Path) -> dict:
    """Compute the v2 metric pack for one (model, resolution) on the combined corridor.

    Returns a flat dict with both the new 5-class metrics and the
    pre-existing tier-A/B/C/F/G metrics (re-derived from the comparison
    frame so the per-model CSV is self-contained).
    """
    from sklearn.metrics import (
        cohen_kappa_score,
        f1_score,
        roc_auc_score,
    )
    from scipy.stats import pearsonr

    # ─ 5-class labels ─
    lg, lp = build_5class_labels(df)
    cm = _confusion_5x5(lg, lp)
    _save_confusion_csvs(cm, model_id, resolution_m, cm_dir)
    _plot_confusion_heatmap(cm, model_id, resolution_m,
                             cm_dir / f"cm_pct_{model_id}_{_res_slug(resolution_m)}.png")

    kappa_5cls = float(cohen_kappa_score(lg, lp, weights="quadratic", labels=LABELS_5))
    mf1_5cls   = float(f1_score(lg, lp, average="macro", labels=LABELS_5, zero_division=0))
    per_class_f1 = f1_score(lg, lp, average=None, labels=LABELS_5, zero_division=0)

    # ─ Branch-flip precision (B2 precision) ─
    tp_b2 = int(((df["b2_gt"]) & (df["b2_pred"])).sum())
    fp_b2 = int(((~df["b2_gt"]) & (df["b2_pred"])).sum())
    fn_b2 = int(((df["b2_gt"]) & (~df["b2_pred"])).sum())
    tn_b2 = int(((~df["b2_gt"]) & (~df["b2_pred"])).sum())
    b2_precision = tp_b2 / max(tp_b2 + fp_b2, 1)
    b2_recall    = tp_b2 / max(tp_b2 + fn_b2, 1)

    # ─ Both-B2 subset for the existing tier-B/C/G metrics ─
    sub = df[df["both_b2"]].copy()
    n_b2_both = len(sub)

    # κ_B2 (4-class quadratic on both-B2 cells)
    kappa_b2 = np.nan
    mf1_b2   = np.nan
    if n_b2_both >= 2:
        gt4 = sub["stormfald_class_gt"].astype(str).to_numpy()
        pr4 = sub["stormfald_class_pred"].astype(str).to_numpy()
        labels4 = ["low", "medium", "high", "very_high"]
        kappa_b2 = float(cohen_kappa_score(gt4, pr4, weights="quadratic", labels=labels4))
        mf1_b2   = float(f1_score(gt4, pr4, average="macro", labels=labels4, zero_division=0))

    # κ_B2 jackknife SE/CI (lightweight: drop-1 across cells; for n>5000 we
    # subsample 200 jackknife replicates to keep cost bounded — same approach
    # as Tier G4 in risk_eval.py).
    kappa_jk_lo, kappa_jk_hi, kappa_jk_se = np.nan, np.nan, np.nan
    if n_b2_both >= 30:
        rng = np.random.default_rng(0)
        n = n_b2_both
        gt4 = sub["stormfald_class_gt"].astype(str).to_numpy()
        pr4 = sub["stormfald_class_pred"].astype(str).to_numpy()
        labels4 = ["low", "medium", "high", "very_high"]
        replicates = min(200, n)
        idxs = rng.choice(n, size=replicates, replace=False)
        ks = []
        for i in idxs:
            mask = np.ones(n, dtype=bool); mask[i] = False
            try:
                ks.append(cohen_kappa_score(gt4[mask], pr4[mask],
                                              weights="quadratic", labels=labels4))
            except ValueError:
                pass
        if ks:
            ks_arr = np.array(ks, dtype=float)
            kappa_jk_se = float(((replicates - 1) / replicates) ** 0.5
                                 * (ks_arr.std(ddof=0) * (replicates / max(replicates - 1, 1)) ** 0.5))
            # Wald CI around the point estimate
            kappa_jk_lo = float(kappa_b2 - 1.96 * kappa_jk_se)
            kappa_jk_hi = float(kappa_b2 + 1.96 * kappa_jk_se)

    # ─ Continuous risk metrics (R², Pearson r) on both-B2 cells ─
    r2 = np.nan
    pearson_r = np.nan
    if n_b2_both >= 2 and "stormfald_risk_gt" in sub.columns:
        yg = sub["stormfald_risk_gt"].astype(float).to_numpy()
        yp = sub["stormfald_risk_pred"].astype(float).to_numpy()
        if np.isfinite(yg).all() and np.isfinite(yp).all():
            ss_res = float(((yg - yp) ** 2).sum())
            ss_tot = float(((yg - yg.mean()) ** 2).sum())
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
            if yg.std() > 0 and yp.std() > 0:
                pearson_r = float(pearsonr(yg, yp).statistic)

    # ─ ROC-AUC for binary "at-risk" (T ≤ 18 yr) on both-B2 cells ─
    roc_auc = np.nan
    if n_b2_both >= 2 and "return_period_yr_gt" in sub.columns:
        at_risk_gt = (sub["return_period_yr_gt"].astype(float) <= 18).astype(int).to_numpy()
        # Use predicted continuous risk score as the ROC ranker (higher = more at-risk)
        risk_pred = sub["stormfald_risk_pred"].astype(float).to_numpy()
        if at_risk_gt.sum() > 0 and at_risk_gt.sum() < len(at_risk_gt) and np.isfinite(risk_pred).all():
            roc_auc = float(roc_auc_score(at_risk_gt, risk_pred))

    # ─ Top-N hotspot recall (top-100 by GT risk) ─
    top100_recall = np.nan
    if n_b2_both >= 100 and "stormfald_risk_gt" in sub.columns:
        n_top = 100
        gt_top = sub.nlargest(n_top, "stormfald_risk_gt").index
        pr_top = sub.nlargest(n_top, "stormfald_risk_pred").index
        top100_recall = len(gt_top.intersection(pr_top)) / n_top

    # ─ Binary at-risk precision / recall / F1 (T ≤ 18 yr) on both-B2 ─
    binary_p = binary_r = binary_f1 = np.nan
    if n_b2_both >= 2 and {"return_period_yr_gt", "return_period_yr_pred"}.issubset(sub.columns):
        gt_ar = (sub["return_period_yr_gt"].astype(float)   <= 18).astype(int).to_numpy()
        pr_ar = (sub["return_period_yr_pred"].astype(float) <= 18).astype(int).to_numpy()
        tp = int(((gt_ar == 1) & (pr_ar == 1)).sum())
        fp = int(((gt_ar == 0) & (pr_ar == 1)).sum())
        fn = int(((gt_ar == 1) & (pr_ar == 0)).sum())
        binary_p = tp / max(tp + fp, 1)
        binary_r = tp / max(tp + fn, 1)
        binary_f1 = 2 * tp / max(2 * tp + fp + fn, 1)

    return {
        "model_id":              model_id,
        "resolution_m":          float(resolution_m),
        "n_total":               int(len(df)),
        "n_b2_both":             int(n_b2_both),
        # 5-class (the new MVB metrics)
        "kappa_5cls":            kappa_5cls,
        "mf1_5cls":              mf1_5cls,
        "F1_Branch1":            float(per_class_f1[0]),
        "F1_low":                float(per_class_f1[1]),
        "F1_medium":             float(per_class_f1[2]),
        "F1_high":               float(per_class_f1[3]),
        "F1_very_high":          float(per_class_f1[4]),
        # B2 / branch-flip
        "tp_b2":                 tp_b2,
        "fp_b2":                 fp_b2,
        "fn_b2":                 fn_b2,
        "tn_b2":                 tn_b2,
        "B2_precision":          b2_precision,
        "B2_recall":             b2_recall,
        # Existing tier metrics — re-computed for self-contained CSVs
        "kappa_B2_quadratic":    kappa_b2,
        "mf1_B2":                mf1_b2,
        "kappa_B2_jackknife_se": kappa_jk_se,
        "kappa_B2_jackknife_lo": kappa_jk_lo,
        "kappa_B2_jackknife_hi": kappa_jk_hi,
        "R2_continuous_risk":    r2,
        "pearson_r_continuous_risk": pearson_r,
        "ROC_AUC_at_risk_T18":   roc_auc,
        "top100_hotspot_recall": top100_recall,
        "binary_at_risk_F1":     binary_f1,
        "binary_at_risk_precision": binary_p,
        "binary_at_risk_recall": binary_r,
    }


# ── Orchestrator ─────────────────────────────────────────────────────────────

def run(line_names: list[str] | None = None,
        model_ids: list[str] | None = None,
        predictions_root: Path = DEFAULT_PREDICTIONS_ROOT,
        out_root: Path = OUT_ROOT) -> Path:
    """Run the v2 evaluation across every (model, native_resolution) pair."""
    if line_names is None:
        line_names = list(DEFAULT_LINES)
    if model_ids is None:
        model_ids = auto_discover_model_ids(predictions_root)
    if not model_ids:
        raise SystemExit(f"no models found under {predictions_root}")

    out_root.mkdir(parents=True, exist_ok=True)
    per_model_dir = out_root / "per_model"
    cm_dir        = out_root / "confusion_matrices"
    per_model_dir.mkdir(parents=True, exist_ok=True)
    cm_dir.mkdir(parents=True, exist_ok=True)

    # Stage combined grids (same logic risk_eval_combined uses; reuses cache
    # if already present at app/data/corridor/_combined/).
    combined_corridor_dir = REPO_ROOT / "app" / "data" / "corridor" / "_combined"
    combined_corridor_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Combined-corridor risk-eval v2 (5-class metrics + B2 precision)")
    print(f"  lines:   {line_names}")
    print(f"  models:  {model_ids}")
    print(f"  output:  {out_root}")
    print("=" * 78)

    summary_rows: list[dict] = []
    for res_m in ALL_RESOLUTIONS:
        print(f"\n--- {res_m} m ---")
        grid_path = stage_combined_grid(line_names, res_m, combined_corridor_dir)
        if grid_path is None:
            print(f"  no per-line grids at {res_m} m — skipping")
            continue
        for mid in model_ids:
            ext = discover_predictions_path(mid, res_m, predictions_root)
            if ext is None:
                print(f"  skip {mid} @ {res_m} m — no consolidated parquet under "
                      f"{predictions_root}/{mid}/.")
                continue
            print(f"  · {mid} @ {res_m} m …", flush=True)
            df = build_comparison(grid_path, predictions_path=ext)
            row = compute_v2_metrics(df, mid, res_m, cm_dir)

            # Per-model CSV (full metric pack)
            csv_path = per_model_dir / f"{mid}_{_res_slug(res_m)}_metrics.csv"
            pd.DataFrame([row]).to_csv(csv_path, index=False)
            summary_rows.append(row)

    if not summary_rows:
        print("\nno per-model rows produced — nothing to summarise")
        return out_root

    # ── Summary CSV (the MVB §1 8-column table + a few key extras) ──
    summary_df = pd.DataFrame(summary_rows)
    cols_summary = [
        "model_id", "resolution_m", "n_total", "n_b2_both",
        "kappa_B2_quadratic", "kappa_5cls",
        "mf1_B2",             "mf1_5cls",
        "F1_low", "F1_medium", "F1_high", "F1_very_high",
        "B2_precision", "B2_recall",
        "ROC_AUC_at_risk_T18",
        "R2_continuous_risk", "pearson_r_continuous_risk",
        "top100_hotspot_recall",
        "binary_at_risk_F1", "binary_at_risk_precision", "binary_at_risk_recall",
        "kappa_B2_jackknife_se", "kappa_B2_jackknife_lo", "kappa_B2_jackknife_hi",
    ]
    summary_df = summary_df[cols_summary].sort_values(["resolution_m", "model_id"]).reset_index(drop=True)
    summary_df.to_csv(out_root / "summary.csv", index=False)

    _write_summary_md(summary_df, line_names, out_root)
    _write_readme(line_names, out_root)

    print(f"\nsummary  → {out_root/'summary.csv'}  "
          f"({len(summary_df)} rows × {len(summary_df.columns)} cols)")
    print(f"per_model/ → {len(summary_rows)} files")
    print(f"confusion_matrices/ → {len(summary_rows) * 3} files (count.csv, pct.csv, png each)")
    return out_root


# ── Output writers ───────────────────────────────────────────────────────────

def _write_summary_md(df: pd.DataFrame, line_names: list[str], out_root: Path) -> None:
    """Compact 8-column MVB §1 summary as markdown."""
    md = ["# Combined Risk-Eval v2 — Summary\n"]
    md.append(f"**Lines:** {', '.join(line_names)}\n")
    md.append("**Source:** `app/risk_eval/MVB_Eval_Adjustments.md` §1\n\n")
    md.append("Each row covers the **union of all listed lines' corridor cells**. "
              "5-class metrics are computed across all corridor cells "
              "(Branch1 + four risk classes); B2 metrics are restricted to both-B2 "
              "cells (h ≥ 15 m on both GT and predicted sides).\n\n")
    md.append("## §1 Summary table (8-column MVB form)\n\n")
    cols = ["model_id", "resolution_m", "kappa_B2_quadratic", "kappa_5cls",
            "mf1_B2", "mf1_5cls", "F1_low", "F1_medium", "F1_high", "F1_very_high"]
    md.append("| " + " | ".join(cols) + " |\n")
    md.append("|" + "|".join(["---"] * len(cols)) + "|\n")
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("—" if pd.isna(v) else f"{v:.3f}")
            else:
                cells.append(str(v))
        md.append("| " + " | ".join(cells) + " |\n")

    md.append("\n## Inline metrics (MVB §3)\n\n")
    cols2 = ["model_id", "resolution_m", "B2_precision", "ROC_AUC_at_risk_T18",
             "R2_continuous_risk", "pearson_r_continuous_risk",
             "top100_hotspot_recall", "binary_at_risk_F1",
             "kappa_B2_jackknife_se"]
    md.append("| " + " | ".join(cols2) + " |\n")
    md.append("|" + "|".join(["---"] * len(cols2)) + "|\n")
    for _, r in df.iterrows():
        cells = []
        for c in cols2:
            v = r[c]
            if isinstance(v, float):
                cells.append("—" if pd.isna(v) else f"{v:.3f}")
            else:
                cells.append(str(v))
        md.append("| " + " | ".join(cells) + " |\n")

    md.append("\n## Files in this directory\n\n")
    md.append("- `summary.csv` / `summary.md` — this two-table summary.\n")
    md.append("- `per_model/<model>_<res>m_metrics.csv` — full v2 metric pack per (model, resolution).\n")
    md.append("- `confusion_matrices/cm_count_<model>_<res>m.csv` — raw 5×5 counts (with `row_n`).\n")
    md.append("- `confusion_matrices/cm_pct_<model>_<res>m.csv` — row-normalised 5×5 percentages (with `row_n`).\n")
    md.append("- `confusion_matrices/cm_pct_<model>_<res>m.png` — annotated heatmap of the same.\n")

    (out_root / "summary.md").write_text("".join(md))


def _write_readme(line_names: list[str], out_root: Path) -> None:
    txt = [
        "# Combined Risk-Eval v2\n\n",
        "Output of `python -m src.corridor.risk_eval_combined_v2`.  Runs the metrics from "
        "`app/risk_eval/MVB_Eval_Adjustments.md` over the **union of all configured "
        "lines' corridor cells**.\n\n",
        f"Active lines: {', '.join(line_names)}\n\n",
        "**What this evaluation adds on top of `_combined/`:**\n",
        "- 5-class κ (Branch1 + 4 risk classes), all corridor cells\n",
        "- 5-class macro-F1 + per-class F1 (low/medium/high/very_high), all cells\n",
        "- Branch-flip precision (B2 precision)\n",
        "- Row-normalised 5×5 confusion matrices + heatmap PNGs\n\n",
        "**Existing tier metrics also re-computed and shipped in each per-model CSV** so "
        "downstream thesis tables don't need to cross-reference `_combined/`:\n",
        "- κ_B2 quadratic + jackknife SE/CI (Tier B / G4)\n",
        "- macro-F1 B2 (Tier B)\n",
        "- ROC-AUC binary at-risk T ≤ 18 yr (Tier G)\n",
        "- R² + Pearson r on continuous risk score (Tier C)\n",
        "- Top-100 hotspot recall (Tier F)\n",
        "- Binary at-risk F1 / precision / recall (Tier A)\n\n",
        "Regenerate with:\n\n",
        "```bash\npython -m src.corridor.risk_eval_combined_v2\n```\n\n",
        "Implementation: `src/corridor/risk_eval_combined_v2.py`.\n",
    ]
    (out_root / "README.md").write_text("".join(txt))


# ── CLI ──────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Combined-corridor risk-eval v2 (5-class metrics)")
    p.add_argument("--line-name", action="append", default=None,
                   help=f"Active line(s); repeat for multiple. Default: {list(DEFAULT_LINES)}")
    p.add_argument("--model-id", action="append", default=None,
                   help="Model id(s); repeat for multiple. Default: auto-discover.")
    p.add_argument("--predictions-root", default=str(DEFAULT_PREDICTIONS_ROOT))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    run(line_names=args.line_name,
        model_ids=args.model_id,
        predictions_root=Path(args.predictions_root))


if __name__ == "__main__":
    main()
