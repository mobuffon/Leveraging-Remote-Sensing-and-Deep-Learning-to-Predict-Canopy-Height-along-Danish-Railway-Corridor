# Risk Evaluation Output

**What this folder is:** Results from evaluating canopy-height model predictions through the Stormfald windthrow chain. Each model's predicted heights are run through Stormfald alongside the LiDAR ground-truth heights, and the disagreement is measured.

**Date of last run:** 2026-05-07

---

## Files

| File/Folder | What it is |
|---|---|
| `leaderboard.parquet` / `leaderboard.csv` | One row per (model, resolution) with all metrics. Start here. |
| `<model_id>/<res>m/report.md` | Human-readable dump of every metric for that model/resolution. |
| `<model_id>/<res>m/figs/` | Diagnostic figures — see Figures section below. |
| `<model_id>/<res>m/tables/` | Confusion matrices and per-stratum breakdowns — see Tables section below. |
| `<model_id>/<res>m/per_cell.parquet` | Per-cell GT vs predicted values — used for pairwise model comparisons (H3). |
| `multi_model/` | Cross-model comparisons — see Multi-model section below. |

---

## Figures (`figs/`)

| File | What it shows |
|---|---|
| `C1_scatter_risk.png` | Scatter of GT risk score vs predicted risk score for all Branch-2 cells. Ideal = diagonal. |
| `C4_residuals_by_gt_class.png` | Box plot of risk score residuals (pred − GT) split by GT risk class. Shows which classes the model gets wrong. |
| `C5_reliability.png` | Reliability (calibration) diagram — predicted risk score bins vs actual fraction of high-risk cells. |
| `C6_log10_T_ratio.png` | Distribution of log10(T_pred / T_GT) where T = return period in years. Ratio = 1 means perfect; < 1 means model underestimates risk. |
| `D1_height_delta.png` | Histogram of (height_predicted − height_GT) across all cells, split by branch. Shows overall height bias. |
| `D2_uh_scatter.png` | Scatter of GT critical wind speed (uh) vs predicted uh. Derived from height via DBH formula. |
| `D3_T_scatter.png` | Log-log scatter of GT return period T vs predicted T. Spread here translates directly to risk class errors. |
| `F1_per_soil_residuals.png` | Mean risk score residual broken down by soil type. Flags soil-dependent biases. |
| `F2_per_distance_band.png` | Mean risk residual by distance band from the track. Checks if model errors worsen near/far from track. |
| `F3_per_height_bin.png` | MAE on height broken down by GT height bin. Shows where the model struggles (typically tall trees). |
| `F4_along_track_residual.png` | Risk residual plotted along the track distance axis + autocorrelation. Spatial clustering of errors. |
| `G1_roc_at_risk.png` | ROC curve for binary at-risk classification (T ≤ 18 years). AUC in leaderboard as `G1_roc_auc_at_risk_T18`. |
| `G2_pr_at_risk.png` | Precision-recall curve for the same binary at-risk task. |

---

## Tables (`tables/`)

| File | What it shows |
|---|---|
| `A1_confusion_4x4.csv` | 4×4 confusion matrix of GT vs predicted Stormfald risk class (low / medium / high / very_high). Branch-1 cells excluded. |
| `A2_binary_at_risk.csv` | 2×2 confusion for the binary task: at-risk (T ≤ 18 y) vs not. |
| `A3_needs_clearance.csv` | 2×2 confusion for the clearance-needed task (highest risk class). |
| `A4_branch_routing.csv` | 3-way routing breakdown: both B1, both B2, branch flip. |
| `A5_confusion_5x5.csv` | Full 5×5 confusion including Branch-1 cells and directional flip counts. |
| `D4_flip_attribution.csv` | For cells that flip risk class, attribution of the flip cause (height error, pathway flip, threshold proximity). |
| `F1_per_soil_residuals.csv` | Numeric version of the F1 figure. |
| `F2_per_distance_band.csv` | Numeric version of the F2 figure. |
| `F3_per_height_bin.csv` | Numeric version of the F3 figure. |

---

## Multi-model (`multi_model/`)

Only populated when ≥2 models are evaluated at the same resolution.

| File | What it shows |
|---|---|
| `H2_pareto_<res>m.png` | Pareto front plot of κ vs RMSE across models at that resolution. Models on the front dominate all others. |
| `H3_pairwise_model_kappa.csv` | Pairwise quadratic κ computed from per-cell caches — how much each pair of models agree with each other. |
| `H4_winners.csv` | Per risk-class winner — which model is most accurate for each of the four risk classes. |

---

## How Stormfald routing works

Stormfald splits cells into two branches based on canopy height:

- **Branch 1** — height < 15 m: tree is below the windthrow threshold. No risk class assigned (`stormfald_class = NaN`).
- **Branch 2** — height ≥ 15 m: full Stormfald chain runs → produces a risk score and class (low / medium / high / very_high).

For evaluation, only cells where **both** GT and predicted land in Branch 2 are used for the main metrics (κ, confusion matrix). This is `A1_n_both_b2` in the leaderboard — the effective sample size.

---

## Key leaderboard columns

| Column | What it measures |
|---|---|
| `A1_n_both_b2` | Number of cells where both GT and model predict Branch 2 (≥15 m). Effective sample size for all main metrics. |
| `B1_kappa_quadratic` | **Headline metric.** Quadratic Cohen's κ on the 4-class risk classification. Penalises large misclassifications more than small ones. Range −1 to 1; higher is better. |
| `B3_balanced_accuracy` | Mean recall across the 4 risk classes. Useful when classes are imbalanced. |
| `A5_n_flip_gt_b2_pred_b1` | Operationally serious misses: GT says tall tree (≥15 m), model says short. These are missed windthrow risks. |
| `A5_n_flip_pred_b2_gt_b1` | False alarms: model says tall tree, GT says short. |
| `G4_kappa_jackknife_ci_lo/hi` | 95% confidence interval on κ via block-jackknife. Wide CIs = small `n_both_b2`, interpret with caution. |
| `E1_equal_kappa_quadratic` | Same as B1 but explicit equal-weighting label (headline weighting policy). |
| `E2_dist_kappa_quadratic` | Sensitivity check: cells weighted by distance to track (closer = higher weight). |
| `D1_h_mae_all` | MAE on raw predicted height across all corridor cells (not just Branch 2). |

---

## Current models

| Model | Resolution | κ | Bal. Acc | n_both_b2 | Notes |
|---|---|---|---|---|---|
| `v2_light_ae_s1_10m_nomask` | 10 m | 0.901 | 0.679 | 632 | Wide CI — small sample |
| `v2_1_heavy_multiday_ae_s1_10m` | 10 m | 0.781 | 0.549 | 441 | Wide CI |
| `v2_heavy_ae_s1_10m` | 10 m | 0.650 | 0.679 | 292 | Tightest CI [0.53–0.77] |
| `v2_1_heavy_multiday_ae_s1_5m` | 5 m | 0.830 | 0.741 | 1725 | Wide CI |
| `v2_heavy_ae_s1_5m` | 5 m | NaN | NaN | 0 | Max predicted height 11.88 m — never reaches Branch 2 |
| `v2_light_ae_s1_2_5m` | 2.5 m | 0.763 | 0.560 | 6960 | Wide CI |

**Chosen models for the app:** `v2_heavy_ae_s1_10m` (10 m), `v2_1_heavy_multiday_ae_s1_5m` (5 m), `v2_light_ae_s1_2_5m` (2.5 m).

---

## Caveat on wide confidence intervals

`n_both_b2` is small (292–6960) because Branch 2 cells are rare along the corridor. The block-jackknife CIs are wide for most models — treat κ point estimates as indicative, not conclusive.
