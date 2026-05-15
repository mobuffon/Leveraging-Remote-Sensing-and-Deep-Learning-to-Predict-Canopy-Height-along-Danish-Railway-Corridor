# Risk Evaluation Results — Canopy Height → Windthrow Risk

*Vendsysselbanen corridor. Generated 2026-05-07. Six models evaluated.*

---

## 1. Evaluation Framework

### 1.1 Stormfald Windthrow Chain

Stormfald is a physical windthrow model. Each corridor cell is routed into one of two branches based on canopy height:

- **Branch 1** (height < 15 m): tree is below the windthrow threshold — no risk class assigned.
- **Branch 2** (height ≥ 15 m): full chain runs → produces a continuous risk score and a discrete risk class (low / medium / high / very_high), plus a return period T (years).

The 15 m Branch 2 threshold is a hard gate. A model that systematically underpredicts height below 15 m will produce **zero** Branch 2 predictions, yielding no evaluable risk classifications at all (see §4.5, v2_heavy_ae_s1_5m).

### 1.2 Effective Sample Size

Primary metrics are computed only on cells where **both** GT and predicted height place the cell in Branch 2. This count is `n_both_b2`. Cells where either side lands in Branch 1 are excluded from κ and confusion matrices. Branch routing errors are tracked separately (§3, branch flip counts).

### 1.3 Metric Hierarchy

| Code | Metric | What it measures |
|---|---|---|
| **B1** | κ_quadratic | **Headline.** Quadratic Cohen's κ on 4-class risk. Penalises large misclassifications quadratically. Range [−1, 1]; higher is better. |
| B3 | Balanced accuracy | Mean recall across all 4 risk classes. Important when class distribution is skewed. |
| B2 | κ_linear | Linear κ — lower weight on large errors than quadratic. |
| A2 | At-risk binary (T ≤ 18 y) | Recall / precision / F1 / AUC for binary "is this cell imminently at risk" classification. |
| A3 | Clearance-needed binary | Binary: does this cell require pre-storm clearance (highest risk class only). |
| A5 | Branch flip counts | **Operationally critical.** GT B2 → Pred B1 = missed windthrow risk. Pred B2 → GT B1 = false alarm. |
| C2 | Risk score RMSE / MAE / bias | Error on the continuous Stormfald risk score (0–1 scale). |
| C3 | Pearson r / R² | Correlation of predicted vs GT risk score. |
| C6 | log10(T_pred / T_GT) MAE | Error on log-scale return period ratio. 0 = perfect; negative = model underestimates risk. |
| D1 | Height RMSE / MAE / bias | Height prediction error across all corridor cells (not just Branch 2). |
| D4 | Flip attribution | For cells that flip risk class: cause = near_threshold_shift / dominant_pathway_flip / reach_flip. |
| E1–E5 | Weighting sensitivity | κ under equal, distance-weighted, reach-only, cost-weighted, height-weighted schemes. |
| F4 | Spatial ACF | Lag-1 autocorrelation of risk residuals along track. High = spatially clustered errors. |
| F5 | Top-100 hotspot IoU / recall | How well model identifies the 100 highest-risk GT cells. |
| G1 | ROC-AUC at-risk T18 | AUC for binary at-risk classification. |
| G3 | Threshold sweep | κ under ±5 % shifts of risk class boundaries — robustness to threshold choice. |
| G4 | Jackknife CI | 95 % CI on κ via block-jackknife. Wide CI = small n_both_b2. |

### 1.4 Confidence Intervals

Block-jackknife (G4) CIs are wide for most models because n_both_b2 is small (Branch 2 cells are rare). Treat κ point estimates as indicative, not conclusive, especially for models with n_both_b2 < 500.

---

## 2. Model Inventory

Six models evaluated across three source resolutions. Model ID encodes architecture size (light/heavy), training variant (single-day ae vs multiday ae), sensor (s1 = Sentinel-1 SAR), resolution, and masking strategy.

| Model ID | Res | App role |
|---|---|---|
| v2_heavy_ae_s1_10m | 10 m | Deployed — default 10 m |
| v2_1_heavy_multiday_ae_s1_10m | 10 m | Deployed — 10 m variant |
| v2_light_ae_s1_10m_nomask | 10 m | Deployed — 10 m variant |
| v2_1_heavy_multiday_ae_s1_5m | 5 m | Deployed — default 5 m |
| v2_heavy_ae_s1_5m | 5 m | Deployed — 5 m comparison (non-functional; see §4.5) |
| v2_light_ae_s1_2_5m | 2.5 m | Deployed — only 2.5 m model |

---

## 3. Full Leaderboard

### 3.1 Headline metrics

| Model | Res | n_both_b2 | κ (B1) | Bal.Acc (B3) | κ CI 95 % |
|---|---|---|---|---|---|
| v2_light_ae_s1_10m_nomask | 10 m | 632 | **0.901** | 0.679 | [0.698–1.0] |
| v2_1_heavy_multiday_ae_s1_10m | 10 m | 441 | 0.781 | 0.549 | [0.489–1.0] |
| v2_heavy_ae_s1_10m | 10 m | 292 | 0.650 | 0.679 | [0.532–0.767] |
| v2_1_heavy_multiday_ae_s1_5m | 5 m | 1725 | **0.830** | 0.741 | [0.594–1.0] |
| v2_heavy_ae_s1_5m | 5 m | **0** | N/A | N/A | N/A |
| v2_light_ae_s1_2_5m | 2.5 m | 6960 | 0.763 | 0.560 | [0.372–1.0] |

### 3.2 Height error (all corridor cells)

| Model | Res | RMSE_h | MAE_h | h_bias |
|---|---|---|---|---|
| v2_heavy_ae_s1_10m | 10 m | 1.768 | 1.080 | +0.149 |
| v2_1_heavy_multiday_ae_s1_10m | 10 m | 1.817 | 1.084 | +0.339 |
| v2_light_ae_s1_10m_nomask | 10 m | 2.317 | 1.251 | +0.564 |
| v2_1_heavy_multiday_ae_s1_5m | 5 m | 1.888 | 1.035 | +0.152 |
| v2_heavy_ae_s1_5m | 5 m | 2.797 | 1.566 | **−0.497** |
| v2_light_ae_s1_2_5m | 2.5 m | 1.947 | 1.174 | +0.733 |

### 3.3 Risk score correlation

| Model | Res | Spearman | Pearson r | R² | C6_log10T_MAE | ROC-AUC |
|---|---|---|---|---|---|---|
| v2_light_ae_s1_10m_nomask | 10 m | 0.795 | 0.935 | 0.871 | 0.085 | 0.967 |
| v2_1_heavy_multiday_ae_s1_10m | 10 m | 0.679 | 0.857 | 0.722 | 0.066 | 0.939 |
| v2_heavy_ae_s1_10m | 10 m | 0.665 | 0.711 | −0.261 | 0.075 | 0.986 |
| v2_1_heavy_multiday_ae_s1_5m | 5 m | 0.753 | 0.874 | 0.740 | 0.061 | 0.948 |
| v2_heavy_ae_s1_5m | 5 m | N/A | N/A | N/A | N/A | N/A |
| v2_light_ae_s1_2_5m | 2.5 m | 0.652 | 0.815 | 0.654 | 0.078 | 0.882 |

### 3.4 Weighting sensitivity

| Model | Res | E1_equal_κ | E2_dist_κ | E5_height_κ |
|---|---|---|---|---|
| v2_light_ae_s1_10m_nomask | 10 m | 0.901 | 0.927 | 0.902 |
| v2_1_heavy_multiday_ae_s1_10m | 10 m | 0.781 | 0.761 | 0.776 |
| v2_heavy_ae_s1_10m | 10 m | 0.650 | 0.583 | 0.594 |
| v2_1_heavy_multiday_ae_s1_5m | 5 m | 0.830 | 0.827 | 0.812 |
| v2_light_ae_s1_2_5m | 2.5 m | 0.763 | 0.783 | 0.757 |

### 3.5 Branch routing errors

| Model | Res | Missed risk (GT B2→Pred B1) | False alarms (Pred B2→GT B1) | Total flips |
|---|---|---|---|---|
| v2_heavy_ae_s1_10m | 10 m | 564 | 107 | 671 |
| v2_1_heavy_multiday_ae_s1_10m | 10 m | 415 | 401 | 816 |
| v2_light_ae_s1_10m_nomask | 10 m | 224 | 1182 | 1406 |
| v2_1_heavy_multiday_ae_s1_5m | 5 m | 889 | 3758 | 4647 |
| v2_heavy_ae_s1_5m | 5 m | 2614 | 0 | 2614 |
| v2_light_ae_s1_2_5m | 2.5 m | 3739 | 11056 | 14795 |

### 3.6 Hotspot detection

| Model | Res | F5_top100_IoU | F5_top100_recall |
|---|---|---|---|
| v2_1_heavy_multiday_ae_s1_10m | 10 m | 0.695 | 0.82 |
| v2_heavy_ae_s1_10m | 10 m | 0.681 | 0.81 |
| v2_light_ae_s1_10m_nomask | 10 m | 0.538 | 0.70 |
| v2_1_heavy_multiday_ae_s1_5m | 5 m | 0.587 | 0.74 |
| v2_light_ae_s1_2_5m | 2.5 m | 0.563 | 0.72 |

---

## 4. Per-Model Detail

---

### 4.1 v2_heavy_ae_s1_10m @ 10 m

**Summary:** Lowest κ of the three 10 m models (0.650), but tightest confidence interval ([0.532–0.767]) — the only model where the CI is fully bounded below 1.0. Near-zero height bias (+0.149 m). Highest AUC for binary at-risk (0.986). Conservative height predictions → fewest false alarms (107) but most missed-risk flips (564) of the 10 m models. R² is negative (−0.261) — large variance in risk scores despite adequate κ. All 14 class flips are near_threshold_shift.

#### Full metric set

| Metric | Value |
|---|---|
| n_total | 77,515 |
| n_both_b2 | 292 |
| A1_overall_accuracy | 0.952 |
| A2_recall (at-risk) | 1.000 |
| A2_specificity | 0.969 |
| A2_precision | 0.400 |
| A2_f1 | 0.571 |
| A3_recall (clearance) | 1.000 |
| A3_specificity | 0.976 |
| A3_f1 | 0.533 |
| A4_routing_accuracy | 0.991 |
| A5_n_flip_gt_b2_pred_b1 | 564 |
| A5_n_flip_pred_b2_gt_b1 | 107 |
| A5_n_branch_flip | 671 |
| B1_kappa_quadratic | 0.650 |
| B2_kappa_linear | 0.571 |
| B3_balanced_accuracy | 0.679 |
| B4_macro_f1 | 0.496 |
| B4_weighted_f1 | 0.963 |
| B5_spearman | 0.665 |
| B5_kendall | 0.660 |
| C2_rmse_risk | 0.0799 |
| C2_mae_risk | 0.0170 |
| C2_bias_risk | +0.0165 |
| C3_pearson_r | 0.711 |
| C3_r2 | −0.261 |
| C6_log10T_mae | 0.0754 |
| D1_h_rmse | 1.768 |
| D1_h_mae | 1.080 |
| D1_h_bias | +0.149 |
| D4_n_flips | 14 |
| D4_pct_flips | 4.8 % |
| D4_cause_share | near_threshold_shift: 14, reach_flip: 0, dominant_pathway_flip: 0 |
| E1_equal_kappa_quadratic | 0.650 |
| E2_dist_kappa_quadratic | 0.583 |
| E5_height_kappa_quadratic | 0.594 |
| F4_acf_lag1 | 0.421 |
| F5_top100_IoU | 0.681 |
| F5_top100_recall | 0.81 |
| G1_roc_auc_at_risk_T18 | 0.986 |
| G4_kappa_jackknife_point | 0.650 |
| G4_kappa_jackknife_mean | 0.647 |
| G4_kappa_jackknife_se | 0.052 |
| G4_kappa_jackknife_ci_lo | 0.532 |
| G4_kappa_jackknife_ci_hi | 0.767 |
| G4_n_blocks | 10 |

#### Threshold sweep (G3)

| Shift | Thresholds | κ |
|---|---|---|
| −0.05 | [0.10, 0.30, 0.50] | 0.619 |
| −0.02 | [0.13, 0.33, 0.53] | 0.656 |
| 0.00 | [0.15, 0.35, 0.55] | 0.650 |
| +0.02 | [0.17, 0.37, 0.57] | 0.656 |
| +0.05 | [0.20, 0.40, 0.60] | 0.666 |

#### 4×4 Confusion Matrix (Branch 2 only)

| | P_low | P_medium | P_high | P_very_high |
|---|---|---|---|---|
| **GT_low** | 274 | 6 | 2 | 2 |
| **GT_medium** | 0 | 1 | 3 | 0 |
| **GT_high** | 0 | 0 | 1 | 1 |
| **GT_very_high** | 0 | 0 | 0 | 2 |

#### Binary at-risk (T ≤ 18 y)

| | Pred not-at-risk | Pred at-risk |
|---|---|---|
| **GT not-at-risk** | 277 | 9 |
| **GT at-risk** | 0 | 6 |

#### Clearance-needed

| | Pred below | Pred above |
|---|---|---|
| **GT below** | 281 | 7 |
| **GT above** | 0 | 4 |

#### 5×5 Branch routing matrix

| | Pred B1 | Pred low | Pred med | Pred high | Pred v.high |
|---|---|---|---|---|---|
| **GT B1** | 76,552 | 92 | 4 | 6 | 5 |
| **GT low** | 478 | 274 | 6 | 2 | 2 |
| **GT medium** | 26 | 0 | 1 | 3 | 0 |
| **GT high** | 30 | 0 | 0 | 1 | 1 |
| **GT v.high** | 30 | 0 | 0 | 0 | 2 |

#### Class flip attribution (D4)

| GT class | Pred class | Cause | n |
|---|---|---|---|
| low | medium | near_threshold_shift | 6 |
| low | high | near_threshold_shift | 2 |
| low | very_high | near_threshold_shift | 2 |
| medium | high | near_threshold_shift | 3 |
| high | very_high | near_threshold_shift | 1 |

#### Per-soil risk residuals (F1)

| Soil | n | Mean residual | Std |
|---|---|---|---|
| Brown earth | 109 | 0.000 | 0.000 |
| Peaty gley | 26 | +0.169 | 0.206 |
| Podzol | 157 | +0.003 | 0.019 |

#### Per-distance-band (F2)

| Band | n | Mean residual | Std |
|---|---|---|---|
| 0–17 m | 53 | +0.031 | 0.136 |
| 17–33 m | 100 | +0.017 | 0.073 |
| 33–50 m | 139 | +0.010 | 0.046 |

#### Per-height-bin MAE (F3)

| GT height bin | n | Mean | Std |
|---|---|---|---|
| 15–20 m | 112 | 0.016 | 0.084 |
| 20–25 m | 130 | 0.021 | 0.086 |
| 25–30 m | 46 | 0.005 | 0.029 |
| 30+ m | 4 | 0.000 | 0.000 |

---

### 4.2 v2_1_heavy_multiday_ae_s1_10m @ 10 m

**Summary:** Mid-range κ (0.781) but lowest balanced accuracy among functional models (0.549). Multiday training strongly improves risk score agreement vs single-day heavy (C3_r2 = 0.722 vs −0.261). Moderate missed-risk flips (415) and similar false alarms (401) — roughly symmetric branch routing errors. Near-zero risk bias (+0.002). Height positively biased (+0.339 m). Widest CI among functional models (SE = 0.137). Best Top-100 recall at 10 m (0.82).

#### Full metric set

| Metric | Value |
|---|---|
| n_total | 77,515 |
| n_both_b2 | 441 |
| A1_overall_accuracy | 0.961 |
| A2_recall (at-risk) | 0.737 |
| A2_specificity | 0.986 |
| A2_precision | 0.700 |
| A2_f1 | 0.718 |
| A3_recall (clearance) | 0.824 |
| A3_specificity | 0.993 |
| A3_f1 | 0.824 |
| A4_routing_accuracy | 0.989 |
| A5_n_flip_gt_b2_pred_b1 | 415 |
| A5_n_flip_pred_b2_gt_b1 | 401 |
| A5_n_branch_flip | 816 |
| B1_kappa_quadratic | 0.781 |
| B2_kappa_linear | 0.712 |
| B3_balanced_accuracy | 0.549 |
| B4_macro_f1 | 0.537 |
| B4_weighted_f1 | 0.963 |
| B5_spearman | 0.679 |
| B5_kendall | 0.672 |
| C2_rmse_risk | 0.0711 |
| C2_mae_risk | 0.0147 |
| C2_bias_risk | +0.0015 |
| C3_pearson_r | 0.857 |
| C3_r2 | 0.722 |
| C6_log10T_mae | 0.0665 |
| D1_h_rmse | 1.817 |
| D1_h_mae | 1.084 |
| D1_h_bias | +0.339 |
| D4_n_flips | 17 |
| D4_pct_flips | 3.9 % |
| D4_cause_share | near_threshold_shift: 17, reach_flip: 0, dominant_pathway_flip: 0 |
| E1_equal_kappa_quadratic | 0.781 |
| E2_dist_kappa_quadratic | 0.761 |
| E5_height_kappa_quadratic | 0.776 |
| F4_acf_lag1 | 0.072 |
| F5_top100_IoU | 0.695 |
| F5_top100_recall | 0.82 |
| G1_roc_auc_at_risk_T18 | 0.939 |
| G4_kappa_jackknife_point | 0.781 |
| G4_kappa_jackknife_mean | 0.779 |
| G4_kappa_jackknife_se | 0.137 |
| G4_kappa_jackknife_ci_lo | 0.489 |
| G4_kappa_jackknife_ci_hi | 1.000 |
| G4_n_blocks | 17 |

#### Threshold sweep (G3)

| Shift | Thresholds | κ |
|---|---|---|
| −0.05 | [0.10, 0.30, 0.50] | 0.764 |
| −0.02 | [0.13, 0.33, 0.53] | 0.792 |
| 0.00 | [0.15, 0.35, 0.55] | 0.781 |
| +0.02 | [0.17, 0.37, 0.57] | 0.782 |
| +0.05 | [0.20, 0.40, 0.60] | 0.790 |

#### 4×4 Confusion Matrix

| | P_low | P_medium | P_high | P_very_high |
|---|---|---|---|---|
| **GT_low** | 414 | 4 | 3 | 0 |
| **GT_medium** | 3 | 0 | 0 | 0 |
| **GT_high** | 0 | 0 | 4 | 2 |
| **GT_very_high** | 3 | 0 | 2 | 6 |

#### Binary at-risk

| | Pred not-at-risk | Pred at-risk |
|---|---|---|
| **GT not-at-risk** | 416 | 6 |
| **GT at-risk** | 5 | 14 |

#### Clearance-needed

| | Pred below | Pred above |
|---|---|---|
| **GT below** | 421 | 3 |
| **GT above** | 3 | 14 |

#### 5×5 Branch routing matrix

| | Pred B1 | Pred low | Pred med | Pred high | Pred v.high |
|---|---|---|---|---|---|
| **GT B1** | 76,258 | 366 | 18 | 9 | 8 |
| **GT low** | 341 | 414 | 4 | 3 | 0 |
| **GT medium** | 27 | 3 | 0 | 0 | 0 |
| **GT high** | 26 | 0 | 0 | 4 | 2 |
| **GT v.high** | 21 | 3 | 0 | 2 | 6 |

#### Class flip attribution (D4)

| GT class | Pred class | Cause | n |
|---|---|---|---|
| low | medium | near_threshold_shift | 4 |
| low | high | near_threshold_shift | 3 |
| medium | low | near_threshold_shift | 3 |
| very_high | low | near_threshold_shift | 3 |
| high | very_high | near_threshold_shift | 2 |
| very_high | high | near_threshold_shift | 2 |

#### Per-soil (F1)

| Soil | n | Mean residual | Std |
|---|---|---|---|
| Brown earth | 147 | +0.000 | 0.002 |
| Peaty gley | 43 | +0.011 | 0.226 |
| Podzol | 251 | +0.001 | 0.017 |

#### Per-distance-band (F2)

| Band | n | Mean residual | Std |
|---|---|---|---|
| 0–17 m | 115 | −0.007 | 0.094 |
| 17–33 m | 147 | +0.005 | 0.069 |
| 33–50 m | 179 | +0.004 | 0.053 |

#### Per-height-bin (F3)

| GT height bin | n | Mean | Std |
|---|---|---|---|
| 15–20 m | 226 | −0.006 | 0.086 |
| 20–25 m | 159 | +0.012 | 0.057 |
| 25–30 m | 52 | 0.000 | 0.000 |
| 30+ m | 4 | 0.000 | 0.000 |

---

### 4.3 v2_light_ae_s1_10m_nomask @ 10 m

**Summary:** Highest κ across all models (0.901). Largest n_both_b2 among 10 m models (632). "nomask" = no masking of non-forest pixels during training, which causes the model to predict taller canopy more liberally → many more false alarms (1182) but far fewer missed risks (224) compared to the other 10 m models. Height positively biased (+0.564 m — highest of all). Risk score nearly unbiased (−0.006). Distance-weighted κ (0.927) exceeds equal-weighted — model performs better near the track. Threshold sweep is very stable (κ barely changes). All class flips are near_threshold_shift.

#### Full metric set

| Metric | Value |
|---|---|
| n_total | 77,515 |
| n_both_b2 | 632 |
| A1_overall_accuracy | 0.959 |
| A2_recall (at-risk) | 0.725 |
| A2_specificity | 0.997 |
| A2_precision | 0.949 |
| A2_f1 | 0.822 |
| A3_recall (clearance) | 0.846 |
| A3_specificity | 1.000 |
| A3_f1 | 0.917 |
| A4_routing_accuracy | 0.982 |
| A5_n_flip_gt_b2_pred_b1 | 224 |
| A5_n_flip_pred_b2_gt_b1 | 1182 |
| A5_n_branch_flip | 1406 |
| B1_kappa_quadratic | 0.901 |
| B2_kappa_linear | 0.839 |
| B3_balanced_accuracy | 0.679 |
| B4_macro_f1 | 0.724 |
| B4_weighted_f1 | 0.955 |
| B5_spearman | 0.795 |
| B5_kendall | 0.787 |
| C2_rmse_risk | 0.0619 |
| C2_mae_risk | 0.0154 |
| C2_bias_risk | −0.0064 |
| C3_pearson_r | 0.935 |
| C3_r2 | 0.871 |
| C6_log10T_mae | 0.0845 |
| D1_h_rmse | 2.317 |
| D1_h_mae | 1.251 |
| D1_h_bias | +0.564 |
| D4_n_flips | 26 |
| D4_pct_flips | 4.1 % |
| D4_cause_share | near_threshold_shift: 26, reach_flip: 0, dominant_pathway_flip: 0 |
| E1_equal_kappa_quadratic | 0.901 |
| E2_dist_kappa_quadratic | 0.927 |
| E5_height_kappa_quadratic | 0.902 |
| F4_acf_lag1 | 0.097 |
| F5_top100_IoU | 0.538 |
| F5_top100_recall | 0.70 |
| G1_roc_auc_at_risk_T18 | 0.967 |
| G4_kappa_jackknife_point | 0.901 |
| G4_kappa_jackknife_mean | 0.901 |
| G4_kappa_jackknife_se | 0.097 |
| G4_kappa_jackknife_ci_lo | 0.698 |
| G4_kappa_jackknife_ci_hi | 1.000 |
| G4_n_blocks | 20 |

#### Threshold sweep (G3)

| Shift | Thresholds | κ |
|---|---|---|
| −0.05 | [0.10, 0.30, 0.50] | 0.899 |
| −0.02 | [0.13, 0.33, 0.53] | 0.913 |
| 0.00 | [0.15, 0.35, 0.55] | 0.901 |
| +0.02 | [0.17, 0.37, 0.57] | 0.903 |
| +0.05 | [0.20, 0.40, 0.60] | 0.910 |

#### 4×4 Confusion Matrix

| | P_low | P_medium | P_high | P_very_high |
|---|---|---|---|---|
| **GT_low** | 572 | 5 | 0 | 0 |
| **GT_medium** | 11 | 5 | 0 | 0 |
| **GT_high** | 3 | 1 | 8 | 2 |
| **GT_very_high** | 2 | 0 | 2 | 21 |

#### Binary at-risk

| | Pred not-at-risk | Pred at-risk |
|---|---|---|
| **GT not-at-risk** | 579 | 2 |
| **GT at-risk** | 14 | 37 |

#### Clearance-needed

| | Pred below | Pred above |
|---|---|---|
| **GT below** | 593 | 0 |
| **GT above** | 6 | 33 |

#### 5×5 Branch routing matrix

| | Pred B1 | Pred low | Pred med | Pred high | Pred v.high |
|---|---|---|---|---|---|
| **GT B1** | 75,477 | 1,115 | 28 | 17 | 22 |
| **GT low** | 185 | 572 | 5 | 0 | 0 |
| **GT medium** | 14 | 11 | 5 | 0 | 0 |
| **GT high** | 18 | 3 | 1 | 8 | 2 |
| **GT v.high** | 7 | 2 | 0 | 2 | 21 |

#### Class flip attribution (D4)

| GT class | Pred class | Cause | n |
|---|---|---|---|
| medium | low | near_threshold_shift | 11 |
| low | medium | near_threshold_shift | 5 |
| high | low | near_threshold_shift | 3 |
| high | very_high | near_threshold_shift | 2 |
| very_high | high | near_threshold_shift | 2 |
| very_high | low | near_threshold_shift | 2 |
| high | medium | near_threshold_shift | 1 |

#### Per-soil (F1)

| Soil | n | Mean residual | Std |
|---|---|---|---|
| Brown earth | 221 | +0.001 | 0.010 |
| Peaty gley | 91 | −0.035 | 0.156 |
| Podzol | 320 | −0.003 | 0.018 |

#### Per-distance-band (F2)

| Band | n | Mean residual | Std |
|---|---|---|---|
| 0–17 m | 163 | +0.001 | 0.039 |
| 17–33 m | 216 | −0.008 | 0.084 |
| 33–50 m | 253 | −0.009 | 0.049 |

#### Per-height-bin (F3)

| GT height bin | n | Mean | Std |
|---|---|---|---|
| 15–20 m | 387 | −0.012 | 0.075 |
| 20–25 m | 188 | +0.004 | 0.031 |
| 25–30 m | 53 | 0.000 | 0.000 |
| 30+ m | 4 | 0.000 | 0.000 |

---

### 4.4 v2_1_heavy_multiday_ae_s1_5m @ 5 m

**Summary:** Best performing 5 m model and best balanced accuracy across all models (0.741). κ = 0.830. Low height bias (+0.152 m). Lowest log10(T) MAE across all models (0.061). Large false-alarm count in absolute terms (3758) — this reflects the larger 5 m grid (310k cells vs 77k at 10 m) more than model quality. Equal, distance-weighted, and height-weighted κ all closely track — no systematic spatial or height-dependent bias. Threshold sweep shows slight improvement with upward shift, suggesting very mild underestimation of risk scores. Near-zero spatial ACF (0.003) — residuals are spatially independent along the track.

#### Full metric set

| Metric | Value |
|---|---|
| n_total | 310,101 |
| n_both_b2 | 1725 |
| A1_overall_accuracy | 0.966 |
| A2_recall (at-risk) | 0.808 |
| A2_specificity | 0.985 |
| A2_precision | 0.724 |
| A2_f1 | 0.764 |
| A3_recall (clearance) | 0.810 |
| A3_specificity | 0.992 |
| A3_f1 | 0.797 |
| A4_routing_accuracy | 0.985 |
| A5_n_flip_gt_b2_pred_b1 | 889 |
| A5_n_flip_pred_b2_gt_b1 | 3758 |
| A5_n_branch_flip | 4647 |
| B1_kappa_quadratic | 0.830 |
| B2_kappa_linear | 0.772 |
| B3_balanced_accuracy | 0.741 |
| B4_macro_f1 | 0.711 |
| B4_weighted_f1 | 0.969 |
| B5_spearman | 0.753 |
| B5_kendall | 0.747 |
| C2_rmse_risk | 0.0653 |
| C2_mae_risk | 0.0136 |
| C2_bias_risk | +0.0020 |
| C3_pearson_r | 0.874 |
| C3_r2 | 0.740 |
| C6_log10T_mae | 0.0605 |
| D1_h_rmse | 1.888 |
| D1_h_mae | 1.035 |
| D1_h_bias | +0.152 |
| D4_n_flips | 58 |
| D4_pct_flips | 3.4 % |
| D4_cause_share | near_threshold_shift: 58, reach_flip: 0, dominant_pathway_flip: 0 |
| E1_equal_kappa_quadratic | 0.830 |
| E2_dist_kappa_quadratic | 0.827 |
| E5_height_kappa_quadratic | 0.812 |
| F4_acf_lag1 | 0.003 |
| F5_top100_IoU | 0.587 |
| F5_top100_recall | 0.74 |
| G1_roc_auc_at_risk_T18 | 0.948 |
| G4_kappa_jackknife_point | 0.830 |
| G4_kappa_jackknife_mean | 0.830 |
| G4_kappa_jackknife_se | 0.112 |
| G4_kappa_jackknife_ci_lo | 0.594 |
| G4_kappa_jackknife_ci_hi | 1.000 |
| G4_n_blocks | 19 |

#### Threshold sweep (G3)

| Shift | Thresholds | κ |
|---|---|---|
| −0.05 | [0.10, 0.30, 0.50] | 0.823 |
| −0.02 | [0.13, 0.33, 0.53] | 0.828 |
| 0.00 | [0.15, 0.35, 0.55] | 0.830 |
| +0.02 | [0.17, 0.37, 0.57] | 0.841 |
| +0.05 | [0.20, 0.40, 0.60] | 0.849 |

#### 4×4 Confusion Matrix

| | P_low | P_medium | P_high | P_very_high |
|---|---|---|---|---|
| **GT_low** | 1608 | 20 | 7 | 3 |
| **GT_medium** | 8 | 12 | 3 | 1 |
| **GT_high** | 5 | 3 | 19 | 3 |
| **GT_very_high** | 3 | 1 | 1 | 28 |

#### Binary at-risk

| | Pred not-at-risk | Pred at-risk |
|---|---|---|
| **GT not-at-risk** | 1623 | 24 |
| **GT at-risk** | 15 | 63 |

#### Clearance-needed

| | Pred below | Pred above |
|---|---|---|
| **GT below** | 1648 | 14 |
| **GT above** | 12 | 51 |

#### 5×5 Branch routing matrix

| | Pred B1 | Pred low | Pred med | Pred high | Pred v.high |
|---|---|---|---|---|---|
| **GT B1** | 303,729 | 3,646 | 42 | 36 | 34 |
| **GT low** | 704 | 1,608 | 20 | 7 | 3 |
| **GT medium** | 66 | 8 | 12 | 3 | 1 |
| **GT high** | 59 | 5 | 3 | 19 | 3 |
| **GT v.high** | 60 | 3 | 1 | 1 | 28 |

#### Class flip attribution (D4)

| GT class | Pred class | Cause | n |
|---|---|---|---|
| low | medium | near_threshold_shift | 20 |
| low | high | near_threshold_shift | 7 |
| medium | low | near_threshold_shift | 8 |
| high | low | near_threshold_shift | 5 |
| high | medium | near_threshold_shift | 3 |
| high | very_high | near_threshold_shift | 3 |
| low | very_high | near_threshold_shift | 3 |
| very_high | low | near_threshold_shift | 3 |
| medium | high | near_threshold_shift | 3 |
| medium | very_high | near_threshold_shift | 1 |
| very_high | high | near_threshold_shift | 1 |
| very_high | medium | near_threshold_shift | 1 |

#### Per-soil (F1)

| Soil | n | Mean residual | Std |
|---|---|---|---|
| ? | 7 | 0.000 | 0.000 |
| BE/Gley | 4 | −0.102 | 0.238 |
| Brown earth | 551 | +0.001 | 0.009 |
| Peaty gley | 166 | +0.032 | 0.201 |
| Podzol | 997 | −0.002 | 0.016 |

#### Per-distance-band (F2)

| Band | n | Mean residual | Std |
|---|---|---|---|
| 0–17 m | 359 | −0.013 | 0.082 |
| 17–33 m | 623 | +0.010 | 0.076 |
| 33–50 m | 743 | +0.003 | 0.041 |

#### Per-height-bin (F3)

| GT height bin | n | Mean | Std |
|---|---|---|---|
| 15–20 m | 990 | −0.001 | 0.077 |
| 20–25 m | 571 | +0.008 | 0.050 |
| 25–30 m | 154 | 0.000 | 0.000 |
| 30+ m | 10 | 0.000 | 0.000 |

---

### 4.5 v2_heavy_ae_s1_5m @ 5 m — Non-Functional

**Summary:** This model systematically underestimates height. Maximum predicted height across the entire corridor = 11.88 m — it never reaches the 15 m Branch 2 threshold. n_both_b2 = 0; no risk classification metrics are available. All 2,614 GT Branch 2 cells are missed. Height is negatively biased at −0.497 m corridor-wide. Included in the app for completeness and comparison but should not be interpreted as a valid windthrow risk model.

#### Available metrics

| Metric | Value |
|---|---|
| n_total | 310,101 |
| n_both_b2 | 0 |
| max predicted height (corridor) | 11.88 m |
| A4_routing_accuracy | 0.992 (trivially high — all cells routed B1) |
| A5_n_flip_gt_b2_pred_b1 | 2614 (all GT B2 cells missed) |
| A5_n_flip_pred_b2_gt_b1 | 0 |
| D1_h_rmse | 2.797 |
| D1_h_mae | 1.566 |
| D1_h_bias | −0.497 |

#### 5×5 Branch routing matrix

| | Pred B1 | Pred low | Pred med | Pred high | Pred v.high |
|---|---|---|---|---|---|
| **GT B1** | 307,487 | 0 | 0 | 0 | 0 |
| **GT low** | 2,342 | 0 | 0 | 0 | 0 |
| **GT medium** | 90 | 0 | 0 | 0 | 0 |
| **GT high** | 89 | 0 | 0 | 0 | 0 |
| **GT v.high** | 93 | 0 | 0 | 0 | 0 |

---

### 4.6 v2_light_ae_s1_2_5m @ 2.5 m

**Summary:** Only 2.5 m model. Largest n_both_b2 across all models (6960). Largest absolute flip counts in raw terms (3739 missed risks, 11 056 false alarms) — these reflect the scale of the 2.5 m grid (1.24 M total cells) more than model quality. Height positively biased (+0.733 m). Near-zero risk score bias (−0.006). Lowest ROC-AUC (0.882) and balanced accuracy (0.560). Distance-weighted κ (0.783) slightly exceeds equal-weighted (0.763). Mildly negative lag-1 ACF (−0.084) and lag-10 ACF (−0.123) — slight alternating-sign residual pattern along the track. All 327 class flips are near_threshold_shift. Threshold sweep suggests a small upward shift of risk class boundaries would help (κ = 0.766 at +0.05).

#### Full metric set

| Metric | Value |
|---|---|
| n_total | 1,240,344 |
| n_both_b2 | 6960 |
| A1_overall_accuracy | 0.953 |
| A2_recall (at-risk) | 0.571 |
| A2_specificity | 0.991 |
| A2_precision | 0.768 |
| A2_f1 | 0.655 |
| A3_recall (clearance) | 0.594 |
| A3_specificity | 0.994 |
| A3_f1 | 0.677 |
| A4_routing_accuracy | 0.988 |
| A5_n_flip_gt_b2_pred_b1 | 3739 |
| A5_n_flip_pred_b2_gt_b1 | 11056 |
| A5_n_branch_flip | 14795 |
| B1_kappa_quadratic | 0.763 |
| B2_kappa_linear | 0.671 |
| B3_balanced_accuracy | 0.560 |
| B4_macro_f1 | 0.591 |
| B4_weighted_f1 | 0.949 |
| B5_spearman | 0.652 |
| B5_kendall | 0.645 |
| C2_rmse_risk | 0.0751 |
| C2_mae_risk | 0.0176 |
| C2_bias_risk | −0.0059 |
| C3_pearson_r | 0.815 |
| C3_r2 | 0.654 |
| C6_log10T_mae | 0.0784 |
| D1_h_rmse | 1.947 |
| D1_h_mae | 1.174 |
| D1_h_bias | +0.733 |
| D4_n_flips | 327 |
| D4_pct_flips | 4.7 % |
| D4_cause_share | near_threshold_shift: 327, reach_flip: 0, dominant_pathway_flip: 0 |
| E1_equal_kappa_quadratic | 0.763 |
| E2_dist_kappa_quadratic | 0.783 |
| E5_height_kappa_quadratic | 0.757 |
| F4_acf_lag1 | −0.084 |
| F4_acf_lag10 | −0.123 |
| F5_top100_IoU | 0.563 |
| F5_top100_recall | 0.72 |
| G1_roc_auc_at_risk_T18 | 0.882 |
| G4_kappa_jackknife_point | 0.763 |
| G4_kappa_jackknife_mean | 0.765 |
| G4_kappa_jackknife_se | 0.179 |
| G4_kappa_jackknife_ci_lo | 0.372 |
| G4_kappa_jackknife_ci_hi | 1.000 |
| G4_n_blocks | 13 |

#### Threshold sweep (G3)

| Shift | Thresholds | κ |
|---|---|---|
| −0.05 | [0.10, 0.30, 0.50] | 0.743 |
| −0.02 | [0.13, 0.33, 0.53] | 0.750 |
| 0.00 | [0.15, 0.35, 0.55] | 0.763 |
| +0.02 | [0.17, 0.37, 0.57] | 0.759 |
| +0.05 | [0.20, 0.40, 0.60] | 0.766 |

#### 4×4 Confusion Matrix

| | P_low | P_medium | P_high | P_very_high |
|---|---|---|---|---|
| **GT_low** | 6460 | 69 | 13 | 3 |
| **GT_medium** | 82 | 40 | 22 | 5 |
| **GT_high** | 73 | 13 | 33 | 10 |
| **GT_very_high** | 17 | 5 | 15 | 100 |

#### Binary at-risk

| | Pred not-at-risk | Pred at-risk |
|---|---|---|
| **GT not-at-risk** | 6566 | 58 |
| **GT at-risk** | 144 | 192 |

#### Clearance-needed

| | Pred below | Pred above |
|---|---|---|
| **GT below** | 6651 | 43 |
| **GT above** | 108 | 158 |

#### 5×5 Branch routing matrix

| | Pred B1 | Pred low | Pred med | Pred high | Pred v.high |
|---|---|---|---|---|---|
| **GT B1** | 1,218,589 | 9,997 | 408 | 214 | 437 |
| **GT low** | 3,024 | 6,460 | 69 | 13 | 3 |
| **GT medium** | 252 | 82 | 40 | 22 | 5 |
| **GT high** | 233 | 73 | 13 | 33 | 10 |
| **GT v.high** | 230 | 17 | 5 | 15 | 100 |

#### Class flip attribution (D4)

| GT class | Pred class | Cause | n |
|---|---|---|---|
| medium | low | near_threshold_shift | 82 |
| high | low | near_threshold_shift | 73 |
| low | medium | near_threshold_shift | 69 |
| medium | high | near_threshold_shift | 22 |
| very_high | low | near_threshold_shift | 17 |
| very_high | high | near_threshold_shift | 15 |
| low | high | near_threshold_shift | 13 |
| high | medium | near_threshold_shift | 13 |
| high | very_high | near_threshold_shift | 10 |
| medium | very_high | near_threshold_shift | 5 |
| very_high | medium | near_threshold_shift | 5 |
| low | very_high | near_threshold_shift | 3 |

#### Per-soil (F1)

| Soil | n | Mean residual | Std |
|---|---|---|---|
| ? | 43 | 0.000 | 0.000 |
| Brown earth | 1927 | 0.000 | 0.000 |
| Peaty gley | 855 | −0.042 | 0.204 |
| Podzol | 4135 | −0.001 | 0.024 |

#### Per-distance-band (F2)

| Band | n | Mean residual | Std |
|---|---|---|---|
| 0–17 m | 1477 | −0.006 | 0.069 |
| 17–33 m | 2626 | −0.007 | 0.092 |
| 33–50 m | 2857 | −0.005 | 0.058 |

#### Per-height-bin (F3)

| GT height bin | n | Mean | Std |
|---|---|---|---|
| 15–20 m | 3851 | −0.014 | 0.096 |
| 20–25 m | 2424 | +0.005 | 0.037 |
| 25–30 m | 646 | 0.000 | 0.000 |
| 30+ m | 39 | 0.000 | 0.000 |

---

## 5. Multi-Model Comparisons

### 5.1 Per-resolution winners (H4)

| Res | Metric | Winner | Value |
|---|---|---|---|
| 10 m | B1_kappa_quadratic | v2_light_ae_s1_10m_nomask | 0.901 |
| 10 m | B3_balanced_accuracy | v2_light_ae_s1_10m_nomask | 0.679 |
| 10 m | C2_rmse_risk | v2_light_ae_s1_10m_nomask | 0.062 |
| 10 m | F5_top100_IoU | v2_1_heavy_multiday_ae_s1_10m | 0.695 |
| 5 m | B1_kappa_quadratic | v2_1_heavy_multiday_ae_s1_5m | 0.830 |
| 5 m | B3_balanced_accuracy | v2_1_heavy_multiday_ae_s1_5m | 0.741 |
| 5 m | C2_rmse_risk | v2_1_heavy_multiday_ae_s1_5m | 0.065 |
| 5 m | F5_top100_IoU | v2_1_heavy_multiday_ae_s1_5m | 0.587 |

Note: v2_light_ae_s1_10m_nomask wins κ, balanced accuracy, and risk RMSE at 10 m simultaneously — it lies on the Pareto front for all major metrics. v2_1_heavy_multiday_ae_s1_10m wins only hotspot detection (F5_top100_IoU = 0.695 vs 0.538).

### 5.2 Pairwise inter-model agreement (H3)

κ computed on cells where both models predict Branch 2.

| Models | Res | Shared n_both_b2 | Inter-model κ |
|---|---|---|---|
| v2_1_heavy_multiday vs v2_heavy | 10 m | 373 | 0.376 |
| v2_1_heavy_multiday vs v2_light_nomask | 10 m | 785 | 0.710 |
| v2_heavy vs v2_light_nomask | 10 m | 399 | 0.338 |
| v2_1_heavy_multiday_5m vs v2_heavy_5m | 5 m | 0 | N/A |

The two heavy 10 m models agree with each other (0.376) less than either agrees with the light-nomask model (0.710 and 0.338 respectively). v2_heavy_ae_s1_5m predicts no Branch 2 cells, so pairwise comparison with the other 5 m model is undefined.

### 5.3 Pareto front

Figures at `multi_model/H2_pareto_10.0m.png` and `multi_model/H2_pareto_5.0m.png` plot κ vs risk RMSE across models at each resolution. At 10 m, v2_light_ae_s1_10m_nomask dominates — highest κ and lowest risk RMSE simultaneously. At 5 m there is effectively one functional model.

---

## 6. Figure Inventory

All per-model figures are in `<model_id>/<res>m/figs/`. Multi-model figures are in `multi_model/`.

### Per-model figures

| File | What it shows |
|---|---|
| C1_scatter_risk.png | GT risk score vs predicted risk score (scatter). Diagonal = perfect. |
| C4_residuals_by_gt_class.png | Risk score residuals (pred − GT) by GT risk class (box plot). Shows class-specific bias direction. |
| C5_reliability.png | Calibration curve — predicted risk score bins vs fraction of high-risk cells. |
| C6_log10_T_ratio.png | Distribution of log10(T_pred / T_GT). 0 = perfect; negative = model underestimates risk (return period too long). |
| D1_height_delta.png | Histogram of (height_pred − height_GT) across all corridor cells, split by branch. |
| D2_uh_scatter.png | GT vs predicted critical wind speed uh (derived from height via DBH formula). |
| D3_T_scatter.png | Log-log scatter of GT return period T vs predicted T. Spread here translates directly to risk class errors. |
| F1_per_soil_residuals.png | Mean risk score residual by soil type. |
| F2_per_distance_band.png | Mean risk residual by distance band from track (0–17 m, 17–33 m, 33–50 m). |
| F3_per_height_bin.png | MAE on height by GT height bin (15–20, 20–25, 25–30, 30+ m). |
| F4_along_track_residual.png | Risk residual plotted along track distance + autocorrelation function. |
| G1_roc_at_risk.png | ROC curve for binary at-risk (T ≤ 18 y) classification. |
| G2_pr_at_risk.png | Precision-recall curve for the same binary task. |

### Multi-model figures

| File | What it shows |
|---|---|
| multi_model/H2_pareto_10.0m.png | Pareto front — κ vs RMSE across 10 m models. |
| multi_model/H2_pareto_5.0m.png | Pareto front — κ vs RMSE across 5 m models. |

---

## 7. Key Caveats for Thesis Writing

1. **Confidence intervals are wide for most models.** Branch 2 cells are sparse along the corridor. Block-jackknife CIs are reliable only when n_blocks ≥ ~15; most models have 10–20 blocks. The CI for every model except v2_heavy_ae_s1_10m includes 1.0. Present κ with its CI; do not interpret point estimates in isolation.

2. **v2_heavy_ae_s1_5m is non-functional.** It never predicts heights ≥ 15 m (max = 11.88 m corridor-wide). It is retained in the app for comparison and to illustrate the Branch 2 gate failure mode, but must not be described as a valid risk model.

3. **2.5 m model now has 100 % corridor coverage.** Earlier runs showed apparent 50 % coverage; that was a float32 precision artefact in the consolidation script — at UTM northings ~6.3 M, float32 ULP is 1.0, large enough to push ~50 % of 2.5 m pixels into adjacent cell bins on the inner join. Fix (cast to float64 before computing cell keys) lifted n_both_b2 from 3 481 to 6 960 and replaced the apparent height bias of −0.77 m with the true value of +0.73 m. 10 m and 5 m results were unaffected (the float32 ULP is below their cell size).

4. **All class flips are near_threshold_shift.** No flip in any model was attributed to pathway flip (dominant wind direction) or reach flip (distance to forest edge). All risk class disagreements originate from predicted heights near the class-boundary risk scores, not from structural differences in Stormfald routing. This is a key result: the source of model error is height magnitude, not pathway topology.

5. **Peaty gley soils consistently show the highest residual variance.** Across all models, Peaty gley has the largest risk-residual standard deviation of any soil class. This may reflect sparse representation in the training corridor and/or genuine sensitivity of the Mikkelsen soil factor to the high peat drainage variability.

6. **Distance from track shows no systematic effect.** Residuals do not grow monotonically with distance band in any model. The nomask model shows a weak negative trend (better near the track, consistent with E2_dist_κ > E1_equal_κ), but this is a small effect.

7. **All Tier E weighting checks are internally consistent.** No model reverses rank under equal, distance, reach-only, or height-weighted κ. The weighting scheme does not change interpretation.

8. **E4 (cost-weighted κ) is skipped for all models.** Requires Banedanmark FN/FP asymmetric cost numbers, which have not been specified.

9. **Height bias direction differs by model and resolution.** All functional models (10 m and 5 m multiday, 2.5 m light) are positively biased (+0.15 to +0.73 m). Only v2_heavy_ae_s1_5m has a negative bias (−0.50 m), and it is the non-functional one — its negative bias is what keeps it from ever reaching the 15 m Branch 2 gate. The 2.5 m model has the largest positive bias (+0.73 m), tracking the pattern that smaller-cell models tend to overshoot height more.
