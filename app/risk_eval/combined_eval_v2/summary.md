# Combined Risk-Eval v2 — Summary
**Lines:** Vendsysselbanen, Østjyske Længdebane
**Source:** `app/risk_eval/MVB_Eval_Adjustments.md` §1

Each row covers the **union of all listed lines' corridor cells**. 5-class metrics are computed across all corridor cells (Branch1 + four risk classes); B2 metrics are restricted to both-B2 cells (h ≥ 15 m on both GT and predicted sides).

## §1 Summary table (8-column MVB form)

| model_id | resolution_m | kappa_B2_quadratic | kappa_5cls | mf1_B2 | mf1_5cls | F1_low | F1_medium | F1_high | F1_very_high |
|---|---|---|---|---|---|---|---|---|---|
| v2_light_ae_s1_2_5m | 2.500 | 0.742 | 0.474 | 0.641 | 0.438 | 0.495 | 0.148 | 0.162 | 0.393 |
| v2_1_heavy_multiday_ae_s1_5m | 5.000 | 0.654 | 0.452 | 0.560 | 0.428 | 0.461 | 0.191 | 0.143 | 0.357 |
| v2_heavy_ae_s1_5m | 5.000 | 0.802 | 0.129 | 0.574 | 0.292 | 0.123 | 0.057 | 0.264 | 0.029 |
| v2_1_heavy_multiday_ae_s1_10m | 10.000 | 0.814 | 0.484 | 0.610 | 0.439 | 0.501 | 0.167 | 0.250 | 0.286 |
| v2_heavy_ae_s1_10m | 10.000 | 0.769 | 0.337 | 0.465 | 0.315 | 0.393 | 0.103 | 0.091 | 0.000 |
| v2_light_ae_s1_10m_nomask | 10.000 | 0.745 | 0.495 | 0.543 | 0.479 | 0.471 | 0.178 | 0.245 | 0.513 |

## Inline metrics (MVB §3)

| model_id | resolution_m | B2_precision | ROC_AUC_at_risk_T18 | R2_continuous_risk | pearson_r_continuous_risk | top100_hotspot_recall | binary_at_risk_F1 | kappa_B2_jackknife_se |
|---|---|---|---|---|---|---|---|---|
| v2_light_ae_s1_2_5m | 2.500 | 0.438 | — | 0.662 | 0.817 | 0.780 | — | 0.000 |
| v2_1_heavy_multiday_ae_s1_5m | 5.000 | 0.347 | — | 0.562 | 0.752 | 0.570 | — | 0.000 |
| v2_heavy_ae_s1_5m | 5.000 | 0.212 | — | 0.737 | 0.863 | 0.950 | — | 0.001 |
| v2_1_heavy_multiday_ae_s1_10m | 10.000 | 0.500 | — | 0.676 | 0.831 | 0.890 | — | 0.002 |
| v2_heavy_ae_s1_10m | 10.000 | 0.617 | — | 0.301 | 0.830 | 0.900 | — | 0.003 |
| v2_light_ae_s1_10m_nomask | 10.000 | 0.395 | — | 0.564 | 0.774 | 0.740 | — | 0.001 |

## Files in this directory

- `summary.csv` / `summary.md` — this two-table summary.
- `per_model/<model>_<res>m_metrics.csv` — full v2 metric pack per (model, resolution).
- `confusion_matrices/cm_count_<model>_<res>m.csv` — raw 5×5 counts (with `row_n`).
- `confusion_matrices/cm_pct_<model>_<res>m.csv` — row-normalised 5×5 percentages (with `row_n`).
- `confusion_matrices/cm_pct_<model>_<res>m.png` — annotated heatmap of the same.
