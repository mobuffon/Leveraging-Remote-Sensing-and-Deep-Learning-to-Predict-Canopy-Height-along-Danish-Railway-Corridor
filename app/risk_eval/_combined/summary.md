# Combined Risk-Eval Summary
**Lines:** Vendsysselbanen, Østjyske Længdebane
**Generated:** see leaderboard.parquet timestamp

Each row covers the union of all listed lines' corridor cells.

## Headline metrics

| model_id | resolution_m | n_total | n_b2_both | B1_kappa_quadratic | C2_rmse_risk |
|---|---|---|---|---|---|
| v2_light_ae_s1_2_5m | 2.5000 | 2247014 | 22123 | 0.7422 | 0.0376 |
| v2_1_heavy_multiday_ae_s1_5m | 5.0000 | 561805 | 6684 | 0.6541 | 0.0439 |
| v2_heavy_ae_s1_5m | 5.0000 | 561805 | 854 | 0.8020 | 0.0481 |
| v2_1_heavy_multiday_ae_s1_10m | 10.0000 | 140460 | 1460 | 0.8141 | 0.0406 |
| v2_heavy_ae_s1_10m | 10.0000 | 140460 | 820 | 0.7690 | 0.0310 |
| v2_light_ae_s1_10m_nomask | 10.0000 | 140460 | 1774 | 0.7454 | 0.0591 |

## How to interpret

- `B1_kappa_quadratic` — Cohen's quadratic-weighted κ on the 4-class label. **Higher is better.**
- `C2_rmse_risk` — RMSE on the continuous `stormfald_risk` score. **Lower is better.**
- `A1_macro_F1` — macro-F1 across the 4 risk classes. **Higher is better.**
- `F1_top_pct_iou` — IoU on the union of the top-1 % cells (predicted vs GT). **Higher is better.**
- `n_b2_both` — Branch-2 cells (h ≥ 15 m) on both GT and predicted sides; the metrics are computed over this subset.
