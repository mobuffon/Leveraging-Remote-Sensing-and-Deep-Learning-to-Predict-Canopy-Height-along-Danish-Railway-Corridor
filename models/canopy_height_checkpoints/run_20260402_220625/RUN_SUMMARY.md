# Run summary

Compare all variants saved in subfolders of this run.

## Global settings

- **device:** `mps`
- **GT:** `_10m` (100²) · **loss:** mse · **bin weights:** True
- **Validation:** 4-fold CV · **fold 1**
- **tiles:** train 3,900 · val 1,300 · test 900

## Test metrics by variant

| Variant | MAE (m) | RMSE (m) | R² | MAE_veg |
|---------|--------:|---------:|------:|--------:|
| `ae_only` | 0.837 | 1.901 | 0.8472 | 2.800 |
| `s2_only` | 2.006 | 4.192 | 0.2567 | 5.775 |

**Best (lowest test MAE):** `ae_only`
