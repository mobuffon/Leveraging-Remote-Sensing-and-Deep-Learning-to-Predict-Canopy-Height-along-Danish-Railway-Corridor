# Run summary

Compare all variants saved in subfolders of this run.

## Global settings

- **device:** `mps`
- **GT:** `_5m` (200²) · **loss:** mse · **bin weights:** True
- **Validation:** random holdout
- **tiles:** train 4,283 · val 917 · test 900

## Test metrics by variant

| Variant | MAE (m) | RMSE (m) | R² | MAE_veg |
|---------|--------:|---------:|------:|--------:|
| `ae_s1` | 0.922 | 2.114 | 0.8234 | 3.123 |
| `ae_s2` | 1.044 | 2.559 | 0.7413 | 3.855 |
| `s1_s2` | 1.323 | 2.829 | 0.6838 | 4.138 |

**Best (lowest test MAE):** `ae_s1`
