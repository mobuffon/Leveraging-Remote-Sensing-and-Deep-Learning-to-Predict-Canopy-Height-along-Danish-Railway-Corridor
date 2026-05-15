# Run summary

Compare all variants saved in subfolders of this run.

## Global settings

- **device:** `cuda`
- **GT:** `_2_5m` (400²) · **loss:** mse · **bin weights:** True
- **Validation:** random holdout
- **tiles:** train 4,283 · val 917 · test 900

## Test metrics by variant

| Variant | MAE (m) | RMSE (m) | R² | MAE_veg |
|---------|--------:|---------:|------:|--------:|
| `ae_s1` | 1.020 | 2.365 | 0.7894 | 3.272 |
| `ae_s1_s2` | 1.130 | 2.746 | 0.7161 | 3.875 |
| `ae_s2` | 1.066 | 2.526 | 0.7597 | 3.499 |

**Best (lowest test MAE):** `ae_s1`
