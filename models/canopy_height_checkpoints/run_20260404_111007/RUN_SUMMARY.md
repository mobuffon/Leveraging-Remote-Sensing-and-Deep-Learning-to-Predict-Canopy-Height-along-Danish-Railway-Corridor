# Run summary

Compare all variants saved in subfolders of this run.

## Global settings

- **device:** `cuda`
- **GT:** `_5m` (200²) · **loss:** mse · **bin weights:** True
- **Validation:** random holdout
- **tiles:** train 4,283 · val 917 · test 900

## Test metrics by variant

| Variant | MAE (m) | RMSE (m) | R² | MAE_veg |
|---------|--------:|---------:|------:|--------:|
| `ae_s1` | 0.904 | 2.049 | 0.8341 | 3.018 |
| `ae_s1_s2` | 0.852 | 2.015 | 0.8396 | 3.084 |
| `ae_s2` | 1.173 | 2.785 | 0.6936 | 4.137 |

**Best (lowest test MAE):** `ae_s1_s2`
