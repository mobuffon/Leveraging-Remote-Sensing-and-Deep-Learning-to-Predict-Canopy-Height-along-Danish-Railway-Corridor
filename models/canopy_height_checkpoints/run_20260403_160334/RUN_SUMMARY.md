# Run summary

Compare all variants saved in subfolders of this run.

## Global settings

- **device:** `cuda`
- **GT:** `_10m` (100²) · **loss:** mse · **bin weights:** True
- **Validation:** random holdout
- **tiles:** train 4,283 · val 917 · test 900

## Test metrics by variant

| Variant | MAE (m) | RMSE (m) | R² | MAE_veg |
|---------|--------:|---------:|------:|--------:|
| `ae_only` | 0.741 | 1.726 | 0.8740 | 2.550 |
| `ae_s1` | 0.719 | 1.692 | 0.8789 | 2.547 |
| `ae_s1_s2` | 0.900 | 2.203 | 0.7947 | 3.286 |
| `ae_s2` | 0.990 | 2.374 | 0.7617 | 3.553 |
| `s1_s2` | 1.331 | 2.915 | 0.6406 | 4.122 |
| `s2_only` | 1.431 | 2.991 | 0.6218 | 4.238 |

**Best (lowest test MAE):** `ae_s1`
