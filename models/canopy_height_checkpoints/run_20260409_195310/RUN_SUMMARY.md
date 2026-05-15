# Run summary

Compare all variants saved in subfolders of this run.

## Global settings

- **device:** `mps`
- **GT:** `_10m` (100²) · **loss:** mse · **bin weights:** True
- **Validation:** random holdout
- **tiles:** train 4,283 · val 917 · test 900

## Test metrics by variant

| Variant | MAE (m) | RMSE (m) | R² | MAE_veg |
|---------|--------:|---------:|------:|--------:|
| `ae_s1` | 0.772 | 1.799 | 0.8632 | 2.735 |

**Best (lowest test MAE):** `ae_s1`
