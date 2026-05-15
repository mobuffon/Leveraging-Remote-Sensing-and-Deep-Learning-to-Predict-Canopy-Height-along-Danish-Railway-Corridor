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
| `ae_s1` | 1.179 | 2.793 | 0.6916 | 4.242 |

**Best (lowest test MAE):** `ae_s1`
