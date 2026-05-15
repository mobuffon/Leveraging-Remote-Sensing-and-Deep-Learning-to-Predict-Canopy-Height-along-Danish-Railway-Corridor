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
| `ae_only` | 1.074 | 2.552 | 0.7425 | 3.779 |

**Best (lowest test MAE):** `ae_only`
