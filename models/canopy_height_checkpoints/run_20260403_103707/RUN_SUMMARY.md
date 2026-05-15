# Run summary

Compare all variants saved in subfolders of this run.

## Global settings

- **device:** `mps`
- **GT:** `_10m` (100²) · **loss:** mse · **bin weights:** True
- **Validation:** random holdout
- **tiles:** train 1,713 · val 367 · test 360

## Test metrics by variant

| Variant | MAE (m) | RMSE (m) | R² | MAE_veg |
|---------|--------:|---------:|------:|--------:|
| `ae_s1` | 0.736 | 1.690 | 0.8829 | 2.495 |

**Best (lowest test MAE):** `ae_s1`
