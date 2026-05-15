# Run summary

Compare all variants saved in subfolders of this run.

## Global settings

- **device:** `mps`
- **GT:** `_10m` (100²) · **loss:** mae · **bin weights:** True
- **Validation:** random holdout
- **tiles:** train 4,283 · val 917 · test 900

## Test metrics by variant

| Variant | MAE (m) | RMSE (m) | R² | MAE_veg |
|---------|--------:|---------:|------:|--------:|
| `s2_only` | 1.570 | 3.562 | 0.4636 | 5.192 |

**Best (lowest test MAE):** `s2_only`
