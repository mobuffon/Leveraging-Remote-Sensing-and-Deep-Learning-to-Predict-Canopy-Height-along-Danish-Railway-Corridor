# Checkpoint: `s2_only`

## Run configuration

- **Variants in this run:** 'ae_s1', 'ae_only', 's2_only', 's1_s2', 'ae_s2', 'ae_s1_s2'
- **This variant:** `s2_only` · **in_channels:** 10
- **epochs (max):** 40 · **early-stop patience:** 5 · **epochs trained:** 19
- **early stop:** epoch 19 (hit patience)
- **batch_size:** 8 · **lr:** 0.002 · **weight_decay:** 0.0001
- **loss:** mse · **bin-weighted loss:** True
- **augmentation:** False · **scheduler:** cosine
- **model:** HeavyUNet (02_02) · **base_filters:** 32 · **depth:** 4 · **device:** `cuda`
- **embed_year / prediction_year:** 2024 / 2025
- **GT resolution:** `_10m` · **100×100** px per 1 km tile
- **Validation:** random holdout (~15% of train+val tiles)

## Data split (tile counts)

- **Train:** 4,283 · **Val:** 917 · **Test:** 900

## Validation (best epoch)

- **Best val MAE:** 1.1738 m (epoch 14)

## Test set (final weights)

- **MAE:** 1.4306 m
- **RMSE:** 2.9906 m
- **R²:** 0.6218
- **MAE_veg (≥2 m):** 4.2382 m
- **ME (bias):** +0.9041 m

## Saved files (this folder)

- `heavy_unet.pt` — weights + metadata
- `CONFIG.md` — this file
- `training_history.csv` — per-epoch train loss, lr, val metrics
- `learning_curves.png` — same plots as the notebook learning-curve section
- `prediction_panel.png` — same 5-panel figure as the notebook prediction section
