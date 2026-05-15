# Checkpoint: `ae_s1_s2`

## Run configuration

- **Variants in this run:** 'ae_s1', 'ae_s2', 'ae_s1_s2'
- **This variant:** `ae_s1_s2` · **in_channels:** 22
- **epochs (max):** 40 · **early-stop patience:** 5 · **epochs trained:** 11
- **early stop:** epoch 11 (hit patience)
- **batch_size:** 8 · **lr:** 0.002 · **weight_decay:** 0.0001
- **loss:** mse · **bin-weighted loss:** True
- **augmentation:** False · **scheduler:** cosine
- **model:** HeavyUNet (02_02) · **base_filters:** 32 · **depth:** 4 · **device:** `cuda`
- **embed_year / prediction_year:** 2024 / 2025
- **GT resolution:** `_2_5m` · **400×400** px per 1 km tile
- **Validation:** random holdout (~15% of train+val tiles)

## Data split (tile counts)

- **Train:** 4,283 · **Val:** 917 · **Test:** 900

## Validation (best epoch)

- **Best val MAE:** 1.0629 m (epoch 6)

## Test set (final weights)

- **MAE:** 1.1301 m
- **RMSE:** 2.7459 m
- **R²:** 0.7161
- **MAE_veg (≥2 m):** 3.8751 m
- **ME (bias):** +0.5325 m

## Saved files (this folder)

- `heavy_unet.pt` — weights + metadata
- `CONFIG.md` — this file
- `training_history.csv` — per-epoch train loss, lr, val metrics
- `learning_curves.png` — same plots as the notebook learning-curve section
- `prediction_panel.png` — same 5-panel figure as the notebook prediction section
