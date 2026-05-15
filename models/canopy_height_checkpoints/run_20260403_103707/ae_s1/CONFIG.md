# Checkpoint: `ae_s1`

## Run configuration

- **Variants in this run:** 'ae_s1'
- **This variant:** `ae_s1` · **in_channels:** 12
- **epochs (max):** 40 · **early-stop patience:** 4 · **epochs trained:** 25
- **early stop:** epoch 25 (hit patience)
- **batch_size:** 4 · **lr:** 0.002 · **weight_decay:** 0.0001
- **loss:** mse · **bin-weighted loss:** True
- **augmentation:** False · **scheduler:** cosine
- **model:** HeavyUNet (02_02) · **base_filters:** 32 · **depth:** 4 · **device:** `mps`
- **embed_year / prediction_year:** 2024 / 2025
- **GT resolution:** `_10m` · **100×100** px per 1 km tile
- **Validation:** random holdout (~15% of train+val tiles)

## Data split (tile counts)

- **Train:** 1,713 · **Val:** 367 · **Test:** 360

## Validation (best epoch)

- **Best val MAE:** 0.7661 m (epoch 21)

## Test set (final weights)

- **MAE:** 0.7356 m
- **RMSE:** 1.6901 m
- **R²:** 0.8829
- **MAE_veg (≥2 m):** 2.4950 m
- **ME (bias):** +0.1783 m

## Saved files (this folder)

- `heavy_unet.pt` — weights + metadata
- `CONFIG.md` — this file
- `training_history.csv` — per-epoch train loss, lr, val metrics
- `learning_curves.png` — same plots as the notebook learning-curve section
- `prediction_panel.png` — same 5-panel figure as the notebook prediction section
