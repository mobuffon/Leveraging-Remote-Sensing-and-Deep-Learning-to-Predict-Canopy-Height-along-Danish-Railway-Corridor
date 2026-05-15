# Checkpoint: `ae_only`

## Run configuration

- **Variants in this run:** 'ae_only'
- **This variant:** `ae_only` · **in_channels:** 10
- **epochs (max):** 40 · **early-stop patience:** 5 · **epochs trained:** 31
- **early stop:** epoch 31 (hit patience)
- **batch_size:** 8 · **lr:** 0.002 · **weight_decay:** 0.0001
- **loss:** mse · **bin-weighted loss:** True
- **augmentation:** False · **scheduler:** cosine
- **model:** LightUNet · **base_filters:** 32 · **depth:** 4 · **device:** `mps`
- **embed_year / prediction_year:** 2024 / 2025
- **GT resolution:** `_5m` · **200×200** px per 1 km tile
- **Validation:** random holdout (~15% of train+val tiles)

## Data split (tile counts)

- **Train:** 4,283 · **Val:** 917 · **Test:** 900

## Validation (best epoch)

- **Best val MAE:** 0.9475 m (epoch 26)

## Test set (final weights)

- **MAE:** 1.0736 m
- **RMSE:** 2.5524 m
- **R²:** 0.7425
- **MAE_veg (≥2 m):** 3.7795 m
- **ME (bias):** +0.6079 m

## Saved files (this folder)

- `light_unet.pt` — weights + metadata
- `CONFIG.md` — this file
- `training_history.csv` — per-epoch train loss, lr, val metrics
- `learning_curves.png` — same plots as the notebook learning-curve section
- `prediction_panel.png` — same 5-panel figure as the notebook prediction section
