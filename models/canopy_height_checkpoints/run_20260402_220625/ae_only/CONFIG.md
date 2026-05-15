# Checkpoint: `ae_only`

## Run configuration

- **Variants in this run:** 'ae_only', 's2_only'
- **This variant:** `ae_only` · **in_channels:** 10
- **epochs (max):** 40 · **early-stop patience:** 5 · **epochs trained:** 18
- **early stop:** epoch 18 (hit patience)
- **batch_size:** 8 · **lr:** 0.002 · **weight_decay:** 0.0001
- **loss:** mse · **bin-weighted loss:** True
- **augmentation:** True · **scheduler:** cosine
- **base_filters:** 32 · **depth:** 4 · **device:** `mps`
- **embed_year / prediction_year:** 2024 / 2025
- **GT resolution:** `_10m` · **100×100** px per 1 km tile
- **Validation:** **4-fold** block CV, **fold 1** (index 0)

## Data split (tile counts)

- **Train:** 3,900 · **Val:** 1,300 · **Test:** 900

## Validation (best epoch)

- **Best val MAE:** 0.9293 m (epoch 13)

## Test set (final weights)

- **MAE:** 0.8366 m
- **RMSE:** 1.9009 m
- **R²:** 0.8472
- **MAE_veg (≥2 m):** 2.8004 m
- **ME (bias):** +0.2611 m

## Saved files (this folder)

- `light_unet.pt` — weights + metadata
- `CONFIG.md` — this file
- `training_history.csv` — per-epoch train loss, lr, val metrics
- `learning_curves.png` — same plots as the notebook learning-curve section
- `prediction_panel.png` — same 5-panel figure as the notebook prediction section
