# Checkpoint: `ae_s1_s2`

## Run configuration

- **Variants in this run:** 'ae_s1_s2'
- **This variant:** `ae_s1_s2` · **in_channels:** 22
- **epochs (max):** 40 · **early-stop patience:** 5 · **epochs trained:** 10
- **early stop:** epoch 10 (hit patience)
- **batch_size:** 8 · **lr:** 0.002 · **weight_decay:** 0.0001
- **loss:** mse · **bin-weighted loss:** True
- **aux losses:** gradient=False (λ=0.0) · bias=False (λ=0.0)
- **LR schedule:** cosine · min_lr=0.01×lr
- **augmentation:** False
- **model:** HeavyUNet · **base_filters:** 32 · **depth:** 4 · **dropout:** 0.0 · **device:** `cuda`
- **embed_year / prediction_year:** 2024 / 2025
- **GT resolution:** `_10m` · **100×100** px per 1 km tile
- **S1 inventory:** single-day (`vv` / `vh`)
- **Validation:** random holdout (~15% of train+val tiles)

## Data split (tile counts)

- **Train:** 4,283 · **Val:** 917 · **Test:** 900

## Validation (best epoch)

- **Best val MAE:** 0.7200 m (epoch 5)

## Test set (final weights)

- **MAE:** 0.9261 m
- **RMSE:** 2.2732 m
- **R²:** 0.7815
- **MAE_veg (≥2 m):** 3.5044 m
- **ME (bias):** +0.4310 m

## Saved files (this folder)

- `heavy_unet.pt` — weights + metadata
- `CONFIG.md` — this file
- `training_history.csv` — per-epoch train loss, lr, val metrics
- `learning_curves.png` — same plots as the notebook learning-curve section
- `prediction_panel.png` — same 5-panel figure as the notebook prediction section
