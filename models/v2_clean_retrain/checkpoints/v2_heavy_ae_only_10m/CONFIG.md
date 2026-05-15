# Checkpoint: `ae_only`

## Run configuration

- **Variants in this run:** 'ae_only'
- **This variant:** `ae_only` · **in_channels:** 10
- **epochs (max):** 40 · **early-stop patience:** 5 · **epochs trained:** 7
- **early stop:** epoch 7 (hit patience)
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

- **Best val MAE:** 0.9661 m (epoch 2)

## Test set (final weights)

- **MAE:** 1.0633 m
- **RMSE:** 2.4726 m
- **R²:** 0.7415
- **MAE_veg (≥2 m):** 4.0180 m
- **ME (bias):** -0.5741 m

## Saved files (this folder)

- `heavy_unet.pt` — weights + metadata
- `CONFIG.md` — this file
- `training_history.csv` — per-epoch train loss, lr, val metrics
- `learning_curves.png` — same plots as the notebook learning-curve section
- `prediction_panel.png` — same 5-panel figure as the notebook prediction section
