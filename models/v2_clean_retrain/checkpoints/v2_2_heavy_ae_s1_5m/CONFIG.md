# Checkpoint: `ae_s1`

## Run configuration

- **Variants in this run:** 'ae_s1'
- **This variant:** `ae_s1` · **in_channels:** 12
- **epochs (max):** 40 · **early-stop patience:** 10 · **epochs trained:** 40
- **early stop:** epoch 40 (ran full schedule)
- **batch_size:** 8 · **lr:** 0.0005 · **weight_decay:** 0.0001
- **loss:** mse · **bin-weighted loss:** True
- **aux losses:** gradient=False (λ=0.0) · bias=False (λ=0.0)
- **LR schedule:** cosine · min_lr=0.01×lr
- **augmentation:** False
- **model:** HeavyUNet · **base_filters:** 32 · **depth:** 4 · **dropout:** 0.0 · **device:** `mps`
- **embed_year / prediction_year:** 2024 / 2025
- **GT resolution:** `_5m` · **200×200** px per 1 km tile
- **S1 inventory:** single-day (`vv` / `vh`)
- **Validation:** random holdout (~15% of train+val tiles)

## Data split (tile counts)

- **Train:** 4,283 · **Val:** 917 · **Test:** 900

## Validation (best epoch)

- **Early-stop metric:** validation **loss** (masked; training objective)
- **Best val loss:** 3.2740 (epoch 31)
- **Val MAE at that epoch:** 0.9180 m

## Test set (final weights)

- **MAE:** 1.0343 m
- **RMSE:** 2.4923 m
- **R²:** 0.7545
- **MAE_veg (≥2 m):** 3.6452 m
- **ME (bias):** +0.5889 m

## Saved files (this folder)

- `heavy_unet.pt` — weights + metadata
- `CONFIG.md` — this file
- `training_history.csv` — per-epoch train loss, lr, val metrics
- `learning_curves.png` — same plots as the notebook learning-curve section
- `prediction_panel.png` — same 5-panel figure as the notebook prediction section
