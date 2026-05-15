# Checkpoint: `ae_s1`

## Run configuration

- **Variants in this run:** 'ae_s1'
- **This variant:** `ae_s1` · **in_channels:** 12
- **epochs (max):** 40 · **early-stop patience:** 10 · **epochs trained:** 15
- **early stop:** epoch 15 (hit patience)
- **batch_size:** 8 · **lr:** 0.0005 · **weight_decay:** 0.0001
- **loss:** mse · **bin-weighted loss:** True
- **aux losses:** gradient=False (λ=0.0) · bias=False (λ=0.0)
- **LR schedule:** cosine · min_lr=0.01×lr
- **augmentation:** False
- **model:** LightUNet · **base_filters:** 32 · **depth:** 4 · **dropout:** 0.0 · **device:** `mps`
- **embed_year / prediction_year:** 2024 / 2025
- **GT resolution:** `_10m` · **100×100** px per 1 km tile
- **S1 inventory:** single-day (`vv` / `vh`)
- **Validation:** random holdout (~15% of train+val tiles)

## Data split (tile counts)

- **Train:** 4,283 · **Val:** 917 · **Test:** 900

## Validation (best epoch)

- **Early-stop metric:** validation **loss** (masked; training objective)
- **Best val loss:** 2.4162 (epoch 5)
- **Val MAE at that epoch:** 0.7664 m

## Test set (final weights)

- **MAE:** 0.8142 m
- **RMSE:** 1.9134 m
- **R²:** 0.8452
- **MAE_veg (≥2 m):** 2.8514 m
- **ME (bias):** +0.3429 m

## Saved files (this folder)

- `light_unet.pt` — weights + metadata
- `CONFIG.md` — this file
- `training_history.csv` — per-epoch train loss, lr, val metrics
- `learning_curves.png` — same plots as the notebook learning-curve section
- `prediction_panel.png` — same 5-panel figure as the notebook prediction section
