# Checkpoint: `ae_s1`

## Run configuration

- **Variants in this run:** 'ae_s1'
- **This variant:** `ae_s1` · **in_channels:** 18
- **epochs (max):** 40 · **early-stop patience:** 5 · **epochs trained:** 34
- **early stop:** epoch 34 (hit patience)
- **batch_size:** 8 · **lr:** 0.002 · **weight_decay:** 0.0001
- **loss:** huber · **bin-weighted loss:** True
- **aux losses:** gradient=False (λ=0.0) · bias=False (λ=0.0)
- **LR schedule:** cosine · min_lr=0.01×lr
- **augmentation:** False
- **model:** HeavyUNet · **base_filters:** 32 · **depth:** 4 · **dropout:** 0.0 · **device:** `cuda`
- **embed_year / prediction_year:** 2024 / 2025
- **GT resolution:** `_10m` · **100×100** px per 1 km tile
- **S1 inventory:** multi-day · **stacked d1–d4** (8 ch: `vv_d*` / `vh_d*` per date)
- **Validation:** random holdout (~15% of train+val tiles)

## Data split (tile counts)

- **Train:** 4,283 · **Val:** 917 · **Test:** 900

## Validation (best epoch)

- **Best val MAE:** 0.7124 m (epoch 29)

## Test set (final weights)

- **MAE:** 0.8271 m
- **RMSE:** 2.0525 m
- **R²:** 0.8219
- **MAE_veg (≥2 m):** 3.1030 m
- **ME (bias):** +0.2727 m

## Saved files (this folder)

- `heavy_unet.pt` — weights + metadata
- `CONFIG.md` — this file
- `training_history.csv` — per-epoch train loss, lr, val metrics
- `learning_curves.png` — same plots as the notebook learning-curve section
- `prediction_panel.png` — same 5-panel figure as the notebook prediction section
