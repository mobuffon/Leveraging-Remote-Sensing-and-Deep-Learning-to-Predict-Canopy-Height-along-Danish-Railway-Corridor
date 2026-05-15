# Checkpoint: `s2_only`

## Run configuration

- **Variants in this run:** 's2_only'
- **This variant:** `s2_only` · **in_channels:** 10
- **epochs (max):** 40 · **early-stop patience:** 5 · **epochs trained:** 13
- **early stop:** epoch 13 (hit patience)
- **batch_size:** 8 · **lr:** 0.002 · **weight_decay:** 0.0001
- **loss:** mae · **bin-weighted loss:** True
- **aux losses:** gradient=False (λ=0.1) · bias=False (λ=0.1)
- **LR schedule:** cosine · min_lr=0.01×lr
- **augmentation:** False
- **model:** HeavyUNet (02_02) · **base_filters:** 32 · **depth:** 4 · **dropout:** 0.0 · **device:** `mps`
- **embed_year / prediction_year:** 2024 / 2025
- **GT resolution:** `_10m` · **100×100** px per 1 km tile
- **S1 inventory:** single-day (`vv` / `vh`)
- **Validation:** random holdout (~15% of train+val tiles)

## Data split (tile counts)

- **Train:** 4,283 · **Val:** 917 · **Test:** 900

## Validation (best epoch)

- **Best val MAE:** 1.0767 m (epoch 8)

## Test set (final weights)

- **MAE:** 1.5701 m
- **RMSE:** 3.5615 m
- **R²:** 0.4636
- **MAE_veg (≥2 m):** 5.1921 m
- **ME (bias):** +1.0230 m

## Saved files (this folder)

- `heavy_unet.pt` — weights + metadata
- `CONFIG.md` — this file
- `training_history.csv` — per-epoch train loss, lr, val metrics
- `learning_curves.png` — same plots as the notebook learning-curve section
- `prediction_panel.png` — same 5-panel figure as the notebook prediction section
