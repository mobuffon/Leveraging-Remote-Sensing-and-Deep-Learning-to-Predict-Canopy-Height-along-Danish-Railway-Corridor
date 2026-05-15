# Checkpoint: `swin_multimodal_ae_s1_10m`

## Architecture

- **Model:** SwinMultiModalCanopyModel
- **S2 branch (frozen):** Satlas `Sentinel2_SwinB_SI_MS`, 9 bands (no nir08)
- **Aux branch (trainable):** AE 10 ch + S1 2 ch = 12 ch
- **Input channels:** 21  [S2(9) | AE(10) | S1(2)]
- **GT resolution:** `_10m` · 100×100 px per 1 km tile
- **Pad strategy:** reflect-pad 100→224, crop output

## Run configuration

- **epochs (max):** 40 · **early-stop patience:** 5 · **epochs trained:** 40
- **early stop:** epoch 40 (ran full schedule)
- **batch_size:** 2 · **lr:** 0.001 · **weight_decay:** 0.0001
- **loss:** L1 · **scheduler:** cosine · **device:** `cuda`

## Data split

- **Train:** 4,283 · **Val:** 917 · **Test:** 900

## Validation (best epoch)

- **Best val MAE:** 0.6714 m (epoch 39)

## Test set metrics

- **MAE:** 0.7870 m
- **RMSE:** 1.7400 m
- **ME (bias):** -0.0617 m
- **R²:** 0.8911
- **MAE veg (≥2 m):** 2.3845 m
- **MAE GT >1.5 m:** 2.2793 m
- **MAE GT >2 m:** 2.3845 m

## Saved files

- `best.pt` — weights + metadata
- `config.json` — run settings
- `CONFIG.md` — this file
- `training_history.csv` — per-epoch metrics
- `learning_curves.png` — loss / val MAE curves
