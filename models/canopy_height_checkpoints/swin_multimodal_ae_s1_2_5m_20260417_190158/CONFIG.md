# Checkpoint: `swin_multimodal_ae_s1_2_5m`

## Architecture

- **Model:** SwinMultiModalCanopyModel
- **S2 branch (frozen):** Satlas `Sentinel2_SwinB_SI_MS`, 9 bands (no nir08)
- **Aux branch (trainable):** AE 10 ch + S1 2 ch = 12 ch
- **Input channels:** 21  [S2(9) | AE(10) | S1(2)]
- **GT resolution:** `_2_5m` · 400×400 px per 1 km tile
- **Pad strategy:** reflect-pad 400→448, crop output

## Run configuration

- **epochs (max):** 40 · **early-stop patience:** 5 · **epochs trained:** 28
- **early stop:** epoch 28 (hit patience)
- **batch_size:** 2 · **lr:** 0.001 · **weight_decay:** 0.0001
- **loss:** L1 · **scheduler:** cosine · **device:** `cuda`

## Data split

- **Train:** 4,283 · **Val:** 917 · **Test:** 900

## Validation (best epoch)

- **Best val MAE:** 0.8236 m (epoch 23)

## Test set metrics

- **MAE:** 0.9127 m
- **RMSE:** 2.2114 m
- **ME (bias):** -0.0545 m
- **R²:** 0.8447
- **MAE veg (≥2 m):** 3.0656 m
- **MAE GT >1.5 m:** 3.0142 m
- **MAE GT >2 m:** 3.0656 m

## Saved files

- `best.pt` — weights + metadata
- `config.json` — run settings
- `CONFIG.md` — this file
- `training_history.csv` — per-epoch metrics
- `learning_curves.png` — loss / val MAE curves
