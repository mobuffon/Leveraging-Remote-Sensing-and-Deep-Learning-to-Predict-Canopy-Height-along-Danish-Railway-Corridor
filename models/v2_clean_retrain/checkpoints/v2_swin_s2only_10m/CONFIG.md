# Checkpoint: Swin multimodal — `v2_swin_s2only_10m`

## Architecture
- **Model:** SwinMultiModalCanopyModel (frozen Satlas Swin-B + trainable aux + decoder)
- **Variant / aux_sel:** `s2_only`
- **n_s2:** 9  **n_aux:** 0  **n_in:** 9
- **GT resolution:** `_10m`

## Training
- **epochs:** 40  **stopped:** 26  **patience:** 5
- **batch_size:** 2  **lr:** 0.001  **wd:** 0.0001
- **loss:** L1  **scheduler:** cosine  **grad_clip:** 1.0
- **seed:** 0  **embed_year:** 2024
- **v2:** True  **building_mask:** N/A (mosaic pipeline; GT not NaN-masked)

## Test metrics
- **MAE (all GT≥0):** 1.3626 m
- **MAE (GT≥1.5m):** 3.2179 m
- **RMSE:** 2.6711 m
- **R²:** 0.7319
- **ME (bias):** -1.6053 m
- **MAE_veg (≥2m):** 3.3443 m

## Note
- Artifacts after `swin.pt` were repaired after a `KeyError: val_MAE_veg` in `save_training_history_csv`.
- Per-epoch `val_R2` / `val_MAE_veg` in `training_history.csv` are NaN (not logged per epoch).
