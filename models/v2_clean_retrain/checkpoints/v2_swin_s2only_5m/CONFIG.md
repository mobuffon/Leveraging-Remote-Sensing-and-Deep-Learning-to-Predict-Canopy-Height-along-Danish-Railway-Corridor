# Checkpoint: Swin multimodal — `v2_swin_s2only_5m`

## Architecture
- **Model:** SwinMultiModalCanopyModel (frozen Satlas Swin-B + trainable aux + decoder)
- **Variant / aux_sel:** `s2_only`
- **n_s2:** 9  **n_aux:** 0  **n_in:** 9
- **GT resolution:** `_5m`

## Training
- **epochs:** 40  **stopped:** 6  **patience:** 5
- **batch_size:** 2  **lr:** 0.001  **wd:** 0.0001
- **loss:** L1  **scheduler:** cosine  **grad_clip:** 1.0
- **device:** `cuda`  **amp:** True
- **seed:** 0  **embed_year:** 2024
- **v2:** True  **building_mask:** N/A (mosaic pipeline; GT not NaN-masked)

## Data split
- train blocks: 42  val blocks: 9  test blocks: 10
- train tiles: 664  val tiles: 144  test tiles: 160

## Test metrics
- **MAE (all GT≥0):** 3.1197 m
- **MAE (GT≥1.5m):** 9.0993 m
- **RMSE:** 6.2195 m
- **R²:** -0.3362
- **ME (bias):** -9.0993 m
- **MAE_veg (≥2m):** 9.5181 m
