# SwinMultiModal training — handoff notes

## Status (2026-04-17)

| Resolution | Script | Status | S3 checkpoint |
|------------|--------|--------|---------------|
| 10 m | `run_swin_multimodal_10m.py` | ✅ Done | `s3://canopy-height-dat/models/swin_multimodal_ae_s1_10m_20260416_212959/` |
| 5 m  | `run_swin_multimodal_5m.py`  | ✅ Done | `s3://canopy-height-dat/models/swin_multimodal_ae_s1_5m_20260416_203348/` |
| 2.5 m | `run_swin_multimodal_2_5m.py` | ✅ Done | `s3://canopy-height-dat/models/swin_multimodal_ae_s1_2_5m_20260417_190158/` |

2.5 m run (2026-04-17): early stop epoch 28; local copy `data/models/swin_multimodal_ae_s1_2_5m/`. **Deps:** Swin scripts need `satlaspretrain_models` — `pip install satlaspretrain-models --no-deps` if missing (see `environment.yml`).

## Final test metrics

| Resolution | MAE | RMSE | R² | MAE >1.5 m | MAE >2 m | Bias |
|------------|----:|-----:|---:|-----------:|---------:|-----:|
| 10 m | 0.787 m | 1.740 m | 0.891 | 2.28 m | 2.38 m | −0.06 m |
| 5 m  | 0.786 m | 1.839 m | 0.887 | 2.54 m | 2.61 m | −0.05 m |
| 2.5 m | 0.913 m | 2.211 m | 0.845 | 3.01 m | 3.07 m | −0.05 m |

## How to run 2.5 m

**Important:** the 2.5 m job loads ~47 GB of tiles. It must run **alone** — no other
swin jobs in parallel, and ideally on a freshly started machine with no other heavy
processes. On a **~62 GB RAM** host it OOMs if anything else is competing; a **1 TB**
machine has headroom, but keep the habit of not parallelising heavy jobs.

```bash
cd /workspace/canopy-height-v2
# Use project Python with satlaspretrain-models installed (see Status note).
/venv/main/bin/python scripts/run_swin_multimodal_2_5m.py 2>&1 | tee /tmp/swin_2_5m.log
```

### Upload checkpoint to S3 (repeat after retraining)

```bash
cd /workspace/canopy-height-v2
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
aws s3 sync \
    data/models/swin_multimodal_ae_s1_2_5m/ \
    s3://canopy-height-dat/models/swin_multimodal_ae_s1_2_5m_${TIMESTAMP}/ \
    --no-progress
```

## Architecture summary

- **Model:** `SwinMultiModalCanopyModel` (`models/canopy_height_modal_compare/swin_multimodal.py`)
- **S2 branch (frozen):** Satlas `Sentinel2_SwinB_SI_MS`, 9 bands (drops nir08)
- **Aux branch (trainable):** AE 10 ch + S1 2 ch = 12 ch
- **Input:** `[S2(9) | AE(10) | S1(2)]` = 21 channels
- **Padding:** reflect-pad to nearest multiple of 224 before Swin, crop output back
  - 10 m tiles (100×100) → pad to 224, zero-pad mode (reflect would exceed input size)
  - 5 m tiles (200×200) → pad to 224, reflect mode
  - 2.5 m tiles (400×400) → pad to 448, reflect mode
- **Training:** 40 epochs max, early-stop patience 5, L1 loss, AdamW, cosine LR
- **Data:** 61 blocks, 15% held out as test (same split across all resolutions, seed=42)

## Run scripts

| Script | GT suffix | Pad size | Tile size | Workers |
|--------|-----------|----------|-----------|---------|
| `run_swin_multimodal_10m.py` | `10m` | 224 | 100×100 | 2 |
| `run_swin_multimodal_5m.py` | `5m` | 224 | 200×200 | 0 |
| `run_swin_multimodal_2_5m.py` | `2_5m` | 448 | 400×400 | 0 |
