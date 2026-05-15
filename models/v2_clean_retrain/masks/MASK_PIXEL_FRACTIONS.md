# v2 building masks — pixel coverage (from build summaries)

Source: historical build run — `summary_10m.json`, `summary_5m.json`, `summary_2_5m.json` under `masks/build_20260425_*` (6100 tiles, 5200 train+val / 900 test). Canonical artifacts are `v2_building_mask_*.npz` only.  
GT floor for “tall” pool: **1.5 m**.

| Resolution | Pixels: valid (GT ≥ 0, finite) | Pixels: GT ≥ 1.5 m | of **valid**: GT ≥ 1.5 m | of **GT ≥ 1.5 m**: **keep** (non-building) | of **GT ≥ 1.5 m**: **building** (excl. from loss) |
|------------|---------------------------------|--------------------|---------------------------|---------------------------------------------|--------------------------------------------------|
| 10 m | 61,000,000 | 17,335,051 | 28.4% | 99.39% | 0.61% |
| 5 m | 244,000,000 | 64,410,562 | 26.4% | 99.32% | 0.68% |
| 2.5 m | 976,000,000 | 243,933,705 | 25.0% | 99.28% | 0.72% |

**Read rows 4–5:** among pixels where the model is supposed to care about canopy height (GT ≥ 1.5 m), you **retain >99% of pixels** for the loss; only about **0.6–0.7%** of *that pool* is stripped as building. Masking is **not** removing most supervision — it targets a small subset of (usually urban) pixels.

**“% of all valid that is keep”** (rough share of the full raster used in training signal for the tall canopy): 10 m ≈ 28.2%, 5 m ≈ 26.2%, 2.5 m ≈ 24.8% (≈ *gtmin/valid* × 0.994).

*Note: NDVI/“height_ndvi”/combined masks from the test-residuals app are **not** in these NPZ files; those need S2 at eval time. This table is **building vs keep** on GT only, matching the building columns in the canonical `v2_building_mask_*.npz` files.*
