# Analysis 37 — Native vs upsampled disclaimer (input-side note)

The corridor pipeline produces parquets at three nested resolutions:

| Resolution | What is native vs upsampled |
|------------|------------------------------|
| **10 m**   | Native — matches the v2 canopy-height ML model's training grid (Sentinel-1/2 input). |
| **5 m**    | Upsampled — heights are propagated from the 10 m grid; Stormfald is then recomputed at sub-pixel resolution against the propagated heights. |
| **2.5 m**  | Upsampled — same path as 5 m. |

What is propagated vs sub-pixel-resolved at the finer grids (empirical, from
Analysis 36):

- **GT height (LiDAR):** has *real* sub-pixel variation. The 2.5 m grid is
  aggregated from the 2.5 m DHM point cloud, so the intra-10 m-parent std of
  `height` is non-zero (median ≈ 0.2 m across both lines; tail to several
  metres in canopy-edge cells). The GT layer therefore carries genuine
  sub-pixel signal.
- **Predicted height:** *broadcast from the parent 10 m cell* — the intra-10 m
  std of `height_predicted` is exactly 0 m for every parent cell. Section 10
  Analysis 36 confirms this empirically. The 5 m and 2.5 m predicted layers
  are not bilinearly interpolated; they replicate the 10 m model output
  across all sub-cells.
- **Soil class, drainage, Weibull A/k:** propagated as "first" within each
  parent 10 m cell — the same value is repeated across the 4 (5 m) or 16
  (2.5 m) sub-cells.
- **Stormfald risk fields (uh_break, uh_over, T_break, T_turn, stormfald_risk,
  stormfald_class):** *recomputed at sub-pixel resolution* against the
  per-sub-cell height. When the dashboard's "Ground truth" toggle is active,
  Stormfald scores acquire genuine sub-pixel detail from the GT height
  variation. Under the "Model predicted" toggle the predicted height is
  constant within a 10 m parent, so the sub-pixel risk scores end up nearly
  constant within that parent as well — variation comes only from sub-cell-
  specific geometric `dist_to_track_m` (which is computed in continuous space).
- **Building-mask and OSM corridor geometry:** sub-pixel-faithful because they
  are computed in continuous space.

Implication for the thesis:

- Citing predicted height *resolution* as 5 m or 2.5 m is misleading without
  this disclaimer; the model's resolving power is the 10 m grid. The finer
  grids increase the *spatial density* of risk scoring but do not introduce
  new height information beyond what the 10 m model resolved.
- Analyses that depend on intra-10 m height variability (e.g. micro-edge
  effects within a 10 m cell) should be reported with the caveat that the
  finer-grid variation is bilinear-stencil-bounded.

Tracked as B2 in `SUMMARY_260510.md` §11.2.
