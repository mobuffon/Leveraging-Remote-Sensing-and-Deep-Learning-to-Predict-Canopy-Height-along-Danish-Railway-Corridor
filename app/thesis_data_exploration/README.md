# Thesis — Data exploration (Stormfald input side)

Concrete outputs for every analysis listed in
`app/THESIS_DATA_EXPLORATION_STORMFALD_260510.md`. All 37 analyses are
implemented as small standalone scripts that read existing parquets / rasters
under `app/data/` and `app/predictions/`; nothing requires re-running the
corridor pipeline.

**Build date:** 2026-05-11

---

## How to reproduce

From the repo root, with the `canopy-height` conda env active:

```bash
./app/thesis_data_exploration/run_all.sh
```

Or run sections individually:

```bash
python app/thesis_data_exploration/scripts/section1_canopy_height.py
python app/thesis_data_exploration/scripts/section2_distance.py
# … etc
```

Outputs land under `figures/` (PNG) and `tables/` (CSV + a few MD notes).

---

## Output inventory (one row per analysis number)

| #  | Section                                | Output(s)                                                                                                              |
|----|----------------------------------------|------------------------------------------------------------------------------------------------------------------------|
| 1  | Canopy height — histograms             | `figures/a01_height_histogram_per_line.png`                                                                            |
| 2  | Canopy height — Branch-2 share         | `figures/a02_branch2_share.png`, `tables/a02_branch2_share.csv`                                                        |
| 3  | Canopy height — tall-tree tail         | `figures/a03_tall_trees_dist.png`, `tables/a03_tall_trees_count.csv`, `tables/a03_tall_trees_top_tiles.csv`            |
| 4  | Canopy height — building-mask audit    | `figures/a04_building_mask_audit.png`, `tables/a04_building_mask_audit.csv`                                            |
| 5  | Canopy height — Østjyske gap-fill      | `figures/a05_gap_fill_height_dist.png`, `tables/a05_gap_fill_summary.csv`                                              |
| 6  | Distance — dist_to_track histograms    | `figures/a06_dist_to_track_histogram.png`                                                                              |
| 7  | Distance — reach buckets               | `figures/a07_reach_buckets.png`, `tables/a07_reach_buckets.csv`                                                        |
| 8  | Distance — h vs dist scatter           | `figures/a08_h_vs_dist_scatter.png`                                                                                    |
| 9  | Distance — OSM topology audit          | `tables/a09_osm_topology_audit.csv`                                                                                    |
| 10 | Wind — Weibull A / k histograms        | `figures/a10_weibull_A_k_histograms.png`                                                                               |
| 11 | Wind — A_h vs canopy height            | `figures/a11_A_h_vs_height.png`                                                                                        |
| 12 | Wind — projection path 25 m vs 50 m    | `figures/a12_projection_path_comparison.png`, `tables/a12_projection_path_comparison.csv`                              |
| 13 | Wind — spatial k map                   | `figures/a13_k_spatial_map.png`, `tables/a13_k_summary_by_line.csv`                                                    |
| 14 | Wind — γ roughness sensitivity         | `figures/a14_roughness_gamma_sensitivity.png`, `tables/a14_roughness_gamma_sensitivity.csv`                            |
| 15 | Wind — source comparison table         | `tables/a15_wind_source_comparison.csv`                                                                                |
| 16 | Soil — composition per line            | `figures/a16_soil_composition_per_line.png`, `tables/a16_soil_composition_per_line.csv`                                |
| 17 | Soil — GEUS crosswalk audit            | `tables/a17_geus_crosswalk_audit.csv`, `tables/a17_geus_crosswalk_summary.csv`                                         |
| 18 | Soil — compound-code handling          | `tables/a18_compound_code_diffs.csv`, `tables/a18_compound_code_summary.csv`                                           |
| 19 | Soil — absent classes (2, 4, 7, 8)     | `tables/a19_absent_classes_audit.csv`                                                                                  |
| 20 | Soil — soil × height contingency       | `figures/a20_soil_x_height.png`, `tables/a20_soil_x_height_stats.csv`                                                  |
| 21 | Drainage — C_reg sensitivity           | `figures/a21_creg_drainage_sensitivity.png`, `tables/a21_creg_drainage_sensitivity.csv`, `tables/a21_creg_drainage_weighted_corridor.csv` |
| 22 | Drainage — proxy options table         | `tables/a22_drainage_proxy_options.csv`                                                                                |
| 23 | Allometry — Table 3.1 fit residuals    | `figures/a23_table_31_fit_residuals.png`, `tables/a23_table_31_residuals.csv`                                          |
| 24 | Allometry — per-cell dbh uncertainty   | `figures/a24_per_cell_dbh_uncertainty.png`, `tables/a24_per_cell_dbh_uncertainty.csv`                                  |
| 25 | Allometry — single-species note        | `tables/a25_single_species_constraint.md`                                                                              |
| 26 | Reference — Table 4.1 stands plot      | `figures/a26_table_41_stands.png`, `tables/a26_table_41_stands.csv`                                                    |
| 27 | Reference — stand-count footnote       | `tables/a27_stand_count_footnote.md`                                                                                   |
| 28 | Reference — storm history table        | `tables/a28_storm_history.csv`                                                                                         |
| 29 | ML — GT vs predicted scatter (6 panel) | `figures/a29_gt_vs_pred_scatter.png`                                                                                   |
| 30 | ML — residual stats by GT band         | `tables/a30_residual_stats_by_band.csv`                                                                                |
| 31 | ML — branch-flip audit                 | `tables/a31_branch_flip_audit.csv`, `tables/a31_branch_flip_soil.csv`                                                  |
| 32 | ML — 10 m model disagreement zones     | `figures/a32_model_disagreement_zones.png`, `tables/a32_model_disagreement_summary.csv`                                |
| 33 | Per-corridor — input cards             | `figures/a33_side_by_side_inputs.png`, `tables/a33_side_by_side_input_cards.csv`                                       |
| 34 | Per-corridor — land-cover scaffold     | `tables/a34_land_cover_scaffold.md`                                                                                    |
| 35 | Resolution — cell-count multiplier     | `tables/a35_cell_count_multiplier.csv`                                                                                 |
| 36 | Resolution — sub-pixel height jitter   | `figures/a36_subpixel_jitter.png`, `tables/a36_subpixel_jitter.csv`                                                    |
| 37 | Resolution — native-vs-upsampled note  | `tables/a37_native_vs_upsampled.md`                                                                                    |

---

## Suggested figure / table inventory (per the source doc)

Tight 6-figure + 4-table set that the exploration doc calls out at the end.

**Figures (6 candidates):**
1. `a01_height_histogram_per_line.png` — height histogram per line with the 15 m split.
2. `a06_dist_to_track_histogram.png` and `a07_reach_buckets.png` — `dist_to_track_m` distribution + reach-buckets.
3. `a10_weibull_A_k_histograms.png` — GWA3 `k` histogram overlaid with Mikkelsen calibration.
4. `a16_soil_composition_per_line.png` — soil-class composition per line.
5. `a29_gt_vs_pred_scatter.png` — GT-vs-predicted scatter for the headline model (six panels — extract one for the main figure).
6. `a23_table_31_fit_residuals.png` — Mikkelsen Table 3.1 fit-residual plot.

**Tables (4 candidates):**
1. `a17_geus_crosswalk_audit.csv` — GEUS-crosswalk audit.
2. `a19_absent_classes_audit.csv` — Mikkelsen soil-class absence audit.
3. `a15_wind_source_comparison.csv` — wind-source comparison.
4. `a30_residual_stats_by_band.csv` — per-model residual statistics.

---

## Selected headline numbers (extracted from the tables)

These are some of the more thesis-quotable input-side observations the
analyses surface; the underlying CSVs have the full breakdown.

- **Branch-2 share** (Analysis 2): Vendsysselbanen 1.10 % at 10 m / 0.86 % at 2.5 m; Østjyske Længdebane 3.23 % / 2.77 %. Both lines have a tiny modelled-regime tail.
- **Reach buckets** (Analysis 7): roughly half of all Branch-2 cells on both lines sit in `h / dist ∈ [0.2, 0.4)`; only 12 % (Vendsysselbanen) / 6 % (Østjyske) sit at `h / dist ≥ 1.0` (i.e. "tree can geometrically reach the track").
- **GWA3 k median** (Analysis 13): 2.448 (Vendsysselbanen) / 2.431 (Østjyske) — confirms the SUMMARY §2 "GWA3 N-Jutland modal k ≈ 2.45" claim, well above Mikkelsen's calibration k ≈ 1.85.
- **γ sensitivity** (Analysis 14): switching γ = 0.20 → γ = 0.30 (Class 2 → Class 3 roughness) drops A_h by ≈ 0.5 m/s on average across Branch-2 cells.
- **Compound-code audit** (Analysis 18): 110 cells in the corridor use compound GEUS codes; in **0** of them would the second component map to a different Mikkelsen class. The first-component simplification is benign for this corridor.
- **Drainage sensitivity** (Analysis 21): the corridor-weighted `C_reg` drop from average → poor drainage is on the order of 22–24 % across both lines.
- **dbh fit residuals** (Analysis 23): post-refit `(0.5278, 1.2677)` reproduces Mikkelsen's 15 measured H/D pairs with mean |err| = 3.32 % and max |err| = 7.69 % (signed mean +0.08 %).
- **Branch-flip audit** (Analysis 31): the 10 m `v2_heavy_ae_s1_10m` model under-predicts in the Branch-2 band — only ~30 % of true Branch-2 cells get classified Branch-2 by the model, and a smaller set flips the other way.
- **Model disagreement** (Analysis 32): the three 10 m models disagree by > 3 m on 12.6 % of corridor cells; 2,017 of those have GT h ≥ 15 m, i.e. real Branch-2 cells where the prediction reliability is poorest.
- **Cell-count multiplier** (Analysis 35): both lines hit the exact 1× / 4× / 16× ratios across 10 / 5 / 2.5 m — confirms space-filling grid.
- **Sub-pixel jitter** (Analysis 36): LiDAR GT carries real sub-pixel variation (intra-10m parent std median ≈ 0.2 m); `height_predicted` is 0 m (broadcast from the parent 10 m cell). This corrects the SUMMARY §11 B2 phrasing about "5 m / 2.5 m upsampled, sub-pixel re-run mitigates" — the *risk recomputation* is sub-pixel, but the *predicted height* itself has no sub-pixel resolving power.

---

## Caveats

- **Section 4 a17 crosswalk-summary "n_excluded_code_hits"** counts Branch-2
  cells whose primary code is in `EXCLUDED_GEUS_CODES` (water, town, pit). The
  `n_branch2_cells_no_geus_polygon` column tracks Branch-2 cells where the
  spatial join returned NaN (point outside any polygon, e.g. coastal nodata).
  Both are 0 in this corridor.
- **Section 8 (analyses 29–32)** combines per-line GT grids and joins on
  `(cell_x, cell_y)`. The combined corridor has 140 k cells at 10 m, 562 k at
  5 m, 2.25 M at 2.5 m — predictions cover all of them by construction
  (consolidated by `risk_eval_consolidate.py`).
- **Section 9 a34 (land cover)** is left as a scaffold per the source doc —
  the Copernicus CLC zonal-statistics analysis is not currently in the
  pipeline and would require a separate fetch + raster intersection step.
- **Section 7 a28 storm history** transcribes the Mikkelsen Table 5.1 event
  list; the qualitative severity column draws on Cappelen 2002 (DMI 02-08) for
  the December 1999 entry only. The remaining qualitative descriptors are
  conservative paraphrases — verify against Mikkelsen Table 5.1 directly
  before quoting.
- All figures save at 140 DPI by default. Re-render at higher DPI for print
  via the `savefig.dpi` rcParam in `_common.py`.
