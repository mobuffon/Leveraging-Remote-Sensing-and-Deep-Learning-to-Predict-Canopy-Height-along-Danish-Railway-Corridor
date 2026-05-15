# Risk Evaluation Output

**What this folder is:** GT-vs-predicted Stormfald risk-scoring evaluations. Each model's predicted canopy heights are pushed through the full Stormfald chain (Phases 1+2+3) alongside the LiDAR ground-truth heights, and the disagreement is measured per-(model, resolution).

**Layout (post 2026-05-10 multi-line refactor):**

```
app/risk_eval/
├── README.md                          ← this file
├── vendsysselbanen/                   per-line eval, Vendsysselbanen
├── oestjyske_laengdebane/             per-line eval, Østjyske Længdebane
├── _combined/                         cross-line eval — both lines unioned
└── _legacy_pre_260510/                pre-refactor outputs, kept for reference
```

Each per-line folder (and `_combined/`) contains:

| File / folder | What it is |
|---|---|
| `leaderboard.parquet` / `leaderboard.csv` | One row per `(model, resolution)` with all tier-A through tier-G metrics. Start here. |
| `<model_id>/<res>m/report.md` | Human-readable dump of every metric for that model/resolution. |
| `<model_id>/<res>m/figs/` | Diagnostic figures (calibration, scatter, residuals, etc.). |
| `<model_id>/<res>m/tables/` | Confusion matrices + per-stratum breakdowns. |
| `<model_id>/<res>m/per_cell.parquet` | Per-cell GT vs predicted values — used for pairwise model comparisons (tier H3). |
| `multi_model/` | Cross-model comparisons (Pareto fronts, pairwise κ matrices). Only populated when ≥ 2 models share a resolution. |

`_combined/` additionally has a `summary.md` — a one-page headline-metrics table for the thesis discussion (model × resolution × κ / RMSE).

## How to (re)generate

After per-line corridor grids and per-(model, resolution) prediction parquets exist:

```bash
python -m src.corridor.risk_eval --line-name "Vendsysselbanen"          # → vendsysselbanen/
python -m src.corridor.risk_eval --line-name "Østjyske Længdebane"      # → oestjyske_laengdebane/
python -m src.corridor.risk_eval_combined                                # → _combined/
```

~10–15 min per pipeline (6 models × native resolutions); 30–45 min total.

Implementation: `src/corridor/risk_eval.py` (per-line); `src/corridor/risk_eval_combined.py` (cross-line, unions corridor cells from every line in `DEFAULT_LINES`).

## Pre-refactor outputs

`_legacy_pre_260510/` contains the single-line outputs that lived directly at `app/risk_eval/` before 2026-05-10. Layout was: `leaderboard.parquet` + `<model_id>/<res>m/...` directly at the top level. Same metric tiers as the new layout — just no line scoping. The original README and a `RESULTS_260507.md` write-up are preserved inside.

Numbers in `_legacy_pre_260510/` are pre-dbh-refit (allometric `(0.9329, 1.0327)` instead of the post-refit `(0.5278, 1.2677)`), so the metrics differ from the new per-line runs even on Vendsysselbanen alone. See `app/STORMFALD_V2_OUTCOME_260510.md` for the full pre-vs-post comparison.
