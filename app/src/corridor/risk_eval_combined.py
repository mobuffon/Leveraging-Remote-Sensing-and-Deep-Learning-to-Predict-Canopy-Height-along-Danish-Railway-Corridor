"""Risk-eval pipeline run over the **union of all configured lines**.

Builds a synthetic "_combined" corridor grid by concatenating the per-line
``corridor_grid_<res>.parquet`` files in ``app/data/corridor/<slug>/`` and
runs the existing ``risk_eval.run_for_resolution`` against it for every
(model, resolution) pair.

Outputs go to ``app/risk_eval/_combined/``:

    leaderboard.parquet           — one row per (model, resolution)
    leaderboard.csv
    <model>/<res>m/report.md      — full per-tier metrics
    <model>/<res>m/figs/, tables/ — figures + intermediate tables
    <model>/<res>m/per_cell.parquet
    multi_model/                  — H2/H3/H4 cross-model artefacts
    summary.md                    — one-page comparison vs per-line leaderboards

Why this exists
---------------
Per-line risk-eval (``risk_eval.run_all``) reports each line's leaderboard
in isolation.  For the thesis discussion we want a single leaderboard
covering the full Frederikshavn–Aalborg–Hobro corridor — that's what this
module produces.  Models are ranked on the union of cells, so a model that
does well on Vendsysselbanen but badly on Østjyske gets a fair, weighted
score.

Usage
-----
::

    python -u -m src.corridor.risk_eval_combined                                # all configured lines, all auto-discovered models
    python -u -m src.corridor.risk_eval_combined --line-name Vendsysselbanen \\
                                                  --line-name "Østjyske Længdebane"
    python -u -m src.corridor.risk_eval_combined --model-id v2_heavy_ae_s1_10m
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

from .config import corridor_paths  # noqa: E402
from .risk_eval import (  # noqa: E402
    ALL_RESOLUTIONS,
    DEFAULT_PREDICTIONS_ROOT,
    _res_slug,
    auto_discover_model_ids,
    discover_predictions_path,
    run_for_resolution,
    tier_H_multi_model,
)

# Default lines — kept in sync with the rest of the pipeline (wind_atlas /
# soil_atlas / stormfald / risk_eval_consolidate).  Override per run with
# repeated --line-name.
DEFAULT_LINES: tuple[str, ...] = ("Vendsysselbanen", "Østjyske Længdebane")

COMBINED_SLUG: str = "_combined"


# ── Combined grid construction ───────────────────────────────────────────────

def build_combined_grid(line_names: list[str], resolution_m: float) -> pd.DataFrame | None:
    """Concatenate every line's per-resolution corridor grid into one DataFrame.

    Each line's existing ``line_name`` column is preserved as-is; rows are
    de-duplicated on (cell_x, cell_y) by keeping the first occurrence (so a
    cell that sits in both lines' corridors is attributed to whichever
    appears first in ``line_names``).  Returns None if no line has a grid
    for this resolution.
    """
    suffix = _res_slug(resolution_m)
    pieces: list[pd.DataFrame] = []
    for ln in line_names:
        slug = corridor_paths(ln, REPO_ROOT)["corridor_dir"].name
        gp = REPO_ROOT / "app" / "data" / "corridor" / slug / f"corridor_grid_{suffix}.parquet"
        if not gp.exists():
            print(f"  skip {ln}: missing {gp}")
            continue
        df = pd.read_parquet(gp)
        if "line_name" not in df.columns:
            df["line_name"] = ln
        pieces.append(df)
    if not pieces:
        return None
    combined = pd.concat(pieces, ignore_index=True)
    n_pre = len(combined)
    combined = combined.drop_duplicates(subset=["cell_x", "cell_y"], keep="first").reset_index(drop=True)
    if len(combined) < n_pre:
        print(f"    dedupe: {n_pre:,} → {len(combined):,} cells "
              f"(removed {n_pre - len(combined):,} cross-line duplicates)")
    return combined


def stage_combined_grid(line_names: list[str], resolution_m: float,
                        combined_dir: Path) -> Path | None:
    """Build + write the combined grid to disk so run_for_resolution can
    consume it as a normal corridor grid parquet."""
    suffix = _res_slug(resolution_m)
    df = build_combined_grid(line_names, resolution_m)
    if df is None:
        return None
    out_path = combined_dir / f"corridor_grid_{suffix}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"    staged {len(df):,} combined cells → {out_path.name}")
    return out_path


# ── Main orchestrator ────────────────────────────────────────────────────────

def run_combined(line_names: list[str], model_ids: list[str],
                 predictions_root: Path = DEFAULT_PREDICTIONS_ROOT) -> Path:
    """Run risk_eval against the union of every line's corridor cells.

    Mirrors ``risk_eval.run_all`` but:
      * Builds a synthetic combined grid in memory + on disk per resolution.
      * Writes outputs to ``app/risk_eval/_combined/``.
      * Tags each leaderboard row with ``n_lines`` for traceability.
    """
    out_root = REPO_ROOT / "app" / "risk_eval" / COMBINED_SLUG
    combined_dir = REPO_ROOT / "app" / "data" / "corridor" / COMBINED_SLUG
    out_root.mkdir(parents=True, exist_ok=True)
    combined_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*72}")
    print(f"Risk-eval — combined run")
    print(f"  lines:  {line_names}")
    print(f"  models: {model_ids}")
    print(f"  output: {out_root}")
    print(f"{'='*72}\n")

    rows: list[dict] = []
    for res_m in ALL_RESOLUTIONS:
        print(f"\n--- Resolution {res_m} m ---")
        grid_path = stage_combined_grid(line_names, res_m, combined_dir)
        if grid_path is None:
            print(f"  no per-line grid available at {res_m} m — skipping")
            continue
        for mid in model_ids:
            ext = discover_predictions_path(mid, res_m, predictions_root)
            if ext is None:
                print(f"  skip {mid} @ {res_m} m — no consolidated parquet "
                      f"under {predictions_root}/{mid}/.  Run "
                      f"`python -m src.corridor.risk_eval_consolidate` first.")
                continue
            row = run_for_resolution(grid_path, mid, res_m, out_root, predictions_path=ext)
            row["n_lines"] = len(line_names)
            row["lines"]   = ",".join(line_names)
            rows.append(row)

    if not rows:
        print("\nno leaderboard rows produced — aborting summary write")
        return out_root

    df_lb = pd.DataFrame(rows)
    df_lb.to_parquet(out_root / "leaderboard.parquet", index=False)
    df_lb.to_csv(out_root / "leaderboard.csv", index=False)
    print(f"\ncombined leaderboard → {out_root/'leaderboard.parquet'}  "
          f"({len(df_lb)} rows × {len(df_lb.columns)} cols)")

    tier_H_multi_model(df_lb, out_root)

    _write_summary_md(df_lb, line_names, out_root)
    return out_root


def _write_summary_md(df_lb: pd.DataFrame, line_names: list[str],
                       out_root: Path) -> None:
    """One-page summary suitable for thesis discussion: top metrics per
    (model, resolution) on the combined corridor."""
    md = ["# Combined Risk-Eval Summary\n"]
    md.append(f"**Lines:** {', '.join(line_names)}\n")
    md.append(f"**Generated:** see leaderboard.parquet timestamp\n\n")
    md.append("Each row covers the union of all listed lines' corridor cells.\n\n")

    headline_cols = [
        "model_id", "resolution_m", "n_total", "n_b2_both",
        "B1_kappa_quadratic", "C2_rmse_risk", "A1_macro_F1", "F1_top_pct_iou",
    ]
    cols = [c for c in headline_cols if c in df_lb.columns]
    md.append("## Headline metrics\n\n")
    md.append("| " + " | ".join(cols) + " |\n")
    md.append("|" + "|".join(["---"] * len(cols)) + "|\n")
    for _, r in df_lb.sort_values(["resolution_m", "model_id"]).iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append(f"{v:.4f}")
            else:
                cells.append(str(v))
        md.append("| " + " | ".join(cells) + " |\n")

    md.append("\n## How to interpret\n\n")
    md.append("- `B1_kappa_quadratic` — Cohen's quadratic-weighted κ on the 4-class label. **Higher is better.**\n")
    md.append("- `C2_rmse_risk` — RMSE on the continuous `stormfald_risk` score. **Lower is better.**\n")
    md.append("- `A1_macro_F1` — macro-F1 across the 4 risk classes. **Higher is better.**\n")
    md.append("- `F1_top_pct_iou` — IoU on the union of the top-1 % cells (predicted vs GT). **Higher is better.**\n")
    md.append("- `n_b2_both` — Branch-2 cells (h ≥ 15 m) on both GT and predicted sides; the metrics are computed over this subset.\n")

    (out_root / "summary.md").write_text("".join(md))
    print(f"summary → {out_root/'summary.md'}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Combined risk-eval over multiple lines")
    p.add_argument("--line-name", action="append", default=None,
                   help=f"Active line(s); repeat for multiple. "
                        f"Default: {list(DEFAULT_LINES)}")
    p.add_argument("--model-id", action="append", default=None,
                   help="Model id(s); repeat for multiple. "
                        "Default: auto-discover from --predictions-root")
    p.add_argument("--predictions-root", default=str(DEFAULT_PREDICTIONS_ROOT),
                   help="Root dir containing <model>/corridor_grid_<res>.parquet")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    lines = args.line_name if args.line_name else list(DEFAULT_LINES)
    pred_root = Path(args.predictions_root)
    if args.model_id:
        mids = args.model_id
    else:
        mids = auto_discover_model_ids(pred_root)
        print(f"auto-discovered models: {mids}")

    if not mids:
        print(f"no models found under {pred_root}; nothing to evaluate")
        return

    run_combined(lines, mids, predictions_root=pred_root)


if __name__ == "__main__":
    main()
