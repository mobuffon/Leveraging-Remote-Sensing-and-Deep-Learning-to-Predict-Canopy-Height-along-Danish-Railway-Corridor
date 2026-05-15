"""Consolidate per-tile model predictions into the grid format risk_eval reads.

The canopy-height training writes per-tile parquets at:

    DEPRECATED/DEPRECATED_predictions_v2/gt_predicted/<model_id>/GT_1km_<x>_<y>_<res>.parquet

with columns (block_id, source_file, resolution_m, row_index, col_index,
x_utm, y_utm, **canopy_height_m**, tile_row, tile_col).  The
``canopy_height_m`` column actually contains the *model's predicted* height
(despite the name) — the directory is `gt_predicted` and the same column
name is reused for the predictions side of the GT/pred pair.

`risk_eval.py` and the Marimo dashboard consume a per-(model, resolution)
consolidated parquet at:

    app/predictions/<model_id>/corridor_grid_<res_slug>.parquet

with columns (cell_x, cell_y, height_predicted), keyed on the same cell
grid as ``app/data/corridor/<line>/corridor_grid_<res_slug>.parquet``.

This module bridges the two by:

1. Loading all matching tile parquets for a (model, resolution) pair.
2. Computing cell_x / cell_y using grid.py's exact formula
   (``floor(x_utm / res) * res + res / 2``).
3. Max-aggregating height_predicted to cells (matches grid.py's
   ``height_predicted: max`` aggregation rule).
4. Inner-joining to the **union** of every active line's corridor-grid
   cells so the consolidated file covers all lines without duplicating
   per-line files for the dashboard.
5. Writing the consolidated parquet under ``app/predictions/`` (where the
   dashboard auto-discovers it).

Usage:
    python -u -m src.corridor.risk_eval_consolidate                          # every model, all native resolutions, all active lines
    python -u -m src.corridor.risk_eval_consolidate --model-id v2_heavy_ae_s1_10m
    python -u -m src.corridor.risk_eval_consolidate --line-name Vendsysselbanen --line-name "Østjyske Længdebane"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

from .config import DEFAULT_LINE_NAME, corridor_paths  # noqa: E402

# Per-tile prediction root (read-only inputs).  The 2026-05 repo restructure
# moved this from `predictions_v2/` (root) into `DEPRECATED/`.
DEFAULT_PREDICTIONS_ROOT = (
    REPO_ROOT / "DEPRECATED" / "DEPRECATED_predictions_v2" / "gt_predicted"
)

# Consolidated output root — dashboard auto-discovers from here.
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "app" / "predictions"

# Active lines whose corridor cells are unioned into each consolidated parquet.
# Scope re-extended on 2026-05-09 to cover the Frederikshavn–Aalborg–Hobro
# backbone within the 16-tile northern-Jutland GT bbox.
DEFAULT_LINES: tuple[str, ...] = ("Vendsysselbanen", "Østjyske Længdebane")

_RES_SUFFIX = {10.0: "10m", 5.0: "5m", 2.5: "2_5m"}


def _slug(res_m: float) -> str:
    return _RES_SUFFIX[res_m]


def _detect_native_resolutions(model_dir: Path) -> list[float]:
    """Read tile filenames in <model_dir> and return all resolutions present."""
    found: set[float] = set()
    for f in model_dir.glob("GT_1km_*.parquet"):
        m = re.match(r"GT_1km_\d+_\d+_(2_5|5|10)m\.parquet$", f.name)
        if not m:
            continue
        tag = m.group(1)
        found.add({"10": 10.0, "5": 5.0, "2_5": 2.5}[tag])
    return sorted(found, reverse=True)


def _union_corridor_cells(line_names: list[str], suffix: str) -> pd.DataFrame:
    """Read every line's corridor grid and return the union of (cell_x, cell_y)."""
    pieces: list[pd.DataFrame] = []
    for ln in line_names:
        gpath = corridor_paths(ln, REPO_ROOT)["corridor_dir"] / f"corridor_grid_{suffix}.parquet"
        if not gpath.exists():
            raise FileNotFoundError(f"missing corridor grid {gpath} (line={ln!r})")
        pieces.append(pd.read_parquet(gpath, columns=["cell_x", "cell_y"]))
    return (pd.concat(pieces, ignore_index=True)
              .drop_duplicates(subset=["cell_x", "cell_y"])
              .reset_index(drop=True))


def consolidate_one(model_id: str, resolution_m: float, line_names: list[str],
                    predictions_root: Path = DEFAULT_PREDICTIONS_ROOT,
                    output_root: Path = DEFAULT_OUTPUT_ROOT,
                    overwrite: bool = False) -> Path | None:
    """Consolidate one (model, resolution) pair across every line in
    ``line_names``.

    The output covers the **union** of corridor cells across the supplied
    lines, so the dashboard's model-variant selector works seamlessly when
    the user switches between lines without per-line model files.

    Returns the consolidated parquet path on success, or None if there are
    no tile parquets for that resolution.  Skips the work if the output
    file already exists and ``overwrite`` is False.
    """
    suffix = _slug(resolution_m)
    model_dir_in = predictions_root / model_id
    out_path = output_root / model_id / f"corridor_grid_{suffix}.parquet"
    if out_path.exists() and not overwrite:
        return out_path

    tile_files = sorted(model_dir_in.glob(f"GT_1km_*_{suffix}.parquet"))
    if not tile_files:
        return None

    print(f"  consolidate {model_id} @ {resolution_m} m  ({len(tile_files)} tiles, "
          f"lines={line_names})")

    # Load union of corridor cells across every line up front so we filter
    # per tile and keep each tile_agg tiny (~thousands of rows) instead of
    # ~1M, making the final concat trivial.
    grid_cells = _union_corridor_cells(line_names, suffix)

    tile_aggs: list[pd.DataFrame] = []
    for i, f in enumerate(tile_files, 1):
        t = pd.read_parquet(f, columns=["x_utm", "y_utm", "canopy_height_m"])
        # Promote x_utm/y_utm to float64 before arithmetic.  The parquet
        # stores them as float32, whose ULP is ~1 m at the ~6.3M UTM
        # northings of northern Jutland — large enough that intermediate
        # results like 6 323 993.75 round up to 6 323 994.0, shifting
        # ~50 % of 2.5 m pixels into the wrong cell on the inner join.
        # Float64 has sub-millimetre precision in this range and is fine.
        x = t["x_utm"].astype(np.float64)
        y = t["y_utm"].astype(np.float64)
        t["cell_x"] = (np.floor(x / resolution_m) * resolution_m
                       + resolution_m / 2).astype(int)
        t["cell_y"] = (np.floor(y / resolution_m) * resolution_m
                       + resolution_m / 2).astype(int)
        tile_agg = (t.merge(grid_cells, on=["cell_x", "cell_y"], how="inner")
                     .groupby(["cell_x", "cell_y"], as_index=False)["canopy_height_m"]
                     .max()
                     .rename(columns={"canopy_height_m": "height_predicted"}))
        tile_aggs.append(tile_agg)
        print(f"    tile {i}/{len(tile_files)}: {f.name}  ({len(tile_agg):,} corridor cells)", flush=True)

    cell_pred = (pd.concat(tile_aggs, ignore_index=True)
                   .groupby(["cell_x", "cell_y"], as_index=False)["height_predicted"]
                   .max())

    out = grid_cells.merge(cell_pred, on=["cell_x", "cell_y"], how="left")
    n_total   = len(out)
    n_matched = int(out["height_predicted"].notna().sum())
    print(f"    cells: {n_total:,} corridor / {n_matched:,} predicted "
          f"({n_matched / max(n_total, 1) * 100:.1f}%)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"    → {out_path}")
    return out_path


def consolidate_all(line_names: list[str] | None = None,
                    predictions_root: Path = DEFAULT_PREDICTIONS_ROOT,
                    output_root: Path = DEFAULT_OUTPUT_ROOT,
                    model_ids: list[str] | None = None,
                    overwrite: bool = False) -> dict[tuple[str, float], Path]:
    """Walk predictions_root, consolidate every (model_id, native_resolution) pair
    over the union of corridor cells from every line in ``line_names``."""
    if not predictions_root.exists():
        raise FileNotFoundError(f"predictions root missing: {predictions_root}")

    if not line_names:
        line_names = list(DEFAULT_LINES)

    candidates = [d for d in sorted(predictions_root.iterdir()) if d.is_dir()]
    if model_ids:
        candidates = [d for d in candidates if d.name in set(model_ids)]
    # Strip non-model directories (e.g. _archive_train_test_mirror, archive)
    candidates = [d for d in candidates if not d.name.startswith(("_", "."))
                                          and d.name != "archive"]
    if not candidates:
        print(f"  no model directories under {predictions_root}")
        return {}

    out: dict[tuple[str, float], Path] = {}
    for model_dir in candidates:
        res_list = _detect_native_resolutions(model_dir)
        if not res_list:
            print(f"  skip: {model_dir.name} (no GT_1km_*_<res>m.parquet tiles)")
            continue
        for res_m in res_list:
            p = consolidate_one(model_dir.name, res_m, line_names,
                                predictions_root=predictions_root,
                                output_root=output_root,
                                overwrite=overwrite)
            if p is not None:
                out[(model_dir.name, res_m)] = p
    return out


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Consolidate per-tile model predictions")
    p.add_argument("--line-name", action="append", default=None,
                   help=f"Active line(s); repeat for multiple. Default: {list(DEFAULT_LINES)}")
    p.add_argument("--model-id", action="append", default=None,
                   help="Restrict to specific model id(s); default: every model under root")
    p.add_argument("--predictions-root", default=str(DEFAULT_PREDICTIONS_ROOT))
    p.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT),
                   help=f"Where consolidated parquets are written. Default: {DEFAULT_OUTPUT_ROOT}")
    p.add_argument("--overwrite", action="store_true",
                   help="Re-consolidate even if the output parquet already exists")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out = consolidate_all(line_names=args.line_name,
                          predictions_root=Path(args.predictions_root),
                          output_root=Path(args.output_root),
                          model_ids=args.model_id,
                          overwrite=args.overwrite)
    print(f"\nConsolidated {len(out)} (model, resolution) pairs.")


if __name__ == "__main__":
    main()
