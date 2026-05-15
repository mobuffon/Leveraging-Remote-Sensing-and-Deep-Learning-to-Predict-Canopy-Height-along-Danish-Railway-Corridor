#!/usr/bin/env python3
"""
Empirical checks for thesis preprocessing assumptions (S2 p99 heuristic, S1 dB affine).

Run from repo root:
  python data_loading/check_preprocessing_assumptions.py

Or with custom paths:
  python data_loading/check_preprocessing_assumptions.py --s2-dir data/s2_1km --s1-dir data/s1_1km

Does not verify PB 04.00 / STAC harmonisation (requires metadata / vendor docs).

Parquet reads: if pandas/pyarrow raises ``OSError`` (e.g. repetition-level histogram),
this script falls back to DuckDB when installed (`pip install duckdb`).
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

# Repo root: .../canopy-heightv2
REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    import duckdb  # noqa: F401 — optional; reads some parquets PyArrow 19 rejects
except ImportError:
    duckdb = None


def _read_parquet_columns(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read selected columns; prefers pandas, falls back to DuckDB if PyArrow fails."""
    try:
        return pd.read_parquet(path, columns=columns)
    except OSError:
        pass
    try:
        return pd.read_parquet(path)[columns]
    except OSError:
        pass
    if duckdb is None:
        raise OSError(
            "Cannot read parquet with pandas/pyarrow. Install duckdb: pip install duckdb"
        ) from None
    cols = ", ".join(f'"{c}"' for c in columns)
    esc = str(path.resolve()).replace("'", "''")
    return duckdb.sql(f"SELECT {cols} FROM read_parquet('{esc}')").df()

# Mirrors models/canopy_height_modal_compare/data_pipeline.py (no torch import).
S2_KEEP_BANDS = [
    "blue", "green", "red",
    "rededge1", "rededge2", "rededge3",
    "nir", "nir08", "swir16", "swir22",
]


def reconstruct_bands_from_df(
    df: pd.DataFrame, band_cols: list[str], *, grid_size: int | None = None,
) -> np.ndarray:
    df = df.sort_values(["row_index", "col_index"])
    h = int(df["row_index"].max()) + 1
    w = int(df["col_index"].max()) + 1
    if grid_size is not None and (h != grid_size or w != grid_size):
        raise ValueError(f"Raster grid ({h},{w}) != expected {grid_size}×{grid_size}")
    bands = []
    for col in band_cols:
        assert col in df.columns, f"Missing column {col}"
        bands.append(df[col].values.reshape(h, w).astype(np.float32))
    return np.stack(bands, axis=0)


def normalize_s2(arr: np.ndarray) -> np.ndarray:
    mask = arr > 0
    if mask.any():
        p99 = float(np.percentile(arr[mask], 99))
        if p99 > 2.0:
            arr = arr / 10000.0
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _s2_tile_stats(parquet_path: Path, max_tiles: int | None) -> list[dict]:
    """Per source_file tile: p99 on positive pixels (same rule as normalize_s2), max, flags."""
    cols = ["source_file", "row_index", "col_index"] + S2_KEEP_BANDS
    df = _read_parquet_columns(parquet_path, cols)
    groups = list(df.groupby("source_file", sort=False))
    if max_tiles is not None and len(groups) > max_tiles:
        random.shuffle(groups)
        groups = groups[:max_tiles]

    rows: list[dict] = []
    for sf, g in groups:
        arr = reconstruct_bands_from_df(g, S2_KEEP_BANDS, grid_size=None)
        mask = arr > 0
        if not mask.any():
            p99 = float("nan")
            max_pos = float("nan")
        else:
            pos = arr[mask]
            p99 = float(np.percentile(pos, 99))
            max_pos = float(np.max(pos))

        would_divide = p99 > 2.0 if not np.isnan(p99) else False
        # After one divide-by-10000 if would_divide:
        arr_norm = arr.copy()
        out = normalize_s2(arr_norm)
        mean_after = float(np.mean(out))

        rows.append(
            {
                "parquet": parquet_path.name,
                "source_file": str(sf)[:80],
                "p99_pos": p99,
                "max_pos": max_pos,
                "would_divide": would_divide,
                "mean_normalized": mean_after,
            }
        )
    return rows


def _s2_misclass_flags(tile_rows: list[dict]) -> dict:
    """Heuristic edge cases: DN missed (high max, low p99) vs double-scale risk (p99>2, low max)."""
    missed_dn = []  # p99<=2 but max suggests DN (>100)
    double_risk = []  # p99>2 but max<=1.5 (already reflectance-like — rare)
    for r in tile_rows:
        p99, mx = r["p99_pos"], r["max_pos"]
        if np.isnan(p99):
            continue
        if p99 <= 2.0 and mx > 100.0:
            missed_dn.append(r)
        if p99 > 2.0 and mx <= 1.5:
            double_risk.append(r)
    return {"missed_dn": missed_dn, "double_risk": double_risk}


def _s1_sample_stats(parquet_path: Path, sample_rows: int) -> dict:
    df = _read_parquet_columns(parquet_path, ["vv", "vh"])
    n = len(df)
    if n > sample_rows:
        idx = np.random.choice(n, size=sample_rows, replace=False)
        vv = df["vv"].values[idx].astype(np.float64)
        vh = df["vh"].values[idx].astype(np.float64)
    else:
        vv = df["vv"].values.astype(np.float64)
        vh = df["vh"].values.astype(np.float64)

    def pct(x: np.ndarray, q: float) -> float:
        return float(np.percentile(x, q))

    def clip_frac(x: np.ndarray) -> float:
        lo = (x + 50.0) / 55.0 < 0.0
        hi = (x + 50.0) / 55.0 > 1.0
        return float(np.mean(lo | hi))

    out: dict = {}
    for name, x in [("vv", vv), ("vh", vh)]:
        out[name] = {
            "min": float(np.min(x)),
            "p1": pct(x, 1),
            "p50": pct(x, 50),
            "p99": pct(x, 99),
            "max": float(np.max(x)),
            "frac_clipped_affine": clip_frac(x),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2-dir", type=Path, default=REPO_ROOT / "data" / "s2_1km")
    ap.add_argument("--s1-dir", type=Path, default=REPO_ROOT / "data" / "s1_1km")
    ap.add_argument("--max-parquets", type=int, default=12, help="How many parquet files per modality")
    ap.add_argument("--max-tiles-per-parquet", type=int, default=30, help="Random subset of tiles per file")
    ap.add_argument("--s1-sample-rows", type=int, default=200_000, help="Random rows per S1 parquet")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    print("=== S2: p99>2 → /10000 (matches data_pipeline.normalize_s2) ===\n")
    s2_files = sorted(args.s2_dir.glob("S2_1km_*.parquet"))[: args.max_parquets]
    if not s2_files:
        print(f"No S2 parquets under {args.s2_dir}")
    all_s2: list[dict] = []
    for p in s2_files:
        all_s2.extend(_s2_tile_stats(p, args.max_tiles_per_parquet))

    if all_s2:
        divide_count = sum(1 for r in all_s2 if r["would_divide"])
        print(f"Tiles sampled: {len(all_s2)}  |  would_divide (p99>2): {divide_count} ({100*divide_count/len(all_s2):.1f}%)")
        p99s = [r["p99_pos"] for r in all_s2 if not np.isnan(r["p99_pos"])]
        if p99s:
            print(f"p99_pos over tiles: min={min(p99s):.4g}  median={float(np.median(p99s)):.4g}  max={max(p99s):.4g}")

        flags = _s2_misclass_flags(all_s2)
        print(f"\nEdge-case counts (see docstring):")
        print(f"  p99<=2 but max>100 (possible DN not scaled): {len(flags['missed_dn'])}")
        print(f"  p99>2 but max<=1.5 (possible double-scale risk): {len(flags['double_risk'])}")
        if flags["missed_dn"][:3]:
            print("  examples (missed_dn):", [(x["parquet"], x["p99_pos"], x["max_pos"]) for x in flags["missed_dn"][:3]])
        if flags["double_risk"][:3]:
            print("  examples (double_risk):", [(x["parquet"], x["p99_pos"], x["max_pos"]) for x in flags["double_risk"][:3]])

    print("\n=== S1: empirical dB vs affine (dB+50)/55 clipped to [0,1] ===\n")
    print("Implied comfortable dB range before clipping: (-50, 5). Pixels outside map to 0 or 1.\n")
    s1_files = sorted(args.s1_dir.glob("S1_1km_*.parquet"))[: args.max_parquets]
    if not s1_files:
        print(f"No S1 parquets under {args.s1_dir}")

    agg_vv: list[float] = []
    agg_vh: list[float] = []
    for p in s1_files:
        st = _s1_sample_stats(p, args.s1_sample_rows)
        print(p.name)
        for band in ("vv", "vh"):
            s = st[band]
            print(
                f"  {band}: min={s['min']:.2f}  p1={s['p1']:.2f}  p50={s['p50']:.2f}  "
                f"p99={s['p99']:.2f}  max={s['max']:.2f}  frac_clipped={s['frac_clipped_affine']:.4f}"
            )
            if band == "vv":
                agg_vv.append(s["frac_clipped_affine"])
            else:
                agg_vh.append(s["frac_clipped_affine"])

    if agg_vv:
        print(f"\nAcross sampled S1 files — mean frac_clipped: VV {float(np.mean(agg_vv)):.5f}  VH {float(np.mean(agg_vh)):.5f}")

    print("\n=== SCL (Scene Classification) ===\n")
    print(
        "Training tile code (`canopy_height_modal_compare/data_pipeline.py`) reads only "
        f"S2_KEEP_BANDS = {S2_KEEP_BANDS!r}; SCL is not a column in S2_COLUMNS and is not fed to the model."
    )
    sample_s2 = next(iter(s2_files), None)
    if sample_s2:
        if duckdb is not None:
            esc = str(sample_s2.resolve()).replace("'", "''")
            sch = duckdb.sql(f"DESCRIBE SELECT * FROM read_parquet('{esc}')").df()["column_name"].tolist()
        else:
            sch = list(pd.read_parquet(sample_s2).columns)
        print(f"On-disk parquet columns in {sample_s2.name} include 'scl': {'scl' in sch}")

    print("\n=== PB 04.00 / Element84 harmonisation ===\n")
    print(
        "Not checked by this script. Confirm with STAC scene metadata / Element84 docs or support "
        "whether L2A reflectance is harmonised across acquisition periods."
    )


if __name__ == "__main__":
    main()
