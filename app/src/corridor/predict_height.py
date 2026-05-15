"""
Phase 3b: Join Model Predictions to Corridor GT
================================================
Adds a `height_predicted` column to corridor_gt.parquet by joining the
swin_multimodal prediction parquets on (x_utm, y_utm).

Active scope (2026-05-09 onwards): every named railway line whose 100 m
buffer intersects the 16-tile GT bbox in northern Jutland.  Currently:
Vendsysselbanen and Østjyske Længdebane (the Frederikshavn–Aalborg–Hobro
corridor).  The same per-tile prediction parquets cover both lines because
prediction tiles are gridded by location, not by line.

Usage:
    python -m src.corridor.predict_height                              # Vendsysselbanen
    python -m src.corridor.predict_height --line-name "Østjyske Længdebane"
    python -m src.corridor.predict_height --resolution 5m
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import DEFAULT_LINE_NAME, corridor_paths

REPO_ROOT = Path(__file__).resolve().parents[2]

# Prediction tile root.  All northern-Jutland prediction parquets live
# under DEPRECATED_predictions_v2 (the legacy location after the 2026-05
# repo restructure).  Same files cover every line whose corridor falls
# within the 16-tile GT bbox.
PREDICTION_ROOT: Path = (
    REPO_ROOT / "DEPRECATED" / "DEPRECATED_predictions_v2" / "gt_predicted"
)

# Prediction directories per line.  All northern-Jutland lines share the
# same prediction-tile root (the tiles are gridded by UTM, not by line).
PREDICTION_DIRS: dict[str, Path] = {
    "Vendsysselbanen":      PREDICTION_ROOT,
    "Østjyske Længdebane":  PREDICTION_ROOT,
}

# Run IDs (folder names) for each resolution.  Updated 2026-05-09 to point
# at the v2 production models that ship with corridor_gt.parquet (per
# SUMMARY_260510.md §4.2).  The legacy swin_multimodal_* runs only exist
# for 5 m / 2.5 m and live under DEPRECATED_predictions/, not _v2/.
RUN_IDS: dict[str, str] = {
    "10m":  "v2_heavy_ae_s1_10m",
    "5m":   "v2_heavy_ae_s1_5m",
    "2.5m": "v2_light_ae_s1_2_5m",
}


def _load_predictions(pred_dir: Path, resolution: str) -> pd.DataFrame:
    """Load all prediction parquets for a given resolution into one DataFrame."""
    suffix_map = {"10m": "10m", "5m": "5m", "2.5m": "2_5m"}
    suffix = suffix_map[resolution]
    run_dir = pred_dir / RUN_IDS[resolution]
    files = sorted(run_dir.glob(f"GT_1km_*_{suffix}.parquet"))
    if not files:
        raise FileNotFoundError(f"No prediction parquets found in {run_dir}")
    dfs = [pd.read_parquet(f, columns=["x_utm", "y_utm", "canopy_height_m"]) for f in files]
    pred = pd.concat(dfs, ignore_index=True)
    pred = pred.rename(columns={"canopy_height_m": "height_predicted"})
    pred["x_utm"] = pred["x_utm"].round(1)
    pred["y_utm"] = pred["y_utm"].round(1)
    return pred.drop_duplicates(subset=["x_utm", "y_utm"])


def join_predictions(
    line_name: str = DEFAULT_LINE_NAME,
    resolution: str = "10m",
) -> pd.DataFrame:
    """
    Load corridor_gt.parquet, join height_predicted from predictions, save in place.
    Points with no matching prediction cell get NaN.
    """
    if line_name not in PREDICTION_DIRS:
        raise ValueError(
            f"No prediction directory configured for {line_name!r}. "
            f"Available: {list(PREDICTION_DIRS)}"
        )

    paths = corridor_paths(line_name, REPO_ROOT)
    gt_path = paths["gt_parquet"]

    print(f"\n{'='*60}")
    print(f"VegRisk — Join Predictions")
    print(f"  Line:       {line_name}")
    print(f"  Resolution: {resolution}")
    print(f"{'='*60}\n")

    df = pd.read_parquet(gt_path)
    print(f"Loaded {len(df):,} corridor points from {gt_path.name}")

    # Drop existing height_predicted column if re-running
    if "height_predicted" in df.columns:
        df = df.drop(columns=["height_predicted"])

    pred_dir = PREDICTION_DIRS[line_name]
    print(f"Loading predictions from {pred_dir.name}/{RUN_IDS[resolution]}/…")
    pred = _load_predictions(pred_dir, resolution)
    print(f"  {len(pred):,} prediction cells loaded")

    # Round join keys to avoid floating-point mismatch
    df["x_utm_r"] = df["x_utm"].round(1)
    df["y_utm_r"] = df["y_utm"].round(1)

    df = df.merge(
        pred,
        left_on=["x_utm_r", "y_utm_r"],
        right_on=["x_utm", "y_utm"],
        how="left",
        suffixes=("", "_pred"),
    )
    df = df.drop(columns=["x_utm_r", "y_utm_r", "x_utm_pred", "y_utm_pred"], errors="ignore")

    matched = df["height_predicted"].notna().sum()
    total = len(df)
    print(f"  Matched: {matched:,}/{total:,} points ({matched/total*100:.1f}%)")
    if matched < total:
        print(f"  NaN (no prediction): {total-matched:,} points")

    df.to_parquet(gt_path, index=False)
    print(f"\nSaved → {gt_path}")

    h = df["height_predicted"].dropna()
    print(f"  height_predicted: min={h.min():.1f}  max={h.max():.1f}  mean={h.mean():.2f}")
    return df


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--line-name", default=DEFAULT_LINE_NAME)
    p.add_argument("--resolution", default="10m", choices=["10m", "5m", "2.5m"])
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    join_predictions(args.line_name, args.resolution)
