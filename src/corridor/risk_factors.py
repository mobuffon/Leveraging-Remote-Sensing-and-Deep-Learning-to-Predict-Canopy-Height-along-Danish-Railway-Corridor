"""
Phase 3: ForestGALES Risk Factors
===================================
Compute per-point risk scores from height, species group, and gap factor.

Usage:
    python -m src.corridor.risk_factors
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_LINE_NAME,
    GAP_FACTOR_CALIBRATED_CEILING,
    GAP_FACTOR_HEIGHT_MULTIPLIER,
    GAP_FACTOR_MAX,
    HEIGHT_EXPONENT,
    HEIGHT_REFERENCE_M,
    MIN_HAZARD_HEIGHT_M,
    RISK_THRESHOLDS,
    SPECIES_VULNERABILITY,
    TREE_HEIGHT_THRESHOLD_M,
    WEIGHTS,
    corridor_paths,
)

# Re-export so grid.py can import from one place
__all__ = ["height_score", "gap_factor", "reach_factor", "composite_risk", "classify_risk"]

REPO_ROOT = Path(__file__).resolve().parents[2]


# ── Scoring functions ──────────────────────────────────────────────────────────

def height_score(h: np.ndarray | float) -> np.ndarray | float:
    """Normalised 0–1, non-linear: penalises tall trees more strongly."""
    return np.minimum((np.asarray(h) / HEIGHT_REFERENCE_M) ** HEIGHT_EXPONENT, 1.0)


def gap_factor(wind_scalar: np.ndarray | float = 1.0) -> np.ndarray | float:
    """
    Wind exposure multiplier.

    gap_factor = clip(wind_scalar, 1.0, GAP_FACTOR_CALIBRATED_CEILING)

    wind_scalar is the ratio of local ERA5 wind speed to the corridor mean.
    Values above 1.0 amplify risk; values below 1.0 are floored at 1.0 (no
    suppression — a sheltered tree is not less dangerous, just not more so).

    No distance component: proximity to the track is fully handled by
    reach_factor, avoiding double-counting.
    """
    return np.clip(np.asarray(wind_scalar, dtype=float), 1.0, GAP_FACTOR_CALIBRATED_CEILING)


def reach_factor(
    dist_m: np.ndarray | float,
    h: np.ndarray | float,
) -> np.ndarray | float:
    """
    Geometric fall-reach factor: can the tree physically reach the track if it falls?

    reach_factor = clip(tree_height / dist_to_track, 0, 1)

    Trees below MIN_HAZARD_HEIGHT_M are zeroed out — low scrub adjacent to the
    track cannot meaningfully obstruct or derail a train regardless of distance.
    Points on the track (dist=0) with h >= MIN_HAZARD_HEIGHT_M score 1.0.
    """
    dist_m = np.asarray(dist_m, dtype=float)
    h = np.asarray(h, dtype=float)
    safe_dist = np.where(dist_m <= 0.0, 1.0, dist_m)
    reach = np.where(dist_m <= 0.0, 1.0, h / safe_dist)
    reach = np.clip(reach, 0.0, 1.0)
    return np.where(h < MIN_HAZARD_HEIGHT_M, 0.0, reach)


def composite_risk(
    species_score: np.ndarray,
    h_score: np.ndarray,
    g_factor: np.ndarray,
    r_factor: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Weighted composite clipped to [0, 1]."""
    base = WEIGHTS["species"] * species_score + WEIGHTS["height"] * h_score
    return np.minimum(base * g_factor * r_factor, 1.0)


def classify_risk(scores: np.ndarray) -> list[str]:
    """Map continuous scores to risk class labels."""
    labels = np.empty(len(scores), dtype=object)
    for cls, (lo, hi) in RISK_THRESHOLDS.items():
        mask = (scores >= lo) & (scores < hi)
        labels[mask] = cls
    # top boundary
    labels[scores >= 1.0] = "very_high"
    return labels.tolist()


# ── Main ──────────────────────────────────────────────────────────────────────

def compute_risk_factors(
    input_parquet: str | Path | None = None,
    output_parquet: str | Path | None = None,
    line_name: str = DEFAULT_LINE_NAME,
    species_col: str = "species_group",  # column to use for species; falls back to "unknown"
) -> pd.DataFrame:
    """
    Load corridor_gt.parquet, compute risk scores, save corridor_risk.parquet.

    Added columns:
        species_group, species_score,
        height_score, gap_factor,
        composite_risk, risk_class
    """
    paths = corridor_paths(line_name, REPO_ROOT)
    if input_parquet is None:
        input_parquet = paths["gt_parquet"]
    if output_parquet is None:
        output_parquet = paths["risk_parquet"]
    input_parquet = Path(input_parquet)
    output_parquet = Path(output_parquet)

    print(f"\n{'='*60}")
    print(f"VegRisk — Risk Factor Computation")
    print(f"{'='*60}\n")

    df = pd.read_parquet(input_parquet)
    print(f"Loaded {len(df):,} points from {input_parquet.name}")

    # ── Species group & score ──────────────────────────────────────────────────
    if species_col in df.columns:
        df["species_group"] = df[species_col].fillna("unknown")
    else:
        print(f"  No '{species_col}' column found — using 'unknown' for all points")
        df["species_group"] = "unknown"

    df["species_score"] = df["species_group"].map(SPECIES_VULNERABILITY).fillna(
        SPECIES_VULNERABILITY["unknown"]
    )

    # ── Height score ───────────────────────────────────────────────────────────
    df["height_score"] = height_score(df["canopy_height_m"].values).round(4)

    # ── Gap factor ─────────────────────────────────────────────────────────────
    _tree_pts = df.loc[df["canopy_height_m"] >= TREE_HEIGHT_THRESHOLD_M, "canopy_height_m"]
    if len(_tree_pts) > 0:
        mean_h = float(_tree_pts.mean())
        print(f"  Mean canopy height for gap factor: {mean_h:.2f} m "
              f"(from {len(_tree_pts):,} tree points ≥ {TREE_HEIGHT_THRESHOLD_M} m; "
              f"{len(_tree_pts)/len(df)*100:.1f}% of corridor)")
    else:
        mean_h = float(df["canopy_height_m"].mean())
        print(f"  Mean canopy height for gap factor: {mean_h:.2f} m "
              f"(WARNING: no points ≥ {TREE_HEIGHT_THRESHOLD_M} m — using all-point mean)")

    if "wind_scalar" in df.columns:
        wind_scalar_vals = df["wind_scalar"].values
        print(f"  Wind calibration active — wind_scalar range: "
              f"{wind_scalar_vals.min():.3f} – {wind_scalar_vals.max():.3f}")
    else:
        wind_scalar_vals = 1.0
        print("  Wind calibration inactive — run wind.py first to enable")

    df["gap_factor"] = gap_factor(wind_scalar_vals).round(4)

    # ── Reach factor ───────────────────────────────────────────────────────────
    df["reach_factor"] = reach_factor(
        df["dist_to_track_m"].values,
        df["canopy_height_m"].values,
    ).round(4)

    # ── Composite risk ─────────────────────────────────────────────────────────
    df["composite_risk"] = composite_risk(
        df["species_score"].values,
        df["height_score"].values,
        df["gap_factor"].values,
        df["reach_factor"].values,
    ).round(4)

    df["risk_class"] = classify_risk(df["composite_risk"].values)

    # Provenance: legacy composite_risk pipeline.  If Stormfald has already
    # tagged this parquet (`stormfald_full` / `proximity_binary`), leave the
    # row-wise tag alone — we never want the legacy step to clobber a
    # Stormfald-derived provenance label, since the canonical risk on the
    # parquet is stormfald_risk + stormfald_class + potential_risk.
    if "score_mode" not in df.columns:
        df["score_mode"] = "legacy"

    # ── Summary ────────────────────────────────────────────────────────────────
    print(f"\nRisk distribution:")
    counts = df["risk_class"].value_counts()
    for cls in ["very_high", "high", "medium", "low"]:
        n = counts.get(cls, 0)
        print(f"  {cls:10s}: {n:6,}  ({n/len(df)*100:.1f}%)")

    print(f"\nScore stats:")
    print(f"  composite_risk: mean={df['composite_risk'].mean():.3f}  p95={df['composite_risk'].quantile(0.95):.3f}  max={df['composite_risk'].max():.3f}")

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)
    print(f"\nSaved → {output_parquet}")
    return df


# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--line-name", default=DEFAULT_LINE_NAME)
    p.add_argument("--input", default=None, help="Override input path")
    p.add_argument("--output", default=None, help="Override output path")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    compute_risk_factors(args.input, args.output, line_name=args.line_name)
