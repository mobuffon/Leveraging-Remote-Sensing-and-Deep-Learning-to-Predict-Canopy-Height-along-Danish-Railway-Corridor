"""
VegRisk — Configuration
========================
Species vulnerability scores, risk weights, thresholds, and constants.
All values are derived from ForestGALES literature for Northern European species.
"""

import re
from pathlib import Path

# ── Default railway line ───────────────────────────────────────────────────────
# Project scope narrowed to Vendsysselbanen on 2026-05-04.

DEFAULT_LINE_NAME: str = "Vendsysselbanen"

# Extra OSM line names (and an optional x/y bounding box in EPSG:25832) to include
# when building the track union for a given line. Used for shared track sections
# that are tagged under a different OSM name.
# Format: { primary_line_name: [(osm_name, x_min, y_min, x_max, y_max), ...] }
SUPPLEMENTARY_TRACKS: dict[str, list[tuple]] = {}


def line_to_slug(line_name: str) -> str:
    """Convert a railway line name to a filesystem-safe directory slug.

    Examples:
        "København-Køge-Ringsted-banen" → "koebenhavn_koege_ringsted_banen"
        "Østjyske Længdebane"           → "oestjyske_laengdebane"
    """
    s = line_name.lower()
    for dk, en in [("æ", "ae"), ("ø", "oe"), ("å", "aa")]:
        s = s.replace(dk, en)
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def corridor_paths(line_name: str, repo_root: Path) -> dict[str, Path]:
    """Return the standard set of file paths for a given railway line.

    Keys: corridor_dir, gt_parquet, risk_parquet, grid_parquet, s2_tif, wind_dir
    """
    slug = line_to_slug(line_name)
    d = repo_root / "app" / "data" / "corridor" / slug
    s2_dir = repo_root / "app" / "data" / "sentinel2" / slug
    return {
        "corridor_dir":  d,
        "gt_parquet":    d / "corridor_gt.parquet",
        "risk_parquet":  d / "corridor_risk.parquet",
        "grid_parquet":  d / "corridor_grid_10m.parquet",
        "s2_tif":        s2_dir / "corridor_s2_composite.tif",   # existing .npy mosaic
        "s2_summer_tif": s2_dir / "corridor_s2_summer.tif",      # STAC Jun–Aug
        "s2_winter_tif": s2_dir / "corridor_s2_winter.tif",      # STAC Dec–Feb
        "wind_dir":            repo_root / "app" / "data" / "wind" / slug,
        "building_footprints": d / "building_footprints.geojson",
    }

# ── Species vulnerability scores (0–1) ────────────────────────────────────────
# Derived from ForestGALES critical wind speed literature.
# Higher = more vulnerable to windthrow.

SPECIES_VULNERABILITY: dict[str, float] = {
    "spruce":          1.00,   # Norway/Sitka spruce — very high (shallow roots)
    "douglas_fir":     0.85,   # High
    "pine":            0.80,   # Scots pine — high
    "larch":           0.65,   # European larch — medium-high
    "ash":             0.55,   # Medium
    "beech":           0.50,   # European beech — medium (deep roots)
    "maple":           0.45,   # Medium
    "poplar":          0.45,   # Medium
    "birch":           0.40,   # Low-medium (flexible)
    "oak":             0.35,   # Pedunculate oak — low (deep taproot)
    "alder":           0.25,   # Low
    "other_broadleaf": 0.40,   # Default broadleaf fallback
    "unknown":         0.50,   # Neutral fallback
}

# TreeSatAI genus → ForestGALES risk group
TREESAT_TO_RISK_GROUP: dict[str, str] = {
    "Picea":       "spruce",
    "Pinus":       "pine",
    "Larix":       "larch",
    "Pseudotsuga": "douglas_fir",
    "Fagus":       "beech",
    "Quercus":     "oak",
    "Betula":      "birch",
    "Alnus":       "alder",
    "Fraxinus":    "ash",
    "Acer":        "maple",
    "Populus":     "poplar",
}

# ── Height scoring ─────────────────────────────────────────────────────────────

HEIGHT_REFERENCE_M: float = 25.0   # normalisation reference (tall mature stand)
HEIGHT_EXPONENT: float = 1.5       # non-linear penalty for tall trees
TREE_HEIGHT_THRESHOLD_M: float = 3.0   # minimum height to count as a tree for gap factor reference
MIN_HAZARD_HEIGHT_M: float = 5.0       # legacy reach_factor floor (kept for the legacy composite only)

# ── Stormfald applicability gate (Branch 2 threshold) ─────────────────────────
# Mikkelsen (2007) p. 13: "15 meters of height is often used as a practical
# guideline by foresters, as the height where the stand stability starts to
# decrease."  All stands in his Table 4.1 calibration set are ≥ 10.8 m, and
# the explicit design choice for the at-risk analysis is 15 m.  Below that
# threshold the Stormfald formula is pure extrapolation: the allometric DBH
# is fit to tall-tree data, so short objects get unrealistically thin trunks
# and near-zero return periods (the source of the spurious red cells on the
# track).
#
# Cells with canopy_height_m ≥ STORMFALD_MIN_HEIGHT_M go through the full
# Stormfald chain (wind atlas, soil atlas, Phases 1–3).  Cells below it are
# handled by the binary proximity flag (`potential_risk = h ≥ d`) and never
# enter Stormfald.  See app/PROXIMITY_RISK_MODEL_260504.md.
STORMFALD_MIN_HEIGHT_M: float = 15.0

# ── Gap factor ─────────────────────────────────────────────────────────────────

GAP_FACTOR_MAX: float = 1.5        # maximum wind load multiplier at track edge
GAP_FACTOR_HEIGHT_MULTIPLIER: float = 2.0  # critical distance = N × mean_height

# ── Wind climate ──────────────────────────────────────────────────────────────

WIND_SCALAR_MIN: float = 0.5    # never suppress gap factor amplitude by more than 50 %
WIND_SCALAR_MAX: float = 2.0    # never amplify gap factor amplitude by more than 2×
GAP_FACTOR_CALIBRATED_CEILING: float = 2.0  # absolute cap on wind-calibrated gap factor

# ── Risk weights ──────────────────────────────────────────────────────────────
# Renormalised to sum to 1.0 (ratio 8:7 preserved from original 0.40/0.35).
# gap_factor is multiplicative — it does not belong in this dict.

WEIGHTS: dict[str, float] = {
    "height":  0.533,
    "species": 0.467,
}

# ── Risk classification thresholds ────────────────────────────────────────────

RISK_THRESHOLDS: dict[str, tuple[float, float]] = {
    "low":       (0.00, 0.30),
    "medium":    (0.30, 0.55),
    "high":      (0.55, 0.75),
    "very_high": (0.75, 1.00),
}

# ── Stormfald edge-exposure factor (calibration lever) ────────────────────────
# Mikkelsen ran every Table 4.1 stand with `Dist. Edge = 0` (most-exposed
# position; Materials & Methods p. 17).  Stormfald maps that internally to an
# edge-exposure multiplier f_edge ≈ 3–7 (Gardiner et al. 1997 edge function).
#
# The default below is the result of the f_edge sweep in stormfald_validate.py
# against Mikkelsen Table 4.1 reality labels (damaged/undamaged after the
# 1999 storm).  The chosen value f_edge = 1.5 is the smallest sweep step that
# materially improves recall (60% vs 36% at f_edge=1.0) while remaining
# defensible against Mikkelsen's own Stormfald reference performance:
#     f_edge=1.5 → accuracy 70.3 %, recall 60 %, specificity 92 %, F1 73 %
#     Mikkelsen → accuracy 70.3 %, recall 56 %, specificity 100 %
# We trade 1 FP on 12 undamaged stands for catching ~10 more of the real
# damaged stands.  Corridor `very_high` stays at 7.4 % of tree cells, well
# within the 10 % sanity cap.
#
# Override per run:    python -m src.corridor.stormfald --f-edge <value>
# Re-sweep:            python -m src.corridor.stormfald_validate --sweep
STORMFALD_F_EDGE: float = 1.5
