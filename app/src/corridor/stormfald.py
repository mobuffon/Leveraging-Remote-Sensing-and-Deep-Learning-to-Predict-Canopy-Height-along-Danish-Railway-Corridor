"""
Stormfald Risk Framework — Phases 1, 2 & 3
============================================
Phase 1 — Critical wind speed for stem breakage (uh_break):
    Mikkelsen 2007 Eq 2.1 with allometric dbh from canopy height.

Phase 2 — Return period & breakage risk (per 10-min interval → years):
    Mikkelsen 2007 Eq 2.3, Stormfald cap at 200 years (Table 4.1).

Phase 3 — Critical wind speed for overturning (uh_over) + combined risk:
    Mikkelsen 2007 Eq 2.2 using GEUS Jordartskort soil class + species-soil
    C_reg lookup (Nicoll, Gardiner & Quine 2006; Hale et al. 2015) and an
    allometric stem-weight estimate.  Final stand return period is the
    minimum of the breakage and overturning return periods, matching
    Mikkelsen's narrative on p. 26 ("either overturning or breakages").

Equations (Mikkelsen 2007 / Gardiner, Suárez & Quine 2003):

    Eq 2.1:  uh_break = (1/(k·D))
                        × √(π·MOR·dbh³ / (32·G·(d−1.3)))
                        × √(f_knot/(f_edge·f_CW))
                        × ln((h−d)/z₀)

    Eq 2.2:  uh_over  = (1/(k·D))
                        × √(C_reg·SW / (ρ·G·d))
                        × √(f_knot/(f_edge·f_CW))
                        × ln((h−d)/z₀)

    Eq 2.3:  P_10min  = exp(−(uh / A_h)^k)
             T_years  = 1 / (P_10min · 52,560)
             T_capped = min(T_years, 200)

    Combined: T_yr = min(T_break, T_over)
              breakage_score  = 1 − log10(T_break)  / log10(200)
              overturn_score  = 1 − log10(T_over)   / log10(200)
              risk_score      = max(breakage_score, overturn_score)
              stormfald_risk  = reach_factor × risk_score

Preconditions in corridor_gt.parquet:
    Phase 0 — weibull_A_h, weibull_k (wind_atlas.py)
    Phase 3 — mikkelsen_soil, drainage (soil_atlas.py)
    Always — canopy_height_m, dist_to_track_m

Output columns:
    Phase 1: dbh_m, uh_break
    Phase 2: return_period_break_yr, breakage_score
    Phase 3: stem_weight_kg, uh_over, return_period_turn_yr, overturn_score
    Combined: return_period_yr, stormfald_risk, stormfald_class

Usage:
    python -m src.corridor.stormfald                              # default line
    python -m src.corridor.stormfald --line-name "Vendsysselbanen"
    python -m src.corridor.stormfald --all-lines
    python -m src.corridor.stormfald --all-lines --phase1-only    # uh_break + potential_risk only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

from .config import (  # noqa: E402
    DEFAULT_LINE_NAME,
    MIN_HAZARD_HEIGHT_M,         # legacy floor (5 m) — kept for compute_return_period back-compat
    STORMFALD_F_EDGE,
    STORMFALD_MIN_HEIGHT_M,      # 15 m — Stormfald applicability gate (Branch 2)
    corridor_paths,
)
from .risk_factors import reach_factor as _reach_factor                      # noqa: E402


# ── Score mode + branch helpers (proximity model 2026-05-04) ─────────────────

# Per-row provenance values written to corridor_gt.parquet's `score_mode`
# column.  Replaces the old global-string score_mode.  See PROXIMITY_RISK_MODEL.
SCORE_MODE_STORMFALD = "stormfald_full"     # h ≥ STORMFALD_MIN_HEIGHT_M  → Stormfald 4-class
SCORE_MODE_PROXIMITY = "proximity_binary"   # h <  STORMFALD_MIN_HEIGHT_M → potential_risk flag
SCORE_MODE_LEGACY    = "legacy"             # written by the legacy risk_factors composite


def stormfald_branch_mask(h_m: np.ndarray) -> np.ndarray:
    """Boolean mask: True for cells that go through the Stormfald formula."""
    return np.asarray(h_m, dtype=np.float64) >= STORMFALD_MIN_HEIGHT_M


def compute_potential_risk(h_m: np.ndarray, dist_m: np.ndarray) -> np.ndarray:
    """
    Binary geometric reach flag: ``True`` iff the canopy is at least as tall as
    its perpendicular distance to the track centreline (`h ≥ d`).  Defined for
    every cell regardless of branch.  For Branch 1 cells (h < 15 m) this is
    the only risk indicator we expose; for Branch 2 cells the continuous
    Stormfald score takes over but the flag is still meaningful.
    """
    h = np.asarray(h_m, dtype=np.float64)
    d = np.asarray(dist_m, dtype=np.float64)
    return (h >= d) & (h > 0.0)

# ── Phase 1 parameters ────────────────────────────────────────────────────────
# All values sourced from Mikkelsen (2007) or the underlying ForestGALES papers.

STORMFALD_PARAMS: dict = {
    # Von Karman's constant — universally fixed
    # Source: Mikkelsen (2007) p.7: "k = 0.4 is Von Karman's constant"
    "k": 0.4,

    # Modulus of Rupture (Pa) — bending stress at outer-fibre failure
    # Source: ForestGALES (Gardiner et al. 2003/2004).  Mikkelsen uses
    # species-specific values from compartment schedules; Norway spruce
    # is ~40–50 MPa.  40 MPa is the conservative lower bound for mixed
    # Danish conifers without species data.
    "MOR_Pa": 40e6,

    # Empirically derived gust factor
    # Source: Mikkelsen (2007) p.7–8: "G is an empirically derived gust
    # factor (Gardiner et al. 1997)".  Standard ForestGALES value.
    "G": 1.5,

    # Average spacing between trees (m)
    # Source: Mikkelsen Table 3.1 shows ~3.0–3.5 m for Giesegaard stands
    # (compartment 150j: 3.5 m; appendix worked example 132d: 3.1 m;
    # Stormfald UI default Fig 3.2: 3.0 m).
    # 3.0 m is the Stormfald program's own UI default and the lower end of
    # Mikkelsen's reported range — kept here as the production value.
    # Note on direction: D appears in the denominator of Eq 2.1/2.2
    # (1/(k·D)), so SMALLER D produces LARGER uh_break and uh_over (i.e.
    # LOWER risk).  Choosing the lower end is therefore the risk-DECREASING
    # convention, modelling the mutual-sheltering effect of denser stands.
    # (Earlier comment incorrectly labelled this "risk-amplifying" — see
    # Issue 4 of STORMFALD_REVIEW_ISSUES_260509.md.)
    "D_m": 3.0,

    # Wood strength reduction factor for knots (dimensionless, 0–1)
    # Source: ForestGALES standard (Gardiner et al. 2004).  Represents a
    # 30% reduction from clear-wood MOR.
    "f_knot": 0.7,

    # Edge position factor (dimensionless)
    # Source: Following Mikkelsen (2007) p.17: the analysis is run from
    # the most exposed position (Dist. Edge = 0).  Mikkelsen's Stormfald
    # internally maps Dist.Edge=0 to a f_edge multiplier of ~3–7 via
    # Gardiner et al. (1997) edge function.
    # The default below is the calibration lever exposed in config.py
    # (STORMFALD_F_EDGE) — see stormfald_validate.py for the sweep.
    "f_edge": STORMFALD_F_EDGE,

    # Crown weight overhanging load factor (dimensionless)
    # Source: Mikkelsen (2007) p.17: "Snow was not used in this analysis."
    # f_CW = 1.0 is appropriate for annual average risk without snow.
    "f_CW": 1.0,

    # Air density (kg/m³) — used in Phase 3 overturning equation
    # Source: Mikkelsen (2007) p.8: "ρ is the air density (usually set
    # to 1.226 kg/m³)"
    "rho": 1.226,

    # Zero-plane displacement as fraction of stand height
    # Source: Standard forest aerodynamics (Gardiner et al. 2000).
    # d = 0.75 × h is the canonical value for closed-canopy forest.
    "d_ratio": 0.75,

    # Aerodynamic roughness length as fraction of stand height
    # Source: ForestGALES standard.  z₀ = 0.05 × h gives the clean
    # property: ln((h−d)/z₀) = ln(0.25h / 0.05h) = ln(5) ≈ 1.609,
    # constant for all tree heights.
    "z0_ratio": 0.05,

    # Allometric power law: dbh_cm = a × h_m^b
    # Source: Re-fitted (2026-05-09) by least-squares-in-log-space to the
    # 15 *measured* H/D pairs in Mikkelsen (2007) Table 3.1 p. 14
    # (Giesegaard sub-compartments).  Reproducible via
    # `python -m src.corridor.stormfald_calibrate_dbh`.
    # Fit metrics on the measured pairs:
    #   mean|err| = 3.32 %, max|err| = 7.69 %, signed mean = +0.08 %
    #   (i.e. unbiased — the previous (0.9329, 1.0327) fit was
    #    systematically −9.23 % and underpredicted dbh by 13–20 % for
    #    h ≥ 18 m, which propagated to a ~22 % bias in uh_break).
    # Stormfald program UI default (h=12 m → dbh=12 cm) reproduces to
    # 12.32 cm — within 3 % — so the (h=12, dbh=12) anchor still holds.
    # Audit table: app/STORMFALD_DBH_REFIT_260509.md.
    "allo_a": 0.5278,
    "allo_b": 1.2677,
}

# ── Phase 2 parameters ────────────────────────────────────────────────────────

# 10-minute intervals per year: 6 × 24 × 365 = 52,560
# Source: Mikkelsen (2007) p.8: "probabilities can be transformed into
# return periods" — standard Weibull wind-energy convention.  We use 365
# (not 365.25) days, matching Mikkelsen's printed Stormfald outputs in
# Table 4.1; the 0.07 % difference vs 365.25 is far below the parquet
# rounding precision of np.round(T, 1).
PERIODS_PER_YEAR: int = 52_560

# Maximum return period output (years) — cap for "stable / no risk" class.
# Source: Mikkelsen (2007) Table 4.1: all undamaged stands output exactly
# 200 years, which is the ceiling of the Stormfald program.
MAX_RETURN_PERIOD_YR: float = 200.0

# Risk classification thresholds on stormfald_risk (0–1 score).
# Derived from Mikkelsen's 18-year threshold (Table 5.1 / Discussion §5.1):
#   breakage_score at T=18y = 1 − log10(18)/log10(200) ≈ 0.45
#   A tree at reach_factor=1.0 with T=18y → stormfald_risk = 0.45
# Thresholds set so that the 18-year boundary falls in "high" risk.
STORMFALD_RISK_THRESHOLDS: dict[str, tuple[float, float]] = {
    "low":       (0.00, 0.15),
    "medium":    (0.15, 0.35),
    "high":      (0.35, 0.55),
    "very_high": (0.55, 1.01),
}

# ── Phase 3 parameters — overturning ─────────────────────────────────────────
# Eq 2.2 needs: C_reg (anchorage strength, depends on species × soil × drainage)
# and SW (stem weight, allometric from h and dbh).

# Stem-weight allometric (form-factor approach, ForestGALES / Mikkelsen Stormfald)
#   SW_kg = π × (dbh/2)² × h × form_factor × ρ_wood
#
# form_factor: ratio between actual stem volume and the cylinder volume
#   π·(dbh/2)²·h.  Norway spruce stems taper, so form_factor ≈ 0.42.
#   Source: Magnussen (1983) growth model — the same model that built
#   Mikkelsen's compartment schedules (p. 14).
STEM_FORM_FACTOR_NORWAY_SPRUCE: float = 0.42
STEM_DENSITY_NORWAY_SPRUCE_KG_M3: float = 700.0   # green-wood density incl. moisture

# C_reg: regression slope from Nicoll & Gardiner (2003) "Anchorage of
# coniferous trees in relation to species, soil type and rooting depth"
# (Canadian Journal of Forest Research 36:1871–1883; values reproduced
# in Hale et al. 2015 Table A1).  Units: N·m / kg.  Higher = better
# anchorage = higher uh_over.
#
# Mikkelsen restricted his Stormfald test to monoculture Norway spruce
# (Table 4.1, "Species" column = 9), so we follow the same approach: use
# Norway spruce C_reg uniformly for all corridor points (decision 4a in
# the Phase 3 plan).  Norway spruce has shallower rooting and slightly
# lower C_reg than Sitka spruce — the values below scale Sitka values
# down ~10% accordingly.
#
# Key (mikkelsen_soil, drainage) → C_reg:
C_REG_NORWAY_SPRUCE: dict[tuple[int, int], float] = {
    # Brown earth (1) — mineral, well-drained, strongest anchorage
    (1, 1): 142.0,   # average drainage
    (1, 2): 110.0,   # poor drainage
    # Intergrade BE-ironpan (2) — slightly weaker than pure BE due to ironpan
    # restricting rooting depth.
    (2, 1): 120.0,
    (2, 2):  90.0,
    # Podzol (3) — sandy, moderate anchorage; deep roots possible if no pan
    (3, 1): 102.0,
    (3, 2):  80.0,
    # Ironpan (4) — podzol with hard iron horizon limiting rooting depth
    (4, 1):  80.0,
    (4, 2):  62.0,
    # Brown earth/Gley intergrade (5) — periodically waterlogged; weaker
    (5, 1):  88.0,
    (5, 2):  68.0,
    # Peaty gley (6) — wet, organic, very weak anchorage (worst case)
    (6, 1):  56.0,
    (6, 2):  42.0,
}
# Calibration note: these values are the published-literature starting point
# (decision 5a).  The validation script src/corridor/stormfald_validate.py
# (decision 5c) recreates Mikkelsen's Table 4.1 stand inputs and compares
# predicted Ret_Per_Turn / Ret_Per_Break with the printed outputs; if the
# match is poor we will retune this table.

# Lines to process when --all-lines is passed.
# Scope re-extended on 2026-05-09 to the full Frederikshavn–Aalborg–Hobro
# corridor backbone within the 16-tile northern-Jutland GT bbox.
ALL_LINES = [
    "Vendsysselbanen",
    "Østjyske Længdebane",
]


# ── Phase 1: Allometric & critical wind speed ─────────────────────────────────

def dbh_from_height(
    h_m: np.ndarray,
    a: float = STORMFALD_PARAMS["allo_a"],
    b: float = STORMFALD_PARAMS["allo_b"],
) -> np.ndarray:
    """
    Estimate diameter at breast height from canopy height via power law.

    dbh_cm = a × h_m^b  →  returns dbh in metres.

    Parameters re-fitted (2026-05-09) by least-squares-in-log-space to
    the 15 *measured* H/D pairs in Mikkelsen (2007) Table 3.1 p. 14
    (Giesegaard sub-compartments).  Mean |err| = 3.32 %, max |err| =
    7.69 % across h ∈ [10.2, 24.0] m; signed mean = +0.08 % (unbiased).
    Reproduces the Stormfald UI default (h=12 m → dbh=12 cm) within 3 %
    (12.32 cm).  Audit: app/STORMFALD_DBH_REFIT_260509.md.

    Trees below 2 m are clamped to 2 m (keeps d > 1.3 in Eq 2.1).
    """
    h = np.clip(np.asarray(h_m, dtype=np.float64), 2.0, None)
    return (a * h ** b) / 100.0


def compute_uh_break(
    h_m: np.ndarray,
    p: dict = STORMFALD_PARAMS,
) -> np.ndarray:
    """
    Critical wind speed at the canopy top for stem breakage (Eq 2.1).

    Implements Mikkelsen (2007) Eq 2.1 / Gardiner, Suárez & Quine (2003):

        uh_break = (1/(k×D)) × sqrt(π×MOR×dbh³ / (32G(d−1.3)))
                              × sqrt(f_knot / (f_edge × f_CW))
                              × ln((h−d) / z₀)

    With d = d_ratio × h and z₀ = z0_ratio × h:
        ln((h−d)/z₀) = ln((1−d_ratio)/z0_ratio) — constant for all heights.
        For d_ratio=0.75, z0_ratio=0.05: ln(5) ≈ 1.609.

    Trees below 2 m are clamped (avoids d < 1.3 in denominator).
    Returns float32 array in m/s.
    """
    h   = np.clip(np.asarray(h_m, dtype=np.float64), 2.0, None)
    dbh = dbh_from_height(h, p["allo_a"], p["allo_b"])
    d   = p["d_ratio"] * h
    z0  = p["z0_ratio"] * h

    stem_resistance = np.pi * p["MOR_Pa"] * dbh ** 3 / (32.0 * p["G"] * (d - 1.3))
    strength_factor = p["f_knot"] / (p["f_edge"] * p["f_CW"])
    log_profile     = np.log((h - d) / z0)

    uh = (1.0 / (p["k"] * p["D_m"])) \
         * np.sqrt(stem_resistance) \
         * np.sqrt(strength_factor) \
         * log_profile

    return uh.astype(np.float32)


# ── Phase 2: Return period & combined risk ────────────────────────────────────

def compute_return_period(
    uh_break: np.ndarray,
    A_h: np.ndarray,
    k: np.ndarray,
    h_m: np.ndarray,
    periods_per_year: int = PERIODS_PER_YEAR,
    max_yr: float = MAX_RETURN_PERIOD_YR,
    min_h: float = MIN_HAZARD_HEIGHT_M,
) -> np.ndarray:
    """
    Weibull exceedance probability → return period in years (Eq 2.3).

    P_10min = exp(−(uh_break / A_h)^k)
    T_yr    = 1 / (P_10min × periods_per_year)
    T_capped = min(T_yr, max_yr)   [Stormfald cap: 200 years]

    Trees below min_h (MIN_HAZARD_HEIGHT_M = 5 m) are assigned T = max_yr:
      • The ForestGALES stem-breakage model was calibrated on 10–30 m
        plantation conifers; applying it to 3–5 m scrub gives unrealistically
        low uh_break (thin allometric dbh) and therefore spurious sub-1-year
        return periods.
      • Trees < 5 m are already zeroed by reach_factor, so this cap has no
        net effect on stormfald_risk but keeps return_period_yr interpretable.

    Returns float32 array (years).
    """
    h  = np.asarray(h_m,    dtype=np.float64)
    uh = np.asarray(uh_break, dtype=np.float64)
    A  = np.asarray(A_h,    dtype=np.float64).clip(0.1)   # guard zero
    k_ = np.asarray(k,      dtype=np.float64)

    exponent = (uh / A) ** k_
    p_fail   = np.exp(-exponent)

    # Where p_fail underflows to 0, assign the maximum return period directly
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        T_raw = np.where(p_fail > 0, 1.0 / (p_fail * periods_per_year), max_yr)

    T_capped = np.minimum(T_raw, max_yr)
    T_capped = np.where(h < min_h, max_yr, T_capped)

    return T_capped.astype(np.float32)


def compute_stormfald_risk(
    T_yr: np.ndarray,
    dist_m: np.ndarray,
    h_m: np.ndarray,
    max_yr: float = MAX_RETURN_PERIOD_YR,
) -> np.ndarray:
    """
    Combined Stormfald risk score (0–1).

    breakage_score = 1 − log10(T_capped) / log10(max_yr)
        T = 200y (max) → 0.0   (stable — no breakage risk)
        T = 18y        → 0.45  (Mikkelsen's 'at risk' threshold)
        T = 1y         → 1.0   (maximum breakage risk)

    stormfald_risk = reach_factor(dist, h) × breakage_score

    reach_factor zeros out trees < MIN_HAZARD_HEIGHT_M and trees that
    geometrically cannot fall onto the track (h < dist), so no separate
    height filter is needed here.
    """
    T  = np.clip(np.asarray(T_yr, dtype=np.float64), 1.0, max_yr)
    breakage_score = 1.0 - np.log10(T) / np.log10(max_yr)

    rf = _reach_factor(dist_m, h_m).astype(np.float64)

    return (rf * breakage_score).clip(0.0, 1.0).astype(np.float32)


def classify_stormfald_risk(scores: np.ndarray) -> list[str]:
    """Map stormfald_risk scores to risk class labels."""
    scores = np.asarray(scores, dtype=float)
    labels = np.empty(len(scores), dtype=object)
    for cls, (lo, hi) in STORMFALD_RISK_THRESHOLDS.items():
        labels[(scores >= lo) & (scores < hi)] = cls
    return labels.tolist()


def breakage_score_from_T(
    T_yr: np.ndarray,
    max_yr: float = MAX_RETURN_PERIOD_YR,
) -> np.ndarray:
    """
    Map a return period (years) to a 0–1 risk score.

    score = 1 − log10(T_capped) / log10(max_yr)
        T = 200y → 0.0 (stable),  T = 18y → 0.45,  T ≤ 1y → 1.0

    Same mapping for breakage and overturning return periods — the input
    is a return period regardless of failure mode.
    """
    T = np.clip(np.asarray(T_yr, dtype=np.float64), 1.0, max_yr)
    return (1.0 - np.log10(T) / np.log10(max_yr)).astype(np.float32)


# ── Phase 3: Overturning ──────────────────────────────────────────────────────

def stem_weight_kg(
    h_m: np.ndarray,
    dbh_m: np.ndarray,
    form_factor: float = STEM_FORM_FACTOR_NORWAY_SPRUCE,
    rho_wood: float = STEM_DENSITY_NORWAY_SPRUCE_KG_M3,
) -> np.ndarray:
    """
    Stem weight via the form-factor approach used by ForestGALES / Stormfald.

        SW = π × (dbh/2)² × h × form_factor × ρ_wood

    Defaults are Norway spruce (decision 4a — uniform across all corridor
    points to match Mikkelsen's monoculture-spruce test setup).
    """
    h = np.asarray(h_m, dtype=np.float64)
    d = np.asarray(dbh_m, dtype=np.float64)
    return (np.pi * (d / 2.0) ** 2 * h * form_factor * rho_wood).astype(np.float32)


def lookup_creg(
    mikkelsen_soil: np.ndarray,
    drainage: np.ndarray,
    table: dict[tuple[int, int], float] = C_REG_NORWAY_SPRUCE,
) -> np.ndarray:
    """
    Vectorised C_reg lookup for arrays of (soil, drainage) pairs.

    Unknown combinations fall back to Brown earth / average (1, 1).
    """
    # Coerce to float first so NaN sentinels survive into a single np.where pass;
    # then fill NaNs with the (1, 1) fallback key before casting to int.  Direct
    # int cast on a NaN-bearing array emits a RuntimeWarning under NumPy ≥ 1.24.
    soil_f  = np.asarray(mikkelsen_soil, dtype=float)
    drain_f = np.asarray(drainage,       dtype=float)
    soil_a  = np.where(np.isnan(soil_f),  1, soil_f).astype(int)
    drain_a = np.where(np.isnan(drain_f), 1, drain_f).astype(int)
    fallback = float(table[(1, 1)])
    out = np.full(soil_a.shape, fallback, dtype=np.float64)
    for (s, d), c in table.items():
        out[(soil_a == s) & (drain_a == d)] = float(c)
    return out


def compute_uh_over(
    h_m: np.ndarray,
    dbh_m: np.ndarray,
    mikkelsen_soil: np.ndarray,
    drainage: np.ndarray,
    p: dict = STORMFALD_PARAMS,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Critical wind speed at the canopy top for overturning (Eq 2.2).

        uh_over = (1/(k·D)) × √(C_reg × SW / (ρ × G × d))
                            × √(f_knot / (f_edge × f_CW))
                            × ln((h − d) / z₀)

    Trees below 2 m are clamped to 2 m (keeps d > 1.3 — same as breakage).
    Reuses the same f_edge=1.0 and f_CW=1.0 as breakage (decision 8 — same
    Dist.Edge=0 / no-snow setup as Mikkelsen p. 17).

    Returns (uh_over [m/s], stem_weight [kg]).
    """
    h    = np.clip(np.asarray(h_m, dtype=np.float64), 2.0, None)
    dbh  = np.asarray(dbh_m, dtype=np.float64)
    SW   = stem_weight_kg(h, dbh).astype(np.float64)
    Creg = lookup_creg(mikkelsen_soil, drainage)

    d   = p["d_ratio"]  * h
    z0  = p["z0_ratio"] * h

    anchor_resistance = Creg * SW / (p["rho"] * p["G"] * d)
    strength_factor   = p["f_knot"] / (p["f_edge"] * p["f_CW"])
    log_profile       = np.log((h - d) / z0)

    uh = (1.0 / (p["k"] * p["D_m"])) \
         * np.sqrt(anchor_resistance) \
         * np.sqrt(strength_factor) \
         * log_profile

    return uh.astype(np.float32), SW.astype(np.float32)


# ── Data-readiness check ──────────────────────────────────────────────────────

# Each entry: (column, friendly_label, upstream_step)
_PIPELINE_STAGES = [
    ("canopy_height_m",  "LiDAR canopy height",      "corridor.py"),
    ("dist_to_track_m",  "distance to track",        "corridor.py"),
    ("weibull_A_h",      "Weibull A projected to h", "wind_atlas.py (Phase 0, Branch 2 only)"),
    ("weibull_k",        "Weibull shape k",          "wind_atlas.py (Phase 0, Branch 2 only)"),
    ("mikkelsen_soil",   "Mikkelsen soil class",     "soil_atlas.py (Phase 3a, Branch 2 only)"),
    ("drainage",         "drainage class",           "soil_atlas.py (Phase 3a, Branch 2 only)"),
    ("potential_risk",   "binary proximity flag",    "stormfald.py Phase 1 (all cells)"),
    ("dbh_m",            "allometric dbh",           "stormfald.py Phase 1 (Branch 2)"),
    ("uh_break",         "uh_break (Eq 2.1)",        "stormfald.py Phase 1 (Branch 2)"),
    ("return_period_break_yr", "T_break (years)",    "stormfald.py Phase 2 (Branch 2)"),
    ("breakage_score",   "breakage score 0–1",       "stormfald.py Phase 2 (Branch 2)"),
    ("uh_over",          "uh_over (Eq 2.2)",         "stormfald.py Phase 3 (Branch 2)"),
    ("return_period_turn_yr",  "T_turn (years)",     "stormfald.py Phase 3 (Branch 2)"),
]


def print_readiness(df: pd.DataFrame, required: tuple[str, ...]) -> None:
    """
    Print a [✓]/[✗] readiness checklist showing which pipeline columns are
    present in the parquet and where missing ones come from.  Stages not
    relevant to the current step are listed as informational.
    """
    print("Pipeline readiness:")
    for col, label, stage in _PIPELINE_STAGES:
        marker = "✓" if col in df.columns else "✗"
        prefix = "REQ" if col in required else "   "
        print(f"  [{marker}] {prefix}  {col:<24s} — {label} ({stage})")
    print()


# ── Parquet enrichment ────────────────────────────────────────────────────────

def _stamp_score_mode_per_row(df: pd.DataFrame, branch2_mask: np.ndarray) -> None:
    """
    Per-row provenance tag in `score_mode`.

    Values:
        "stormfald_full"    — Phases 1 + 2 + 3 ran for this row (h ≥ 15 m)
        "proximity_binary"  — Branch 1 cell, only `potential_risk` is set (h < 15 m)
        "legacy"            — preserved from the legacy risk_factors composite

    Existing rows already tagged "legacy" by `risk_factors.py` are left alone:
    we only overwrite blanks or older Stormfald-derived tags.
    """
    if "score_mode" not in df.columns:
        df["score_mode"] = pd.Series([None] * len(df), dtype=object)

    new_mode = np.where(branch2_mask, SCORE_MODE_STORMFALD, SCORE_MODE_PROXIMITY)
    legacy_keep = df["score_mode"].astype(object).fillna("").to_numpy() == SCORE_MODE_LEGACY
    df["score_mode"] = np.where(legacy_keep, SCORE_MODE_LEGACY, new_mode)


def _stamp_score_mode(df: pd.DataFrame, mode: str) -> None:
    """Backwards-compatible scalar tagger (legacy callers only)."""
    valid = {SCORE_MODE_STORMFALD, SCORE_MODE_PROXIMITY, SCORE_MODE_LEGACY}
    if mode not in valid:
        raise ValueError(f"score_mode must be one of {valid}, got {mode!r}")
    df["score_mode"] = mode


def add_uh_break_to_corridor(
    line_name: str = DEFAULT_LINE_NAME,
    gt_parquet: Path | None = None,
) -> pd.DataFrame:
    """
    Phase 1: compute `dbh_m` and `uh_break` for **Branch 2** cells only
    (h ≥ STORMFALD_MIN_HEIGHT_M = 15 m), write the `potential_risk` flag for
    every cell, and stamp `score_mode` per row.

    Branch 1 cells (h < 15 m) get NaN in `dbh_m` / `uh_break` — Stormfald is
    not applicable below the calibrated range.
    """
    paths = corridor_paths(line_name, REPO_ROOT)
    if gt_parquet is None:
        gt_parquet = paths["gt_parquet"]
    gt_parquet = Path(gt_parquet)

    print(f"\n{'='*60}")
    print(f"Stormfald — Phase 1: Critical Wind Speed (uh_break)")
    print(f"  Line   : {line_name}")
    print(f"  Params : MOR={STORMFALD_PARAMS['MOR_Pa']/1e6:.0f} MPa  "
          f"G={STORMFALD_PARAMS['G']}  D={STORMFALD_PARAMS['D_m']} m  "
          f"f_knot={STORMFALD_PARAMS['f_knot']}  "
          f"f_edge={STORMFALD_PARAMS['f_edge']}")
    print(f"  Gate   : h ≥ {STORMFALD_MIN_HEIGHT_M:.0f} m  (Mikkelsen 2007 p. 13)")
    print(f"{'='*60}\n")

    df = pd.read_parquet(gt_parquet)
    print(f"Loaded {len(df):,} points")
    print_readiness(df, required=("canopy_height_m", "dist_to_track_m",
                                  "weibull_A_h", "weibull_k"))

    missing = [c for c in ("weibull_A_h", "weibull_k", "dist_to_track_m") if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"Missing columns {missing} — run wind_atlas.py (Phase 0) first."
        )

    h_all    = df["canopy_height_m"].to_numpy()
    dist_all = df["dist_to_track_m"].to_numpy()
    b2       = stormfald_branch_mask(h_all)
    n_total  = len(df)
    n_b2     = int(b2.sum())
    n_b1     = n_total - n_b2

    print(f"Branch split:")
    print(f"  Branch 2 (h ≥ {STORMFALD_MIN_HEIGHT_M:.0f} m, Stormfald): "
          f"{n_b2:,} ({n_b2/n_total*100:.2f}%)")
    print(f"  Branch 1 (h < {STORMFALD_MIN_HEIGHT_M:.0f} m, proximity): "
          f"{n_b1:,} ({n_b1/n_total*100:.2f}%)")

    # Geometric reach flag for ALL cells (Branch 1's primary signal)
    potential = compute_potential_risk(h_all, dist_all)
    print(f"  potential_risk = (h ≥ d): {int(potential.sum()):,} cells flagged")

    # dbh + uh_break only for Branch 2; NaN otherwise
    dbh_full = np.full(n_total, np.nan, dtype=np.float64)
    uh_full  = np.full(n_total, np.nan, dtype=np.float64)
    if n_b2 > 0:
        h_b2     = h_all[b2]
        dbh_b2   = dbh_from_height(h_b2)
        uh_b2    = compute_uh_break(h_b2)
        dbh_full[b2] = dbh_b2
        uh_full[b2]  = uh_b2
        print(f"\nBranch 2 stats:")
        print(f"  dbh:      {(dbh_b2*100).min():.1f} – {(dbh_b2*100).max():.1f} cm  "
              f"(mean {(dbh_b2*100).mean():.1f} cm)")
        print(f"  uh_break: {uh_b2.min():.1f} – {uh_b2.max():.1f} m/s  "
              f"(mean {uh_b2.mean():.1f} m/s)")
        A_h_b2 = df.loc[b2, "weibull_A_h"].to_numpy()
        pct_above = (uh_b2 > A_h_b2).mean() * 100
        print(f"  uh_break > A_h: {pct_above:.1f}% of Branch 2 cells")

    for col in ("dbh_m", "uh_break", "potential_risk"):
        if col in df.columns:
            df = df.drop(columns=[col])

    df["dbh_m"]          = np.round(dbh_full, 4)
    df["uh_break"]       = np.round(uh_full, 2)
    df["potential_risk"] = potential

    _stamp_score_mode_per_row(df, b2)

    df.to_parquet(gt_parquet, index=False)
    print(f"\nSaved → {gt_parquet}  (added dbh_m, uh_break, potential_risk, score_mode)")
    return df


def add_risk_to_corridor(
    line_name: str = DEFAULT_LINE_NAME,
    gt_parquet: Path | None = None,
) -> pd.DataFrame:
    """
    Phase 2: compute breakage return period and `breakage_score` for
    **Branch 2** cells only (h ≥ STORMFALD_MIN_HEIGHT_M = 15 m).
    Branch 1 cells get NaN.

    Combined `stormfald_risk` / `stormfald_class` are written by Phase 3.
    """
    paths = corridor_paths(line_name, REPO_ROOT)
    if gt_parquet is None:
        gt_parquet = paths["gt_parquet"]
    gt_parquet = Path(gt_parquet)

    print(f"\n{'='*60}")
    print(f"Stormfald — Phase 2: Breakage Return Period")
    print(f"  Line      : {line_name}")
    print(f"  Periods/yr: {PERIODS_PER_YEAR:,}  (10-min intervals)")
    print(f"  Max T     : {MAX_RETURN_PERIOD_YR:.0f} years (Stormfald cap)")
    print(f"  Gate      : h ≥ {STORMFALD_MIN_HEIGHT_M:.0f} m")
    print(f"{'='*60}\n")

    df = pd.read_parquet(gt_parquet)
    print(f"Loaded {len(df):,} points")
    print_readiness(df, required=("canopy_height_m", "uh_break",
                                  "weibull_A_h", "weibull_k"))

    missing = [c for c in ("uh_break", "weibull_A_h", "weibull_k",
                           "canopy_height_m")
               if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"Missing columns {missing} — run Phase 0 (wind_atlas.py) and "
            f"Phase 1 (stormfald.py --phase1-only) first."
        )

    h_all   = df["canopy_height_m"].to_numpy()
    b2      = stormfald_branch_mask(h_all)
    n_total = len(df)
    n_b2    = int(b2.sum())

    T_break_full = np.full(n_total, np.nan, dtype=np.float64)
    bs_full      = np.full(n_total, np.nan, dtype=np.float64)

    if n_b2 > 0:
        h_b2   = h_all[b2]
        uh_b2  = df.loc[b2, "uh_break"].to_numpy()
        A_h_b2 = df.loc[b2, "weibull_A_h"].to_numpy()
        k_b2   = df.loc[b2, "weibull_k"].to_numpy()

        print(f"Computing breakage return periods on {n_b2:,} Branch 2 cells …")
        T_break_b2 = compute_return_period(uh_b2, A_h_b2, k_b2, h_b2,
                                           min_h=STORMFALD_MIN_HEIGHT_M)
        bs_b2      = breakage_score_from_T(T_break_b2)

        T_break_full[b2] = T_break_b2
        bs_full[b2]      = bs_b2

        print(f"  T_break: "
              f"p10={np.percentile(T_break_b2, 10):.0f}  "
              f"p25={np.percentile(T_break_b2, 25):.0f}  "
              f"p50={np.percentile(T_break_b2, 50):.0f}  "
              f"p75={np.percentile(T_break_b2, 75):.0f} yr")
        at_risk = int((T_break_b2 < 200).sum())
        mik_threshold = int((T_break_b2 <= 18).sum())
        print(f"  T_break < 200y (any risk) : {at_risk:,} ({at_risk/n_b2*100:.1f}%)")
        print(f"  T_break ≤ 18y  (Mikkelsen at-risk): {mik_threshold:,} "
              f"({mik_threshold/n_b2*100:.1f}%)")

    for col in ("return_period_break_yr", "breakage_score"):
        if col in df.columns:
            df = df.drop(columns=[col])

    df["return_period_break_yr"] = np.round(T_break_full, 1)
    df["breakage_score"]         = np.round(bs_full, 4)

    df.to_parquet(gt_parquet, index=False)
    print(f"\nSaved → {gt_parquet}  (added return_period_break_yr, breakage_score)")
    return df


def add_overturning_to_corridor(
    line_name: str = DEFAULT_LINE_NAME,
    gt_parquet: Path | None = None,
) -> pd.DataFrame:
    """
    Phase 3: compute overturning critical wind speed, return period, and the
    combined Stormfald risk (min of breakage / overturning return periods)
    for **Branch 2** cells only.  Branch 1 cells stay NaN / None.

    Reads from corridor_gt.parquet — requires Phases 0, 1, 2, 3a (soil_atlas)
    columns.  Writes back to the same file.
    """
    paths = corridor_paths(line_name, REPO_ROOT)
    if gt_parquet is None:
        gt_parquet = paths["gt_parquet"]
    gt_parquet = Path(gt_parquet)

    print(f"\n{'='*60}")
    print(f"Stormfald — Phase 3: Overturning Risk")
    print(f"  Line       : {line_name}")
    print(f"  C_reg table: Norway spruce (Nicoll & Gardiner 2003 / Hale 2015)")
    print(f"  SW model   : form-factor "
          f"{STEM_FORM_FACTOR_NORWAY_SPRUCE} × ρ "
          f"{STEM_DENSITY_NORWAY_SPRUCE_KG_M3:.0f} kg/m³")
    print(f"  Gate       : h ≥ {STORMFALD_MIN_HEIGHT_M:.0f} m")
    print(f"{'='*60}\n")

    df = pd.read_parquet(gt_parquet)
    print(f"Loaded {len(df):,} points")

    required = ("dbh_m", "uh_break", "weibull_A_h", "weibull_k",
                "canopy_height_m", "dist_to_track_m",
                "mikkelsen_soil", "drainage", "return_period_break_yr")
    print_readiness(df, required=required)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"Missing columns {missing}.  Required pipeline order:\n"
            f"  1) wind_atlas.py     (Phase 0)\n"
            f"  2) soil_atlas.py     (Phase 3a — soil sampling)\n"
            f"  3) stormfald.py --phase1-only  (Phase 1)\n"
            f"  4) stormfald.py --phases12     (Phase 2)\n"
            f"  5) stormfald.py        (Phase 3 — this step)"
        )

    h_all     = df["canopy_height_m"].to_numpy()
    dist_all  = df["dist_to_track_m"].to_numpy()
    b2        = stormfald_branch_mask(h_all)
    n_total   = len(df)
    n_b2      = int(b2.sum())

    SW_full        = np.full(n_total, np.nan, dtype=np.float64)
    uh_over_full   = np.full(n_total, np.nan, dtype=np.float64)
    T_turn_full    = np.full(n_total, np.nan, dtype=np.float64)
    overturn_full  = np.full(n_total, np.nan, dtype=np.float64)
    T_combined_full = np.full(n_total, np.nan, dtype=np.float64)
    sf_risk_full   = np.full(n_total, np.nan, dtype=np.float64)
    sf_class_full  = np.array([None] * n_total, dtype=object)

    if n_b2 > 0:
        h_b2     = h_all[b2]
        dist_b2  = dist_all[b2]
        dbh_b2   = df.loc[b2, "dbh_m"].to_numpy()
        A_h_b2   = df.loc[b2, "weibull_A_h"].to_numpy()
        k_b2     = df.loc[b2, "weibull_k"].to_numpy()
        soil_b2  = df.loc[b2, "mikkelsen_soil"].to_numpy()
        drain_b2 = df.loc[b2, "drainage"].to_numpy()
        T_break_b2 = df.loc[b2, "return_period_break_yr"].to_numpy()
        bs_b2      = df.loc[b2, "breakage_score"].to_numpy()

        print(f"Computing overturning on {n_b2:,} Branch 2 cells …")
        uh_over_b2, SW_b2 = compute_uh_over(h_b2, dbh_b2, soil_b2, drain_b2)
        print(f"  SW     : {SW_b2.min():.0f} – {SW_b2.max():.0f} kg  (mean {SW_b2.mean():.0f} kg)")
        print(f"  uh_over: {uh_over_b2.min():.1f} – {uh_over_b2.max():.1f} m/s  "
              f"(mean {uh_over_b2.mean():.1f} m/s)")

        T_turn_b2 = compute_return_period(uh_over_b2, A_h_b2, k_b2, h_b2,
                                          min_h=STORMFALD_MIN_HEIGHT_M)
        overturn_b2 = breakage_score_from_T(T_turn_b2)

        # Combined: stand-level return period is the minimum (Mikkelsen p. 26)
        T_combined_b2 = np.minimum(T_break_b2, T_turn_b2).astype(np.float64)
        risk_score_b2 = np.maximum(bs_b2, overturn_b2).astype(np.float64)
        rf_b2 = _reach_factor(dist_b2, h_b2).astype(np.float64)
        stormfald_risk_b2 = np.clip(rf_b2 * risk_score_b2, 0.0, 1.0)
        stormfald_class_b2 = classify_stormfald_risk(stormfald_risk_b2)

        SW_full[b2]         = SW_b2
        uh_over_full[b2]    = uh_over_b2
        T_turn_full[b2]     = T_turn_b2
        overturn_full[b2]   = overturn_b2
        T_combined_full[b2] = T_combined_b2
        sf_risk_full[b2]    = stormfald_risk_b2
        sf_class_full[b2]   = np.array(stormfald_class_b2, dtype=object)

        # Mode dominance among Branch 2 cells.  Both T_turn and T_break clamp at
        # MAX_RETURN_PERIOD_YR; cells that hit the cap on *both* sides aren't
        # really "bound" by either pathway — they are inert.  Report them in their
        # own category so the binding split is interpretable when the breakage
        # tail underflows (see app/WIP/PIPELINE_ISSUES_260504.md §A1).
        both_inert = (T_turn_b2 >= MAX_RETURN_PERIOD_YR) & (T_break_b2 >= MAX_RETURN_PERIOD_YR)
        turn_dom   = (T_turn_b2  < T_break_b2) & ~both_inert
        break_dom  = (T_break_b2 < T_turn_b2)  & ~both_inert
        n_b2       = max(len(T_turn_b2), 1)
        print(f"\nMode dominance among Branch 2 cells:")
        print(f"  Overturning binds              : "
              f"{int(turn_dom.sum()):,} ({turn_dom.sum()/n_b2*100:.1f}%)")
        print(f"  Breakage binds                 : "
              f"{int(break_dom.sum()):,} ({break_dom.sum()/n_b2*100:.1f}%)")
        print(f"  Both at 200-yr cap (inert)     : "
              f"{int(both_inert.sum()):,} ({both_inert.sum()/n_b2*100:.1f}%)")

    new_cols = ("stem_weight_kg", "uh_over",
                "return_period_turn_yr", "overturn_score",
                "return_period_yr", "stormfald_risk", "stormfald_class")
    for col in new_cols:
        if col in df.columns:
            df = df.drop(columns=[col])

    df["stem_weight_kg"]        = np.round(SW_full, 1)
    df["uh_over"]               = np.round(uh_over_full, 2)
    df["return_period_turn_yr"] = np.round(T_turn_full, 1)
    df["overturn_score"]        = np.round(overturn_full, 4)
    df["return_period_yr"]      = np.round(T_combined_full, 1)
    df["stormfald_risk"]        = np.round(sf_risk_full, 4)
    df["stormfald_class"]       = sf_class_full

    _stamp_score_mode_per_row(df, b2)

    counts = pd.Series(sf_class_full).value_counts(dropna=True)
    print(f"\nCombined Stormfald risk distribution (Branch 2 cells, n={n_b2:,}):")
    for cls in ["very_high", "high", "medium", "low"]:
        n = int(counts.get(cls, 0))
        denom = max(n_b2, 1)
        print(f"  {cls:10s}: {n:6,}  ({n/denom*100:.1f}%)")

    n_proximity = int((~b2 & df["potential_risk"].astype(bool).to_numpy()).sum()) \
                   if "potential_risk" in df.columns else 0
    print(f"  potential_risk (h<{STORMFALD_MIN_HEIGHT_M:.0f} m, h≥d): {n_proximity:,}")

    df.to_parquet(gt_parquet, index=False)
    print(f"\nSaved → {gt_parquet}  "
          f"(added stem_weight_kg, uh_over, return_period_turn_yr, "
          f"overturn_score, return_period_yr, stormfald_risk, stormfald_class)")
    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def run(
    line_name: str = DEFAULT_LINE_NAME,
    all_lines: bool = False,
    phase1_only: bool = False,
    f_edge: float | None = None,
) -> None:
    if f_edge is not None:
        STORMFALD_PARAMS["f_edge"] = float(f_edge)

    print(f"\n{'='*60}")
    print("Stormfald — Wind Risk Pipeline (Phases 1, 2 & 3)")
    print(f"  f_edge = {STORMFALD_PARAMS['f_edge']:.2f}  "
          f"(config default {STORMFALD_F_EDGE:.2f}; "
          f"{'overridden via --f-edge' if f_edge is not None else 'using default'})")
    print(f"  Branch gate: h ≥ {STORMFALD_MIN_HEIGHT_M:.0f} m (proximity model below)")
    print(f"{'='*60}\n")

    lines = ALL_LINES if all_lines else [line_name]

    for ln in lines:
        add_uh_break_to_corridor(line_name=ln)
        if phase1_only:
            continue
        add_risk_to_corridor(line_name=ln)
        add_overturning_to_corridor(line_name=ln)

    if phase1_only:
        print("\nDone (Phase 1 only). Run without --phase1-only for return periods.")
    else:
        print("\nDone (Phases 1 + 2 + 3). "
              "Rebuild grids with grid.py to propagate new risk columns.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stormfald wind risk pipeline (Phases 1, 2 & 3) "
                    "with the 15 m proximity branch."
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--line-name", default=DEFAULT_LINE_NAME)
    g.add_argument("--all-lines", action="store_true",
                   help="Process every line in ALL_LINES (Vendsysselbanen + Østjyske Længdebane)")
    p.add_argument("--phase1-only", action="store_true",
                   help="Compute uh_break + potential_risk only; skip return periods and overturning")
    p.add_argument("--f-edge", type=float, default=None,
                   help=f"Override edge-exposure factor f_edge (default: "
                        f"config.STORMFALD_F_EDGE = {STORMFALD_F_EDGE})")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(
        line_name=args.line_name,
        all_lines=args.all_lines,
        phase1_only=args.phase1_only,
        f_edge=args.f_edge,
    )
