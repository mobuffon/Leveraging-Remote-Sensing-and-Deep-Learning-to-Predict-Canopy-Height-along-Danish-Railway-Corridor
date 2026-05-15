"""
Phase 3a — GEUS Jordartskort (Surface Geology) sampling for Stormfald
=======================================================================
Samples the Danish Surface Geology 1:25,000 v7.1 (GEUS) at corridor points
and crosswalks each lithology code to the 6-category soil classification
that Mikkelsen (2007) used as input to Stormfald (Table 4.1, Eq 2.2).

GEUS dataset:
    Danmarks Digitale Jordartskort 1:25,000 version 7.1
    DOI: 10.22008/FK2/SQI9ZB  (CC-BY-4.0, free)
    Source: Geological Survey of Denmark and Greenland (GEUS)
    Local cache: data/soil/geus_jordartskort_25000_v7_1/QGIS/Jordart_25000_v7_1.shp
    CRS: EPSG:25832 (matches corridor data — no reprojection needed)

Mikkelsen's 6 soil codes (Table 4.1, p. 27):
    1 — Brown earth                 (mineral, well-drained, e.g. ML in fig 3.16)
    2 — Intergrade (BE-ironpan)     (mineral, podzolised, with iron pan)
    3 — Podzol                      (acidic, sandy/gravelly, free-draining)
    4 — Ironpan                     (podzol with cemented iron horizon)
    5 — Intergrade (BE/Gley)        (mineral, periodically waterlogged)
    6 — Peaty gley                  (organic-rich, waterlogged, e.g. FT)

Crosswalk strategy
------------------
GEUS codes are *lithology* (parent material).  Mikkelsen's codes are *soil
type* (genesis × drainage).  The mapping uses the Danish convention where
parent material + topography + drainage together imply the soil type:

    Sandy / gravelly substrates       → Podzol (3)
    Clayey / silty till substrates    → Brown earth (1)
    Organic-rich (peat, gyttja)       → Peaty gley (6)
    Clay / gleyed mineral substrates  → BE/Gley intergrade (5)
    Limestone / chalk parent          → Brown earth (1)

Codes 2 (BE-ironpan) and 4 (Ironpan) require detection of subsurface iron
horizons that GEUS Jordartskort does not capture; Mikkelsen never used
these in Table 4.1, so we don't synthesise them either.

Drainage: set to 1 ("average") for every point — same default Mikkelsen used
for almost all stands, because no historical drainage records existed
(p. 16).  Documented limitation; can be refined with hydrological data
later (e.g. wetness index from DEM, or proximity to GEUS gleyed lithology).

Usage:
    python -m src.corridor.soil_atlas --line-name "Lunderskov-Esbjerg-banen"
    python -m src.corridor.soil_atlas --all-lines
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

from .config import (  # noqa: E402
    DEFAULT_LINE_NAME,
    STORMFALD_MIN_HEIGHT_M,
    corridor_paths,
)

# ── Paths ─────────────────────────────────────────────────────────────────────

JORDARTSKORT_DIR: Path = REPO_ROOT / "app" / "data" / "soil" / "geus_jordartskort_25000_v7_1"
JORDARTSKORT_SHP: Path = JORDARTSKORT_DIR / "QGIS" / "Jordart_25000_v7_1.shp"

# Scope re-extended on 2026-05-09 to the full Frederikshavn–Aalborg–Hobro
# corridor backbone within the 16-tile northern-Jutland GT bbox.
ALL_LINES = [
    "Vendsysselbanen",
    "Østjyske Længdebane",
]

# ── Crosswalk: GEUS lithology → Mikkelsen soil category ──────────────────────
#
# Keys are the canonical 2-letter (or 3-letter) GEUS code parsed from `jsym1`.
# Values are Mikkelsen's soil codes 1–6 (see module docstring).
#
# Compound codes such as "DS-DG" or "ML-MG" use the *first* component (the
# top layer of the local sequence — usually the most relevant for surface
# rooting).  The polygon attribute `Sediment_t` already collapses many of
# these to their primary lithology label, so we use the leading code from
# `jsym1` directly.

GEUS_TO_MIKKELSEN: dict[str, int] = {
    # ── 1 — Brown earth (mineral, well-drained) ──────────────────────────
    "ML": 1,    # Clayey till   — Mikkelsen fig 3.16 example for code 1
    "MI": 1,    # Silty till
    "MV": 1,    # Alternating till beds
    "KML": 1,   # Limey clayey till
    "KMS": 1,   # Limey sandy till  (mineral; well-drained)
    "KMG": 1,   # Limey gravelly till
    "DI": 1,    # Glacial meltwater silt
    "DL": 1,    # Glacial meltwater clay
    "TI": 1,    # Proglacial meltwater silt
    "TL": 1,    # Proglacial meltwater clay
    "ZI": 1,    # Glaciolacustrine silt
    "ZL": 1,    # Glaciolacustrine clay
    "ZV": 1,    # Glaciolacustrine alternating beds
    "QG": 1,    # Interglacial saltwater gravel (consolidated, mineral)
    "QS": 1,    # Interglacial saltwater sand (consolidated)
    "QL": 1,    # Interglacial saltwater clay (consolidated)
    "YL": 1,    # Lateglacial saltwater clay (consolidated)
    "YS": 1,    # Lateglacial saltwater sand (consolidated)
    "YG": 1,    # Lateglacial saltwater gravel
    "YP": 1,    # Lateglacial saltwater gyttja (older, mineralised)
    "BK": 1,    # Danian bryozoan/coral limestone (well-drained)
    "K":  1,    # Chalk and limestone
    "SK": 1,    # Campanian-Maastrichtian chalk
    "ZK": 1,    # Danian chalk / chalk and flint
    "PKV": 1,   # Pre-Quaternary (default to BE)

    # ── 3 — Podzol (acidic, sandy/gravelly, free-draining) ───────────────
    "MS": 3,    # Sandy till
    "MG": 3,    # Gravelly till
    "DS": 3,    # Glacial meltwater sand
    "DG": 3,    # Glacial meltwater gravel
    "DV": 3,    # Glacial meltwater alternating sand/gravel
    "TS": 3,    # Proglacial meltwater sand
    "TG": 3,    # Proglacial meltwater gravel
    "TV": 3,    # Proglacial meltwater alternating
    "ZG": 3,    # Glaciolacustrine gravel
    "ZS": 3,    # Glaciolacustrine sand
    "ES": 3,    # Aeolian sand
    "EK": 3,    # Aeolian dune sand
    "FS": 3,    # Freshwater sand
    "FG": 3,    # Freshwater gravel
    "S":  3,    # Generic "sand" label
    "G":  3,    # Generic "gravel" label
    "KS": 3,    # Miocene quartz sand
    "GS": 3,    # Oligocene/Miocene/Pliocene mica sand

    # ── 5 — Brown earth/Gley intergrade (mineral, periodically wet) ──────
    "FI": 5,    # Freshwater silt   (alluvial, periodically gleyed)
    "FL": 5,    # Freshwater clay   (alluvial)
    "FV": 5,    # Freshwater alternating beds
    "FHL": 5,   # Delta clay
    "FHS": 5,   # Delta sand   (deltaic; partially gleyed)
    "FHG": 5,   # Delta gravel
    "HL": 5,    # Saltwater clay (marine, periodically gleyed)
    "HI": 5,    # Saltwater silt
    "HG": 5,    # Saltwater gravel (marine; mineral but coastal-wet)
    "HS": 5,    # Saltwater sand  (marine)
    "HSG": 5,   # Saltwater shell gravel
    "HV": 5,    # Saltwater alternating beds, marsh
    "GL": 5,    # Oligocene/Miocene/Pliocene mica clay
    "GV": 5,    # Oligocene/Miocene/Pliocene alternating layers
    "GC": 5,    # Brown coal (organic-mineral mix)
    "OL": 5,    # Oligocene clay
    "PL": 5,    # Selandian (Paleocene) clay
    "PS": 5,    # Selandian (Paleocene) sand
    "RL": 5,    # Eocene Røsnæs clay
    "LL": 5,    # Eocene plastic clay
    "SL": 5,    # Eocene Søvind marl
    "ED": 5,    # Eocene diatomite
    "EE": 5,    # Eocene volcanic ash

    # ── 6 — Peaty gley (organic-rich, waterlogged) ───────────────────────
    "FT": 6,    # Freshwater peat — Mikkelsen fig 3.16 example for code 6
    "FP": 6,    # Freshwater gyttja (organic lake mud)
    "FK": 6,    # Tufa, bog- and lake marl (organic-carbonate)
    "FJ": 6,    # Ocher and bog iron (bog-derived)
    "HT": 6,    # Saltwater peat (coastal wet organic)
    "HP": 6,    # Saltwater gyttja
    "IT": 6,    # Interglacial freshwater peat
}

# Polygons with these GEUS codes are masked to NaN (excluded from analysis).
# All are anthropogenic/water/missing-data classes that should not contain
# corridor vegetation in the first place.
EXCLUDED_GEUS_CODES: set[str] = {
    "BY",   # Town
    "SØ",   # Freshwater body
    "HAV",  # Sea
    "TA",   # Technical / artificial construction
    "RÅ",   # Active pit
    "LRÅ",  # Abandoned pit
    "LSL",  # Landslide
    "O",    # Land fill
    "X",    # Bed unknown
    "IA",   # No access
    "WA",   # Water
    "MD",   # Misc dump
    "LR",   # Abandoned pit (variant)
    "LRP",  # Abandoned pit (variant)
}

# Default Mikkelsen soil for any code not in the crosswalk and not excluded.
# Brown earth (1) is the most common Danish soil and the most conservative
# default (highest C_reg → lowest predicted overturning risk; if anything we
# under-warn rather than over-warn for unmapped lithologies).
DEFAULT_MIKKELSEN_SOIL: int = 1

# Drainage default — Mikkelsen p. 16 used "average drainage" (code 1) for all
# stands except the few he had specific records for (152d North/South, 152f,
# 156a → poor drainage = code 2).  We follow the same default.
DEFAULT_DRAINAGE: int = 1


# ── Helpers ──────────────────────────────────────────────────────────────────

def _primary_geus_code(jsym1: str | None) -> str | None:
    """
    Return the canonical leading GEUS lithology code from a `jsym1` value.

    Compound codes use '-' as a separator (e.g. "DS-DG", "ML-MG").  We take
    the first component as the primary surface lithology — that's the layer
    nearest the rooting zone for most Danish forest soils.
    """
    if jsym1 is None or (isinstance(jsym1, float) and np.isnan(jsym1)):
        return None
    s = str(jsym1).strip()
    if not s:
        return None
    return s.split("-")[0].strip()


def crosswalk_to_mikkelsen(geus_codes: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Map a Series of `jsym1` GEUS codes to (mikkelsen_soil, exclusion_flag).

    Returns:
        mikkelsen_soil  — pd.Series[int]   (1, 3, 5, or 6; default 1)
        excluded        — pd.Series[bool]  (True for water/town/pit/no-data)
    """
    primary = geus_codes.map(_primary_geus_code)
    excluded = primary.isin(EXCLUDED_GEUS_CODES) | primary.isna()
    mikkelsen = primary.map(GEUS_TO_MIKKELSEN).fillna(DEFAULT_MIKKELSEN_SOIL).astype(int)
    return mikkelsen, excluded


# ── Spatial join ─────────────────────────────────────────────────────────────

def sample_jordartskort_at_points(
    df: pd.DataFrame,
    soil_shp: Path = JORDARTSKORT_SHP,
    bbox_buffer_m: float = 5_000.0,
) -> pd.DataFrame:
    """
    Spatial-join corridor points (x_utm, y_utm) onto GEUS soil polygons.

    Reads only the polygons within the corridor bounding box (+buffer) to
    keep memory bounded — the full national shapefile is 371 MB / 200 k
    polygons.

    Returns a copy of `df` with three new columns:
        geus_soil_code   — primary jsym1 code (e.g. "ML", "DS", "FT")
        geus_lithology   — Sediment_t description from GEUS
        mikkelsen_soil   — int 1/3/5/6 per the crosswalk above
    Excluded codes (water/town/pit) get mikkelsen_soil = DEFAULT_MIKKELSEN_SOIL
    and a print warning at run time.
    """
    import geopandas as gpd
    from shapely.geometry import box

    if not soil_shp.exists():
        raise FileNotFoundError(
            f"GEUS Jordartskort shapefile not found: {soil_shp}\n"
            f"  Download from https://doi.org/10.22008/FK2/SQI9ZB\n"
            f"  Place QGIS.7z, extract, and ensure the path above exists."
        )

    # Build corridor bbox in EPSG:25832
    x = df["x_utm"].to_numpy()
    y = df["y_utm"].to_numpy()
    bbox = (
        x.min() - bbox_buffer_m, y.min() - bbox_buffer_m,
        x.max() + bbox_buffer_m, y.max() + bbox_buffer_m,
    )
    print(f"  Reading polygons in corridor bbox (+{bbox_buffer_m:.0f} m buffer) …")
    soil = gpd.read_file(soil_shp, bbox=bbox)
    print(f"    Loaded {len(soil):,} polygons (of 199,653 nationally)")
    if soil.crs is None or soil.crs.to_epsg() != 25832:
        soil = soil.to_crs("EPSG:25832")

    pts = gpd.GeoDataFrame(
        df[["x_utm", "y_utm"]].copy(),
        geometry=gpd.points_from_xy(x, y, crs="EPSG:25832"),
    )

    print(f"  Spatial-joining {len(pts):,} corridor points to soil polygons …")
    joined = gpd.sjoin(
        pts,
        soil[["jsym1", "Sediment_t", "geometry"]],
        how="left",
        predicate="within",
    )
    # Some points may fall outside polygons (coastal/no-data) — they get NaN.

    # Drop duplicates if a point hits a polygon boundary and matches multiple
    joined = joined[~joined.index.duplicated(keep="first")]
    joined = joined.reindex(df.index)

    out = df.copy()
    out["geus_soil_code"] = joined["jsym1"].astype(object)
    out["geus_lithology"] = joined["Sediment_t"].astype(object)
    mikkelsen, excluded = crosswalk_to_mikkelsen(out["geus_soil_code"])
    out["mikkelsen_soil"] = mikkelsen
    out["drainage"] = DEFAULT_DRAINAGE  # set uniformly (Mikkelsen p. 16)

    n_excl = int(excluded.sum())
    if n_excl > 0:
        print(f"  Excluded codes (town/water/pit/etc.): {n_excl:,} points "
              f"→ defaulted to mikkelsen_soil = {DEFAULT_MIKKELSEN_SOIL}")
    n_unmapped = int(((~excluded) & (~out["geus_soil_code"].map(_primary_geus_code).isin(GEUS_TO_MIKKELSEN))).sum())
    if n_unmapped > 0:
        print(f"  Unmapped GEUS codes: {n_unmapped:,} points "
              f"→ defaulted to mikkelsen_soil = {DEFAULT_MIKKELSEN_SOIL}")

    return out


# ── Enrich corridor_gt.parquet ───────────────────────────────────────────────

def add_soil_to_corridor(
    line_name: str = DEFAULT_LINE_NAME,
    gt_parquet: Path | None = None,
    soil_shp: Path = JORDARTSKORT_SHP,
) -> pd.DataFrame:
    """
    Sample GEUS Jordartskort at corridor points and write back to
    corridor_gt.parquet.

    Added columns:
        geus_soil_code   — leading GEUS lithology code (e.g. "ML")
        geus_lithology   — English name (e.g. "ML - Clayey till")
        mikkelsen_soil   — int 1/3/5/6 per the documented crosswalk
        drainage         — int 1 (universal "average drainage" default)
    """
    paths = corridor_paths(line_name, REPO_ROOT)
    if gt_parquet is None:
        gt_parquet = paths["gt_parquet"]
    gt_parquet = Path(gt_parquet)

    print(f"\n{'='*60}")
    print(f"VegRisk — GEUS Jordartskort Sampling")
    print(f"  Line   : {line_name}")
    print(f"  Input  : {gt_parquet.name}")
    print(f"  Source : {soil_shp.name}  (CRS: EPSG:25832)")
    print(f"{'='*60}\n")

    df = pd.read_parquet(gt_parquet)
    print(f"Loaded {len(df):,} points")

    # Gate widens to (GT_height ≥ 15) OR (predicted_height ≥ 15) when the
    # predicted column is available — so cells that flip into Branch 2 only
    # under the dashboard's "Model Predicted" toggle still get a real GEUS
    # soil sample, instead of falling through to a silent fillna later.
    # See PIPELINE_ISSUES_260504 §C5.
    h_all = df["canopy_height_m"].to_numpy()
    if "height_predicted" in df.columns:
        h_pred_all = df["height_predicted"].fillna(0.0).to_numpy()
        b2 = (h_all >= STORMFALD_MIN_HEIGHT_M) | (h_pred_all >= STORMFALD_MIN_HEIGHT_M)
        gate_desc = (
            f"Branch 2 gate (GT_h ≥ {STORMFALD_MIN_HEIGHT_M:.0f} m OR "
            f"predicted_h ≥ {STORMFALD_MIN_HEIGHT_M:.0f} m)"
        )
    else:
        b2 = h_all >= STORMFALD_MIN_HEIGHT_M
        gate_desc = f"Branch 2 gate (GT_h ≥ {STORMFALD_MIN_HEIGHT_M:.0f} m)"
    n_total = len(df)
    n_b2 = int(b2.sum())
    print(f"{gate_desc}: {n_b2:,} / {n_total:,} cells ({n_b2/max(n_total,1)*100:.2f}%)")

    if n_b2 == 0:
        for col in ("geus_soil_code", "geus_lithology", "mikkelsen_soil", "drainage"):
            df[col] = np.nan
        df.to_parquet(gt_parquet, index=False)
        print(f"\nSaved → {gt_parquet}  (no Branch 2 cells; soil columns left empty)")
        return df

    sub = df.loc[b2].reset_index(drop=False)  # keep original index in 'index' col
    sub_out = sample_jordartskort_at_points(sub, soil_shp=soil_shp)

    # Allocate full-length columns; fill Branch 2 rows from sub_out
    for col, default in (("geus_soil_code", None),
                         ("geus_lithology", None),
                         ("mikkelsen_soil", np.nan),
                         ("drainage",       np.nan)):
        df[col] = default
    df.loc[sub["index"].values, "geus_soil_code"] = sub_out["geus_soil_code"].values
    df.loc[sub["index"].values, "geus_lithology"] = sub_out["geus_lithology"].values
    df.loc[sub["index"].values, "mikkelsen_soil"] = sub_out["mikkelsen_soil"].values
    df.loc[sub["index"].values, "drainage"]       = sub_out["drainage"].values

    print("\nGEUS lithology distribution (Branch 2 only):")
    counts = df.loc[b2, "geus_soil_code"].value_counts(dropna=False).head(15)
    for code, n in counts.items():
        pct = n / n_b2 * 100
        print(f"  {str(code):8s}  n={n:7,}  ({pct:.1f}%)")

    print("\nMikkelsen soil distribution (Branch 2 only):")
    msc = df.loc[b2, "mikkelsen_soil"].dropna().astype(int).value_counts().sort_index()
    labels = {1: "Brown earth", 3: "Podzol", 5: "BE/Gley intergrade", 6: "Peaty gley"}
    for code, n in msc.items():
        pct = n / n_b2 * 100
        print(f"  {int(code)} ({labels.get(int(code), '?'):20s}): "
              f"n={n:7,}  ({pct:.1f}%)")

    df.to_parquet(gt_parquet, index=False)
    print(f"\nSaved → {gt_parquet}  "
          f"(added geus_soil_code, geus_lithology, mikkelsen_soil, drainage — Branch 2 only)")
    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def run(
    line_name: str = DEFAULT_LINE_NAME,
    all_lines: bool = False,
) -> None:
    print(f"\n{'='*60}")
    print("VegRisk — Soil Atlas Pipeline (Phase 3a)")
    print(f"{'='*60}\n")

    lines = ALL_LINES if all_lines else [line_name]
    for ln in lines:
        add_soil_to_corridor(line_name=ln)

    print("\nDone. Next: run stormfald.py with --phase3 to compute uh_over.")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sample GEUS Jordartskort 1:25,000 at corridor points "
                    "and crosswalk to Mikkelsen's 6-soil classification."
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--line-name", default=DEFAULT_LINE_NAME)
    g.add_argument("--all-lines", action="store_true",
                   help="Process all three active corridor lines")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(line_name=args.line_name, all_lines=args.all_lines)
