"""Section 7 — Mikkelsen Table 4.1 reference data (analyses 26-28).

26. Reproduce Mikkelsen Table 4.1 — 37 stands in (h, dbh) space, colour by
    soil class, shape by damaged/undamaged label.
27. Stand-count footnote (38 in text vs 37 in Table 4.1).
28. Storm-history table (Mikkelsen Table 5.1) — 1934, 1952, 1956, 1967, 1981,
    1999, 2005.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.corridor.stormfald_validate import TABLE_41

from _common import (
    FIG_DIR, TBL_DIR, MIKKELSEN_SOIL_COLOR, MIKKELSEN_SOIL_LABEL,
    init_style, savefig,
)

init_style()


# ── Analysis 26 ──────────────────────────────────────────────────────────────
def fig_table_41_stands() -> None:
    df = TABLE_41.copy()
    df["dbh_cm"] = df["dbh_m"] * 100

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    classes = sorted(df["soil"].unique())
    markers = {"damaged": "X", "undamaged": "o"}
    for soil in classes:
        for status, mk in markers.items():
            sub = df[(df["soil"] == soil) & (df["status"] == status)]
            if not len(sub):
                continue
            ax.scatter(sub["h_m"], sub["dbh_cm"],
                       s=80, marker=mk,
                       color=MIKKELSEN_SOIL_COLOR.get(int(soil), "#888888"),
                       edgecolor="black", linewidth=0.6,
                       label=f"{MIKKELSEN_SOIL_LABEL.get(int(soil), '?')} — "
                             f"{status} (n={len(sub)})")
    ax.set_xlabel("h_m (canopy height)")
    ax.set_ylabel("dbh_cm")
    ax.set_title(f"Analysis 26 — Mikkelsen Table 4.1 stands  "
                 f"(n_total={len(df)};  damaged={int((df['status']=='damaged').sum())} / "
                 f"undamaged={int((df['status']=='undamaged').sum())})")
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    savefig("a26_table_41_stands", fig)

    df.to_csv(TBL_DIR / "a26_table_41_stands.csv", index=False)


# ── Analysis 27 ──────────────────────────────────────────────────────────────
def note_stand_count_discrepancy() -> None:
    text = """# Analysis 27 — Stand-count footnote

Mikkelsen 2007 reports both **38 stands** (PDF p. 13, narrative paragraph
introducing the validation set) and **37 stands** (Table 4.1 itself, also used
by `src/corridor/stormfald_validate.py:TABLE_41`).

The discrepancy resolves as:

- Giesegaard: 25 stands listed in Table 4.1.
- Ostrup: 12 stands listed in Table 4.1.
- Total Table 4.1 → 37.

The introductory paragraph on p. 13 names one additional Ostrup damaged stand
that does not appear in Table 4.1 itself — likely dropped during analysis
because of an inconsistent measurement record, but Mikkelsen does not document
the reason. The validation set actually used in his reliability scoring (and
mirrored by the corridor pipeline's `stormfald_validate.py`) is **37 stands**.

For citation purposes this means:
- Use *37 stands* when reporting the calibration set size (Table 4.1).
- Mention *38 stands in the narrative; 37 in Table 4.1* when documenting the
  reference dataset for transparency.
"""
    (TBL_DIR / "a27_stand_count_footnote.md").write_text(text)


# ── Analysis 28 ──────────────────────────────────────────────────────────────
def table_storm_history() -> None:
    rows = [
        {"event_year": 1934, "month": 11, "name": "—",
         "region": "Jutland",         "severity_qualitative": "Major (early Mikkelsen Table 5.1 entry)",
         "source": "Mikkelsen 2007 Table 5.1"},
        {"event_year": 1952, "month": 1,  "name": "—",
         "region": "Denmark-wide",    "severity_qualitative": "Major mid-century storm",
         "source": "Mikkelsen 2007 Table 5.1"},
        {"event_year": 1956, "month": 1,  "name": "—",
         "region": "Denmark-wide",    "severity_qualitative": "Major windthrow event",
         "source": "Mikkelsen 2007 Table 5.1"},
        {"event_year": 1967, "month": 10, "name": "—",
         "region": "Denmark-wide",    "severity_qualitative": "Major windthrow event",
         "source": "Mikkelsen 2007 Table 5.1"},
        {"event_year": 1981, "month": 11, "name": "—",
         "region": "Denmark-wide",    "severity_qualitative": "Major storm",
         "source": "Mikkelsen 2007 Table 5.1"},
        {"event_year": 1999, "month": 12, "name": "Decembre 1999",
         "region": "Denmark-wide",    "severity_qualitative": "Most damaging storm of the 20th century; the storm Mikkelsen's Giesegaard/Ostrup damage labels come from",
         "source": "Mikkelsen 2007 Table 5.1 / Cappelen 2002 DMI-02-08"},
        {"event_year": 2005, "month": 1,  "name": "Gudrun / Erwin",
         "region": "S. Denmark + S. Sweden", "severity_qualitative": "Major Scandinavian windthrow event",
         "source": "Mikkelsen 2007 Table 5.1"},
    ]
    out = pd.DataFrame(rows)
    out["interval_yr_since_prev"] = (out["event_year"] - out["event_year"].shift()).astype("Int64")
    out.to_csv(TBL_DIR / "a28_storm_history.csv", index=False)


def main() -> None:
    fig_table_41_stands()
    note_stand_count_discrepancy()
    table_storm_history()
    print("Section 7 — done.")


if __name__ == "__main__":
    main()
