"""Section 4 — soil (analyses 16-20).

16. GEUS lithology → Mikkelsen class composition per line (+ combined).
17. GEUS crosswalk audit table — counts per raw geus_soil_code + the Mikkelsen
    class it maps into; flags unmapped codes that default to class 1 + the
    calcareous-collapse fraction.
18. Compound-code handling: cells where the *second* component would have
    mapped into a different Mikkelsen class.
19. Mikkelsen classes 2, 4, 7, 8 absence audit.
20. Soil × height contingency for Branch-2 cells (height histogram per class).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# allow importing src.corridor.soil_atlas for the crosswalk
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.corridor.soil_atlas import (
    GEUS_TO_MIKKELSEN, EXCLUDED_GEUS_CODES, _primary_geus_code,
    DEFAULT_MIKKELSEN_SOIL,
)

from _common import (
    LINES, FIG_DIR, TBL_DIR, BRANCH_THRESHOLD,
    corridor_gt_path, MIKKELSEN_SOIL_LABEL, MIKKELSEN_SOIL_COLOR,
    init_style, savefig,
)

init_style()

# Calcareous GEUS codes that the crosswalk collapses into Mikkelsen class 1
# (Brown earth) as the closest mineral analogue
CALCAREOUS_CODES = {"BK", "K", "SK", "ZK", "PKV"}


def _load_soil_columns(slug: str) -> pd.DataFrame:
    return pd.read_parquet(corridor_gt_path(slug),
                           columns=["canopy_height_m", "geus_soil_code",
                                    "geus_lithology", "mikkelsen_soil"])


# ── Analysis 16 ──────────────────────────────────────────────────────────────
def table_soil_composition() -> None:
    rows = []
    for slug, name, _ in LINES:
        df = _load_soil_columns(slug)
        df = df[df["mikkelsen_soil"].notna()]
        total = len(df)
        for cls in sorted(df["mikkelsen_soil"].dropna().unique()):
            n = int((df["mikkelsen_soil"] == cls).sum())
            rows.append({
                "line": name,
                "mikkelsen_class": int(cls),
                "label": MIKKELSEN_SOIL_LABEL.get(int(cls), "?"),
                "n_cells": n,
                "share_pct": round(100 * n / total, 3) if total else 0.0,
            })
    # Combined
    df_all = pd.concat([_load_soil_columns(s) for s, _, _ in LINES])
    df_all = df_all[df_all["mikkelsen_soil"].notna()]
    total_all = len(df_all)
    for cls in sorted(df_all["mikkelsen_soil"].dropna().unique()):
        n = int((df_all["mikkelsen_soil"] == cls).sum())
        rows.append({
            "line": "Combined",
            "mikkelsen_class": int(cls),
            "label": MIKKELSEN_SOIL_LABEL.get(int(cls), "?"),
            "n_cells": n,
            "share_pct": round(100 * n / total_all, 3) if total_all else 0.0,
        })
    pd.DataFrame(rows).to_csv(TBL_DIR / "a16_soil_composition_per_line.csv",
                              index=False)

    # Bar chart: per-line composition
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pivoted = (pd.DataFrame(rows)
               .pivot(index="line", columns="label", values="share_pct")
               .fillna(0.0))
    pivoted = pivoted.reindex([n for _, n, _ in LINES] + ["Combined"])
    cls_order = [MIKKELSEN_SOIL_LABEL[c] for c in (1, 3, 5, 6)
                 if MIKKELSEN_SOIL_LABEL[c] in pivoted.columns]
    pivoted = pivoted[cls_order]
    pivoted.plot(kind="bar", stacked=True, ax=ax,
                 color=[MIKKELSEN_SOIL_COLOR[c] for c in (1, 3, 5, 6)
                        if MIKKELSEN_SOIL_LABEL[c] in cls_order],
                 width=0.7, edgecolor="white", linewidth=0.5)
    ax.set_ylabel("Share of gated cells (%)")
    ax.set_title("Mikkelsen-class composition per line")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(title="Mikkelsen class", loc="upper right", fontsize=8)
    savefig("a16_soil_composition_per_line", fig)


# ── Analysis 17 ──────────────────────────────────────────────────────────────
def table_crosswalk_audit() -> None:
    rows = []
    counts_combined = {}
    cal_count = 0
    excl_b2 = 0       # Branch-2 cells whose code falls into the excluded set
    nogate_b2 = 0     # Branch-2 cells with no GEUS code (point fell outside polys)
    unmapped_count = 0
    for slug, name, _ in LINES:
        df = _load_soil_columns(slug)
        # need the primary code, not the raw jsym1 (may be compound)
        primary = df["geus_soil_code"].map(_primary_geus_code)
        for code, sub in primary.dropna().groupby(primary):
            counts_combined.setdefault(code, 0)
            counts_combined[code] += len(sub)
        # Restrict the "missing soil" tallies to cells in Branch 2 (h ≥ 15 m on GT)
        b2_mask = df["canopy_height_m"] >= BRANCH_THRESHOLD
        excl_b2 += int(((primary.isin(EXCLUDED_GEUS_CODES)) & b2_mask).sum())
        nogate_b2 += int((primary.isna() & b2_mask).sum())

    # Build audit table over combined corridor primary codes
    for code, n in sorted(counts_combined.items(), key=lambda kv: -kv[1]):
        cls = GEUS_TO_MIKKELSEN.get(code)
        if code in EXCLUDED_GEUS_CODES:
            mapped_to = "EXCLUDED"
        elif cls is None:
            mapped_to = f"{DEFAULT_MIKKELSEN_SOIL} (default — unmapped)"
            unmapped_count += n
        else:
            mapped_to = f"{cls}  ({MIKKELSEN_SOIL_LABEL.get(cls, '?')})"
        if code in CALCAREOUS_CODES:
            cal_count += n
            mapped_to = mapped_to + "  [calcareous-collapse]"
        rows.append({
            "geus_primary_code": code,
            "n_cells_combined": n,
            "mikkelsen_class": mapped_to,
        })
    out = pd.DataFrame(rows)
    out.to_csv(TBL_DIR / "a17_geus_crosswalk_audit.csv", index=False)

    # Top-line summary
    grand_total = sum(counts_combined.values())
    summary = pd.DataFrame([{
        "n_total_gated_cells_combined": grand_total,
        "n_unmapped_default_class1": unmapped_count,
        "unmapped_share_pct": round(100 * unmapped_count / grand_total, 4)
            if grand_total else 0.0,
        "n_calcareous_collapse_into_class1": cal_count,
        "calcareous_share_pct": round(100 * cal_count / grand_total, 4)
            if grand_total else 0.0,
        "n_branch2_cells_excluded_code": excl_b2,
        "n_branch2_cells_no_geus_polygon": nogate_b2,
        "note": ("the gated-cell count here counts only Branch-2 cells with a primary "
                 "GEUS code; n_branch2_cells_no_geus_polygon counts Branch-2 cells "
                 "where the spatial join returned NaN (point outside any polygon)."),
    }])
    summary.to_csv(TBL_DIR / "a17_geus_crosswalk_summary.csv", index=False)


# ── Analysis 18 ──────────────────────────────────────────────────────────────
def table_compound_code_audit() -> None:
    """How often does the second component of a compound `jsym1` map differently?"""
    rows = []
    delta_counts = {"different_class": 0, "same_class": 0, "single_code": 0,
                    "second_excluded": 0, "second_unmapped": 0}
    for slug, name, _ in LINES:
        df = _load_soil_columns(slug)
        codes = df["geus_soil_code"].dropna().astype(str)
        for code in codes:
            parts = [p.strip() for p in code.split("-") if p.strip()]
            if len(parts) <= 1:
                delta_counts["single_code"] += 1
                continue
            c1 = GEUS_TO_MIKKELSEN.get(parts[0])
            if parts[1] in EXCLUDED_GEUS_CODES:
                delta_counts["second_excluded"] += 1
                continue
            c2 = GEUS_TO_MIKKELSEN.get(parts[1])
            if c2 is None:
                delta_counts["second_unmapped"] += 1
                continue
            if c1 == c2:
                delta_counts["same_class"] += 1
            else:
                delta_counts["different_class"] += 1
                rows.append({
                    "line": name,
                    "compound_code": code,
                    "primary": parts[0],
                    "primary_class": c1,
                    "secondary": parts[1],
                    "secondary_class": c2,
                })
    pd.DataFrame(rows).to_csv(TBL_DIR / "a18_compound_code_diffs.csv",
                              index=False)
    pd.DataFrame([delta_counts]).to_csv(
        TBL_DIR / "a18_compound_code_summary.csv", index=False)


# ── Analysis 19 ──────────────────────────────────────────────────────────────
def table_absent_classes() -> None:
    rows = []
    for cls in (1, 2, 3, 4, 5, 6, 7, 8):
        present_in = []
        n_total = 0
        for slug, name, _ in LINES:
            df = _load_soil_columns(slug)
            n = int((df["mikkelsen_soil"] == cls).sum())
            n_total += n
            if n > 0:
                present_in.append(name)
        rows.append({
            "mikkelsen_class": cls,
            "label": MIKKELSEN_SOIL_LABEL.get(cls, "?"),
            "n_cells_combined": n_total,
            "present_in_lines": ", ".join(present_in) if present_in
                else "absent (corridor footprint)",
            "explanation": {
                2: "needs subsurface horizon data GEUS Jordartskort lacks",
                4: "needs subsurface horizon data GEUS Jordartskort lacks",
                7: "calcareous codes collapsed to class 1 (closest mineral analogue)",
                8: "littoral codes excluded — corridor does not pass through coastal littoral",
            }.get(cls, ""),
        })
    pd.DataFrame(rows).to_csv(TBL_DIR / "a19_absent_classes_audit.csv",
                              index=False)


# ── Analysis 20 ──────────────────────────────────────────────────────────────
def fig_soil_x_height() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for col, (slug, name, _) in enumerate(LINES):
        df = _load_soil_columns(slug)
        b2 = df[(df["canopy_height_m"] >= BRANCH_THRESHOLD)
                & df["mikkelsen_soil"].notna()]
        present = sorted(b2["mikkelsen_soil"].dropna().unique())
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        for cls in present:
            sub = b2[b2["mikkelsen_soil"] == cls]
            label = f"{MIKKELSEN_SOIL_LABEL[int(cls)]} (n={len(sub):,})"
            color = MIKKELSEN_SOIL_COLOR.get(int(cls), "#666666")
            ax_top.hist(sub["canopy_height_m"], bins=np.arange(15, 32, 0.5),
                        color=color, alpha=0.55, edgecolor="none",
                        label=label)
            ax_bot.boxplot(sub["canopy_height_m"].dropna().values,
                           positions=[int(cls)], widths=0.6,
                           patch_artist=True,
                           boxprops=dict(facecolor=color, alpha=0.75))
        ax_top.set_title(f"{name} — Branch 2 height by soil")
        ax_top.set_xlabel("canopy_height_m")
        ax_top.set_ylabel("Count")
        ax_top.legend(fontsize=7.5, loc="upper right")
        ax_bot.set_xticks([int(c) for c in present])
        ax_bot.set_xticklabels([MIKKELSEN_SOIL_LABEL[int(c)] for c in present],
                               rotation=20, ha="right")
        ax_bot.set_ylabel("canopy_height_m")
        ax_bot.set_title(f"{name} — boxplot")
    fig.suptitle("Soil and canopy height (Branch 2, point-level)",
                 y=1.01)
    fig.tight_layout()
    savefig("a20_soil_x_height", fig)

    # Numeric table of mean / median per (line, class)
    rows = []
    for slug, name, _ in LINES:
        df = _load_soil_columns(slug)
        b2 = df[(df["canopy_height_m"] >= BRANCH_THRESHOLD)
                & df["mikkelsen_soil"].notna()]
        for cls, sub in b2.groupby("mikkelsen_soil"):
            rows.append({
                "line": name,
                "mikkelsen_class": int(cls),
                "label": MIKKELSEN_SOIL_LABEL.get(int(cls), "?"),
                "n_cells": int(len(sub)),
                "h_mean": round(float(sub["canopy_height_m"].mean()), 3),
                "h_median": round(float(sub["canopy_height_m"].median()), 3),
                "h_p95": round(float(sub["canopy_height_m"].quantile(0.95)), 3),
                "h_max": round(float(sub["canopy_height_m"].max()), 3),
            })
    pd.DataFrame(rows).to_csv(TBL_DIR / "a20_soil_x_height_stats.csv",
                              index=False)


def main() -> None:
    table_soil_composition()
    table_crosswalk_audit()
    table_compound_code_audit()
    table_absent_classes()
    fig_soil_x_height()
    print("Section 4 — done.")


if __name__ == "__main__":
    main()
