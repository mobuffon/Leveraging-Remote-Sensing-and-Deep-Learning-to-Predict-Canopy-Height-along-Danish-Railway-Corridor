#!/usr/bin/env python3
"""Build CHM / canopy-height GT summary tables from ``gt_height_histogram_train_test_bins.csv``.

Reads histogram bins produced by ``canopy_ml_data_eda.py`` (**vegetation / analysis pixels**:
finite GT excluding OSM building footprints when the NPZ mask was used). Aggregates:

- Mean / median per split (train | test | full).
- Cumulative thresholds: ``h < 5``, ``h < 15``, ``h > 15``, ``h > 20`` (**fraction of uniform mass within fine histogram bins** at boundaries).
- Discrete thematic bins (half-open ``[low, high)`` m).

Writes Markdown + CSV + JSON next to the histogram CSV (``exports/`` by default).

Usage::

  conda run -n canopy-height python data_loading/build_chm_gt_distribution_table_from_histogram.py \\
      --histogram-csv data_loading/eda_run/exports/gt_height_histogram_train_test_bins.csv
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


DISCRETE_BINS: tuple[tuple[str, float, float | None], ...] = (
    ("[0, 2)", 0.0, 2.0),
    ("[2, 5)", 2.0, 5.0),
    ("[5, 10)", 5.0, 10.0),
    ("[10, 15)", 10.0, 15.0),
    ("[15, 20)", 15.0, 20.0),
    ("[20, 25)", 20.0, 25.0),
    ("[25, 30)", 25.0, 30.0),
    ("[30, 40)", 30.0, 40.0),
    ("[40, +∞)", 40.0, None),
)


def _frac_below(lo: float, hi: float, thresh: float) -> float:
    """Fraction of uniform mass on ``[lo, hi)`` with ``height < thresh``."""
    if hi <= lo:
        return 0.0
    overlap_hi = min(hi, thresh)
    return max(0.0, overlap_hi - lo) / (hi - lo)


def _frac_above(lo: float, hi: float, thresh: float) -> float:
    """Fraction of uniform mass on ``[lo, hi)`` with ``height > thresh``."""
    if hi <= lo:
        return 0.0
    overlap_lo = max(lo, thresh)
    return max(0.0, hi - overlap_lo) / (hi - lo)


def _overlap_frac(lo: float, hi: float, bin_lo: float, bin_hi: float | None) -> float:
    """Overlap fraction of fine-bin ``[lo, hi)`` inside thematic ``[bin_lo, bin_hi)`` (None hi → unbounded)."""
    if hi <= lo:
        return 0.0
    inner_hi = hi if bin_hi is None else min(hi, bin_hi)
    inner_lo = max(lo, bin_lo)
    return max(0.0, inner_hi - inner_lo) / (hi - lo)


def _weighted_mean(lo: np.ndarray, hi: np.ndarray, counts: np.ndarray) -> float:
    centers = (lo + hi) / 2.0
    tot = float(np.sum(counts))
    if tot <= 0:
        return float("nan")
    return float(np.sum(counts * centers) / tot)


def _weighted_median(lo: np.ndarray, hi: np.ndarray, counts: np.ndarray) -> float:
    """Median assuming uniformity inside each histogram bin."""
    tot = float(np.sum(counts))
    if tot <= 0:
        return float("nan")
    target = 0.5 * tot
    cum = np.cumsum(counts.astype(np.float64))
    idx = int(np.searchsorted(cum, target, side="left"))
    if idx >= len(counts):
        return float(hi[-1])
    prev_cum = float(cum[idx - 1]) if idx > 0 else 0.0
    fraction_into_bin = (target - prev_cum) / max(counts[idx], 1.0)
    fraction_into_bin = min(max(fraction_into_bin, 0.0), 1.0)
    return float(lo[idx] + fraction_into_bin * (hi[idx] - lo[idx]))


def _count_below(lo: np.ndarray, hi: np.ndarray, counts: np.ndarray, thresh: float) -> float:
    s = 0.0
    for i in range(len(counts)):
        s += float(counts[i]) * _frac_below(lo[i], hi[i], thresh)
    return s


def _count_above(lo: np.ndarray, hi: np.ndarray, counts: np.ndarray, thresh: float) -> float:
    s = 0.0
    for i in range(len(counts)):
        s += float(counts[i]) * _frac_above(lo[i], hi[i], thresh)
    return s


def _mass_in_theme(lo: np.ndarray, hi: np.ndarray, counts: np.ndarray, t_lo: float, t_hi: float | None) -> float:
    s = 0.0
    for i in range(len(counts)):
        s += float(counts[i]) * _overlap_frac(lo[i], hi[i], t_lo, t_hi)
    return s


def _fmt_int(x: float) -> str:
    return f"{int(round(x)):,.0f}"


def _fmt_pct(x: float, denom: float) -> str:
    if denom <= 0 or not math.isfinite(x):
        return ""
    return f"{100.0 * x / denom:.1f}"


def _fmt_f(x: float, nd: int = 2) -> str:
    if not math.isfinite(x):
        return ""
    return f"{x:.{nd}f}"


def build_tables(df: pd.DataFrame) -> tuple[list[dict], list[dict], list[dict], dict]:
    lo = df["bin_left_m"].to_numpy(dtype=np.float64)
    hi = df["bin_right_m"].to_numpy(dtype=np.float64)
    ctr = df["train_pixel_count_in_bin"].to_numpy(dtype=np.float64) + df[
        "test_pixel_count_in_bin"
    ].to_numpy(dtype=np.float64)
    c_tr = df["train_pixel_count_in_bin"].to_numpy(dtype=np.float64)
    c_te = df["test_pixel_count_in_bin"].to_numpy(dtype=np.float64)

    splits = {
        "full": ctr,
        "train": c_tr,
        "test": c_te,
    }

    summary_rows: list[dict] = []
    meta: dict = {}

    for split_name, counts in splits.items():
        n_tot = float(np.sum(counts))
        meta[f"n_pixels_{split_name}"] = int(round(n_tot))
        summary_rows.append(
            {
                "row_type": "mean_m",
                "statistic": "Mean height (m)",
                "split": split_name,
                "count": "",
                "pct_within_split": _fmt_f(_weighted_mean(lo, hi, counts)),
            }
        )
        summary_rows.append(
            {
                "row_type": "median_m",
                "statistic": "Median height (m)",
                "split": split_name,
                "count": "",
                "pct_within_split": _fmt_f(_weighted_median(lo, hi, counts), nd=3),
            }
        )
        summary_rows.append(
            {
                "row_type": "n_pixels",
                "statistic": "Analysis pixels (finite GT, excl. buildings)",
                "split": split_name,
                "count": _fmt_int(n_tot),
                "pct_within_split": "100.0",
            }
        )

    cum_specs = [
        ("lt_5_m", "Pixels with height < 5 m", lambda c: _count_below(lo, hi, c, 5.0)),
        ("lt_15_m", "Pixels with height < 15 m", lambda c: _count_below(lo, hi, c, 15.0)),
        ("gt_15_m", "Pixels with height > 15 m", lambda c: _count_above(lo, hi, c, 15.0)),
        ("gt_20_m", "Pixels with height > 20 m", lambda c: _count_above(lo, hi, c, 20.0)),
    ]

    cum_wide: list[dict] = []
    for key, label, fn in cum_specs:
        row: dict[str, str] = {"threshold_or_bin": label, "key": key}
        for split_name, counts in splits.items():
            n_pix = float(np.sum(counts))
            mass = fn(counts)
            row[f"{split_name}_count_est"] = _fmt_int(mass)
            row[f"{split_name}_pct"] = _fmt_pct(mass, n_pix)
        cum_wide.append(row)

    bin_wide: list[dict] = []
    for lab, t_lo, t_hi in DISCRETE_BINS:
        row = {"height_bin": lab, "bin_low_m": t_lo, "bin_high_m": "" if t_hi is None else t_hi}
        for split_name, counts in splits.items():
            n_pix = float(np.sum(counts))
            mass = _mass_in_theme(lo, hi, counts, t_lo, t_hi)
            row[f"{split_name}_count_est"] = _fmt_int(mass)
            row[f"{split_name}_pct"] = _fmt_pct(mass, n_pix)
        bin_wide.append(row)

    meta["note"] = (
        "Counts derive from fine histogram bins (canopy_ml_data_eda). Boundary thresholds "
        "use proportional splits assuming uniform height within each bin. Percent columns "
        "use split-specific analysis-pixel totals as denominator."
    )
    return summary_rows, cum_wide, bin_wide, meta


def emit_markdown_from_parts(
    summary_rows: list[dict],
    cum_wide: list[dict],
    bin_wide: list[dict],
    meta: dict,
) -> str:
    mean_f = mean_tr = mean_te = ""
    med_f = med_tr = med_te = ""
    n_f = n_tr = n_te = ""
    for r in summary_rows:
        if r["row_type"] == "mean_m":
            if r["split"] == "full":
                mean_f = r["pct_within_split"]
            elif r["split"] == "train":
                mean_tr = r["pct_within_split"]
            else:
                mean_te = r["pct_within_split"]
        elif r["row_type"] == "median_m":
            if r["split"] == "full":
                med_f = r["pct_within_split"]
            elif r["split"] == "train":
                med_tr = r["pct_within_split"]
            else:
                med_te = r["pct_within_split"]
        elif r["row_type"] == "n_pixels":
            if r["split"] == "full":
                n_f = r["count"]
            elif r["split"] == "train":
                n_tr = r["count"]
            else:
                n_te = r["count"]

    lines: list[str] = []
    lines.append("# CHM ground truth — distribution (analysis pixels)\n\n")
    lines.append(
        "**Population:** finite GT on **open land** with building footprints excluded "
        "(when EDA used the v2 building mask NPZ). "
        "**Train** vs **test** follow the temporal AE-year split from the EDA run.\n\n"
    )
    lines.append(
        "| Metric | Full dataset | Training | Test |\n"
        "| :--- | :---: | :---: | :---: |\n"
        f"| Mean (m) | {mean_f} | {mean_tr} | {mean_te} |\n"
        f"| Median (m) | {med_f} | {med_tr} | {med_te} |\n"
        f"| Analysis pixels N | {n_f} | {n_tr} | {n_te} |\n\n"
    )

    lines.append("## Cumulative thresholds — count and % of split\n\n")
    lines.append(
        "| Threshold | Full — N (est.) | Full — % | Train — N (est.) | Train — % | "
        "Test — N (est.) | Test — % |\n"
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    )
    for r in cum_wide:
        lines.append(
            f"| {r['threshold_or_bin']} | {r['full_count_est']} | {r['full_pct']} | "
            f"{r['train_count_est']} | {r['train_pct']} | "
            f"{r['test_count_est']} | {r['test_pct']} |\n"
        )
    lines.append("\n## Discrete height bins — count and % of split\n\n")
    lines.append(
        "| Bin (m) | Full — N (est.) | Full — % | Train — N (est.) | Train — % | "
        "Test — N (est.) | Test — % |\n"
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    )
    for r in bin_wide:
        lines.append(
            f"| {r['height_bin']} | {r['full_count_est']} | {r['full_pct']} | "
            f"{r['train_count_est']} | {r['train_pct']} | "
            f"{r['test_count_est']} | {r['test_pct']} |\n"
        )
    lines.append("\n---\n\n")
    lines.append(f"*Notes:* {meta.get('note', '')}\n")
    return "".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--histogram-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "eda_run" / "exports" / "gt_height_histogram_train_test_bins.csv",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for outputs (default: same dir as histogram CSV)",
    )
    args = ap.parse_args()

    csv_path = args.histogram_csv.resolve()
    if not csv_path.is_file():
        raise SystemExit(f"Missing histogram CSV: {csv_path}")

    out_dir = (args.out_dir or csv_path.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    summary_rows, cum_wide, bin_wide, meta = build_tables(df)

    md_path = out_dir / "CHM_GT_DISTRIBUTION_TABLE.md"
    md_path.write_text(
        emit_markdown_from_parts(summary_rows, cum_wide, bin_wide, meta),
        encoding="utf-8",
    )

    pd.DataFrame(summary_rows).to_csv(out_dir / "CHM_GT_DISTRIBUTION_summary_metrics.csv", index=False)
    pd.DataFrame(cum_wide).to_csv(out_dir / "CHM_GT_DISTRIBUTION_cumulative_thresholds.csv", index=False)
    pd.DataFrame(bin_wide).to_csv(out_dir / "CHM_GT_DISTRIBUTION_discrete_bins.csv", index=False)

    json_payload = {
        "source_histogram_csv": str(csv_path),
        **meta,
        "cumulative_thresholds": cum_wide,
        "discrete_bins": bin_wide,
    }
    (out_dir / "CHM_GT_DISTRIBUTION_TABLE.json").write_text(
        json.dumps(json_payload, indent=2),
        encoding="utf-8",
    )

    print(f"Wrote:\n  {md_path}\n  {out_dir / 'CHM_GT_DISTRIBUTION_*.csv'}\n  {out_dir / 'CHM_GT_DISTRIBUTION_TABLE.json'}")


if __name__ == "__main__":
    main()
