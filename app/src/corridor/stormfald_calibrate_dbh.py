"""
Stormfald DBH Allometric Calibration
=====================================
Re-fits the power-law `dbh_cm = a * h_m^b` against the 15 **measured** H/D
pairs published in Mikkelsen (2007) Table 3.1 (Giesegaard sub-compartments,
PDF p. 14).  Mikkelsen labels both columns "(m)" but the D values are
physically in cm — a 21 m spruce cannot have a 26 m diameter.

Why this exists
---------------
The pre-2026-05-09 calibration in `STORMFALD_PARAMS` used `(a, b) =
(0.9329, 1.0327)`.  When applied to the measured H column it gives mean
|err| ≈ 9 %, max ≈ 20 %, with a clear systematic under-prediction for
h ≥ 18 m.  Verified arithmetic + LS-log refit on the same 15 pairs
produces `(a, b) ≈ (0.528, 1.268)` with mean |err| ≈ 3 %, max ≈ 8 %.

This module rebuilds those numbers deterministically so the fit is
reproducible from the SOT and not from an opaque cached calibration.

Usage:
    python -m src.corridor.stormfald_calibrate_dbh

Outputs:
    - prints the fit, residuals, and a comparison table to stdout
    - writes `app/STORMFALD_DBH_REFIT_260509.md` (side-by-side audit)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


# Mikkelsen (2007) Table 3.1 — Measured H/D for Giesegaard, n = 15 stands
# Reference: PDF p. 14, columns "Measured H (m)" and "Measured D (m)" (D is cm)
MEASURED_PAIRS: list[tuple[str, int, float, float]] = [
    # (compartment, age, H_m, D_cm)
    ("114b", 18, 12.0, 12.5),
    ("119f", 37, 20.4, 25.9),
    ("122d", 29, 16.0, 16.9),
    ("124b", 41, 21.0, 26.1),
    ("129b", 35, 20.8, 26.8),
    ("131e", 23, 13.3, 13.6),
    ("150g", 49, 24.0, 28.4),
    ("150h", 54, 23.9, 28.8),
    ("210e", 38, 18.9, 21.1),
    ("211j", 27, 14.2, 15.5),
    ("223e", 28, 14.0, 14.9),
    ("233b", 31, 15.3, 16.1),
    ("254b", 45, 21.2, 25.3),
    ("353a", 36, 21.6, 25.5),
    ("416c", 18, 10.2, 10.3),
]

# Pre-2026-05-09 published constants — kept for the comparison table
OLD_A: float = 0.9329
OLD_B: float = 1.0327


def fit_loglog(h: np.ndarray, d: np.ndarray) -> tuple[float, float]:
    """Least-squares fit of `ln(d) = ln(a) + b·ln(h)` → returns (a, b)."""
    ln_h, ln_d = np.log(h), np.log(d)
    b, ln_a = np.polyfit(ln_h, ln_d, 1)
    return float(np.exp(ln_a)), float(b)


def predict(h: np.ndarray, a: float, b: float) -> np.ndarray:
    """Power-law prediction: `d_cm = a · h^b`."""
    return a * np.asarray(h, dtype=float) ** b


def main() -> None:
    compt = [p[0] for p in MEASURED_PAIRS]
    age   = np.array([p[1] for p in MEASURED_PAIRS])
    h     = np.array([p[2] for p in MEASURED_PAIRS])
    d     = np.array([p[3] for p in MEASURED_PAIRS])

    a_new, b_new = fit_loglog(h, d)
    d_old = predict(h, OLD_A, OLD_B)
    d_new = predict(h, a_new, b_new)

    err_old = (d_old - d) / d * 100.0
    err_new = (d_new - d) / d * 100.0

    print("=" * 78)
    print("Stormfald DBH allometric calibration — Mikkelsen 2007 Table 3.1 (measured)")
    print("=" * 78)
    print(f"\nFit form:   dbh_cm = a · h_m^b   (least squares in log-log space)")
    print(f"Sample:     n = {len(h)} measured H/D pairs (Giesegaard, PDF p. 14)\n")

    print(f"  PRE  (a, b) = ({OLD_A:.4f}, {OLD_B:.4f})  — pre-2026-05-09")
    print(f"  POST (a, b) = ({a_new:.4f}, {b_new:.4f})  — measured-only refit\n")

    print("Per-stand residuals:")
    print(f"  {'Compt':6s} {'Age':>3s}  {'H(m)':>5s} {'D_obs(cm)':>9s}"
          f"   {'Pre_pred':>9s} {'Pre_err':>7s}    {'Post_pred':>10s} {'Post_err':>8s}")
    for c, ag, hi, di, do, dn, eo, en in zip(
        compt, age, h, d, d_old, d_new, err_old, err_new
    ):
        print(f"  {c:6s} {ag:3d}  {hi:5.1f} {di:9.1f}"
              f"   {do:9.2f} {eo:+6.1f}%   {dn:10.2f} {en:+7.1f}%")

    print()
    print(f"  PRE  : mean|err| = {np.abs(err_old).mean():5.2f} %   "
          f"max|err| = {np.abs(err_old).max():5.2f} %   "
          f"signed mean = {err_old.mean():+5.2f} %")
    print(f"  POST : mean|err| = {np.abs(err_new).mean():5.2f} %   "
          f"max|err| = {np.abs(err_new).max():5.2f} %   "
          f"signed mean = {err_new.mean():+5.2f} %")

    print()
    print("Stormfald program UI default check (Fig 3.2: h=12 m → dbh=12 cm):")
    print(f"  PRE  : dbh @ h=12 = {predict(np.array([12.0]), OLD_A, OLD_B)[0]:5.2f} cm")
    print(f"  POST : dbh @ h=12 = {predict(np.array([12.0]), a_new, b_new)[0]:5.2f} cm")

    # Write the audit md
    md = []
    md.append("# Stormfald DBH Allometric Refit — 2026-05-09\n")
    md.append("**Driver:** Issue 1 of `STORMFALD_REVIEW_ISSUES_260509.md`\n")
    md.append("**Source data:** Mikkelsen (2007) Table 3.1, *measured* H/D columns "
              "(PDF p. 14; n = 15 Giesegaard sub-compartments)\n")
    md.append("**Fit method:** Least squares of `ln(D) = ln(a) + b · ln(H)`, "
              "via `numpy.polyfit` (numerically equivalent to `scipy.stats.linregress` "
              "in log-log space).\n")
    md.append("**Reproduce:** `python -m src.corridor.stormfald_calibrate_dbh`\n\n")
    md.append("## Result\n")
    md.append(f"- **PRE**  `(a, b) = ({OLD_A:.4f}, {OLD_B:.4f})` — pre-2026-05-09\n")
    md.append(f"- **POST** `(a, b) = ({a_new:.4f}, {b_new:.4f})` — measured-only refit\n\n")
    md.append("Both metrics (mean |err|, max |err|) are computed against the same "
              "15 measured H/D pairs:\n\n")
    md.append(f"| Fit  | mean \\|err\\| | max \\|err\\| | signed mean | dbh @ h=12 |\n")
    md.append(f"|---|---:|---:|---:|---:|\n")
    md.append(f"| PRE  | {np.abs(err_old).mean():.2f} % | "
              f"{np.abs(err_old).max():.2f} % | {err_old.mean():+.2f} % | "
              f"{predict(np.array([12.0]), OLD_A, OLD_B)[0]:.2f} cm |\n")
    md.append(f"| POST | {np.abs(err_new).mean():.2f} % | "
              f"{np.abs(err_new).max():.2f} % | {err_new.mean():+.2f} % | "
              f"{predict(np.array([12.0]), a_new, b_new)[0]:.2f} cm |\n\n")
    md.append("## Per-stand audit\n\n")
    md.append("| Compt | Age | H (m) | D_obs (cm) | "
              "Pre pred (cm) | Pre err | Post pred (cm) | Post err |\n")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for c, ag, hi, di, do, dn, eo, en in zip(
        compt, age, h, d, d_old, d_new, err_old, err_new
    ):
        md.append(f"| {c} | {ag} | {hi:.1f} | {di:.1f} | "
                  f"{do:.2f} | {eo:+.1f} % | {dn:.2f} | {en:+.1f} % |\n")
    md.append("\n## Patch instructions\n")
    md.append(f"Update `src/corridor/stormfald.py:174–175`:\n\n")
    md.append("```python\n")
    md.append(f'    "allo_a": {a_new:.4f},\n')
    md.append(f'    "allo_b": {b_new:.4f},\n')
    md.append("```\n")

    out_md = REPO_ROOT / "app" / "STORMFALD_DBH_REFIT_260509.md"
    out_md.write_text("".join(md))
    print(f"\nWrote audit → {out_md}")
    print(f"\nPatch values for STORMFALD_PARAMS:")
    print(f'    "allo_a": {a_new:.4f},')
    print(f'    "allo_b": {b_new:.4f},')


if __name__ == "__main__":
    main()
