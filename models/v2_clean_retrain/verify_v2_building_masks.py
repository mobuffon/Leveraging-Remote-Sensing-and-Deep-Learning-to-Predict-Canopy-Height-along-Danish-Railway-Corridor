#!/usr/bin/env python3
"""Sanity-check canonical v2 building-mask NPZ files (no GeoJSON involved).

Files (``uint8``, **1 = building pixel** to mask in loss / eval)::

    models/v2_clean_retrain/masks/v2_building_mask_10m.npz
    models/v2_clean_retrain/masks/v2_building_mask_5m.npz
    models/v2_clean_retrain/masks/v2_building_mask_2_5m.npz

Run::

    conda run -n canopy-height python models/v2_clean_retrain/verify_v2_building_masks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "models"))
from v2_clean_retrain import v2_config


def verify(
    *,
    min_building_pixels_10m: int = 10_000,
    min_building_pixels_5m: int = 10_000,
) -> list[str]:
    """Return a list of error messages; empty means OK."""
    errs: list[str] = []
    for gt in v2_config.GT_SUFFIXES:
        p = v2_config.mask_path_for(gt)
        if not p.is_file():
            errs.append(f"Missing {p}")
            continue
        z = np.load(p)
        n_keys = len(z.files)
        n_bld = 0
        for k in z.files:
            n_bld += int(np.asarray(z[k], dtype=bool).sum())
        if n_bld == 0:
            errs.append(f"{p.name}: all-zero building mask ({n_keys} tile keys)")
            continue
        print(
            f"OK  {p.name}:  {n_keys} tiles,  {n_bld:,} building pixels (True)"
        )
        if gt == "10m" and n_bld < min_building_pixels_10m:
            errs.append(
                f"{p.name}: only {n_bld} building pixels "
                f"(expected >= {min_building_pixels_10m} for a real build)"
            )
        if gt == "5m" and n_bld < min_building_pixels_5m:
            errs.append(
                f"{p.name}: only {n_bld} building pixels "
                f"(expected >= {min_building_pixels_5m} for a real build)"
            )
    return errs


def main() -> None:
    errs = verify()
    if errs:
        print("\nFAIL:")
        for e in errs:
            print(f"  - {e}")
        raise SystemExit(1)
    print("\nAll building-mask NPZ files look usable.")


if __name__ == "__main__":
    main()
