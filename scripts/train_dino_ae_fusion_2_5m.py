#!/usr/bin/env python3
"""Launcher: adds ``models/`` to ``sys.path`` so ``dino_ae_fusion_2_5m`` imports work.

Usage (from repo root)::

    conda run -n canopy-height python scripts/train_dino_ae_fusion_2_5m.py --epochs 40

Or with explicit PYTHONPATH::

    PYTHONPATH=models python -m dino_ae_fusion_2_5m.train --epochs 40
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "models"))

from dino_ae_fusion_2_5m.train import train_main

if __name__ == "__main__":
    raise SystemExit(train_main())
