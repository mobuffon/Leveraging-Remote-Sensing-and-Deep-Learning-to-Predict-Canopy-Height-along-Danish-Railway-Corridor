#!/usr/bin/env python3
"""Replicate marimo training **test** metrics for a saved canopy-height checkpoint.

Rebuilds tiles (``build_all_tiles``) + temporal test split, loads ``light_unet.pt``
or ``heavy_unet.pt``, and runs ``data_pipeline.evaluate`` like the training notebooks.
Works for **10 m** (``10m``), **5 m** (``5m``), and **2.5 m** (``2_5m``, 400² px
per 1 km tile) GT — pass ``--gt-suffix`` if ``CONFIG.md`` omits the GT line.

**Finding (Apr 2026):** Older checkpoints (e.g. ``run_20260402_170154``) were
trained with **AE still in [-2, 2]** inside tiles (``ae_unit_range=False`` /
“AE legacy” in the UI). Using ``ae_unit_range=True`` without matching training
breaks accuracy badly. New checkpoints store ``ae_unit_range`` in the ``.pt``;
this script uses it when present, otherwise guesses by matching ``test_metrics['MAE']``.

Usage::

    conda run -n canopy-height python models/analysis/replicate_light_ae_s1_10m_eval.py
    conda run -n canopy-height python models/analysis/replicate_light_ae_s1_10m_eval.py \\
        --ckpt models/canopy_height_checkpoints/run_20260403_135417/ae_s1/light_unet.pt \\
        --gt-suffix 5m
    conda run -n canopy-height python models/analysis/replicate_light_ae_s1_10m_eval.py \\
        --ckpt models/canopy_height_checkpoints/run_20260404_135456/ae_s1/heavy_unet.pt
    # Dropout-trained checkpoints: ``--ckpt-arch auto`` (default) or ``dropout`` / ``base`` if needed.
    # (``_2_5m`` GT is read from CONFIG; add ``--gt-suffix 2_5m`` if needed)
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "models") not in sys.path:
    sys.path.insert(0, str(REPO / "models"))

import torch
from torch.utils.data import DataLoader

from canopy_height_modal_compare.band_focus_utils import load_model_from_checkpoint
from canopy_height_modal_compare.data_pipeline import (
    ModalDataset,
    assign_train_val_split,
    build_all_tiles,
    evaluate,
)

_RX_EMBED = re.compile(
    r"\*\*embed_year\s*/\s*prediction_year:\*\*\s*(\d+)\s*/",
    re.IGNORECASE,
)
_RX_VARIANTS = re.compile(r"\*\*Variants in this run:\*\*\s*(.+)$", re.MULTILINE)
_RX_VAL_KFOLD = re.compile(
    r"\*\*Validation:\*\*\s*\*\*(\d+)-fold\*\*\s+block CV,\s+\*\*fold\s+\d+\*\*\s+\(index\s+(\d+)\)",
    re.IGNORECASE,
)
_RX_GT = re.compile(r"\*\*GT resolution:\*\*\s*`(_[^`]+)`", re.IGNORECASE)
_RX_TEST_MAE = re.compile(r"\*\*MAE:\*\*\s*([\d.]+)\s*m", re.IGNORECASE)
_RX_TEST_COUNTS = re.compile(
    r"\*\*Train:\*\*\s*([\d,]+)\s*·\s*\*\*Val:\*\*\s*([\d,]+)\s*·\s*\*\*Test:\*\*\s*([\d,]+)",
)


def _parse_cfg(ckpt_dir: Path) -> dict:
    cfg_path = ckpt_dir / "CONFIG.md"
    out = {
        "embed_year": 2024,
        "variants": ("ae_s1",),
        "n_folds": 1,
        "fold_index": 0,
        "gt_suffix": None,
        "cfg_mae": None,
        "train_count": None,
        "val_count": None,
        "test_count": None,
    }
    if not cfg_path.is_file():
        return out
    txt = cfg_path.read_text(encoding="utf-8", errors="replace")
    m = _RX_EMBED.search(txt)
    if m:
        out["embed_year"] = int(m.group(1))
    m = _RX_VARIANTS.search(txt)
    if m:
        raw = m.group(1).strip()
        try:
            wrapped = raw if raw.startswith("[") else f"[{raw}]"
            vals = ast.literal_eval(wrapped)
            if isinstance(vals, list) and vals:
                out["variants"] = tuple(str(v) for v in vals)
        except (SyntaxError, ValueError):
            pass
    m = _RX_VAL_KFOLD.search(txt)
    if m:
        out["n_folds"] = max(1, int(m.group(1)))
        out["fold_index"] = max(0, int(m.group(2)))
    m = _RX_GT.search(txt)
    if m:
        gs = m.group(1).strip().removeprefix("_")
        out["gt_suffix"] = gs
    m = _RX_TEST_COUNTS.search(txt)
    if m:
        out["train_count"] = int(m.group(1).replace(",", ""))
        out["val_count"] = int(m.group(2).replace(",", ""))
        out["test_count"] = int(m.group(3).replace(",", ""))
    sec = txt.split("## Test set")[-1] if "## Test set" in txt else txt
    m = _RX_TEST_MAE.search(sec)
    if m:
        out["cfg_mae"] = float(m.group(1))
    return out


def _eval_once(
    *,
    ckpt: Path,
    device: torch.device,
    gt_suffix: str,
    embed_year: int,
    variants: list[str],
    variant: str,
    n_folds: int,
    fold_index: int,
    seed: int,
    max_tiles_per_block: int,
    batch_size: int,
    ae_unit_range: bool,
    test_count: int | None,
    ckpt_arch: str,
    dropout_fb: float,
) -> dict[str, float]:
    all_tiles, _ = build_all_tiles(
        s2_dir=str(REPO / "data" / "s2_1km"),
        s1_dir=str(REPO / "data" / "s1_1km"),
        gt_dir=str(REPO / "data" / "gt_1km"),
        ae_dir=str(REPO / "data" / "ae_embeddings_10px"),
        gt_suffix=gt_suffix,
        ae_bands=["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"],
        embed_year=embed_year,
        variants=variants,
        max_tiles_per_block=max_tiles_per_block,
        seed=seed,
        ae_unit_range=ae_unit_range,
    )
    test_tiles = [t for t in all_tiles if t.get("ae_year") == embed_year]
    trainval_tiles = [t for t in all_tiles if t.get("ae_year") != embed_year]
    assign_train_val_split(
        trainval_tiles,
        seed=seed,
        n_folds=n_folds,
        fold_index=fold_index,
    )

    if test_count is not None and len(test_tiles) >= test_count:
        test_tiles = sorted(
            test_tiles,
            key=lambda t: (str(t.get("block", "")),int(t.get("tile_row", 0)), int(t.get("tile_col", 0))),
        )[:test_count]

    model, _meta = load_model_from_checkpoint(
        ckpt,
        device,
        architecture=ckpt_arch,
        dropout_fallback=dropout_fb,
    )
    ds = ModalDataset(test_tiles, variant, n_ae=10, augment=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return evaluate(model, dl, device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=REPO
        / "models/canopy_height_checkpoints/run_20260402_170154/ae_s1/light_unet.pt",
        help="Path to light_unet.pt or heavy_unet.pt (default: Light ae_s1 ~0.8 m MAE @ 10 m).",
    )
    ap.add_argument(
        "--gt-suffix",
        default=None,
        help="Parquet GT suffix: 10m, 5m, or 2_5m (2.5 m labels). Default: CONFIG.md or 10m.",
    )
    ap.add_argument(
        "--ae-unit-range",
        default=None,
        choices=("true", "false", "auto"),
        help="Tile AE scaling: true=[0,1], false=[-2,2], auto=from payload or match MAE.",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tiles-per-block", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--ckpt-arch",
        default="auto",
        choices=("auto", "base", "dropout"),
        help="Checkpoint layout: auto (from payload / state_dict), base (no dropout), or dropout.",
    )
    ap.add_argument(
        "--dropout-fallback",
        type=float,
        default=0.1,
        help="When loading dropout checkpoints without dropout in payload, use this p (default 0.1).",
    )
    args = ap.parse_args()

    ckpt = args.ckpt.resolve()
    cfg = _parse_cfg(ckpt.parent)
    gt_suffix = args.gt_suffix or cfg["gt_suffix"] or "10m"
    embed_year = cfg["embed_year"]
    variants = list(cfg["variants"])
    variant = ckpt.parent.name

    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    saved_mae = None
    saved_ae_ur = None
    if isinstance(raw, dict):
        tm = raw.get("test_metrics")
        if isinstance(tm, dict) and "MAE" in tm:
            saved_mae = float(tm["MAE"])
        if isinstance(raw.get("ae_unit_range"), bool):
            saved_ae_ur = bool(raw["ae_unit_range"])

    device = torch.device(
        args.device
        or (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            else "cpu"
        )
    )

    print(f"Checkpoint: {ckpt}")
    print(f"GT: {gt_suffix} | embed_year: {embed_year} | variants: {variants} | folder: {variant}")
    if saved_mae is not None:
        print(f"Payload reference MAE: {saved_mae:.6f}")

    ae_mode = args.ae_unit_range or "auto"
    chosen: bool

    if ae_mode == "auto":
        if saved_ae_ur is not None:
            chosen = saved_ae_ur
            print(f"Using payload ae_unit_range={chosen}")
        elif saved_mae is not None:
            print("No ae_unit_range in payload; comparing MAE for True vs False …")
            m_true = _eval_once(
                ckpt=ckpt,
                device=device,
                gt_suffix=gt_suffix,
                embed_year=embed_year,
                variants=variants,
                variant=variant,
                n_folds=cfg["n_folds"],
                fold_index=cfg["fold_index"],
                seed=args.seed,
                max_tiles_per_block=args.max_tiles_per_block,
                batch_size=args.batch_size,
                ae_unit_range=True,
                test_count=cfg.get("test_count"),
                ckpt_arch=args.ckpt_arch,
                dropout_fb=args.dropout_fallback,
            )["MAE"]
            m_false = _eval_once(
                ckpt=ckpt,
                device=device,
                gt_suffix=gt_suffix,
                embed_year=embed_year,
                variants=variants,
                variant=variant,
                n_folds=cfg["n_folds"],
                fold_index=cfg["fold_index"],
                seed=args.seed,
                max_tiles_per_block=args.max_tiles_per_block,
                batch_size=args.batch_size,
                ae_unit_range=False,
                test_count=cfg.get("test_count"),
                ckpt_arch=args.ckpt_arch,
                dropout_fb=args.dropout_fallback,
            )["MAE"]
            print(f"  MAE (ae_unit_range=True):  {m_true:.6f}")
            print(f"  MAE (ae_unit_range=False): {m_false:.6f}")
            chosen = abs(m_true - saved_mae) <= abs(m_false - saved_mae)
            print(f"Chosen ae_unit_range={chosen} (closer to saved MAE {saved_mae:.6f})")
        else:
            chosen = True
            print("No reference MAE; default ae_unit_range=True")
    elif ae_mode == "true":
        chosen = True
    else:
        chosen = False

    metrics = _eval_once(
        ckpt=ckpt,
        device=device,
        gt_suffix=gt_suffix,
        embed_year=embed_year,
        variants=variants,
        variant=variant,
        n_folds=cfg["n_folds"],
        fold_index=cfg["fold_index"],
        seed=args.seed,
        max_tiles_per_block=args.max_tiles_per_block,
        batch_size=args.batch_size,
        ae_unit_range=chosen,
        test_count=cfg.get("test_count"),
        ckpt_arch=args.ckpt_arch,
        dropout_fb=args.dropout_fallback,
    )
    print(f"Final ae_unit_range={chosen}")
    print("evaluate():", {k: round(float(v), 6) for k, v in metrics.items()})

    ref = saved_mae if saved_mae is not None else cfg.get("cfg_mae")
    if ref is not None:
        delta = abs(metrics["MAE"] - ref)
        print(f"|MAE − reference| = {delta:.6f}")
        if delta < 0.01:
            print("OK — matches saved test MAE.")
        else:
            print("Still mismatched — verify gt_suffix, seed=0, max_tiles_per_block=100, and data files unchanged.")


if __name__ == "__main__":
    main()
