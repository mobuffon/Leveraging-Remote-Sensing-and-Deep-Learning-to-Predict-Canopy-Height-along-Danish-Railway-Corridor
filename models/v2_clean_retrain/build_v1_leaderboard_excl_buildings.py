#!/usr/bin/env python3
"""Build V1 leaderboard tables matching ``V2_STATS_LEADERBOARD_EXCL_BUILDINGS`` columns.

**How the V2 file was produced (no generator was checked in):** each v2 U-Net run writes
``summary.json`` and ``test_report.json`` from ``train_unet.py``. The wide CSV
``V2_STATS_TABLE.csv`` merges those artifacts with ``training_history.csv``; the markdown
``V2_STATS_LEADERBOARD_EXCL_BUILDINGS.md`` is the excl-buildings slice (same columns as
this script’s output), typically rendered from that CSV via Pandas/notebook.

This script **recomputes** the excl-buildings block for **v1** checkpoints:

- **U-Net (Light/Heavy):** temporal test split ``ae_year == embed_year`` from
  ``build_all_tiles`` on ``data/{s2_1km,s1_1km,gt_1km,ae_embeddings_10px}`` (single- or
  multi-day S1 per ``CONFIG.md``), then **one** forward pass via
  ``evaluate_residuals_style_and_building_excluded`` (building-mask metrics + residuals-style
  ``summary_test_me`` — avoids calling ``evaluate_residuals_style`` + ``test_metrics_excluding_building_pixels`` separately).
- **Swin multimodal (first run):** no full-grid inference here; uses exported
  ``GT_1km_*.parquet`` under ``predictions/gt_predicted``, masks under
  ``v2_clean_retrain/masks``, and the same
  temporal test keys as ``run_swin_mm_predictions_export.py --split test``.

Outputs (next to v1 checkpoints root):

  models/canopy_height_checkpoints/V1_STATS_LEADERBOARD_EXCL_BUILDINGS.csv
  models/canopy_height_checkpoints/V1_STATS_LEADERBOARD_EXCL_BUILDINGS.md

Usage::

  conda run -n canopy-height python models/v2_clean_retrain/build_v1_leaderboard_excl_buildings.py
  conda run -n canopy-height python models/v2_clean_retrain/build_v1_leaderboard_excl_buildings.py --only-unet
  conda run -n canopy-height python models/v2_clean_retrain/build_v1_leaderboard_excl_buildings.py --limit 3

Memory (full U-Net pass over all test tiles builds large tensors; coarse GT suffixes dominate RAM)::

  conda run -n canopy-height python .../build_v1_leaderboard_excl_buildings.py --only-unet --batch-size 1 --cpu
  conda run -n canopy-height python .../build_v1_leaderboard_excl_buildings.py --only-unet --tile-cache-cap 0
"""

from __future__ import annotations

import argparse
import ast
import csv
import gc
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

V2_ROOT = Path(__file__).resolve().parent
REPO_ROOT = V2_ROOT.parents[1]
MODELS_ROOT = REPO_ROOT / "models"
sys.path.insert(0, str(MODELS_ROOT))

from canopy_height_modal_compare.band_focus_utils import load_model_from_checkpoint
from canopy_height_modal_compare.data_pipeline import (
    ALL_VARIANTS,
    ModalDataset,
    build_all_tiles,
    evaluate_residuals_style_and_building_excluded,
)

CKPT_ROOT = MODELS_ROOT / "canopy_height_checkpoints"
MASK_DIR = V2_ROOT / "masks"
DATA_ROOT = REPO_ROOT / "data"
AE_BANDS = ["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"]

_RX_EMBED = re.compile(
    r"\*\*embed_year\s*/\s*prediction_year:\*\*\s*(\d+)\s*/",
    re.IGNORECASE,
)
_RX_VARIANTS = re.compile(r"\*\*Variants in this run:\*\*\s*(.+)$", re.MULTILINE)
_RX_GT = re.compile(r"\*\*GT resolution:\*\*\s*`(_[^`]+)`", re.IGNORECASE)
_RX_MODEL = re.compile(
    r"\*\*model:\*\*\s*\*?\*?(LightUNet|HeavyUNet)",
    re.IGNORECASE,
)
_RX_MULTIDAY = re.compile(r"\*\*S1 inventory:\*\*\s*multi[- ]day", re.IGNORECASE)

_CKPT_NAMES = (
    "light_unet.pt",
    "heavy_unet.pt",
    "light_unet_dropout.pt",
    "heavy_unet_dropout.pt",
)

VEG_MIN_M = 1.5
_RX_GT_SRC = re.compile(r"^GT_1km_(?:10m|5m|2_5m)_(\d+)_(\d+)_(\d+)_(\d+)")


def _enforce_tile_cache_cap(cache: dict, cap: int | None) -> None:
    """Drop oldest-inserted entries (Python dict preserves insertion order)."""
    if cap is None or cap < 1:
        return
    while len(cache) > cap:
        oldest = next(iter(cache))
        del cache[oldest]


def _parse_unet_cfg(ckpt_dir: Path) -> dict:
    cfg_path = ckpt_dir / "CONFIG.md"
    out = {
        "embed_year": 2024,
        "variants": ("ae_s1",),
        "gt_suffix": None,
        "s1_multiday": False,
        "architecture": None,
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
    m = _RX_GT.search(txt)
    if m:
        out["gt_suffix"] = m.group(1).strip().removeprefix("_")
    if _RX_MULTIDAY.search(txt):
        out["s1_multiday"] = True
    m = _RX_MODEL.search(txt)
    if m:
        out["architecture"] = m.group(1)
    return out


def _load_masks(npz_path: Path) -> dict[str, np.ndarray]:
    z = np.load(npz_path)
    return {str(k): np.asarray(z[k], dtype=np.uint8) for k in z.files}


def _src_to_offsets(source_file: str, block_id: str) -> tuple[int, int]:
    n_b, e_b = (int(x) for x in block_id.split("_"))
    s = str(source_file)
    m = _RX_GT_SRC.match(s)
    if m:
        n, e, nt, et = (int(x) for x in m.groups())
    else:
        parts = s.split("_")
        if len(parts) != 4:
            raise ValueError(f"Unexpected GT source_file: {source_file}")
        n, e, nt, et = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    if (n, e) != (n_b, e_b):
        raise ValueError(f"Block mismatch {source_file} vs {block_id}")
    return int((n_b * 10 + 9) - nt), int(et - e_b * 10)


def _parse_block_suffix(fname: str) -> tuple[str, str] | None:
    if not fname.startswith("GT_1km_") or not fname.endswith(".parquet"):
        return None
    body = fname[len("GT_1km_") : -len(".parquet")]
    for suf in ("2_5m", "10m", "5m"):
        tok = "_" + suf
        if body.endswith(tok):
            return body[: -len(tok)], suf
    return None


def _infer_arch_from_ckpt_name(name: str) -> str:
    n = name.lower()
    if "heavy" in n:
        return "HeavyUNet"
    return "LightUNet"


def _swin_mm_rows(
    *,
    pred_bases: list[Path],
    data_root: Path,
    masks_by_suffix: dict[str, dict[str, np.ndarray]],
) -> list[dict]:
    """Metrics for first-run Swin MM (parquet exports + temporal test split)."""
    import json as json_m

    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    ck_sw = sorted(CKPT_ROOT.glob("swin_multimodal_ae_s1_*"))
    run_dirs = [p for p in ck_sw if p.is_dir() and (p / "config.json").is_file()]
    rows_out: list[dict] = []
    high_thr = (5, 10, 15, 20, 25, 30)
    for run_dir in run_dirs:
        run_id = run_dir.name
        cfg = json_m.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        gt_suffix = str(cfg["gt_suffix"])
        embed_year = int(cfg["embed_year"])
        seed = int(cfg["seed"])
        pred_run = None
        for base in pred_bases:
            cand = base / run_id
            if cand.is_dir() and list(cand.glob(f"GT_1km_*_{gt_suffix}.parquet")):
                pred_run = cand
                break
        if pred_run is None:
            continue
        all_tiles, _ = build_all_tiles(
            s2_dir=str(data_root / "s2_1km"),
            s1_dir=str(data_root / "s1_1km"),
            gt_dir=str(data_root / "gt_1km"),
            ae_dir=str(data_root / "ae_embeddings_10px"),
            gt_suffix=gt_suffix,
            ae_bands=list(cfg.get("ae_bands") or AE_BANDS),
            embed_year=embed_year,
            variants=["ae_s1_s2"],
            max_tiles_per_block=0,
            seed=seed,
            ae_unit_range=True,
            verbose=False,
        )
        test_keys = {
            (str(t["block"]), int(t["tile_row"]), int(t["tile_col"]))
            for t in all_tiles
            if int(t.get("ae_year", -1)) == embed_year
        }
        mask_dict = masks_by_suffix[gt_suffix]
        gt_root = data_root / "gt_1km"

        pred_all, gt_all, ex_all = [], [], []
        pred_incl, gt_incl = [], []
        for pp in sorted(pred_run.glob(f"GT_1km_*_{gt_suffix}.parquet")):
            parsed = _parse_block_suffix(pp.name)
            if not parsed:
                continue
            block_id, suf = parsed
            if suf != gt_suffix:
                continue
            gp = gt_root / f"GT_1km_{block_id}_{gt_suffix}.parquet"
            if not gp.is_file():
                continue
            gt_df = pd.read_parquet(gp)
            pred_df = pd.read_parquet(pp)
            if len(gt_df) != len(pred_df):
                continue
            gt = gt_df["canopy_height_m"].to_numpy(dtype=np.float32)
            pred = pred_df["canopy_height_m"].to_numpy(dtype=np.float32)
            keys_arr = np.array(
                [_src_to_offsets(sf, block_id) for sf in gt_df["source_file"].astype(str)],
                dtype=np.int32,
            )
            row_idx = gt_df["row_index"].to_numpy(dtype=np.int32)
            col_idx = gt_df["col_index"].to_numpy(dtype=np.int32)
            exclude = np.zeros(len(gt_df), dtype=bool)
            test_row = np.zeros(len(gt_df), dtype=bool)
            for i in range(len(gt_df)):
                tr, tc = int(keys_arr[i, 0]), int(keys_arr[i, 1])
                if (block_id, tr, tc) not in test_keys:
                    continue
                test_row[i] = True
                tid = f"{block_id}_{tr}_{tc}"
                bm = mask_dict.get(tid)
                if bm is not None and bm.ndim == 2:
                    if row_idx[i] < bm.shape[0] and col_idx[i] < bm.shape[1]:
                        if bm[row_idx[i], col_idx[i]] != 0:
                            exclude[i] = True
            if not test_row.any():
                continue
            pred_all.append(pred[test_row])
            gt_all.append(gt[test_row])
            ex_all.append(exclude[test_row])
            pred_incl.append(pred[test_row])
            gt_incl.append(gt[test_row])

        if not pred_all:
            continue

        p_cat = np.concatenate(pred_all).astype(np.float64)
        g_cat = np.concatenate(gt_all).astype(np.float64)
        ex_cat = np.concatenate(ex_all).astype(bool)
        m0 = np.isfinite(g_cat) & np.isfinite(p_cat) & (g_cat >= 0.0) & (~ex_cat)
        m15 = m0 & (g_cat >= VEG_MIN_M)
        p0, g0 = p_cat[m0], g_cat[m0]
        p15, g15 = p_cat[m15], g_cat[m15]
        r15 = p15 - g15
        floor_mae: dict[str, float] = {}
        for t in high_thr:
            fm = g15 > float(t)
            floor_mae[str(t)] = (
                float(np.mean(np.abs(r15[fm]))) if np.any(fm) else float("nan")
            )
        p_inc = np.concatenate(pred_incl).astype(np.float64)
        g_inc = np.concatenate(gt_incl).astype(np.float64)
        m_inc = np.isfinite(g_inc) & np.isfinite(p_inc) & (g_inc >= VEG_MIN_M)
        summary_test_me = (
            float(np.mean(p_inc[m_inc] - g_inc[m_inc])) if m_inc.any() else float("nan")
        )

        rows_out.append(
            {
                "run_id": run_id,
                "summary_architecture": "SwinMultiModal",
                "summary_variant": "ae_s1",
                "summary_gt_suffix": gt_suffix,
                "done": str((pred_run / "metrics.json").is_file()),
                "summary_test_mae_all_ge0_excl_buildings": float(mean_absolute_error(g0, p0)),
                "excl_all_me": "",
                "summary_test_mae_ge1_5m_excl_buildings": float(mean_absolute_error(g15, p15)),
                "excl_ge1_5m_me": float(np.mean(r15)) if r15.size else float("nan"),
                "excl_ge1_5m_rmse": float(np.sqrt(mean_squared_error(g15, p15)))
                if g15.size
                else float("nan"),
                "excl_ge1_5m_r2": float(r2_score(g15, p15)) if g15.size > 1 else float("nan"),
                "excl_ge1_5m_n_pixels": int(m15.sum()),
                "excl_ge1_5m_mae_bin_5": floor_mae["5"],
                "excl_ge1_5m_mae_bin_10": floor_mae["10"],
                "excl_ge1_5m_mae_bin_15": floor_mae["15"],
                "excl_ge1_5m_mae_bin_20": floor_mae["20"],
                "excl_ge1_5m_mae_bin_25": floor_mae["25"],
                "excl_ge1_5m_mae_bin_30": floor_mae["30"],
                "summary_test_me": summary_test_me,
            }
        )
    return rows_out


def _row_from_unet_eval(
    *,
    ckpt: Path,
    device: torch.device,
    batch_size: int,
    masks_by_suffix: dict[str, dict[str, np.ndarray]],
    seed: int,
    test_tiles_cache: dict[tuple, list] | None,
    tile_cache_cap: int | None,
) -> dict | None:
    variant_dir = ckpt.parent
    variant = variant_dir.name
    if variant not in ALL_VARIANTS:
        return None
    run_parent = variant_dir.parent
    run_id = f"{run_parent.name}_{variant}"
    cfg_d = _parse_unet_cfg(variant_dir)
    gt_suffix = cfg_d["gt_suffix"] or "10m"
    embed_year = int(cfg_d["embed_year"])
    variants = list(cfg_d["variants"])
    arch = cfg_d["architecture"] or _infer_arch_from_ckpt_name(ckpt.name)
    s1_dir = (
        str(DATA_ROOT / "s1_multiday_1km")
        if cfg_d["s1_multiday"]
        else str(DATA_ROOT / "s1_1km")
    )

    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    # v1 payloads often omit this key. Training used legacy AlphaEarth tensors in [-2, 2]
    # (same as notebooks' ae_legacy_symmetric). Defaulting True would feed [0, 1] at eval and
    # destroy AE metrics for those runs; see models/analysis/replicate_light_ae_s1_10m_eval.py.
    ae_unit_range = False
    if isinstance(raw, dict) and isinstance(raw.get("ae_unit_range"), bool):
        ae_unit_range = bool(raw["ae_unit_range"])

    mp = MASK_DIR / f"v2_building_mask_{gt_suffix}.npz"
    if not mp.is_file():
        print(f"[skip] {run_id}: missing mask {mp.name}", flush=True)
        return None
    bdict = masks_by_suffix.get(gt_suffix)
    if not bdict:
        return None

    tile_key = (
        gt_suffix,
        tuple(variants),
        embed_year,
        bool(cfg_d["s1_multiday"]),
        seed,
        ae_unit_range,
    )
    if test_tiles_cache is not None:
        test_tiles = test_tiles_cache.get(tile_key)
        if test_tiles is None:
            bt_kw: dict = dict(
                s2_dir=str(DATA_ROOT / "s2_1km"),
                s1_dir=s1_dir,
                gt_dir=str(DATA_ROOT / "gt_1km"),
                ae_dir=str(DATA_ROOT / "ae_embeddings_10px"),
                gt_suffix=gt_suffix,
                ae_bands=AE_BANDS,
                embed_year=embed_year,
                variants=variants,
                max_tiles_per_block=0,
                seed=seed,
                ae_unit_range=ae_unit_range,
                s1_use_multiday=cfg_d["s1_multiday"],
                verbose=False,
            )
            if any("ae" in str(v) for v in variants):
                bt_kw["only_ae_year"] = embed_year
            all_tiles, _ = build_all_tiles(**bt_kw)
            test_tiles = [t for t in all_tiles if t.get("ae_year") == embed_year]
            test_tiles_cache[tile_key] = test_tiles
            _enforce_tile_cache_cap(test_tiles_cache, tile_cache_cap)
    else:
        bt_kw = dict(
            s2_dir=str(DATA_ROOT / "s2_1km"),
            s1_dir=s1_dir,
            gt_dir=str(DATA_ROOT / "gt_1km"),
            ae_dir=str(DATA_ROOT / "ae_embeddings_10px"),
            gt_suffix=gt_suffix,
            ae_bands=AE_BANDS,
            embed_year=embed_year,
            variants=variants,
            max_tiles_per_block=0,
            seed=seed,
            ae_unit_range=ae_unit_range,
            s1_use_multiday=cfg_d["s1_multiday"],
            verbose=False,
        )
        if any("ae" in str(v) for v in variants):
            bt_kw["only_ae_year"] = embed_year
        all_tiles, _ = build_all_tiles(**bt_kw)
        test_tiles = [t for t in all_tiles if t.get("ae_year") == embed_year]
    if not test_tiles:
        print(f"[skip] {run_id}: empty test_tiles", flush=True)
        return None

    ds = ModalDataset(test_tiles, variant, n_ae=len(AE_BANDS), augment=False)
    dl = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False
    )
    model: torch.nn.Module | None = None
    res = None
    test_excl = None
    try:
        model, _ = load_model_from_checkpoint(ckpt, device, architecture="auto")
        model.eval()
        res, test_excl = evaluate_residuals_style_and_building_excluded(
            model, dl, device, test_tiles, bdict,
        )
    finally:
        del dl
        del ds
        if model is not None:
            del model

    if test_excl is None:
        print(f"[skip] {run_id}: test_excl None", flush=True)
        return None

    ex0 = test_excl["all_gt_ge_0"]
    ex15 = test_excl["gt_ge1_5m"]
    mbf = ex15.get("mae_by_gt_floor") or {}
    return {
        "run_id": run_id,
        "summary_architecture": arch,
        "summary_variant": variant,
        "summary_gt_suffix": gt_suffix,
        "done": str(ckpt.is_file()),
        "summary_test_mae_all_ge0_excl_buildings": ex0.get("MAE", float("nan")),
        "excl_all_me": "",
        "summary_test_mae_ge1_5m_excl_buildings": ex15.get("MAE", float("nan")),
        "excl_ge1_5m_me": ex15.get("ME", float("nan")),
        "excl_ge1_5m_rmse": ex15.get("RMSE", float("nan")),
        "excl_ge1_5m_r2": ex15.get("R2", float("nan")),
        "excl_ge1_5m_n_pixels": ex15.get("n_pixels", 0),
        "excl_ge1_5m_mae_bin_5": mbf.get(5, float("nan")),
        "excl_ge1_5m_mae_bin_10": mbf.get(10, float("nan")),
        "excl_ge1_5m_mae_bin_15": mbf.get(15, float("nan")),
        "excl_ge1_5m_mae_bin_20": mbf.get(20, float("nan")),
        "excl_ge1_5m_mae_bin_25": mbf.get(25, float("nan")),
        "excl_ge1_5m_mae_bin_30": mbf.get(30, float("nan")),
        "summary_test_me": float(res["ME"]),
    }


def _fmt_md(rows: list[dict], cols: list[str]) -> str:
    def cell(x) -> str:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return ""
        if isinstance(x, str):
            return x
        if isinstance(x, (np.floating,)):
            x = float(x)
        if isinstance(x, float):
            return f"{x:.4f}".rstrip("0").rstrip(".") if x != int(x) else str(int(x))
        return str(x)

    widths = [len(c) for c in cols]
    str_rows = []
    for r in rows:
        str_rows.append([cell(r.get(c)) for c in cols])
        for i, c in enumerate(cols):
            widths[i] = max(widths[i], len(str_rows[-1][i]))
    sep = "|" + "|".join(":" + "-" * (w + 2) + ":" for w in widths) + "|"
    head = "| " + " | ".join(f"{cols[i]:<{widths[i]}}" for i in range(len(cols))) + " |"
    body = "\n".join(
        "| " + " | ".join(f"{str_rows[ri][i]:<{widths[i]}}" for i in range(len(cols))) + " |"
        for ri in range(len(str_rows))
    )
    return "\n".join([head, sep, body]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Inference batch size; use 1 if MPS/GPU runs out of memory.",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--tile-cache-cap",
        type=int,
        default=3,
        metavar="N",
        help=(
            "Keep at most N cached tile corpora (distinct GT suffix / modality / AE scaling …). "
            "Use 0 to disable caching (slowest, least RAM). Use a negative value for no limit."
        ),
    )
    ap.add_argument(
        "--cpu",
        action="store_true",
        help="Run U-Net inference on CPU (helps when MPS or CUDA exhausts unified/VRAM memory).",
    )
    ap.add_argument("--only-unet", action="store_true")
    ap.add_argument("--only-swin", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="Max U-Net checkpoints (0=all)")
    args = ap.parse_args()

    if args.cpu:
        device = torch.device("cpu")
    else:
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            else "cpu"
        )

    masks_by_suffix: dict[str, dict[str, np.ndarray]] = {}
    for suf in ("10m", "5m", "2_5m"):
        mp = MASK_DIR / f"v2_building_mask_{suf}.npz"
        if mp.is_file():
            masks_by_suffix[suf] = _load_masks(mp)

    data_roots = [
        REPO_ROOT / "predictions" / "data",
        DATA_ROOT,
    ]
    pred_bases = [REPO_ROOT / "predictions" / "gt_predicted"]

    rows: list[dict] = []
    if args.tile_cache_cap == 0:
        test_tiles_cache: dict[tuple, list] | None = None
        tile_evict_cap: int | None = None
    elif args.tile_cache_cap < 0:
        test_tiles_cache = {}
        tile_evict_cap = None  # cache on, eviction off (legacy unbounded RAM)
    else:
        test_tiles_cache = {}
        tile_evict_cap = int(args.tile_cache_cap)

    if not args.only_swin:
        ckpts: list[Path] = []
        for name in _CKPT_NAMES:
            ckpts.extend(CKPT_ROOT.glob(f"run_*/*/{name}"))
        ckpts = sorted({p.resolve() for p in ckpts}, key=lambda p: str(p))
        if args.limit > 0:
            ckpts = ckpts[: args.limit]
        if test_tiles_cache is None:
            cap_msg = "off"
        elif tile_evict_cap is None:
            cap_msg = "unbounded"
        else:
            cap_msg = str(tile_evict_cap)
        print(
            f"[unet] {len(ckpts)} checkpoints  device={device}  "
            f"batch_size={args.batch_size}  tile_cache={cap_msg}",
            flush=True,
        )
        for ckpt in ckpts:
            try:
                row = _row_from_unet_eval(
                    ckpt=ckpt,
                    device=device,
                    batch_size=args.batch_size,
                    masks_by_suffix=masks_by_suffix,
                    seed=args.seed,
                    test_tiles_cache=test_tiles_cache,
                    tile_cache_cap=(
                        tile_evict_cap if test_tiles_cache is not None else None
                    ),
                )
                if row:
                    rows.append(row)
                    print(f"  OK {row['run_id']}", flush=True)
            except Exception as e:
                print(f"  FAIL {ckpt}: {e}", flush=True)
            finally:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                elif device.type == "mps" and hasattr(torch.backends, "mps"):
                    torch.mps.empty_cache()

    if not args.only_unet:
        sw_rows = None
        for dr in data_roots:
            if (dr / "gt_1km").is_dir():
                sw_rows = _swin_mm_rows(
                    pred_bases=pred_bases,
                    data_root=dr,
                    masks_by_suffix=masks_by_suffix,
                )
                if sw_rows:
                    print(f"[swin] used data_root={dr}", flush=True)
                    break
        if sw_rows:
            rows.extend(sw_rows)
            for r in sw_rows:
                print(f"  OK {r['run_id']}", flush=True)

    rows.sort(key=lambda r: (r["summary_architecture"], r["run_id"]))

    cols = [
        "run_id",
        "summary_architecture",
        "summary_variant",
        "summary_gt_suffix",
        "done",
        "summary_test_mae_all_ge0_excl_buildings",
        "excl_all_me",
        "summary_test_mae_ge1_5m_excl_buildings",
        "excl_ge1_5m_me",
        "excl_ge1_5m_rmse",
        "excl_ge1_5m_r2",
        "excl_ge1_5m_n_pixels",
        "excl_ge1_5m_mae_bin_5",
        "excl_ge1_5m_mae_bin_10",
        "excl_ge1_5m_mae_bin_15",
        "excl_ge1_5m_mae_bin_20",
        "excl_ge1_5m_mae_bin_25",
        "excl_ge1_5m_mae_bin_30",
        "summary_test_me",
    ]

    out_csv = CKPT_ROOT / "V1_STATS_LEADERBOARD_EXCL_BUILDINGS.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out_r = dict(r)
            for k in cols:
                v = out_r.get(k)
                if isinstance(v, float) and not np.isfinite(v):
                    out_r[k] = ""
            w.writerow(out_r)

    out_md = CKPT_ROOT / "V1_STATS_LEADERBOARD_EXCL_BUILDINGS.md"
    out_md.write_text(_fmt_md(rows, cols), encoding="utf-8")
    print(f"Wrote {out_csv}\nWrote {out_md}", flush=True)


if __name__ == "__main__":
    main()
