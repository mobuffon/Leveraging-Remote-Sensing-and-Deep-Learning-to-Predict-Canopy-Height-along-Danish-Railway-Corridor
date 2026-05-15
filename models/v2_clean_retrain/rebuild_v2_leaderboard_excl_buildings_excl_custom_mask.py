#!/usr/bin/env python3
"""Build V2 leaderboard excluding building + custom-mask pixels via live inference.

For each run, loads the checkpoint and runs a forward pass on the temporal **test**
split (same tiles as ``train_unet.py`` / ``eval_v2_stage_metrics.py``). **Predictions**
always come from that inference step, not from any saved prediction raster.

**Ground truth** is reference canopy height from ``v2_config.GT_DIR`` parquet tiles
(``canopy_height_m`` via ``build_all_tiles`` / ``ModalDataset``). This pipeline never
reads model-exported ``gt_predicted/*.parquet``.

**Blank metrics:** most often there is **no U-Net ``.pt`` file** under the run directory
(only logs or JSON). **Swin** runs are **not evaluated here** — they use ``swin.pt`` and
the **mosaic** dataloader in ``train_swin.py``, not this 1 km ``ModalDataset`` path; see
``skip_reason`` in the output table.

Pixels: GT ≥ 0 for all-height columns; GT ≥ 1.5 m for canopy-focused columns; both
exclude v2 building footprints and ``custom_structure_mask_*`` pixels.

Writes:
  - checkpoints/V2_STATS_LEADERBOARD_EXCL_BUILDINGS_EXCL_CUSTOM_MASK.csv
  - checkpoints/V2_STATS_LEADERBOARD_EXCL_BUILDINGS_EXCL_CUSTOM_MASK.md

**Why this can feel slow:** each run loads checkpoints and runs a full forward pass over
the temporal test tiles. ``build_all_tiles`` reads many parquet files per block (S2, S1,
GT) plus AlphaEarth ``npz`` — by default that work used to repeat **once per checkpoint**
and used to touch **all** AE-year blocks before filtering to ``ae_year == embed_year``.
The script now passes ``only_ae_year=embed_year`` for AE variants (see ``build_all_tiles``
docstring) and **caches** the test tile list when GT suffix, S1 mode, variant, and embed
year match across runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

V2_ROOT = Path(__file__).resolve().parent
REPO_ROOT = V2_ROOT.parents[1]
CKPT = V2_ROOT / "checkpoints"
OUT_CSV = CKPT / "V2_STATS_LEADERBOARD_EXCL_BUILDINGS_EXCL_CUSTOM_MASK.csv"
OUT_MD = CKPT / "V2_STATS_LEADERBOARD_EXCL_BUILDINGS_EXCL_CUSTOM_MASK.md"
CUSTOM_ROOT = REPO_ROOT / "models" / "analysis" / "artifacts"
VEG_MIN_M = 1.5

sys.path.insert(0, str(REPO_ROOT / "models"))

from canopy_height_modal_compare.band_focus_utils import load_model_from_checkpoint
from canopy_height_modal_compare.data_pipeline import ModalDataset, build_all_tiles
from v2_clean_retrain.v2_config import (
    AE_BANDS,
    AE_DIR,
    GT_DIR,
    MASK_DIR,
    S1_DIR,
    S1_MULTIDAY_DIR,
    S2_DIR,
    TrainingRun,
    V2UNetConfig,
    run_by_id,
)

COLS = [
    "run_id",
    "summary_architecture",
    "summary_variant",
    "summary_gt_suffix",
    "done",
    "skip_reason",
    "summary_test_mae_all_ge0_excl_buildings_excl_custom",
    "excl_all_me",
    "summary_test_mae_ge1_5m_excl_buildings_excl_custom",
    "excl_ge1_5m_me",
    "excl_ge1_5m_rmse",
    "excl_ge1_5m_r2",
    "excl_ge1_5m_r2_gt_15_20",
    "excl_ge1_5m_r2_gt_15_30",
    "excl_ge1_5m_n_pixels",
    "excl_ge1_5m_mae_bin_5",
    "excl_ge1_5m_mae_bin_10",
    "excl_ge1_5m_mae_bin_15",
    "excl_ge1_5m_mae_bin_20",
    "excl_ge1_5m_mae_bin_25",
    "excl_ge1_5m_mae_bin_30",
]


def cell(x: object) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, (np.floating,)):
        x = float(x)
    if isinstance(x, float):
        s = f"{x:.4f}".rstrip("0").rstrip(".")
        return s if s != "-0" else "0"
    if isinstance(x, bool):
        return str(x)
    return str(x)


def fmt_md(rows: list[dict], cols: list[str]) -> str:
    widths = [len(c) for c in cols]
    str_rows = []
    for r in rows:
        str_rows.append([cell(r.get(c)) for c in cols])
        for i in range(len(cols)):
            widths[i] = max(widths[i], len(str_rows[-1][i]))
    sep = "|" + "|".join(":" + "-" * (w + 2) + ":" for w in widths) + "|"
    head = "| " + " | ".join(f"{cols[i]:<{widths[i]}}" for i in range(len(cols))) + " |"
    body = "\n".join(
        "| " + " | ".join(f"{str_rows[ri][i]:<{widths[i]}}" for i in range(len(cols))) + " |"
        for ri in range(len(str_rows))
    )
    return "\n".join([head, sep, body]) + "\n"


def has_weights(d: Path) -> bool:
    for n in (
        "heavy_unet.pt",
        "light_unet.pt",
        "heavy_unet_dropout.pt",
        "light_unet_dropout.pt",
        "swin.pt",
    ):
        if (d / n).is_file():
            return True
    return False


def _load_mask(npz_path: Path) -> dict[str, np.ndarray]:
    if not npz_path.is_file():
        return {}
    z = np.load(str(npz_path), allow_pickle=False)
    return {str(k): np.asarray(z[k], dtype=bool) for k in z.files}


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2:
        return float("nan")
    y_mean = float(np.mean(y_true))
    ss_tot = float(np.sum((y_true - y_mean) ** 2))
    if ss_tot <= 0.0:
        return float("nan")
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    return 1.0 - ss_res / ss_tot


def _resolve_run(run_id: str, summary: dict) -> TrainingRun | None:
    r = run_by_id(run_id)
    if r is not None:
        return r
    arch = summary.get("architecture")
    if arch not in ("LightUNet", "HeavyUNet", "SwinMultiModal"):
        return None
    return TrainingRun(
        run_id=run_id,
        architecture=arch,
        variant=str(summary.get("variant") or "ae_s1"),
        gt_suffix=str(summary.get("gt_suffix") or "10m"),
        dropout=float(summary.get("dropout") or 0.0),
        phase=-1,
    )


def _expected_unet_weight_name(run: TrainingRun) -> str:
    if run.architecture == "HeavyUNet":
        return "heavy_unet_dropout.pt" if run.dropout and run.dropout > 0 else "heavy_unet.pt"
    return "light_unet_dropout.pt" if run.dropout and run.dropout > 0 else "light_unet.pt"


def _checkpoint_path(run: TrainingRun) -> Path | None:
    d = run.checkpoint_dir
    if run.architecture == "SwinMultiModal":
        cand = d / "swin.pt"
        return cand if cand.is_file() else None
    if run.architecture == "HeavyUNet":
        cand = (
            d / "heavy_unet_dropout.pt"
            if run.dropout and run.dropout > 0
            else d / "heavy_unet.pt"
        )
    elif run.architecture == "LightUNet":
        cand = (
            d / "light_unet_dropout.pt"
            if run.dropout and run.dropout > 0
            else d / "light_unet.pt"
        )
    else:
        return None
    return cand if cand.is_file() else None


def _test_tiles_cache_key(
    run: TrainingRun, cfg: V2UNetConfig, s1_multiday: bool
) -> tuple:
    """Inputs that determine the stacked test tensor list from ``build_all_tiles``."""
    return (
        run.gt_suffix,
        run.variant,
        bool(s1_multiday),
        int(cfg.embed_year),
        int(cfg.seed),
        bool(cfg.ae_unit_range),
    )


def _test_tiles_for_run(
    run: TrainingRun, cfg: V2UNetConfig, s1_dir: str, s1_multiday: bool
) -> list[dict]:
    """Temporal test tiles only (``ae_year == embed_year``).

    Uses ``only_ae_year`` when the variant loads AE so blocks from other inventory years
    never hit disk (matches ``train_unet.py`` filter but avoids redundant I/O).
    """
    kw: dict = dict(
        s2_dir=str(S2_DIR),
        s1_dir=s1_dir,
        gt_dir=str(GT_DIR),
        ae_dir=str(AE_DIR),
        gt_suffix=run.gt_suffix,
        ae_bands=list(AE_BANDS),
        embed_year=int(cfg.embed_year),
        variants=[run.variant],
        max_tiles_per_block=0,
        seed=int(cfg.seed),
        ae_unit_range=bool(cfg.ae_unit_range),
        s1_use_multiday=s1_multiday,
        verbose=False,
    )
    # Non-AE variants must not pass only_ae_year (would wrongly drop blocks lacking AE map).
    if "ae" in run.variant:
        kw["only_ae_year"] = int(cfg.embed_year)

    all_tiles, _ = build_all_tiles(**kw)
    return [t for t in all_tiles if t.get("ae_year") == int(cfg.embed_year)]


def _row_blank(
    run_id: str,
    summary: dict,
    done: bool,
    *,
    skip_reason: str = "",
    run: TrainingRun | None = None,
) -> dict:
    arch = summary.get("architecture") or (run.architecture if run else "") or ""
    variant = summary.get("variant") or (run.variant if run else "") or ""
    gt_suffix = summary.get("gt_suffix") or (run.gt_suffix if run else "") or ""
    return {
        "run_id": run_id,
        "summary_architecture": arch,
        "summary_variant": variant,
        "summary_gt_suffix": gt_suffix,
        "done": done,
        "skip_reason": skip_reason,
        "summary_test_mae_all_ge0_excl_buildings_excl_custom": "",
        "excl_all_me": "",
        "summary_test_mae_ge1_5m_excl_buildings_excl_custom": "",
        "excl_ge1_5m_me": "",
        "excl_ge1_5m_rmse": "",
        "excl_ge1_5m_r2": "",
        "excl_ge1_5m_r2_gt_15_20": "",
        "excl_ge1_5m_r2_gt_15_30": "",
        "excl_ge1_5m_n_pixels": "",
        "excl_ge1_5m_mae_bin_5": "",
        "excl_ge1_5m_mae_bin_10": "",
        "excl_ge1_5m_mae_bin_15": "",
        "excl_ge1_5m_mae_bin_20": "",
        "excl_ge1_5m_mae_bin_25": "",
        "excl_ge1_5m_mae_bin_30": "",
    }


def _metrics_for_run(
    run_id: str,
    summary: dict,
    done: bool,
    *,
    device: torch.device,
    batch_size: int,
    test_tiles_cache: dict[tuple, list[dict]] | None,
) -> dict:
    run = _resolve_run(run_id, summary)
    if run is None:
        return _row_blank(run_id, summary, done, skip_reason="unknown_run_not_in_matrix_no_arch_in_summary")

    if run.architecture == "SwinMultiModal":
        ck_sw = _checkpoint_path(run)
        if ck_sw is None:
            return _row_blank(
                run_id, summary, done, skip_reason="missing_swin_pt", run=run,
            )
        return _row_blank(
            run_id,
            summary,
            done,
            skip_reason="swin_skipped_evaluate_via_train_swin_mosaic_dataloader_not_unet_parquets",
            run=run,
        )

    ckpt = _checkpoint_path(run)
    if ckpt is None:
        need = _expected_unet_weight_name(run)
        return _row_blank(
            run_id,
            summary,
            done,
            skip_reason=f"missing_unet_weights_expected_{need}",
            run=run,
        )

    cfg = V2UNetConfig()
    s1_multiday = "multiday" in run_id
    s1_dir = str(S1_MULTIDAY_DIR) if s1_multiday else str(S1_DIR)

    ck_tiles = _test_tiles_cache_key(run, cfg, s1_multiday)
    if test_tiles_cache is not None:
        test_tiles = test_tiles_cache.get(ck_tiles)
        if test_tiles is None:
            test_tiles = _test_tiles_for_run(run, cfg, s1_dir, s1_multiday)
            test_tiles_cache[ck_tiles] = test_tiles
    else:
        test_tiles = _test_tiles_for_run(run, cfg, s1_dir, s1_multiday)
    if not test_tiles:
        return _row_blank(run_id, summary, done, skip_reason="empty_temporal_test_tiles", run=run)

    bmap = _load_mask(MASK_DIR / f"v2_building_mask_{run.gt_suffix}.npz")
    cmap = _load_mask(CUSTOM_ROOT / f"custom_structure_mask_{run.gt_suffix}.npz")

    ds = ModalDataset(test_tiles, run.variant, n_ae=len(AE_BANDS), augment=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)

    try:
        model, _meta = load_model_from_checkpoint(ckpt, device, architecture="auto")
        model.eval()
    except Exception:
        return _row_blank(
            run_id,
            summary,
            done,
            skip_reason="unet_checkpoint_load_failed_corrupt_or_arch_mismatch",
            run=run,
        )

    p_parts: list[np.ndarray] = []
    g_parts: list[np.ndarray] = []
    excl_parts: list[np.ndarray] = []

    try:
        with torch.no_grad():
            for xb, yb in dl:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                if pred.shape != yb.shape:
                    pred = F.interpolate(pred, yb.shape[-2:], mode="bilinear", align_corners=False)
                p_parts.append(pred.detach().cpu().numpy().ravel())
                g_parts.append(yb.detach().cpu().numpy().ravel())

            for t in test_tiles:
                gt = np.asarray(t["gt"], dtype=np.float32)
                h, w = gt.shape[-2], gt.shape[-1]
                tile_id = f"{t['block']}_{int(t['tile_row'])}_{int(t['tile_col'])}"
                bm = bmap.get(tile_id)
                cm = cmap.get(tile_id)
                excluded = np.zeros((h, w), dtype=bool)
                if bm is None and cm is None:
                    pass
                else:
                    if bm is not None and bm.ndim == 2 and bm.shape == (h, w):
                        excluded |= bm.astype(bool)
                    if cm is not None and cm.ndim == 2 and cm.shape == (h, w):
                        excluded |= cm.astype(bool)
                excl_parts.append(excluded.ravel())
    except Exception:
        return _row_blank(run_id, summary, done, skip_reason="unet_inference_failed_runtime_error", run=run)

    if not p_parts:
        return _row_blank(run_id, summary, done, skip_reason="inference_empty_no_batches", run=run)

    p = np.concatenate(p_parts).astype(np.float64)
    g = np.concatenate(g_parts).astype(np.float64)
    excl = np.concatenate(excl_parts).astype(bool)

    n = min(len(p), len(g), len(excl))
    p, g, excl = p[:n], g[:n], excl[:n]

    finite = np.isfinite(p) & np.isfinite(g)
    ok_all = finite & (g >= 0.0) & (~excl)
    ok_veg = finite & (g >= VEG_MIN_M) & (~excl)

    if not np.any(ok_all):
        return _row_blank(run_id, summary, done, skip_reason="no_pixels_ge0_after_masks", run=run)

    r_all = p[ok_all] - g[ok_all]
    p_veg = p[ok_veg]
    g_veg = g[ok_veg]
    r_veg = p_veg - g_veg

    floor_mae: dict[int, float] = {}
    for t in (5, 10, 15, 20, 25, 30):
        fm = g_veg > float(t)
        floor_mae[t] = float(np.mean(np.abs(r_veg[fm]))) if np.any(fm) else float("nan")

    bin_15_20 = ok_veg & (g >= 15.0) & (g < 20.0)
    bin_15_30 = ok_veg & (g >= 15.0) & (g < 30.0)
    g_1520 = g[bin_15_20]
    p_1520 = p[bin_15_20]
    g_1530 = g[bin_15_30]
    p_1530 = p[bin_15_30]

    return {
        "run_id": run_id,
        "summary_architecture": summary.get("architecture") or run.architecture,
        "summary_variant": summary.get("variant") or run.variant,
        "summary_gt_suffix": summary.get("gt_suffix") or run.gt_suffix,
        "done": done,
        "skip_reason": "",
        "summary_test_mae_all_ge0_excl_buildings_excl_custom": float(np.mean(np.abs(r_all))),
        "excl_all_me": float(np.mean(r_all)),
        "summary_test_mae_ge1_5m_excl_buildings_excl_custom": float(np.mean(np.abs(r_veg)))
        if r_veg.size
        else float("nan"),
        "excl_ge1_5m_me": float(np.mean(r_veg)) if r_veg.size else float("nan"),
        "excl_ge1_5m_rmse": float(np.sqrt(np.mean(r_veg**2))) if r_veg.size else float("nan"),
        "excl_ge1_5m_r2": _safe_r2(g_veg, p_veg),
        "excl_ge1_5m_r2_gt_15_20": _safe_r2(g_1520, p_1520),
        "excl_ge1_5m_r2_gt_15_30": _safe_r2(g_1530, p_1530),
        "excl_ge1_5m_n_pixels": int(r_veg.size),
        "excl_ge1_5m_mae_bin_5": floor_mae[5],
        "excl_ge1_5m_mae_bin_10": floor_mae[10],
        "excl_ge1_5m_mae_bin_15": floor_mae[15],
        "excl_ge1_5m_mae_bin_20": floor_mae[20],
        "excl_ge1_5m_mae_bin_25": floor_mae[25],
        "excl_ge1_5m_mae_bin_30": floor_mae[30],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument(
        "--device",
        default=None,
        help="cuda | mps | cpu (default: auto)",
    )
    ap.add_argument("--limit", type=int, default=0, help="Max runs to score (0=all); order is sorted dir listing")
    args = ap.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            else "cpu"
        )

    dirs = sorted((d for d in CKPT.iterdir() if d.is_dir() and d.name.startswith("v2_")), key=lambda p: p.name)
    if args.limit > 0:
        dirs = dirs[: args.limit]

    test_tiles_cache: dict[tuple, list[dict]] = {}
    rows: list[dict] = []
    for d in dirs:
        sp = d / "summary.json"
        summary = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {}
        done = (d / "DONE").is_file() or has_weights(d)
        print(f"infer {d.name} …", flush=True)
        rows.append(
            _metrics_for_run(
                d.name,
                summary,
                done,
                device=device,
                batch_size=args.batch_size,
                test_tiles_cache=test_tiles_cache,
            )
        )

    def sort_key(r: dict) -> tuple:
        v = r.get("summary_test_mae_ge1_5m_excl_buildings_excl_custom")
        if v == "" or v is None:
            return (2, math.inf, str(r.get("run_id", "")))
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return (2, math.inf, str(r.get("run_id", "")))
        if not math.isfinite(fv):
            return (2, math.inf, str(r.get("run_id", "")))
        return (0, fv, str(r.get("run_id", "")))

    rows.sort(key=sort_key)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = {}
            for k in COLS:
                v = r.get(k)
                if isinstance(v, float) and not np.isfinite(v):
                    out[k] = ""
                elif v is None:
                    out[k] = ""
                else:
                    out[k] = v
            w.writerow(out)

    OUT_MD.write_text(fmt_md(rows, COLS), encoding="utf-8")
    print(f"Wrote {len(rows)} rows -> {OUT_CSV}\n{OUT_MD}  device={device}")


if __name__ == "__main__":
    main()
