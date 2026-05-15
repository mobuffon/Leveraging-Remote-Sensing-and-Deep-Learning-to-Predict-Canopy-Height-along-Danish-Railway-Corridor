#!/usr/bin/env python3
"""Evaluate exported GT-format predictions excluding OSM building pixels.

Loads GT heights from ``--gt-root``, predictions from ``--pred-dir/<run>/``, and
building masks from ``--masks-dir/v2_building_mask_<suffix>.npz`` (same semantics as v2:
``1`` = building pixel). Writes ``metrics_excl_buildings.json`` next to each run.

Example::

    conda run -n canopy-height python scripts/eval_gt_predicted_excl_buildings.py \\
        --gt-root \"predictions/data/gt_1km\" \\
        --pred-base \"predictions/gt_predicted\" \\
        --masks-dir \"predictions/masks\" \\
        --runs swin_multimodal_ae_s1_10m_20260416_212959 \\
                  swin_multimodal_ae_s1_5m_20260416_203348 \\
                  swin_multimodal_ae_s1_2_5m_20260417_190158
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


VEG_MIN_M = 1.5
HIGH_THR_M = (5, 10, 15, 20, 25, 30)


def metrics_from_aligned_arrays(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    veg_min_m: float = VEG_MIN_M,
    high_thr_m: tuple[int, ...] = HIGH_THR_M,
) -> dict:
    """Same masking logic as ``run_swin_mm_predictions_export.metrics_from_aligned_arrays``."""
    p_flat = np.asarray(pred, dtype=np.float64).ravel()
    g_flat = np.asarray(gt, dtype=np.float64).ravel()
    if p_flat.shape != g_flat.shape:
        raise ValueError(f"pred/gt shape mismatch: {p_flat.shape} vs {g_flat.shape}")

    m_all = np.isfinite(g_flat) & np.isfinite(p_flat) & (g_flat >= 0)
    res_all = p_flat[m_all] - g_flat[m_all]
    out: dict = {
        "n_pixels_all_gt_ge_0": int(res_all.size),
        "mae_all_gt_ge_0_m": float(np.mean(np.abs(res_all))) if res_all.size else float("nan"),
        "rmse_all_gt_ge_0_m": float(np.sqrt(np.mean(res_all**2))) if res_all.size else float("nan"),
        "me_all_gt_ge_0_m": float(np.mean(res_all)) if res_all.size else float("nan"),
    }

    m_veg = m_all & (g_flat >= veg_min_m)
    res = p_flat[m_veg] - g_flat[m_veg]
    veg2 = g_flat[m_veg] >= 2.0
    floor_mae: dict[str, float] = {}
    for t in high_thr_m:
        fm = g_flat[m_veg] > float(t)
        floor_mae[str(t)] = float(np.mean(np.abs(res[fm]))) if np.any(fm) else float("nan")

    out.update(
        {
            "veg_min_m": veg_min_m,
            "n_pixels_gt_ge_veg_min": int(res.size),
            "mae_vegetation_m": float(np.mean(np.abs(res))) if res.size else float("nan"),
            "rmse_vegetation_m": float(np.sqrt(np.mean(res**2))) if res.size else float("nan"),
            "me_vegetation_m": float(np.mean(res)) if res.size else float("nan"),
            "mae_gt_ge_2m_within_veg_m": float(np.mean(np.abs(res[veg2]))) if np.any(veg2) else float("nan"),
            "floor_mae_gt_above_threshold_m": floor_mae,
        }
    )
    return out


_RX_GT_SRC = re.compile(r"^GT_1km_(?:10m|5m|2_5m)_(\d+)_(\d+)_(\d+)_(\d+)")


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
        raise ValueError(f"Block mismatch in source_file {source_file} vs block {block_id}")
    return int((n_b * 10 + 9) - nt), int(et - e_b * 10)


def _parse_block_suffix(fname: str) -> tuple[str, str] | None:
    """Return ``(block_id, gt_suffix)`` e.g. ``(\"627_54\", \"2_5m\")``."""
    if not fname.startswith("GT_1km_") or not fname.endswith(".parquet"):
        return None
    body = fname[len("GT_1km_") : -len(".parquet")]
    for suf in ("2_5m", "10m", "5m"):
        tok = "_" + suf
        if body.endswith(tok):
            block_id = body[: -len(tok)]
            return block_id, suf
    return None


def _load_masks(npz_path: Path) -> dict[str, np.ndarray]:
    z = np.load(npz_path)
    return {str(k): np.asarray(z[k], dtype=np.uint8) for k in z.files}


def _metrics_with_nan_exclude(pred: np.ndarray, gt: np.ndarray, exclude: np.ndarray) -> dict:
    """Exclude pixels where ``exclude`` is True by setting GT/Pred to NaN before metrics."""
    p = np.asarray(pred, dtype=np.float64).copy()
    g = np.asarray(gt, dtype=np.float64).copy()
    ex = np.asarray(exclude, dtype=bool)
    p[ex] = np.nan
    g[ex] = np.nan
    return metrics_from_aligned_arrays(p.astype(np.float32), g.astype(np.float32))


def eval_run(
    *,
    gt_root: Path,
    pred_run_dir: Path,
    masks_by_suffix: dict[str, dict[str, np.ndarray]],
    gt_suffix: str,
) -> dict:
    mask_dict = masks_by_suffix.get(gt_suffix)
    if not mask_dict:
        raise FileNotFoundError(f"No building mask loaded for suffix _{gt_suffix}")

    pred_parquets = sorted(pred_run_dir.glob(f"GT_1km_*_{gt_suffix}.parquet"))
    if not pred_parquets:
        raise FileNotFoundError(f"No predicted parquets matching _{gt_suffix} under {pred_run_dir}")

    global_exclude_count = 0
    global_row_count = 0
    per_block: dict[str, dict] = {}

    pred_all: list[np.ndarray] = []
    gt_all: list[np.ndarray] = []
    ex_all: list[np.ndarray] = []

    for pp in pred_parquets:
        parsed = _parse_block_suffix(pp.name)
        if not parsed:
            continue
        block_id, suf = parsed
        if suf != gt_suffix:
            continue
        gp = gt_root / f"GT_1km_{block_id}_{gt_suffix}.parquet"
        if not gp.is_file():
            raise FileNotFoundError(f"Missing GT reference parquet: {gp}")

        gt_df = pd.read_parquet(gp)
        pred_df = pd.read_parquet(pp)
        if len(gt_df) != len(pred_df):
            raise ValueError(f"Row count mismatch {gp} vs {pp}")

        gt = gt_df["canopy_height_m"].to_numpy(dtype=np.float32)
        pred = pred_df["canopy_height_m"].to_numpy(dtype=np.float32)
        keys_arr = np.array(
            [_src_to_offsets(sf, block_id) for sf in gt_df["source_file"].astype(str)],
            dtype=np.int32,
        )
        row_idx = gt_df["row_index"].to_numpy(dtype=np.int32)
        col_idx = gt_df["col_index"].to_numpy(dtype=np.int32)

        exclude = np.zeros(len(gt_df), dtype=bool)
        miss_tile = 0
        shape_mismatch = 0
        for i in range(len(gt_df)):
            tr, tc = int(keys_arr[i, 0]), int(keys_arr[i, 1])
            tid = f"{block_id}_{tr}_{tc}"
            bm = mask_dict.get(tid)
            if bm is None:
                miss_tile += 1
                continue
            if bm.ndim != 2:
                continue
            if row_idx[i] >= bm.shape[0] or col_idx[i] >= bm.shape[1]:
                shape_mismatch += 1
                continue
            if bm[row_idx[i], col_idx[i]] != 0:
                exclude[i] = True

        global_exclude_count += int(exclude.sum())
        global_row_count += len(exclude)

        pred_all.append(pred)
        gt_all.append(gt)
        ex_all.append(exclude)

        per_block[block_id] = {
            **_metrics_with_nan_exclude(pred, gt, exclude),
            "n_rows": len(gt_df),
            "n_building_rows_excluded": int(exclude.sum()),
            "tiles_missing_mask_key": miss_tile,
            "mask_shape_mismatch_rows": shape_mismatch,
        }

    pred_cat = np.concatenate(pred_all)
    gt_cat = np.concatenate(gt_all)
    ex_cat = np.concatenate(ex_all)

    return {
        "gt_suffix": gt_suffix,
        "veg_min_m": VEG_MIN_M,
        "reference_gt_root": str(gt_root.resolve()),
        "pred_run_dir": str(pred_run_dir.resolve()),
        "n_parquet_files": len(pred_parquets),
        "total_rows": int(global_row_count),
        "rows_marked_building": int(global_exclude_count),
        "fraction_rows_building": float(global_exclude_count / max(1, global_row_count)),
        "global_excluding_buildings": _metrics_with_nan_exclude(pred_cat, gt_cat, ex_cat),
        "per_block_excluding_buildings": per_block,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gt-root", type=Path, required=True, help="Directory with GT_1km_* reference parquets")
    p.add_argument("--pred-base", type=Path, required=True, help="Parent of per-run prediction folders")
    p.add_argument("--masks-dir", type=Path, required=True, help="Folder containing v2_building_mask_*.npz")
    p.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Run folder names under --pred-base",
    )
    args = p.parse_args()

    gt_root = args.gt_root.expanduser().resolve()
    pred_base = args.pred_base.expanduser().resolve()
    masks_dir = args.masks_dir.expanduser().resolve()

    masks_by_suffix: dict[str, dict[str, np.ndarray]] = {}
    for suf in ("10m", "5m", "2_5m"):
        mp = masks_dir / f"v2_building_mask_{suf}.npz"
        if mp.is_file():
            masks_by_suffix[suf] = _load_masks(mp)

    for run_name in args.runs:
        pred_run = pred_base / run_name
        if not pred_run.is_dir():
            print(f"[skip] not a directory: {pred_run}", flush=True)
            continue

        mpath = pred_run / "metrics.json"
        if mpath.is_file():
            gt_suffix = str(json.loads(mpath.read_text(encoding="utf-8")).get("gt_suffix", ""))
        else:
            gt_suffix = ""

        if gt_suffix not in masks_by_suffix:
            raise SystemExit(
                f"{run_name}: cannot resolve gt_suffix (metrics.json missing or unknown); "
                f"got {gt_suffix!r}. Expected one of {sorted(masks_by_suffix)}."
            )

        print(f"\n=== {run_name} (_{gt_suffix}) ===", flush=True)
        out = eval_run(
            gt_root=gt_root,
            pred_run_dir=pred_run,
            masks_by_suffix=masks_by_suffix,
            gt_suffix=gt_suffix,
        )

        # Strict JSON (sanitize nan)
        def _san(o):
            if isinstance(o, dict):
                return {k: _san(v) for k, v in o.items()}
            if isinstance(o, list):
                return [_san(v) for v in o]
            if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
                return None
            return o

        outp = pred_run / "metrics_excl_buildings.json"
        outp.write_text(json.dumps(_san(out), indent=2), encoding="utf-8")
        g = out["global_excluding_buildings"]

        def _fmt(z):
            try:
                z = float(z)
                return f"{z:.4f}" if np.isfinite(z) else "nan"
            except (TypeError, ValueError):
                return "nan"

        print(
            f"  wrote {outp.name}  veg MAE={_fmt(g['mae_vegetation_m'])} m  "
            f"RMSE={_fmt(g['rmse_vegetation_m'])} m  "
            f"bld rows={out['rows_marked_building']:,}/{out['total_rows']:,} "
            f"({100.0 * out['fraction_rows_building']:.2f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
