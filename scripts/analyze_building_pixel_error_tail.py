#!/usr/bin/env python3
"""Test whether extreme |pred−GT| concentrates on OSM building pixels vs vegetation pool.

Computes MAE-type means over vegetation pixels (GT ≥ 1.5 m), stratified by building mask,
then analyzes **tails**: global max error, counts above absolute-error thresholds,
and composition (building fraction) among the worst-K pixels — without storing all residuals.

Writes ``building_tail_analysis.json`` next to each run folder.

Example::

    conda run -n canopy-height python scripts/analyze_building_pixel_error_tail.py \\
        --gt-root \"predictions/data/gt_1km\" \\
        --pred-base \"predictions/gt_predicted\" \\
        --masks-dir \"predictions/masks\" \\
        --runs swin_multimodal_ae_s1_10m_20260416_212959 \\
                  swin_multimodal_ae_s1_5m_20260416_203348 \\
                  swin_multimodal_ae_s1_2_5m_20260417_190158 \\
        --top-k 5000
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

VEG_MIN_M = 1.5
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


def _sanitize_json(o):
    if isinstance(o, dict):
        return {k: _sanitize_json(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_sanitize_json(v) for v in o]
    if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
        return None
    return o


def analyze_run(
    *,
    gt_root: Path,
    pred_run_dir: Path,
    mask_dict: dict[str, np.ndarray],
    gt_suffix: str,
    veg_min_m: float,
    abs_err_thresholds_m: tuple[float, ...],
    top_k: int,
) -> dict:
    """Streaming accumulation over parquet rows."""
    pred_parquets = sorted(pred_run_dir.glob(f"GT_1km_*_{gt_suffix}.parquet"))
    if not pred_parquets:
        raise FileNotFoundError(f"No predicted parquets matching _{gt_suffix} under {pred_run_dir}")

    # Vegetation pixels: sums for mean |err| stratified by building
    sum_ae_veg_nb = 0.0
    n_veg_nb = 0
    sum_ae_veg_b = 0.0
    n_veg_b = 0

    # All veg pixels (for baseline MAE — matches metrics.json vegetation definition)
    sum_ae_veg_all = 0.0
    n_veg_all = 0

    global_max_ae = -1.0
    global_max_is_building: bool | None = None

    # Above thresholds on veg pixels only (absolute residual)
    above_counts = {str(t): {"n_total": 0, "n_building": 0} for t in abs_err_thresholds_m}

    # Collect union of per-block top-K candidates → global top-K (each global worst-K pixel is block-local top-K)
    merge_candidates: list[tuple[float, bool]] = []

    total_veg_pixels = 0
    veg_building_pixels = 0

    for pp in pred_parquets:
        parsed = _parse_block_suffix(pp.name)
        if not parsed:
            continue
        block_id, suf = parsed
        if suf != gt_suffix:
            continue

        gp = gt_root / f"GT_1km_{block_id}_{gt_suffix}.parquet"
        gt_df = pd.read_parquet(gp)
        pred_df = pd.read_parquet(pp)
        if len(gt_df) != len(pred_df):
            raise ValueError(f"Row mismatch {gp} vs {pp}")

        gt = gt_df["canopy_height_m"].to_numpy(dtype=np.float64)
        pred = pred_df["canopy_height_m"].to_numpy(dtype=np.float64)
        keys_arr = np.array(
            [_src_to_offsets(sf, block_id) for sf in gt_df["source_file"].astype(str)],
            dtype=np.int32,
        )
        row_idx = gt_df["row_index"].to_numpy(dtype=np.int32)
        col_idx = gt_df["col_index"].to_numpy(dtype=np.int32)

        n = len(gt_df)
        is_bld = np.zeros(n, dtype=bool)
        for i in range(n):
            tr, tc = int(keys_arr[i, 0]), int(keys_arr[i, 1])
            tid = f"{block_id}_{tr}_{tc}"
            bm = mask_dict.get(tid)
            if bm is None:
                continue
            if row_idx[i] >= bm.shape[0] or col_idx[i] >= bm.shape[1]:
                continue
            if bm[row_idx[i], col_idx[i]] != 0:
                is_bld[i] = True

        ae = np.abs(pred - gt)
        veg = np.isfinite(gt) & np.isfinite(pred) & (gt >= veg_min_m)
        total_veg_pixels += int(veg.sum())
        veg_building_pixels += int((veg & is_bld).sum())

        if np.any(veg):
            v_ae = ae[veg].astype(np.float64)
            v_b = is_bld[veg]

            sum_ae_veg_all += float(v_ae.sum())
            n_veg_all += int(v_ae.size)

            m_nb = ~v_b
            if np.any(m_nb):
                sum_ae_veg_nb += float(v_ae[m_nb].sum())
                n_veg_nb += int(m_nb.sum())
            if np.any(v_b):
                sum_ae_veg_b += float(v_ae[v_b].sum())
                n_veg_b += int(v_b.sum())

            imax = int(np.argmax(v_ae))
            local_max = float(v_ae[imax])
            local_is_b = bool(v_b[imax])
            if local_max > global_max_ae:
                global_max_ae = local_max
                global_max_is_building = local_is_b

            for t in abs_err_thresholds_m:
                ts = str(t)
                above = v_ae >= float(t)
                above_counts[ts]["n_total"] += int(above.sum())
                above_counts[ts]["n_building"] += int((above & v_b).sum())

            if top_k > 0 and len(v_ae) > 0:
                kk = min(top_k, len(v_ae))
                idx = np.argpartition(v_ae, -kk)[-kk:]
                for ii in idx:
                    merge_candidates.append((float(v_ae[int(ii)]), bool(v_b[int(ii)])))

    merge_candidates.sort(key=lambda x: -x[0])
    worst = merge_candidates[:top_k]
    k_eff = len(worst)
    n_bld_in_worst = sum(1 for _, b in worst if b)

    mae_veg_all = sum_ae_veg_all / max(1, n_veg_all)
    mae_veg_nb = sum_ae_veg_nb / max(1, n_veg_nb)
    mae_veg_b = sum_ae_veg_b / max(1, n_veg_b)

    share_bld_veg = float(veg_building_pixels / max(1, total_veg_pixels))

    above_frac = {}
    for t in abs_err_thresholds_m:
        ts = str(t)
        row = above_counts[ts]
        nt = row["n_total"]
        nb = row["n_building"]
        above_frac[ts] = {
            "n_veg_pixels_with_abs_err_ge": nt,
            "n_of_those_on_buildings": nb,
            "fraction_high_err_that_is_building": float(nb / max(1, nt)),
            "as_share_of_all_veg_pixels": float(nt / max(1, total_veg_pixels)),
        }

    return {
        "veg_min_m": veg_min_m,
        "gt_suffix": gt_suffix,
        "total_vegetation_pixels": int(total_veg_pixels),
        "vegetation_pixels_marked_building": int(veg_building_pixels),
        "share_vegetation_pixels_on_buildings": share_bld_veg,
        "mae_abs_error_vegetation_all_m": float(mae_veg_all),
        "mae_abs_error_vegetation_non_building_m": float(mae_veg_nb),
        "mae_abs_error_vegetation_on_buildings_m": float(mae_veg_b),
        "delta_mae_building_minus_non_building_m": float(mae_veg_b - mae_veg_nb),
        "global_max_abs_error_m": float(global_max_ae) if global_max_ae >= 0 else None,
        "global_max_abs_error_pixel_is_building": global_max_is_building,
        "high_abs_error_thresholds_m": above_frac,
        "top_k": int(top_k),
        "top_k_effective": k_eff,
        "top_k_worst_pixels_building_count": int(n_bld_in_worst),
        "top_k_worst_pixels_building_fraction": float(n_bld_in_worst / max(1, k_eff)),
        "top_k_sample": [
            {"abs_error_m": float(ae), "is_building": b} for ae, b in worst[: min(20, len(worst))]
        ],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gt-root", type=Path, required=True)
    p.add_argument("--pred-base", type=Path, required=True)
    p.add_argument("--masks-dir", type=Path, required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--veg-min-m", type=float, default=VEG_MIN_M)
    p.add_argument(
        "--abs-err-thresholds",
        type=str,
        default="5,10,15,20,25,30,35",
        help="Comma-separated absolute-error cutoffs (m) on vegetation pixels",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=5000,
        help="Track the K largest |pred−GT| among vegetation pixels (union of per-block top-K).",
    )
    args = p.parse_args()

    gt_root = args.gt_root.expanduser().resolve()
    pred_base = args.pred_base.expanduser().resolve()
    masks_dir = args.masks_dir.expanduser().resolve()
    thr = tuple(float(x.strip()) for x in args.abs_err_thresholds.split(",") if x.strip())

    masks_by_suffix = {}
    for suf in ("10m", "5m", "2_5m"):
        mp = masks_dir / f"v2_building_mask_{suf}.npz"
        if mp.is_file():
            masks_by_suffix[suf] = _load_masks(mp)

    for run_name in args.runs:
        pred_run = pred_base / run_name
        mp = pred_run / "metrics.json"
        if not mp.is_file():
            print(f"[skip] no metrics.json: {pred_run}", flush=True)
            continue
        gt_suffix = str(json.loads(mp.read_text(encoding="utf-8")).get("gt_suffix", ""))
        if gt_suffix not in masks_by_suffix:
            print(f"[skip] unknown suffix {gt_suffix!r}: {run_name}", flush=True)
            continue

        out = analyze_run(
            gt_root=gt_root,
            pred_run_dir=pred_run,
            mask_dict=masks_by_suffix[gt_suffix],
            gt_suffix=gt_suffix,
            veg_min_m=float(args.veg_min_m),
            abs_err_thresholds_m=thr,
            top_k=max(0, int(args.top_k)),
        )

        outp = pred_run / "building_tail_analysis.json"
        outp.write_text(json.dumps(_sanitize_json(out), indent=2), encoding="utf-8")

        mx = out["global_max_abs_error_m"]
        mx_str = f"{mx:.3f}" if mx is not None else "nan"
        print(f"\n=== {run_name} (_{gt_suffix}) ===", flush=True)
        print(
            f"  veg pixels: {out['total_vegetation_pixels']:,}  "
            f"building share (veg pool): {100.0 * out['share_vegetation_pixels_on_buildings']:.2f}%",
            flush=True,
        )
        print(
            f"  MAE|err| veg — all {out['mae_abs_error_vegetation_all_m']:.4f} m  "
            f"non-bld {out['mae_abs_error_vegetation_non_building_m']:.4f} m  "
            f"bld {out['mae_abs_error_vegetation_on_buildings_m']:.4f} m  "
            f"(Δ bld−non {out['delta_mae_building_minus_non_building_m']:+.4f} m)",
            flush=True,
        )
        print(
            f"  GLOBAL MAX |err| = {mx_str} m  → pixel is building? {out['global_max_abs_error_pixel_is_building']}",
            flush=True,
        )
        print(
            f"  Worst-{out['top_k_effective']} veg pixels: "
            f"{100.0 * out['top_k_worst_pixels_building_fraction']:.1f}% on buildings "
            f"({out['top_k_worst_pixels_building_count']}/{out['top_k_effective']})",
            flush=True,
        )
        print(f"  wrote {outp}", flush=True)

        tail25 = out["high_abs_error_thresholds_m"].get("25.0") or out["high_abs_error_thresholds_m"].get("25")
        tail30 = out["high_abs_error_thresholds_m"].get("30.0") or out["high_abs_error_thresholds_m"].get("30")
        if tail25:
            print(
                f"  |err|≥25 m (veg): {tail25['n_veg_pixels_with_abs_err_ge']:,} px  "
                f"{100.0 * tail25['fraction_high_err_that_is_building']:.1f}% of those are buildings",
                flush=True,
            )
        if tail30:
            print(
                f"  |err|≥30 m (veg): {tail30['n_veg_pixels_with_abs_err_ge']:,} px  "
                f"{100.0 * tail30['fraction_high_err_that_is_building']:.1f}% of those are buildings",
                flush=True,
            )


if __name__ == "__main__":
    main()
