#!/usr/bin/env python3
"""Headless v2 U-Net inference + GT-format parquet export (10 m / 5 m / 2.5 m).

Loads ``LightUNet`` / ``HeavyUNet`` checkpoints under ``models/v2_clean_retrain/checkpoints/<run_id>/``,
loads modal stacks via ``build_tiles_for_block`` / ``ModalDataset`` like training, and writes
``GT_1km_<block>_<gt_suffix>.parquet`` under ``--out-dir/<run_id>/`` (same row layout as source GT).
Inference runs **one spatial block at a time** so RSS stays bounded on laptop GPUs.

Example::

    conda run -n canopy-height python scripts/run_unet_v2_predictions_export.py \\
        --data-root "predictions/data" \\
        --out-dir "predictions/gt_predicted" \\
        --run-id v2_light_ae_s1_2_5m \\
        --split all
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
_MODELS = REPO_ROOT / "models"
if str(_MODELS) not in sys.path:
    sys.path.insert(0, str(_MODELS))

from canopy_height_modal_compare.band_focus_utils import load_model_from_checkpoint  # noqa: E402
from canopy_height_modal_compare.data_pipeline import (  # noqa: E402
    ModalDataset,
    assign_train_val_split,
    build_tiles_for_block,
    discover_available_blocks,
    _variants_need_ae,
)
from v2_clean_retrain.v2_config import (  # noqa: E402
    AE_BANDS,
    V2UNetConfig,
    run_by_id,
)

_RX_GT_SRC = re.compile(r"^GT_1km_(?:10m|5m|2_5m)_(\d+)_(\d+)_(\d+)_(\d+)")
VEG_MIN_M = 1.5
HIGH_THR_M = (5, 10, 15, 20, 25, 30)


def metrics_from_aligned_arrays(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    veg_min_m: float = VEG_MIN_M,
    high_thr_m: tuple[int, ...] = HIGH_THR_M,
) -> dict:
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


def _sanitize_for_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    if isinstance(obj, (np.floating,)):
        x = float(obj)
        if np.isnan(x) or np.isinf(x):
            return None
        return x
    return obj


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


def _checkpoint_path(run, ckpt_root: Path | None = None) -> Path | None:
    d = (ckpt_root / run.run_id) if ckpt_root is not None else run.checkpoint_dir
    if run.architecture == "HeavyUNet":
        if run.dropout and run.dropout > 0:
            cand = d / "heavy_unet_dropout.pt"
        else:
            cand = d / "heavy_unet.pt"
    else:
        if run.dropout and run.dropout > 0:
            cand = d / "light_unet_dropout.pt"
        else:
            cand = d / "light_unet.pt"
    return cand if cand.is_file() else None


def _tiles_for_split(
    all_tiles: list,
    *,
    split: str,
    embed_year: int,
    seed: int,
    n_folds: int,
    fold_index: int,
) -> list:
    if split == "all":
        return list(all_tiles)
    if split == "test":
        return [t for t in all_tiles if t.get("ae_year") == embed_year]
    if split == "val":
        trainval = [t for t in all_tiles if t.get("ae_year") != embed_year]
        _, val_tiles, _ = assign_train_val_split(
            trainval, seed=seed, n_folds=n_folds, fold_index=fold_index
        )
        return val_tiles
    raise ValueError(f"Unknown split: {split}")


def run_inference_and_export(
    *,
    data_root: Path,
    ckpt_root: Path | None,
    run_id: str,
    out_base: Path,
    split: str,
    max_tiles_per_block: int,
    max_tiles: int,
    batch_size: int,
    ae_unit_range: bool,
    file_prefix: str,
    write_metrics: bool,
    clean_stale_parquets: bool,
) -> None:
    run = run_by_id(run_id)
    if run is None:
        raise SystemExit(f"Unknown run_id (not in v2_config.TRAINING_MATRIX): {run_id}")
    if run.architecture not in ("LightUNet", "HeavyUNet"):
        raise SystemExit(f"run_id {run_id} is {run.architecture}, not a U-Net export target")

    cfg = V2UNetConfig()
    embed_year = int(cfg.embed_year)
    n_folds = int(cfg.n_folds)
    fold_index = 0
    s1_multiday = "multiday" in run.run_id
    s1_sub = "s1_multiday_1km" if s1_multiday else "s1_1km"
    s1_dir = str(data_root / s1_sub)
    gt_suf = run.gt_suffix

    ckpt = _checkpoint_path(run, ckpt_root)
    if ckpt is None:
        cand = (ckpt_root / run.run_id) if ckpt_root is not None else run.checkpoint_dir
        raise FileNotFoundError(f"Missing checkpoint under {cand} (expect light_unet.pt / heavy_unet.pt)")

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"[{run_id}] device={device} gt_suffix={gt_suf} s1={s1_sub}", flush=True)

    t_disc = time.perf_counter()
    blocks, ae_map = discover_available_blocks(
        str(data_root / "s2_1km"),
        s1_dir,
        str(data_root / "gt_1km"),
        str(data_root / "ae_embeddings_10px"),
        gt_suf,
        embed_year,
        [run.variant],
        s1_use_multiday=s1_multiday,
    )
    need_ae = _variants_need_ae([run.variant])
    print(
        f"[{run_id}] discovered {len(blocks)} block(s) in {time.perf_counter() - t_disc:.1f}s",
        flush=True,
    )
    if not blocks:
        print(f"[{run_id}] no blocks — skip", flush=True)
        return

    label = str(ckpt.resolve())
    out_dir = out_base / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if clean_stale_parquets:
        suffix_parquet = f"_{gt_suf}.parquet"
        removed = 0
        for p in out_dir.glob("GT_1km_*.parquet"):
            if not p.name.endswith(suffix_parquet):
                p.unlink()
                removed += 1
        if removed:
            print(f"[{run_id}] removed {removed} stale parquet(s) (suffix != {gt_suf})", flush=True)

    gt_dir = data_root / "gt_1km"
    written: list[str] = []
    log: list[str] = []
    per_block_metrics: dict[str, dict] = {}
    n_tiles_total = 0
    max_left = max_tiles if max_tiles > 0 else None

    t_model = time.perf_counter()
    model, _meta = load_model_from_checkpoint(ckpt, device, architecture="auto")
    model.eval()
    print(f"[{run_id}] model load {time.perf_counter() - t_model:.1f}s  ckpt={ckpt}", flush=True)

    s2_root = str(data_root / "s2_1km")
    gt_root = str(data_root / "gt_1km")
    ae_root = str(data_root / "ae_embeddings_10px")
    seed_i = int(cfg.seed)

    for bid in blocks:
        if max_left == 0:
            break
        ae_info = ae_map.get(bid) if need_ae else None
        meta = ae_map.get(bid)
        yr_meta = int(meta["year"]) if meta else None

        t_blk = time.perf_counter()
        bt = build_tiles_for_block(
            bid,
            s2_root,
            s1_dir,
            gt_root,
            gt_suf,
            list(AE_BANDS),
            len(AE_BANDS),
            max_tiles_per_block,
            seed_i,
            ae_info,
            ae_year_from_map=None if ae_info is not None else yr_meta,
            ae_unit_range=ae_unit_range,
            s1_use_multiday=s1_multiday,
            s1_multiday_day=None,
        )
        tiles_src = _tiles_for_split(
            bt,
            split=split,
            embed_year=embed_year,
            seed=seed_i,
            n_folds=n_folds,
            fold_index=fold_index,
        )
        tiles_b = sorted(
            tiles_src,
            key=lambda t: (str(t["block"]), int(t["tile_row"]), int(t["tile_col"])),
        )
        if max_left is not None:
            tiles_b = tiles_b[:max_left]
            max_left -= len(tiles_b)
        if not tiles_b:
            continue

        n_tiles_total += len(tiles_b)
        ds = ModalDataset(tiles_b, run.variant, n_ae=len(AE_BANDS), augment=False)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)

        hw = tuple(int(x) for x in np.asarray(tiles_b[0]["gt"]).shape)
        pred_tiles = np.empty((len(tiles_b), *hw), dtype=np.float32)
        tile_i = 0
        t_inf = time.perf_counter()
        with torch.no_grad():
            for bi, (xb, yb) in enumerate(dl):
                if bi % max(1, len(dl) // 10) == 0 or bi == len(dl) - 1:
                    print(f"[{run_id}] {bid} batch {bi + 1}/{len(dl)}", flush=True)
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                if pred.shape != yb.shape:
                    pred = F.interpolate(pred, yb.shape[-2:], mode="bilinear", align_corners=False)
                for i in range(pred.shape[0]):
                    pred_tiles[tile_i] = pred[i, 0].cpu().numpy().astype(np.float32)
                    tile_i += 1
        if tile_i != len(tiles_b):
            raise RuntimeError(f"{bid}: prediction count mismatch {tile_i} vs n={len(tiles_b)}")
        print(
            f"[{run_id}] {bid} inference {time.perf_counter() - t_inf:.1f}s  "
            f"(build+tiles {time.perf_counter() - t_blk:.1f}s)",
            flush=True,
        )

        tile_pred_map = {
            (str(tiles_b[i]["block"]), int(tiles_b[i]["tile_row"]), int(tiles_b[i]["tile_col"])): pred_tiles[
                i
            ]
            for i in range(len(tiles_b))
        }

        block_id = str(bid)
        in_path = gt_dir / f"GT_1km_{block_id}_{gt_suf}.parquet"
        if not in_path.is_file():
            log.append(f"⚠️ Missing GT parquet: `{in_path.name}` — skipped")
            del tile_pred_map
            del pred_tiles
            del ds
            del dl
            for t in tiles_b:
                t.pop("gt", None)
            del tiles_b
            gc.collect()
            continue

        df = pd.read_parquet(in_path)
        keys_arr = np.array(
            [_src_to_offsets(sf, block_id) for sf in df["source_file"].astype(str)],
            dtype=np.int32,
        )
        row_idx = df["row_index"].to_numpy(dtype=np.int32)
        col_idx = df["col_index"].to_numpy(dtype=np.int32)
        h = int(df["row_index"].max()) + 1
        w = int(df["col_index"].max()) + 1
        flat_pred = np.full(len(df), np.nan, dtype=np.float32)

        for tr, tc in sorted({(int(keys_arr[k, 0]), int(keys_arr[k, 1])) for k in range(len(keys_arr))}):
            key = (block_id, tr, tc)
            if key not in tile_pred_map:
                continue
            mask_tile = (keys_arr[:, 0] == tr) & (keys_arr[:, 1] == tc)
            pred_2d = tile_pred_map[key]
            if pred_2d.shape != (h, w):
                raise ValueError(
                    f"Prediction shape {pred_2d.shape} ≠ parquet grid {(h, w)} for {key}"
                )
            flat_pred[mask_tile] = pred_2d[row_idx[mask_tile], col_idx[mask_tile]]

        del tile_pred_map
        del pred_tiles

        if np.isnan(flat_pred).any():
            n_miss = int(np.isnan(flat_pred).sum())
            log.append(f"⚠️ `{in_path.name}`: {n_miss} rows could not be mapped — skipped")
            del ds
            del dl
            for t in tiles_b:
                t.pop("gt", None)
            del tiles_b
            gc.collect()
            continue

        if write_metrics:
            gt_flat = df["canopy_height_m"].to_numpy(dtype=np.float32)
            per_block_metrics[block_id] = metrics_from_aligned_arrays(flat_pred, gt_flat)

        df_out = df.copy()
        df_out["canopy_height_m"] = np.clip(flat_pred, 0.0, None).astype(np.float32)
        out_name = f"{file_prefix}_{block_id}_{gt_suf}.parquet"
        out_path = out_dir / out_name
        df_out.to_parquet(out_path, index=False)
        written.append(str(out_path))
        lab_short = ckpt.name
        log.append(f"✅ `{out_name}` — `{lab_short}` ({gt_suf})")

        del ds
        del dl
        for t in tiles_b:
            t.pop("gt", None)
        del tiles_b
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    if n_tiles_total == 0:
        print(f"[{run_id}] no tiles in split — skip", flush=True)
        return

    global_tile_metrics: dict | None = None

    manifest = {
        "run_id": run_id,
        "checkpoint": label,
        "output_dir": str(out_dir.resolve()),
        "files": written,
        "split": split,
        "n_tiles": n_tiles_total,
        "gt_suffix": gt_suf,
        "block_wise_export": True,
    }
    if write_metrics:
        manifest["metrics_file"] = "metrics.json"

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if write_metrics:
        metrics_payload = {
            "run_id": run_id,
            "split": split,
            "gt_suffix": gt_suf,
            "embed_year_config": embed_year,
            "n_tiles": n_tiles_total,
            "veg_min_m": VEG_MIN_M,
            "high_thr_m": list(HIGH_THR_M),
            "global_from_tile_tensors": global_tile_metrics,
            "global_from_tile_tensors_note": (
                "null in block-wise export mode (RAM); use per_block_from_parquet_aligned."
            ),
            "per_block_from_parquet_aligned": per_block_metrics,
        }
        (out_dir / "metrics.json").write_text(
            json.dumps(_sanitize_for_json(metrics_payload), indent=2),
            encoding="utf-8",
        )
        print(
            f"[{run_id}] metrics.json written ({len(per_block_metrics)} block(s)); "
            "global tensor aggregate omitted (block-wise export)",
            flush=True,
        )

    print("\n".join(log), flush=True)
    print(f"[{run_id}] wrote {len(written)} parquet(s) → {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "predictions" / "data",
        help="Folder with s2_1km, s1_1km or s1_multiday_1km, gt_1km, ae_embeddings_10px",
    )
    p.add_argument(
        "--ckpt-root",
        type=Path,
        default=None,
        help="Override checkpoint directory (default: v2_config.CHECKPOINT_DIR; each run is <run_id>/)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "predictions" / "gt_predicted",
        help="Base output directory (run writes to <out-dir>/<run-id>/)",
    )
    p.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="v2_config TrainingRun id, e.g. v2_light_ae_s1_2_5m",
    )
    p.add_argument(
        "--split",
        choices=("test", "val", "all"),
        default="all",
        help="Tile subset: test (AE year == embed_year), val (train_unet-style holdout), or all tiles.",
    )
    p.add_argument(
        "--metrics/--no-metrics",
        dest="write_metrics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write metrics.json. Default: on.",
    )
    p.add_argument("--max-tiles-per-block", type=int, default=0, help="0 = all (build_all_tiles)")
    p.add_argument("--max-tiles", type=int, default=0, help="0 = all tiles in split (debug cap)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--ae-unit-range", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--file-prefix", type=str, default="GT_1km")
    p.add_argument(
        "--clean-stale-parquets/--keep-stale-parquets",
        dest="clean_stale_parquets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove GT_1km_*.parquet in output dir whose suffix does not match run gt_suffix.",
    )
    args = p.parse_args()

    data_root = args.data_root.expanduser().resolve()
    if not (data_root / "s2_1km").is_dir():
        sys.exit(f"Invalid --data-root: missing s2_1km under {data_root}")

    out_base = args.out_dir.expanduser().resolve()
    out_base.mkdir(parents=True, exist_ok=True)

    ckpt_root = args.ckpt_root.expanduser().resolve() if args.ckpt_root else None

    run_inference_and_export(
        data_root=data_root,
        ckpt_root=ckpt_root,
        run_id=args.run_id.strip(),
        out_base=out_base,
        split=args.split,
        max_tiles_per_block=args.max_tiles_per_block,
        max_tiles=args.max_tiles,
        batch_size=args.batch_size,
        ae_unit_range=args.ae_unit_range,
        file_prefix=args.file_prefix.strip() or "GT_1km",
        write_metrics=args.write_metrics,
        clean_stale_parquets=args.clean_stale_parquets,
    )


if __name__ == "__main__":
    main()
