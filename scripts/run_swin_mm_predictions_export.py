#!/usr/bin/env python3
"""Headless Swin multi-modal inference + GT-format parquet export (5 m / 2.5 m).

Mirrors ``predictions/swin_multimodal_prediction_eval.py`` (build tiles, optional split,
forward, write ``GT_1km_*`` parquets under ``--out-dir/<run_name>/``).

Use ``--split all`` to run **every** tile (all AE years); metrics are written to
``metrics.json`` beside ``manifest.json`` (mirrors marimo Swin eval: GT≥0 / vegetation).

Example::

    conda run -n canopy-height python scripts/run_swin_mm_predictions_export.py \\
        --data-root "predictions/data" --out-dir "predictions/gt_predicted" --split test

Requires ``satlaspretrain-models`` (installed on demand like the marimo notebook).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
_MODELS = REPO_ROOT / "models"
if str(_MODELS) not in sys.path:
    sys.path.insert(0, str(_MODELS))

from canopy_height_modal_compare.data_pipeline import (  # noqa: E402
    S2_KEEP_BANDS,
    assign_train_val_split,
    build_all_tiles,
)
from canopy_height_modal_compare.swin_multimodal import (  # noqa: E402
    SwinMultiModalCanopyModel,
    SwinMultiModalConfig,
)

try:
    import satlaspretrain_models as spm  # noqa: F401
except ImportError:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "satlaspretrain-models", "--no-deps", "-q"]
    )
    import satlaspretrain_models as spm

_DEFAULT_RUNS_5_25 = (
    "swin_multimodal_ae_s1_5m_20260416_203348",
    "swin_multimodal_ae_s1_2_5m_20260417_190158",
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
    """Same masking logic as ``predictions/swin_multimodal_prediction_eval.py``."""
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
    """Replace nan/inf with None so metrics.json is strict-JSON portable."""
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


def swin_forward_padded(
    model: SwinMultiModalCanopyModel,
    xb: torch.Tensor,
    device: torch.device,
    pad_size: int,
) -> torch.Tensor:
    xb = xb.to(device)
    h, w = int(xb.shape[-2]), int(xb.shape[-1])
    ph, pw = max(0, pad_size - h), max(0, pad_size - w)
    if ph or pw:
        xb = F.pad(xb, (0, pw, 0, ph), mode="constant", value=0.0)
    p = model(xb)
    return p[..., :h, :w]


def run_inference_and_export(
    *,
    data_root: Path,
    ckpt_base: Path,
    run_subdir: str,
    out_base: Path,
    split: str,
    max_tiles_per_block: int,
    max_test_tiles: int,
    batch_size: int,
    seed: int,
    ae_unit_range: bool,
    file_prefix: str,
    write_metrics: bool,
) -> None:
    run_dir = ckpt_base / run_subdir
    best = run_dir / "best.pt"
    cfgp = run_dir / "config.json"
    if not cfgp.is_file():
        raise FileNotFoundError(f"Missing config: {cfgp}")
    if not best.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {best}")

    run_cfg = json.loads(cfgp.read_text(encoding="utf-8"))
    gt_suf = str(run_cfg.get("gt_suffix", "10m"))
    embed_year = int(run_cfg.get("embed_year", 2024))
    n_folds_raw = int(run_cfg.get("n_folds", 0) or 0)
    n_folds = 1 if n_folds_raw <= 0 else n_folds_raw
    fold_idx = int(run_cfg.get("fold_index", 0))
    pad_size = int(run_cfg.get("swin_pad_size", 224))
    default_ae = ["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"]
    ae_bands = list(run_cfg.get("ae_bands") or default_ae)
    if len(ae_bands) != 10:
        ae_bands = default_ae

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"[{run_subdir}] device={device} gt_suffix={gt_suf} pad={pad_size}", flush=True)

    t0 = time.perf_counter()
    all_tiles, _ = build_all_tiles(
        s2_dir=str(data_root / "s2_1km"),
        s1_dir=str(data_root / "s1_1km"),
        gt_dir=str(data_root / "gt_1km"),
        ae_dir=str(data_root / "ae_embeddings_10px"),
        gt_suffix=gt_suf,
        ae_bands=ae_bands,
        embed_year=embed_year,
        variants=["ae_s1_s2"],
        max_tiles_per_block=max_tiles_per_block,
        seed=seed,
        ae_unit_range=ae_unit_range,
        verbose=True,
    )
    if split == "all":
        tiles_src = list(all_tiles)
    elif split == "test":
        tiles_src = [t for t in all_tiles if t.get("ae_year") == embed_year]
    elif split == "val":
        tv = [t for t in all_tiles if t.get("ae_year") != embed_year]
        _, tiles_src, _ = assign_train_val_split(
            tv, seed=seed, n_folds=n_folds, fold_index=fold_idx
        )
    else:
        raise ValueError(f"Unknown split: {split}")

    tiles = sorted(
        tiles_src, key=lambda t: (str(t["block"]), int(t["tile_row"]), int(t["tile_col"]))
    )
    if max_test_tiles > 0:
        tiles = tiles[:max_test_tiles]
    print(
        f"[{run_subdir}] build_all_tiles done in {time.perf_counter() - t0:.1f}s  n_tiles={len(tiles)}",
        flush=True,
    )
    if not tiles:
        print(f"[{run_subdir}] no tiles in split — skip", flush=True)
        return

    satlas_s2_idx = [i for i, b in enumerate(S2_KEEP_BANDS) if b != "nir08"]

    class SwinEvalTileDataset(Dataset):
        def __init__(self, tile_list: list, satlas_idx: list[int]) -> None:
            self.tiles = tile_list
            self._si = satlas_idx

        def __len__(self) -> int:
            return len(self.tiles)

        def __getitem__(self, idx: int):
            t = self.tiles[idx]
            x = np.concatenate(
                [
                    t["s2"].astype(np.float32)[self._si],
                    t["ae"].astype(np.float32),
                    t["s1"].astype(np.float32),
                ],
                axis=0,
            )
            return torch.from_numpy(x), torch.from_numpy(t["gt"].astype(np.float32)[None])

    ds = SwinEvalTileDataset(tiles, satlas_s2_idx)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)

    print(f"[{run_subdir}] loading Satlas + weights…", flush=True)
    t1 = time.perf_counter()
    enc = spm.Weights().get_pretrained_model("Sentinel2_SwinB_SI_MS", device="cpu")
    for p in enc.parameters():
        p.requires_grad = False
    enc.eval()
    mm_cfg = SwinMultiModalConfig(
        n_s2=int(run_cfg["n_s2"]),
        n_aux=int(run_cfg["n_aux"]),
        kernel_size=3,
    )
    model = SwinMultiModalCanopyModel(enc, mm_cfg)
    payload = torch.load(best, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    print(f"[{run_subdir}] model load {time.perf_counter() - t1:.1f}s", flush=True)

    pred_list: list[np.ndarray] = []
    t2 = time.perf_counter()
    with torch.no_grad():
        for bi, (xb, yb) in enumerate(dl):
            if bi % max(1, len(dl) // 10) == 0 or bi == len(dl) - 1:
                print(
                    f"[{run_subdir}] batch {bi + 1}/{len(dl)}",
                    flush=True,
                )
            p = swin_forward_padded(model, xb, device, pad_size)
            if p.shape != yb.shape:
                p = F.interpolate(p, yb.shape[-2:], mode="bilinear", align_corners=False)
            for i in range(p.shape[0]):
                pred_list.append(p[i, 0].cpu().numpy().astype(np.float32))
    pred_tiles = np.stack(pred_list, axis=0)
    print(f"[{run_subdir}] inference {time.perf_counter() - t2:.1f}s", flush=True)

    global_tile_metrics: dict | None = None
    if write_metrics:
        gt_stack = np.stack([np.asarray(t["gt"], dtype=np.float32) for t in tiles], axis=0)
        global_tile_metrics = metrics_from_aligned_arrays(pred_tiles, gt_stack)

    label = f"{run_subdir}/best.pt"

    out_dir = out_base / run_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = data_root / "gt_1km"
    written: list[str] = []
    log: list[str] = []

    tile_pred_map = {
        (tile["block"], int(tile["tile_row"]), int(tile["tile_col"])): pred_tiles[idx]
        for idx, tile in enumerate(tiles)
        if idx < pred_tiles.shape[0]
    }
    block_ids = sorted({tile["block"] for tile in tiles})
    lab_short = label.split("/")[-1]
    per_block_metrics: dict[str, dict] = {}

    for block_id in block_ids:
        in_path = gt_dir / f"GT_1km_{block_id}_{gt_suf}.parquet"
        if not in_path.is_file():
            log.append(f"⚠️ Missing GT parquet: `{in_path.name}` — skipped")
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

        if np.isnan(flat_pred).any():
            n_miss = int(np.isnan(flat_pred).sum())
            log.append(f"⚠️ `{in_path.name}`: {n_miss} rows could not be mapped — skipped")
            continue

        if write_metrics:
            gt_flat = df["canopy_height_m"].to_numpy(dtype=np.float32)
            per_block_metrics[str(block_id)] = metrics_from_aligned_arrays(flat_pred, gt_flat)

        df_out = df.copy()
        df_out["canopy_height_m"] = np.clip(flat_pred, 0.0, None).astype(np.float32)
        out_name = f"{file_prefix}_{block_id}_{gt_suf}.parquet"
        out_path = out_dir / out_name
        df_out.to_parquet(out_path, index=False)
        written.append(str(out_path))
        log.append(f"✅ `{out_name}` — `{lab_short}` ({gt_suf})")

    manifest = {
        "exported_checkpoints": [label],
        "output_dir": str(out_dir.resolve()),
        "files": written,
        "split": split,
        "n_tiles": len(tiles),
    }
    if write_metrics:
        manifest["metrics_file"] = "metrics.json"

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if write_metrics:
        metrics_payload = {
            "run_subdir": run_subdir,
            "split": split,
            "gt_suffix": gt_suf,
            "embed_year_config": embed_year,
            "n_tiles": len(tiles),
            "veg_min_m": VEG_MIN_M,
            "high_thr_m": list(HIGH_THR_M),
            "global_from_tile_tensors": global_tile_metrics,
            "per_block_from_parquet_aligned": per_block_metrics,
        }
        safe_payload = _sanitize_for_json(metrics_payload)
        (out_dir / "metrics.json").write_text(
            json.dumps(safe_payload, indent=2),
            encoding="utf-8",
        )
        mv = global_tile_metrics or {}
        _mae = mv.get("mae_vegetation_m")
        _rmse = mv.get("rmse_vegetation_m")

        def _fmt_num(z):
            try:
                z = float(z)
                return f"{z:.4f}" if np.isfinite(z) else "nan"
            except (TypeError, ValueError):
                return "nan"

        print(
            f"[{run_subdir}] metrics  MAE(veg≥{VEG_MIN_M}m)={_fmt_num(_mae)} m  RMSE(veg)={_fmt_num(_rmse)} m",
            flush=True,
        )

    print("\n".join(log), flush=True)
    print(f"[{run_subdir}] wrote {len(written)} parquet(s) → {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "predictions" / "data",
        help="Folder with s2_1km, s1_1km, gt_1km, ae_embeddings_10px",
    )
    p.add_argument(
        "--ckpt-base",
        type=Path,
        default=REPO_ROOT / "models" / "canopy_height_checkpoints",
        help="Directory containing swin_multimodal_* run folders",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "predictions" / "gt_predicted",
        help="Base output directory (each run gets a subfolder)",
    )
    p.add_argument(
        "--split",
        choices=("test", "val", "all"),
        default="test",
        help="Tile subset: test (AE year == embed_year), val fold on non-embed years, or all tiles.",
    )
    p.add_argument(
        "--metrics/--no-metrics",
        dest="write_metrics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write metrics.json (pixel MAE/RMSE vs GT; vegetation mask GT≥1.5 m). Default: on.",
    )
    p.add_argument(
        "--runs",
        nargs="+",
        default=list(_DEFAULT_RUNS_5_25),
        help="Checkpoint folder names under --ckpt-base (default: 5 m + 2.5 m Swin MM runs)",
    )
    p.add_argument("--max-tiles-per-block", type=int, default=0, help="0 = all (passed to build_all_tiles)")
    p.add_argument("--max-test-tiles", type=int, default=0, help="0 = all tiles in split")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ae-unit-range", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--file-prefix", type=str, default="GT_1km")
    args = p.parse_args()

    data_root = args.data_root.expanduser().resolve()
    if not (data_root / "s2_1km").is_dir():
        sys.exit(f"Invalid --data-root: missing s2_1km under {data_root}")

    out_base = args.out_dir.expanduser().resolve()
    out_base.mkdir(parents=True, exist_ok=True)

    for run_subdir in args.runs:
        print(f"\n========== {run_subdir} ==========", flush=True)
        run_inference_and_export(
            data_root=data_root,
            ckpt_base=args.ckpt_base.expanduser().resolve(),
            run_subdir=run_subdir,
            out_base=out_base,
            split=args.split,
            max_tiles_per_block=args.max_tiles_per_block,
            max_test_tiles=args.max_test_tiles,
            batch_size=args.batch_size,
            seed=args.seed,
            ae_unit_range=args.ae_unit_range,
            file_prefix=args.file_prefix.strip() or "GT_1km",
            write_metrics=args.write_metrics,
        )


if __name__ == "__main__":
    main()
