#!/usr/bin/env python3
"""Headless Swin multimodal training — v2 clean retrain (stage 4).

Usage:
    python train_swin.py --run-id v2_swin_ae_s1_10m
    python train_swin.py --run-id v2_swin_s2only_10m
    python train_swin.py --run-id v2_swin_ae_s1_2_5m
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ── Repo path setup ──────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "models"))

from canopy_height_modal_compare.checkpoint_artifacts import (
    save_learning_curves_png,
    save_training_history_csv,
)
from canopy_height_modal_compare.data_pipeline import (
    evaluate,
    evaluate_residuals_style,
    lr_scheduler_step,
    make_lr_scheduler,
)
from canopy_height_modal_compare.satlas_pretrained import load_satlas_foundation_model
from canopy_height_modal_compare.swin_multimodal import (
    MosaicSwinCanopyModel,
    MosaicSwinDecoder,
    SwinMultiModalCanopyModel,
    SwinMultiModalConfig,
)
from v2_clean_retrain.v2_config import (
    AE_BANDS,
    AE_DIR,
    GT_DIR,
    MASK_DIR,
    S1_DIR,
    S2_DIR,
    V2SwinConfig,
    run_by_id,
)

# ── Swin dataset constants ────────────────────────────────────────────────────

MM_S2_BANDS_SATLAS = [
    "blue", "green", "red",
    "rededge1", "rededge2", "rededge3",
    "nir", "swir16", "swir22",
]
MM_S1_BANDS = ["vv", "vh"]
MM_SATLAS_DN_SCALE = 8160.0
AE_FILE_RX = re.compile(r"^AEEmb_(\d+_\d+)_y(\d+)_patch10\.npz$")

# Marimo ``03_swin_canopy_height.py`` defaults for S2-only Swin (split, batch, early-stop patience).
NOTEBOOK_SWIN_SPLIT_SEED = 42
NOTEBOOK_SWIN_BATCH_SIZE = 4
NOTEBOOK_SWIN_PATIENCE = 8


def _mem_available_gb_linux() -> float | None:
    """``MemAvailable`` from ``/proc/meminfo`` (Linux). Returns GiB or ``None``."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        return None
    return None


def choose_swin_dataloader_workers(
    cuda: bool,
    cfg_default: int,
    override: int | None,
) -> tuple[int, int]:
    """Pick ``(num_workers, prefetch_factor)`` from CPU + available RAM.

    Many workers duplicate parquet block caches across processes; we cap workers
    when ``MemAvailable`` is low. ``prefetch_factor`` is reduced on tiny worker
    counts to limit queued batch RAM.
    """
    if not cuda:
        return 0, 0
    if override is not None:
        w = max(0, int(override))
        return w, (4 if w > 0 else 0)

    mem_gib = _mem_available_gb_linux()
    cpu = os.cpu_count() or 8
    # Up to ~1/4 of logical CPUs, capped (each worker can hold mosaic block caches).
    by_cpu = min(16, max(2, cpu // 4))
    w = min(16, max(int(cfg_default), by_cpu))

    if mem_gib is not None:
        if mem_gib < 8:
            w = min(w, 2)
        elif mem_gib < 20:
            w = min(w, 4)
        elif mem_gib < 48:
            w = min(w, 8)

    w = max(0, w)
    if w == 0:
        return 0, 0
    if w <= 2:
        pf = 2
    elif w <= 5:
        pf = 3
    else:
        pf = 4
    return w, pf


# ── MosaicMultiModalDataset (self-contained copy from 03b notebook) ──────────

def _canonical_source_file(val: str) -> str:
    s = str(val).strip()
    if not s.startswith("CHM_"):
        return s
    i = 0
    while True:
        idx = s.find("_d", i)
        if idx < 0:
            return s[4:]
        if len(s) >= idx + 10 and s[idx + 2: idx + 10].isdigit():
            return s[4:idx]
        i = idx + 1


class MosaicMultiModalDataset(Dataset):
    """Per-mosaic-tile stack: S2(9) + [AE(10)] + [S1(2)] depending on aux_sel."""

    def __init__(self, tile_keys, s2_paths, s1_paths, gt_paths, ae_paths,
                 aux_sel: str = "ae_s1", seed_offset: int = 0):
        assert aux_sel in ("ae_s1", "ae", "s1", "s2_only"), f"aux_sel {aux_sel!r}"
        self.tile_keys = list(tile_keys)
        self.s2_paths = s2_paths
        self.s1_paths = s1_paths
        self.gt_paths = gt_paths
        self.ae_paths = ae_paths
        self.aux_sel = aux_sel
        self._s2_cache: dict = {}
        self._s1_cache: dict = {}
        self._gt_cache: dict = {}
        self._ae_cache: dict = {}
        self._rng = np.random.default_rng(seed_offset)

    def _fill(self, sub_df, value_col, h, w):
        arr = np.zeros((h, w), dtype=np.float32)
        ri = sub_df["row_index"].to_numpy()
        ci = sub_df["col_index"].to_numpy()
        mask = (ri >= 0) & (ri < h) & (ci >= 0) & (ci < w)
        ri, ci = ri[mask], ci[mask]
        vals = sub_df[value_col].to_numpy(dtype=np.float32)[mask]
        arr[ri, ci] = vals
        return arr

    def _load_ae_block(self, bid: str):
        if bid in self._ae_cache:
            return self._ae_cache[bid]
        info = self.ae_paths[bid]
        z = np.load(info["path"])
        patches = z["patches"]
        n_ae = int(patches.shape[4])
        ae_full = patches.transpose(0, 2, 1, 3, 4).reshape(1000, 1000, n_ae).astype(np.float32)
        meta = dict(
            left=float(z["left"]),
            bottom=float(z["bottom"]),
            right=float(z["right"]),
            top=float(z["top"]),
            res=float(z["resolution_m"]),
            year=int(info["year"]),
            n_ae=n_ae,
        )
        self._ae_cache[bid] = (ae_full, meta)
        return ae_full, meta

    @staticmethod
    def _ae_crop(ae_full, meta, x_min, y_max, h, w):
        res = meta["res"]
        col_start = int(round((x_min - meta["left"] - res / 2) / res))
        row_start = int(round((meta["top"] - res / 2 - y_max) / res))
        return ae_full[row_start:row_start + h, col_start:col_start + w, :]

    def __len__(self) -> int:
        return len(self.tile_keys)

    def __getitem__(self, idx):
        bid, ck = self.tile_keys[idx]
        if bid not in self._s2_cache:
            self._s2_cache[bid] = pd.read_parquet(self.s2_paths[bid])
        if bid not in self._gt_cache:
            self._gt_cache[bid] = pd.read_parquet(self.gt_paths[bid])

        s2_df = self._s2_cache[bid]
        gt_df = self._gt_cache[bid]
        s1_df = None
        if self.aux_sel != "s2_only":
            if bid not in self._s1_cache:
                self._s1_cache[bid] = pd.read_parquet(self.s1_paths[bid])
            s1_df = self._s1_cache[bid]

        ck_s = str(ck).strip()
        s2_sub = s2_df[s2_df["source_file"].map(_canonical_source_file) == ck_s]
        gt_sub = gt_df[gt_df["source_file"].map(_canonical_source_file) == ck_s]

        if self.aux_sel == "s2_only":
            if s2_sub.empty or gt_sub.empty:
                raise KeyError(f"Missing tile {bid} ck={ck_s}")
            # Notebook: S2 defines the grid; GT pixels outside it are dropped in ``_fill``.
            h = int(s2_sub["row_index"].max()) + 1
            w = int(s2_sub["col_index"].max()) + 1
            s1_sub = None
        else:
            assert s1_df is not None
            s1_sub = s1_df[s1_df["source_file"].map(_canonical_source_file) == ck_s]
            if s2_sub.empty or gt_sub.empty:
                raise KeyError(f"Missing tile {bid} ck={ck_s}")
            h = int(max(s2_sub["row_index"].max(), s1_sub["row_index"].max() if not s1_sub.empty else 0)) + 1
            w = int(max(s2_sub["col_index"].max(), s1_sub["col_index"].max() if not s1_sub.empty else 0)) + 1

        s2_bands = [self._fill(s2_sub, b, h, w) for b in MM_S2_BANDS_SATLAS]
        s2 = np.clip(np.stack(s2_bands, axis=0) / MM_SATLAS_DN_SCALE, 0.0, 1.0).astype(np.float32)

        aux_parts = []
        if "ae" in self.aux_sel:
            x_min = float(s2_sub["x_utm"].min())
            y_max = float(s2_sub["y_utm"].max())
            ae_full, meta = self._load_ae_block(bid)
            ae_slab = self._ae_crop(ae_full, meta, x_min, y_max, h, w)
            ae = np.transpose(ae_slab, (2, 0, 1))
            ae = ((np.clip(ae, -2.0, 2.0) + 2.0) / 4.0).astype(np.float32)
            aux_parts.append(ae)

        if "s1" in self.aux_sel and s1_sub is not None and not s1_sub.empty:
            s1_bands = [self._fill(s1_sub, b, h, w) for b in MM_S1_BANDS]
            s1 = np.clip((np.stack(s1_bands, axis=0) + 50.0) / 55.0, 0.0, 1.0).astype(np.float32)
            aux_parts.append(s1)

        if aux_parts:
            x = np.concatenate([s2, np.concatenate(aux_parts, axis=0)], axis=0).astype(np.float32)
        else:
            x = s2

        gt = self._fill(gt_sub, "canopy_height_m", h, w)
        gt = np.clip(gt, 0.0, None).astype(np.float32)

        return torch.from_numpy(x), torch.from_numpy(gt[None, :, :])


# ── Data discovery and split ──────────────────────────────────────────────────

def discover_mosaic_data(
    gt_suffix: str,
    embed_year: int,
    seed: int,
    max_tiles: int,
    repo_root: Path,
    *,
    s2_gt_only: bool = False,
):
    s2_mosaic_dir = repo_root / "data" / "s2_mosaic"
    s1_mosaic_dir = repo_root / "data" / "s1_mosaic"
    gt_mosaic_dir = repo_root / "data" / "gt_mosaic"
    ae_dir = repo_root / "data" / "ae_embeddings_10px"

    s2_paths = {p.stem.replace("S2_mosaic_", ""): p for p in s2_mosaic_dir.glob("S2_mosaic_*.parquet")}
    s1_paths = {p.stem.replace("S1_mosaic_", ""): p for p in s1_mosaic_dir.glob("S1_mosaic_*.parquet")}

    gt_paths = {}
    suffix_tag = f"_{gt_suffix}"
    for p in gt_mosaic_dir.glob(f"CHM_*_{gt_suffix}.parquet"):
        bid = p.stem[4: -len(suffix_tag)]
        gt_paths[bid] = p

    ae_by_block: dict = {}
    for p in ae_dir.glob("AEEmb_*_patch10.npz"):
        m = AE_FILE_RX.match(p.name)
        if m:
            ae_by_block.setdefault(m.group(1), []).append((int(m.group(2)), p))
    ae_paths = {}
    for bid, items in ae_by_block.items():
        items = sorted(items)
        preferred = [it for it in items if it[0] == embed_year]
        yr, path = preferred[-1] if preferred else items[-1]
        ae_paths[bid] = {"year": yr, "path": path}

    if s2_gt_only:
        common = sorted(
            set(s2_paths) & set(gt_paths),
            key=lambda b: tuple(int(x) for x in b.split("_")),
        )
        if len(common) < 3:
            raise ValueError(f"Need ≥3 blocks; found {len(common)} with S2+GT mosaics.")
        s1_paths = {}
        ae_paths = {}
    else:
        common = sorted(
            set(s2_paths) & set(s1_paths) & set(gt_paths) & set(ae_paths),
            key=lambda b: tuple(int(x) for x in b.split("_")),
        )
        if len(common) < 3:
            raise ValueError(f"Need ≥3 blocks; found {len(common)} with all modalities.")

    rng = random.Random(seed)
    rng.shuffle(common)
    n = len(common)
    idx_tr = max(1, min(int(0.70 * n), n - 2))
    idx_va = max(idx_tr + 1, min(int(0.85 * n), n - 1))
    train_blocks = common[:idx_tr]
    val_blocks = common[idx_tr:idx_va]
    test_blocks = common[idx_va:]

    def tile_keys_for_blocks(block_ids):
        keys = []
        for bid in block_ids:
            s2_sf = pd.read_parquet(s2_paths[bid], columns=["source_file"])["source_file"]
            gt_sf = pd.read_parquet(gt_paths[bid], columns=["source_file"])["source_file"]
            s2_set = set(s2_sf.map(_canonical_source_file))
            gt_set = set(gt_sf.map(_canonical_source_file))
            if s2_gt_only:
                ufs = sorted(s2_set & gt_set)
            else:
                s1_sf = pd.read_parquet(s1_paths[bid], columns=["source_file"])["source_file"]
                s1_set = set(s1_sf.map(_canonical_source_file))
                ufs = sorted(s2_set & s1_set & gt_set)
            rng.shuffle(ufs)
            if max_tiles and max_tiles > 0:
                ufs = ufs[:max_tiles]
            keys.extend((bid, ck) for ck in ufs)
        return keys

    return (
        tile_keys_for_blocks(train_blocks),
        tile_keys_for_blocks(val_blocks),
        tile_keys_for_blocks(test_blocks),
        s2_paths, s1_paths, gt_paths, ae_paths,
        len(train_blocks), len(val_blocks), len(test_blocks),
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train_swin")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def upload_run_to_s3(run_dir: Path, s3_bucket: str, run_id: str) -> None:
    if not s3_bucket:
        return
    target = f"s3://{s3_bucket}/canopy-heightv2/v2_checkpoints/{run_id}/"
    ret = os.system(
        f'aws s3 sync "{run_dir}" "{target}" --exact-timestamps --no-progress'
    )
    if ret != 0:
        print(f"WARNING: S3 upload failed (exit {ret}). Checkpoint is safe on disk.")


def resolve_swin_num_workers_override(args: argparse.Namespace) -> tuple[int | None, str]:
    """CLI > env SWIN_OVERRIDE_NUM_WORKERS > cloud/swin_override_num_workers > auto."""
    if args.override_num_workers is not None:
        return args.override_num_workers, "cli"
    env = os.environ.get("SWIN_OVERRIDE_NUM_WORKERS", "").strip()
    if env:
        try:
            return int(env), "env SWIN_OVERRIDE_NUM_WORKERS"
        except ValueError:
            pass
    path = Path(__file__).resolve().parent / "swin_override_num_workers"
    if path.is_file():
        raw = path.read_text(encoding="utf-8").strip().split("#", 1)[0].strip().split()
        if raw:
            try:
                return int(raw[0]), f"file {path.name}"
            except ValueError:
                pass
    return None, "auto"


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Headless v2 Swin multimodal training")
    p.add_argument("--run-id", required=True)
    p.add_argument("--s3-bucket", default=os.environ.get("S3_BUCKET", ""))
    p.add_argument("--override-epochs", type=int, default=None)
    p.add_argument("--override-batch-size", type=int, default=None)
    p.add_argument("--override-lr", type=float, default=None)
    p.add_argument(
        "--override-num-workers",
        type=int,
        default=None,
        help="DataLoader workers on CUDA (0 = main process only). Default: V2SwinConfig.num_workers",
    )
    p.add_argument("--repo-root", default=str(REPO_ROOT))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run = run_by_id(args.run_id)
    if run is None:
        print(f"ERROR: Unknown run-id '{args.run_id}'")
        sys.exit(1)

    cfg = V2SwinConfig()
    out_dir = REPO_ROOT / "models" / "v2_clean_retrain" / "checkpoints" / run.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    done_file = out_dir / "DONE"

    if done_file.exists():
        print(f"[{args.run_id}] Already complete. Skipping.")
        sys.exit(0)

    log = setup_logging(out_dir / "train.log")
    log.info("=" * 70)
    log.info(f"Starting Swin run: {args.run_id}")
    log.info(f"variant: {run.variant}  gt: {run.gt_suffix}")

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )
    log.info(f"Device: {device}")
    if device.type != "cuda":
        log.warning("Swin training is very slow without CUDA. Consider a GPU instance.")

    epochs = args.override_epochs or int(cfg.epochs)
    lr = args.override_lr or float(cfg.lr)
    s2_gt_only = run.variant == "s2_only"
    if s2_gt_only:
        split_seed = NOTEBOOK_SWIN_SPLIT_SEED
        batch_size = (
            args.override_batch_size
            if args.override_batch_size is not None
            else NOTEBOOK_SWIN_BATCH_SIZE
        )
        patience_used = NOTEBOOK_SWIN_PATIENCE
    else:
        split_seed = int(cfg.seed)
        batch_size = (
            args.override_batch_size
            if args.override_batch_size is not None
            else int(cfg.batch_size)
        )
        patience_used = int(cfg.patience)
    mem_av = _mem_available_gb_linux()
    nw_override, nw_src = resolve_swin_num_workers_override(args)
    num_workers, prefetch_factor = choose_swin_dataloader_workers(
        device.type == "cuda",
        int(cfg.num_workers),
        nw_override,
    )
    mixed_precision = (device.type in ("cuda", "mps"))

    # ── Discover mosaic data ───────────────────────────────────────────────────
    log.info(f"Discovering mosaic data: gt_suffix={run.gt_suffix}  s2_gt_only={s2_gt_only}")
    (
        train_keys, val_keys, test_keys,
        s2_paths, s1_paths, gt_paths, ae_paths,
        n_tr_blocks, n_va_blocks, n_te_blocks
    ) = discover_mosaic_data(
        gt_suffix=run.gt_suffix,
        embed_year=int(cfg.embed_year),
        seed=split_seed,
        max_tiles=int(cfg.max_tiles_per_block),
        repo_root=REPO_ROOT,
        s2_gt_only=s2_gt_only,
    )
    if s2_gt_only:
        log.info(
            "Marimo-aligned S2-only: S2∩GT blocks/tiles, S2-native grid, "
            f"split_seed={split_seed}, batch={batch_size}, patience={patience_used}"
        )
    log.info(
        f"Split: train {n_tr_blocks} bl/{len(train_keys)} tiles | "
        f"val {n_va_blocks} bl/{len(val_keys)} tiles | "
        f"test {n_te_blocks} bl/{len(test_keys)} tiles"
    )

    # ── Datasets ───────────────────────────────────────────────────────────────
    aux_sel = run.variant if run.variant != "s2_only" else "s2_only"
    _ds_seed = split_seed if s2_gt_only else int(cfg.seed)
    ds_tr = MosaicMultiModalDataset(train_keys, s2_paths, s1_paths, gt_paths, ae_paths,
                                     aux_sel=aux_sel, seed_offset=_ds_seed)
    ds_val = MosaicMultiModalDataset(val_keys, s2_paths, s1_paths, gt_paths, ae_paths,
                                      aux_sel=aux_sel, seed_offset=_ds_seed + 1)
    ds_te = MosaicMultiModalDataset(test_keys, s2_paths, s1_paths, gt_paths, ae_paths,
                                     aux_sel=aux_sel, seed_offset=_ds_seed + 2)

    pin = (device.type == "cuda")
    _dl_common: dict = dict(
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=(num_workers > 0),
    )
    if num_workers > 0 and prefetch_factor > 0:
        _dl_common["prefetch_factor"] = prefetch_factor
    dl_tr = DataLoader(
        ds_tr,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(ds_tr) >= batch_size,
        **_dl_common,
    )
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, **_dl_common)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False, **_dl_common)
    _mem_s = f"{mem_av:.1f} GiB avail" if mem_av is not None else "MemAvailable n/a"
    log.info(
        f"DataLoader: num_workers={num_workers} prefetch={_dl_common.get('prefetch_factor', 'n/a')} "
        f"({_mem_s}, workers override: {nw_src})"
    )

    # Sample first batch to determine channel counts
    x_sample, _ = ds_tr[0]
    n_s2 = len(MM_S2_BANDS_SATLAS)
    n_aux = int(x_sample.shape[0]) - n_s2
    log.info(f"Channels: n_s2={n_s2}, n_aux={n_aux}, total={x_sample.shape[0]}")

    # ── Load frozen Swin encoder ──────────────────────────────────────────────
    log.info("Loading frozen Satlas Swin-B encoder (cached; set CANOPY_SATLAS_CACHE or SATLAS_WEIGHTS_PATH to control path) ...")
    try:
        import satlaspretrain_models  # noqa: F401
    except ImportError:
        log.error("satlaspretrain_models not installed. Run: pip install satlaspretrain-models --no-deps")
        sys.exit(1)

    encoder = load_satlas_foundation_model(
        "Sentinel2_SwinB_SI_MS",
        map_location="cpu",
        log=log,
    )
    for p in encoder.parameters():
        p.requires_grad = False
    encoder.eval()
    log.info(f"Encoder frozen. Params: {sum(p.numel() for p in encoder.parameters()):,}")

    # ── Build model ───────────────────────────────────────────────────────────
    if s2_gt_only:
        model = MosaicSwinCanopyModel(encoder, MosaicSwinDecoder()).to(device)
        trainable_params = sum(p.numel() for p in model.decoder.parameters())
        log.info(
            f"Notebook MosaicSwinCanopyModel (marimo 03_swin_canopy_height). "
            f"Trainable (decoder only): {trainable_params:,}"
        )
    else:
        mm_cfg = SwinMultiModalConfig(n_s2=n_s2, n_aux=n_aux)
        model = SwinMultiModalCanopyModel(encoder, mm_cfg).to(device)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log.info(f"Trainable params: {trainable_params:,}")

    # ── Training ──────────────────────────────────────────────────────────────
    criterion = torch.nn.L1Loss()
    if s2_gt_only:
        trainable = list(model.decoder.parameters())
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=float(cfg.weight_decay))
    sched = make_lr_scheduler(opt, {
        "scheduler": "cosine",
        "epochs": epochs,
        "lr": lr,
        "min_lr": 1e-6,
    })
    use_amp_cuda = mixed_precision and device.type == "cuda"
    use_autocast = mixed_precision and device.type in ("cuda", "mps")
    ac_dt = device.type if device.type in ("cuda", "mps") else "cpu"
    scaler = torch.amp.GradScaler(enabled=use_amp_cuda)
    gclip = float(cfg.gradient_clip)
    val_max_batches = 32  # cap val batches for speed

    history: dict = {k: [] for k in ["loss", "val_MAE", "val_RMSE", "val_R2", "val_MAE_veg", "lr"]}
    best_mae = float("inf")
    best_sd = None
    pat = 0
    stopped = epochs
    t_start = time.time()

    log.info(f"Training {epochs} epochs, patience={patience_used}, batch={batch_size}")

    for ep in range(epochs):
        t0 = time.time()
        model.train()
        if s2_gt_only:
            model.encoder.eval()
        else:
            model.swin.eval()
        run_loss = 0.0
        nb = 0

        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=ac_dt, enabled=use_autocast):
                pred = model(xb)
                if pred.shape != yb.shape:
                    pred = F.interpolate(pred, yb.shape[-2:], mode="bilinear", align_corners=False)
                loss = criterion(pred, yb)
            if use_amp_cuda:
                scaler.scale(loss).backward()
                if gclip > 0:
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(trainable, gclip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if gclip > 0:
                    nn.utils.clip_grad_norm_(trainable, gclip)
                opt.step()
            run_loss += float(loss.item())
            nb += 1

        avg_loss = run_loss / max(nb, 1)
        vm = evaluate(model, dl_val, device, max_batches=val_max_batches)
        lr_now = opt.param_groups[0]["lr"]
        lr_scheduler_step(sched, val_mae=vm["MAE"])

        history["loss"].append(avg_loss)
        history["val_MAE"].append(vm["MAE"])
        history["val_RMSE"].append(vm["RMSE"])
        history["val_R2"].append(vm["R2"])
        history["val_MAE_veg"].append(vm["MAE_veg"])
        history["lr"].append(lr_now)

        log.info(
            f"ep {ep + 1:>3}/{epochs} | loss={avg_loss:.4f} | "
            f"val MAE={vm['MAE']:.3f} RMSE={vm['RMSE']:.3f} | "
            f"lr={lr_now:.2e} | no_improve {pat}/{patience_used} | "
            f"{time.time() - t0:.0f}s"
        )

        if vm["MAE"] < best_mae:
            best_mae = vm["MAE"]
            if s2_gt_only:
                best_sd = {"decoder": copy.deepcopy(model.decoder.state_dict())}
            else:
                best_sd = {
                    "aux": (
                        copy.deepcopy(model.aux.state_dict())
                        if model.aux is not None
                        else {}
                    ),
                    "fusions": (
                        copy.deepcopy(model.fusions.state_dict())
                        if model.fusions is not None
                        else {}
                    ),
                    "decoder": copy.deepcopy(model.decoder.state_dict()),
                }
            pat = 0
        else:
            pat += 1

        if pat >= patience_used:
            stopped = ep + 1
            log.info(f"Early stop at epoch {stopped}")
            break

    history["stopped_epoch"] = stopped
    total_time = time.time() - t_start
    log.info(f"Training done in {total_time / 60:.1f} min. Best val MAE: {best_mae:.4f}")

    if best_sd is not None:
        if s2_gt_only:
            model.decoder.load_state_dict(best_sd["decoder"])
        else:
            if model.aux is not None and best_sd.get("aux"):
                model.aux.load_state_dict(best_sd["aux"])
            if model.fusions is not None and best_sd.get("fusions"):
                model.fusions.load_state_dict(best_sd["fusions"])
            model.decoder.load_state_dict(best_sd["decoder"])

    # ── Test evaluation ───────────────────────────────────────────────────────
    log.info("Evaluating on test set ...")
    test_metrics = evaluate(model, dl_te, device)
    test_residuals = evaluate_residuals_style(model, dl_te, device)
    log.info(
        f"TEST MAE={test_metrics['MAE']:.3f} RMSE={test_metrics['RMSE']:.3f} "
        f"R2={test_metrics['R2']:.4f}"
    )
    log.info(
        f"TEST (GT≥1.5m) MAE={test_residuals['MAE']:.3f} "
        f"ME={test_residuals['ME']:+.3f} n={test_residuals['n_pixels_ge_veg_min']:,}"
    )

    # ── Save checkpoint ───────────────────────────────────────────────────────
    swin_config_dict = {
        "gt_suffix": run.gt_suffix,
        "embed_year": int(cfg.embed_year),
        "seed": split_seed,
        "v2_shared_seed_default": int(cfg.seed),
        "epochs": epochs,
        "patience": int(patience_used),
        "marimo_aligned_s2_only": s2_gt_only,
        "notebook_mosaic_swin_canopy_model": s2_gt_only,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": float(cfg.weight_decay),
        "loss_fn": "l1",
        "scheduler": "cosine",
        "gradient_clip": float(cfg.gradient_clip),
        "num_workers": num_workers,
        "n_s2": n_s2,
        "n_aux": n_aux,
        "n_in": n_s2 + n_aux,
        "ae_bands": list(AE_BANDS),
        "aux_sel": aux_sel,
        "v2": True,
        "run_id": args.run_id,
    }

    if s2_gt_only:
        _aux_sd: dict = {}
        _fus_sd: dict = {}
    else:
        _aux_sd = model.aux.state_dict() if model.aux is not None else {}
        _fus_sd = model.fusions.state_dict() if model.fusions is not None else {}

    payload = {
        **swin_config_dict,
        "aux_state_dict": _aux_sd,
        "fusions_state_dict": _fus_sd,
        "decoder_state_dict": model.decoder.state_dict(),
        "test_metrics": test_metrics,
        "test_metrics_residuals": test_residuals,
        "epochs_run": len(history["loss"]),
        "stopped_epoch": int(history.get("stopped_epoch", epochs)),
        "best_val_mae": float(best_mae),
        "training_time_s": int(total_time),
    }
    torch.save(payload, out_dir / "swin.pt")
    (out_dir / "config.json").write_text(json.dumps(swin_config_dict, indent=2), encoding="utf-8")
    log.info(f"Checkpoint saved: {out_dir / 'swin.pt'}")

    # History + learning curves
    swin_history = {
        "loss": history["loss"],
        "val_MAE": history["val_MAE"],
        "val_RMSE": history["val_RMSE"],
        "val_R2": history["val_R2"],
        "val_MAE_veg": history["val_MAE_veg"],
        "lr": history["lr"],
        "stopped_epoch": stopped,
    }
    save_training_history_csv(swin_history, out_dir / "training_history.csv")
    save_learning_curves_png(swin_history, run.variant, out_dir / "learning_curves.png",
                              max_epochs_cfg=epochs)

    # CONFIG.md
    config_md = "\n".join([
        f"# Checkpoint: Swin multimodal — `{run.run_id}`",
        "",
        "## Architecture",
        f"- **Model:** {'MosaicSwinCanopyModel (marimo 03_swin)' if s2_gt_only else 'SwinMultiModalCanopyModel (aux+fusion)'}",
        f"- **Variant / aux_sel:** `{aux_sel}`",
        f"- **n_s2:** {n_s2}  **n_aux:** {n_aux}  **n_in:** {n_s2 + n_aux}",
        f"- **GT resolution:** `_{run.gt_suffix}`",
        "",
        "## Training",
        f"- **epochs:** {epochs}  **stopped:** {stopped}  **patience:** {patience_used}",
        f"- **batch_size:** {batch_size}  **lr:** {lr}  **wd:** {cfg.weight_decay}",
        f"- **loss:** L1  **scheduler:** cosine  **grad_clip:** {gclip}",
        f"- **device:** `{device}`  **amp:** {use_autocast}",
        f"- **split_seed:** {split_seed}  **embed_year:** {cfg.embed_year}  **marimo_s2_only:** {s2_gt_only}",
        f"- **v2:** True  **building_mask:** N/A (mosaic pipeline; GT not NaN-masked)",
        "",
        "## Data split",
        f"- train blocks: {n_tr_blocks}  val blocks: {n_va_blocks}  test blocks: {n_te_blocks}",
        f"- train tiles: {len(train_keys)}  val tiles: {len(val_keys)}  test tiles: {len(test_keys)}",
        "",
        "## Test metrics",
        f"- **MAE (all GT≥0):** {test_metrics['MAE']:.4f} m",
        f"- **MAE (GT≥1.5m):** {test_residuals['MAE']:.4f} m",
        f"- **RMSE:** {test_metrics['RMSE']:.4f} m",
        f"- **R²:** {test_metrics['R2']:.4f}",
        f"- **ME (bias):** {test_residuals['ME']:+.4f} m",
        f"- **MAE_veg (≥2m):** {test_metrics['MAE_veg']:.4f} m",
        "",
    ])
    (out_dir / "CONFIG.md").write_text(config_md, encoding="utf-8")

    # Summary JSON
    summary = {
        "run_id": args.run_id,
        "architecture": "SwinMultiModal",
        "variant": run.variant,
        "gt_suffix": run.gt_suffix,
        "n_s2": n_s2,
        "n_aux": n_aux,
        "epochs_run": len(history["loss"]),
        "best_val_mae": float(best_mae),
        "test_mae": float(test_metrics["MAE"]),
        "test_mae_ge1_5m": float(test_residuals["MAE"]),
        "test_rmse": float(test_metrics["RMSE"]),
        "test_r2": float(test_metrics["R2"]),
        "test_me": float(test_residuals["ME"]),
        "test_mae_veg": float(test_metrics["MAE_veg"]),
        "n_pixels_ge1_5m": int(test_residuals["n_pixels_ge_veg_min"]),
        "training_time_s": int(total_time),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    done_file.write_text(
        f"Completed: {datetime.now(timezone.utc).isoformat()}\n"
        f"test_mae={test_metrics['MAE']:.4f}\n"
        f"test_mae_ge1.5m={test_residuals['MAE']:.4f}\n",
        encoding="utf-8",
    )
    log.info(f"DONE written: {done_file}")

    if args.s3_bucket:
        log.info(f"Uploading to S3: {args.s3_bucket}")
        upload_run_to_s3(out_dir, args.s3_bucket, args.run_id)
        log.info("S3 upload complete.")

    log.info(f"Run '{args.run_id}' finished successfully.")


if __name__ == "__main__":
    main()
