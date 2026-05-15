#!/usr/bin/env python3
"""Headless U-Net training (Light + Heavy) — v2 clean retrain.

Usage:
    python train_unet.py --run-id v2_light_ae_s1_10m
    python train_unet.py --run-id v2_heavy_ae_s1_5m
    python train_unet.py --run-id v2_heavy_depth5_ae_s1_10m --override-depth 5
    python train_unet.py --run-id v2_heavy_wide48_ae_s1_10m --override-base-filters 48
    python train_unet.py --run-id v2_heavy_lr001_ae_s1_10m --override-lr 0.001
    python train_unet.py --run-id v2_heavy_dropout_ae_s1_10m --override-dropout 0.15
    python train_unet.py --run-id v2_light_multiday_ae_s1_10m --s1-multiday
    python train_unet.py --run-id v2_1_light_ae_s1_10m   # Light + MSE + bin max_ratio=25
    python train_unet.py --run-id v2_2_light_ae_s1_10m --val-selection loss  # early-stop on val loss
    python train_unet.py --run-id v2_1_heavy_ae_s1_5m --no-bin-weight-cap  # uncapped inverse-sqrt bin weights
    python train_unet.py --run-id v2_1_light_multiday_ae_s1_5m_binuncap  # Light multiday + uncapped (matrix id)

If a DONE file already exists in the output directory, the script exits
immediately (safe to re-run a stage without re-training completed runs).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ── Repo path setup ──────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "models"))

from canopy_height_modal_compare.checkpoint_artifacts import (
    build_variant_config_markdown,
    save_learning_curves_png,
    save_prediction_panel_png,
    save_training_history_csv,
    write_run_summary_markdown,
)
from canopy_height_modal_compare.data_pipeline import (
    ALL_VARIANTS,
    HeightBinWeighter,
    ModalDataset,
    assign_train_val_split,
    build_all_tiles,
    evaluate,
    evaluate_residuals_style_and_building_excluded,
    gt_grid_size,
    lr_scheduler_step,
    make_loss,
    make_lr_scheduler,
)
from v2_clean_retrain.v2_config import (
    AE_BANDS,
    AE_DIR,
    GT_DIR,
    MASK_DIR,
    S1_DIR,
    S1_MULTIDAY_DIR,
    S2_DIR,
    TRAINING_MATRIX,
    V2UNetConfig,
    finetune_parent_run_id,
    height_bin_weight_max_ratio,
    run_by_id,
    unet_epochs_for_run,
    unet_lr_for_run,
    unet_patience_for_run,
)


def _tile_id(t: dict) -> str:
    return f"{t['block']}_{int(t['tile_row'])}_{int(t['tile_col'])}"


def _say(log: logging.Logger, msg: str) -> None:
    """Show progress on stdout; mirror the same line to train.log (file only)."""
    print(msg, flush=True)
    log.info(msg)


def _val_score_for_selection(
    vm: dict, selection: str, *, val_loss: float | None = None
) -> float:
    """Lower is better. Non-finite MAE_veg (no GT>=2m pixels) => never a new best."""
    if selection == "loss":
        v = float(val_loss) if val_loss is not None else float("nan")
        return v if np.isfinite(v) else float("inf")
    if selection == "mae_veg":
        v = float(vm.get("MAE_veg", float("nan")))
    else:
        v = float(vm["MAE"])
    return v if np.isfinite(v) else float("inf")


@torch.no_grad()
def validation_epoch_masked(
    model: nn.Module,
    dl: DataLoader,
    lfn: nn.Module,
    device: torch.device,
    bw: HeightBinWeighter | None = None,
    mixed_precision: bool = False,
) -> float:
    """Mean validation loss (same masking / bin weighting as ``train_epoch_masked``)."""
    model.eval()
    amp = mixed_precision and device.type == "cuda"
    losses: list[float] = []

    for x, gt in dl:
        x, gt = x.to(device), gt.to(device)
        valid = torch.isfinite(gt)
        n_valid = valid.float().sum().clamp(min=1.0)
        if not valid.any():
            continue
        gt_filled = torch.where(valid, gt, torch.zeros_like(gt))

        with torch.amp.autocast(device.type, enabled=amp):
            p = model(x)
            if p.shape != gt.shape:
                p = F.interpolate(p, gt.shape[-2:], mode="bilinear", align_corners=False)
            px = lfn(p, gt_filled)
            if bw is not None and bw.w is not None:
                px = px * bw(gt_filled)
            px = px * valid.float()
            loss = px.sum() / n_valid

        losses.append(float(loss.item()))

    return float(np.mean(losses)) if losses else float("nan")


def _state_dict_from_train_unet_pt(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload["state_dict"]
    raise ValueError(f"Expected train_unet checkpoint dict with 'state_dict': {path}")


# ── NaN-aware masked training epoch ─────────────────────────────────────────

def train_epoch_masked(
    model: nn.Module,
    dl: DataLoader,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    lfn: nn.Module,
    device: torch.device,
    bw: HeightBinWeighter | None = None,
    mixed_precision: bool = False,
    gradient_clip: float = 1.0,
) -> float:
    """Train one epoch; NaN pixels in GT (building-masked) are excluded from loss."""
    model.train()
    amp = mixed_precision and device.type == "cuda"
    losses: list[float] = []

    for x, gt in dl:
        x, gt = x.to(device), gt.to(device)
        valid = torch.isfinite(gt)
        n_valid = valid.float().sum().clamp(min=1.0)
        if not valid.any():
            continue
        gt_filled = torch.where(valid, gt, torch.zeros_like(gt))

        with torch.amp.autocast(device.type, enabled=amp):
            p = model(x)
            if p.shape != gt.shape:
                p = F.interpolate(p, gt.shape[-2:], mode="bilinear", align_corners=False)
            px = lfn(p, gt_filled)
            if bw is not None and bw.w is not None:
                px = px * bw(gt_filled)
            px = px * valid.float()
            loss = px.sum() / n_valid

        opt.zero_grad()
        if amp:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            opt.step()

        losses.append(float(loss.item()))

    return float(np.mean(losses)) if losses else float("nan")


# ── Building-masked ModalDataset ─────────────────────────────────────────────

class MaskedModalDataset(ModalDataset):
    """ModalDataset that sets building-footprint pixels to NaN in GT."""

    def __init__(self, tiles, variant, n_ae, augment=False, aug_kwargs=None,
                 building_mask_dict: dict | None = None):
        super().__init__(tiles, variant, n_ae=n_ae, augment=augment, aug_kwargs=aug_kwargs)
        self.building_mask_dict: dict = building_mask_dict or {}

    def __getitem__(self, idx):
        x, gt = super().__getitem__(idx)
        tile = self.tiles[idx]
        tile_id = f"{tile['block']}_{int(tile['tile_row'])}_{int(tile['tile_col'])}"
        if tile_id in self.building_mask_dict:
            mask_arr = self.building_mask_dict[tile_id]
            if mask_arr.any():
                gt_np = gt.numpy().copy()
                # mask_arr shape: (H, W); gt shape: (1, H, W)
                if mask_arr.shape == gt_np.shape[1:]:
                    gt_np[0, mask_arr] = float("nan")
                    gt = torch.from_numpy(gt_np)
        return x, gt


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_building_mask(gt_suffix: str) -> dict:
    """Load precomputed per-tile building mask NPZ. Returns {tile_id: bool array}."""
    mask_path = MASK_DIR / f"v2_building_mask_{gt_suffix}.npz"
    if not mask_path.exists():
        return {}
    z = np.load(mask_path)
    return {k: np.asarray(z[k], dtype=bool) for k in z.files}


def setup_logging(log_path: Path) -> logging.Logger:
    """File logging only; use ``_say`` (print + log) for anything you want in the terminal."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train_unet")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def upload_run_to_s3(run_dir: Path, s3_bucket: str, run_id: str) -> None:
    """Upload a completed run directory to S3 using aws cli."""
    if not s3_bucket:
        return
    target = f"s3://{s3_bucket}/canopy-heightv2/v2_checkpoints/{run_id}/"
    ret = os.system(
        f'aws s3 sync "{run_dir}" "{target}" --exact-timestamps --no-progress'
    )
    if ret != 0:
        print(f"WARNING: S3 upload failed (exit {ret}). Checkpoint is safe on disk.")


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Headless v2 U-Net training")
    p.add_argument("--run-id", required=True, help="Run ID from TRAINING_MATRIX")
    p.add_argument("--s3-bucket", default=os.environ.get("S3_BUCKET", ""),
                   help="S3 bucket for auto-upload after training")
    # Architecture overrides (for stage-3 variants)
    p.add_argument("--override-depth", type=int, default=None,
                   help="Override U-Net depth (default from v2_config)")
    p.add_argument("--override-base-filters", type=int, default=None,
                   help="Override base_filters (default 32)")
    p.add_argument("--override-lr", type=float, default=None,
                   help="Override learning rate")
    p.add_argument("--override-patience", type=int, default=None,
                   help="Override early-stopping patience (default: v2_2 uses 10; "
                   "v2_2_heavy_multiday_ae_s1_5m uses 15 unless overridden)")
    p.add_argument("--init-checkpoint", type=str, default="",
                   help="Load initial weights from this .pt (overrides v2_2 parent auto-path)")
    p.add_argument("--no-init-weights", action="store_true",
                   help="Do not load v2_1 parent weights (v2_2 trains from scratch)")
    p.add_argument("--override-dropout", type=float, default=None,
                   help="Override dropout rate (0 = no dropout)")
    p.add_argument("--override-epochs", type=int, default=None,
                   help="Override max epochs (default: v2_2_heavy_multiday_ae_s1_5m uses 60)")
    p.add_argument("--override-batch-size", type=int, default=None,
                   help="Override batch size (default 8)")
    p.add_argument("--s1-multiday", action="store_true",
                   help="Use multi-day S1 inventory (stage-2 multiday comparison)")
    p.add_argument("--no-mask", action="store_true",
                   help="Skip building mask (for debugging only)")
    p.add_argument("--force", action="store_true",
                   help="Train even if DONE exists (e.g. after refreshing v2 mask NPZ)")
    bw = p.add_mutually_exclusive_group()
    bw.add_argument(
        "--no-bin-weight-cap",
        action="store_true",
        help="Disable upper clip on HeightBinWeighter (inverse-sqrt weights still ≥ 1, then mean-normalised)",
    )
    bw.add_argument(
        "--bin-weight-max-ratio",
        type=float,
        default=None,
        metavar="R",
        help="Override v2_config height_bin_weight_max_ratio for this run (mutually exclusive with --no-bin-weight-cap)",
    )
    p.add_argument(
        "--val-selection",
        choices=("mae", "mae_veg", "loss"),
        default="mae",
        help=(
            "Metric for early stopping + best checkpoint: "
            "'mae' = val error all finite GT>=0; "
            "'mae_veg' = val error on GT>=2m only (taller vegetation); "
            "'loss' = masked validation loss (same Huber/MSE + bin weights as training). "
            "LR schedule still steps on val MAE from ``evaluate()``."
        ),
    )
    p.add_argument("--repo-root", default=str(REPO_ROOT),
                   help="Path to repository root")
    return p.parse_args()


def _fmt_bin_weight_cap(r: float) -> str:
    if not math.isfinite(r):
        return "inf (uncapped)"
    return f"{float(r):g}"


def main() -> None:
    args = parse_args()
    run = run_by_id(args.run_id)
    if run is None:
        print(f"ERROR: Unknown run-id '{args.run_id}'. Check TRAINING_MATRIX in v2_config.py")
        sys.exit(1)

    cfg = V2UNetConfig()
    out_dir = REPO_ROOT / "models" / "v2_clean_retrain" / "checkpoints" / run.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    done_file = out_dir / "DONE"

    if done_file.exists() and not args.force:
        print(f"[{args.run_id}] Already complete (DONE file present). Skipping.")
        sys.exit(0)
    if done_file.exists() and args.force:
        print(f"[{args.run_id}] --force: retraining despite DONE file.")

    log = setup_logging(out_dir / "train.log")
    _say(log, "=" * 70)
    _say(log, f"Starting run: {args.run_id}")
    _say(log, f"Architecture: {run.architecture}  variant: {run.variant}  gt: {run.gt_suffix}")
    _say(log, f"Output: {out_dir}")
    _say(log, f"PyTorch: {torch.__version__}  CUDA: {torch.cuda.is_available()}")

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )
    _say(log, f"Device: {device}")

    # ── Effective config (apply overrides) ────────────────────────────────────
    depth = args.override_depth or 4
    base_filters = args.override_base_filters or 32
    lr = unet_lr_for_run(args.run_id, args.override_lr, float(cfg.lr))
    patience_eff = unet_patience_for_run(
        args.run_id, args.override_patience, int(cfg.patience)
    )
    dropout = args.override_dropout if args.override_dropout is not None else float(run.dropout)
    epochs = unet_epochs_for_run(args.run_id, args.override_epochs, int(cfg.epochs))
    batch_size = args.override_batch_size or int(cfg.batch_size)
    # Run IDs with ``_multiday_`` always use multi-day S1 (matches v2_1_*_multiday_* matrix).
    s1_multiday = bool(args.s1_multiday or "_multiday_" in args.run_id)
    mixed_precision = (device.type == "cuda")
    num_workers = 4 if device.type == "cuda" else 0

    _say(
        log,
        f"Config: epochs={epochs}, batch={batch_size}, lr={lr:.5f}, "
        f"patience={patience_eff}, "
        f"depth={depth}, filters={base_filters}, dropout={dropout:.2f}, "
        f"s1_multiday={s1_multiday}, mixed_precision={mixed_precision}",
    )

    # ── Data ──────────────────────────────────────────────────────────────────
    s1_dir = str(S1_MULTIDAY_DIR) if s1_multiday else str(S1_DIR)
    _say(
        log,
        f"Loading tile inventory (build_all_tiles): variant={run.variant} "
        f"gt_suffix={run.gt_suffix} s1_multiday={s1_multiday}",
    )
    _say(log, f"  data paths: s2={S2_DIR} s1={s1_dir} gt={GT_DIR} ae={AE_DIR}")

    all_tiles, _ = build_all_tiles(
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
    )

    blocks_sorted = sorted({str(t["block"]) for t in all_tiles})
    _say(
        log,
        f"Tiles loaded: {len(all_tiles)} tiles in {len(blocks_sorted)} blocks "
        f"(embed_year test={int(cfg.embed_year)})",
    )
    if len(blocks_sorted) <= 12:
        _say(log, f"  blocks: {', '.join(blocks_sorted)}")
    else:
        _say(log, f"  blocks (first 6): {', '.join(blocks_sorted[:6])}")
        _say(log, f"  blocks (last 6):  {', '.join(blocks_sorted[-6:])}")

    # Temporal split: test = AE year 2024 blocks, rest = train+val
    test_tiles = [t for t in all_tiles if t.get("ae_year") == int(cfg.embed_year)]
    trainval_tiles = [t for t in all_tiles if t.get("ae_year") != int(cfg.embed_year)]

    train_tiles, val_tiles, split_desc = assign_train_val_split(
        trainval_tiles, seed=int(cfg.seed), n_folds=0, fold_index=0
    )
    _say(
        log,
        f"Split: train={len(train_tiles)} val={len(val_tiles)} test={len(test_tiles)}",
    )
    _say(log, f"  {split_desc}")
    for name, part in (
        ("train", train_tiles),
        ("val", val_tiles),
        ("test", test_tiles),
    ):
        sample = ", ".join(_tile_id(t) for t in part[:3])
        more = " ..." if len(part) > 3 else ""
        _say(log, f"  {name:>5} sample tile_ids: {sample}{more}")

    # ── Building masks ────────────────────────────────────────────────────────
    building_mask_dict: dict = {}
    if not args.no_mask:
        building_mask_dict = load_building_mask(run.gt_suffix)
        _say(
            log,
            f"Building mask NPZ: {len(building_mask_dict)} tile keys ("
            f"{'OK' if building_mask_dict else 'MISSING — train loss not masked'}) "
            f"path={MASK_DIR / f'v2_building_mask_{run.gt_suffix}.npz'}",
        )
        if building_mask_dict:
            n_tr = sum(1 for t in train_tiles if _tile_id(t) in building_mask_dict)
            n_va = sum(1 for t in val_tiles if _tile_id(t) in building_mask_dict)
            n_te = sum(1 for t in test_tiles if _tile_id(t) in building_mask_dict)
            _say(
                log,
                f"  mask covers train {n_tr}/{len(train_tiles)} val {n_va}/{len(val_tiles)} "
                f"test {n_te}/{len(test_tiles)} tiles (NaN GT on buildings: train only)",
            )
    else:
        _say(log, "Building mask: DISABLED (--no-mask flag)")

    # ── Datasets and DataLoaders ──────────────────────────────────────────────
    n_ae = len(AE_BANDS)
    ds_tr = MaskedModalDataset(
        train_tiles, run.variant, n_ae=n_ae, augment=False,
        building_mask_dict=building_mask_dict
    )
    ds_val = MaskedModalDataset(val_tiles, run.variant, n_ae=n_ae, augment=False)
    ds_te = MaskedModalDataset(test_tiles, run.variant, n_ae=n_ae, augment=False)

    dl_tr = DataLoader(
        ds_tr, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    in_channels = ds_tr.in_channels
    _say(
        log,
        f"Datasets: train_items={len(ds_tr)} val_items={len(ds_val)} test_items={len(ds_te)}",
    )
    _say(
        log,
        f"DataLoader: train_batches/epoch={len(dl_tr)} (batch_size={batch_size}, drop_last=True) | "
        f"val_batches={len(dl_val)} | test_batches={len(dl_te)}",
    )
    _say(
        log,
        f"Model input: in_channels={in_channels}  GT grid={gt_grid_size(run.gt_suffix)}²",
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    if run.architecture == "HeavyUNet":
        if dropout > 0:
            from canopy_height_modal_compare.heavy_unet_02_02_dropout import (
                HeavyUNetConfigDropout,
                HeavyUNetDropout,
            )
            hcfg = HeavyUNetConfigDropout(
                in_channels=in_channels,
                base_filters=base_filters,
                depth=depth,
                kernel_size=3,
                dropout=dropout,
            )
            # Tiles already match label grid (v2 data_pipeline); do not add SR tail.
            model = HeavyUNetDropout(hcfg, upsample_factor=1).to(device)
            ckpt_filename = "heavy_unet_dropout.pt"
            arch_name = "HeavyUNetDropout"
        else:
            from canopy_height_modal_compare.heavy_unet_02_02 import (
                HeavyUNet,
                HeavyUNetConfig,
            )
            hcfg = HeavyUNetConfig(
                in_channels=in_channels,
                base_filters=base_filters,
                depth=depth,
                kernel_size=3,
            )
            model = HeavyUNet(hcfg, upsample_factor=1).to(device)
            ckpt_filename = "heavy_unet.pt"
            arch_name = "HeavyUNet"
    else:  # LightUNet (default)
        if dropout > 0:
            from canopy_height_modal_compare.model_unet_dropout import LightUNetDropout
            model = LightUNetDropout(
                in_channels, base_filters=base_filters, depth=depth, dropout=dropout
            ).to(device)
            ckpt_filename = "light_unet_dropout.pt"
            arch_name = "LightUNetDropout"
        else:
            from canopy_height_modal_compare.model_unet import LightUNet
            model = LightUNet(
                in_channels, base_filters=base_filters, depth=depth
            ).to(device)
            ckpt_filename = "light_unet.pt"
            arch_name = "LightUNet"

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _say(log, f"Model: {arch_name}  params={n_params:,}")

    # ── Optional: init from v2_1 (v2_2) or explicit checkpoint ─────────────────
    parent_id = finetune_parent_run_id(args.run_id)
    loaded_init: str | None = None
    init_path: Path | None = None
    if args.init_checkpoint:
        init_path = Path(args.init_checkpoint).expanduser().resolve()
    elif parent_id and not args.no_init_weights:
        init_path = (
            REPO_ROOT
            / "models"
            / "v2_clean_retrain"
            / "checkpoints"
            / parent_id
            / ckpt_filename
        )
    if init_path is not None:
        if not init_path.is_file():
            _say(
                log,
                f"ERROR: init checkpoint missing: {init_path} "
                f"(parent={parent_id!r}; use --no-init-weights to skip or --init-checkpoint PATH)",
            )
            sys.exit(1)
        sd0 = _state_dict_from_train_unet_pt(init_path)
        model.load_state_dict(sd0, strict=True)
        loaded_init = str(init_path)
        _say(
            log,
            f"Initialized weights from {init_path}"
            + (f" (v2_2 parent run {parent_id})" if parent_id else ""),
        )
    elif parent_id and args.no_init_weights:
        _say(
            log,
            f"v2_2 parent {parent_id} ignored (--no-init-weights); training from scratch.",
        )

    # ── Training ──────────────────────────────────────────────────────────────
    lfn = make_loss(str(cfg.loss_fn))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(cfg.weight_decay))
    sched = make_lr_scheduler(opt, {
        "scheduler": "cosine",
        "epochs": epochs,
        "lr": lr,
        "scheduler_min_lr_frac": float(cfg.scheduler_min_lr_frac),
        "lr_warmup_frac": 0.0,
    })
    scaler = torch.amp.GradScaler(enabled=mixed_precision)

    if args.no_bin_weight_cap:
        bw_cap = float("inf")
    elif args.bin_weight_max_ratio is not None:
        bw_cap = float(args.bin_weight_max_ratio)
    else:
        bw_cap = height_bin_weight_max_ratio(args.run_id)
    bw = HeightBinWeighter(max_ratio=bw_cap)
    if cfg.use_bin_weights:
        _say(
            log,
            f"HeightBinWeighter: max_ratio={_fmt_bin_weight_cap(bw_cap)} "
            f"(run_id={args.run_id})",
        )
        bw_summary = bw.fit_tiles(train_tiles)
        _say(log, "Bin weights:\n" + bw_summary)

    history: dict = {
        k: []
        for k in [
            "loss",
            "val_MAE",
            "val_RMSE",
            "val_R2",
            "val_MAE_veg",
            "val_loss",
            "lr",
        ]
    }

    sel = args.val_selection
    sel_note = {
        "mae": "val MAE (GT≥0)",
        "mae_veg": "val MAE_veg (GT≥2m)",
        "loss": "val loss (masked, training objective)",
    }[sel]
    _say(
        log,
        f"Starting training: max_epochs={epochs} early_stop_patience={patience_eff} | "
        f"best checkpoint + early stop by {sel_note}",
    )
    t_start = time.time()

    best_sd = None
    best_score = float("inf")
    best_val_mae = float("nan")
    best_val_mae_veg = float("nan")
    patience_ctr = 0
    stopped_epoch = epochs
    for ep in range(epochs):
        t0 = time.time()
        loss = train_epoch_masked(
            model, dl_tr, opt, scaler, lfn, device,
            bw=bw if cfg.use_bin_weights else None,
            mixed_precision=mixed_precision,
            gradient_clip=float(cfg.gradient_clip),
        )
        vm = evaluate(model, dl_val, device)
        if sel == "loss":
            val_loss = validation_epoch_masked(
                model,
                dl_val,
                lfn,
                device,
                bw=bw if cfg.use_bin_weights else None,
                mixed_precision=mixed_precision,
            )
        else:
            val_loss = float("nan")

        lr_now = opt.param_groups[0]["lr"]
        lr_scheduler_step(sched, val_mae=vm["MAE"])

        history["loss"].append(loss)
        history["lr"].append(lr_now)
        history["val_MAE"].append(vm["MAE"])
        history["val_RMSE"].append(vm["RMSE"])
        history["val_R2"].append(vm["R2"])
        history["val_MAE_veg"].append(vm["MAE_veg"])
        history["val_loss"].append(val_loss)

        t_ep = int(time.time() - t0)
        vloss_s = f" val_loss={val_loss:.4f} |" if sel == "loss" and np.isfinite(val_loss) else ""
        _say(
            log,
            f"epoch {ep + 1:>3}/{epochs} | train_loss={loss:.4f} |{vloss_s} "
            f"val MAE={vm['MAE']:.4f} RMSE={vm['RMSE']:.4f} R2={vm['R2']:.4f} "
            f"MAE_veg={vm['MAE_veg']:.4f} | lr={lr_now:.2e} | {t_ep}s",
        )

        score = _val_score_for_selection(vm, sel, val_loss=val_loss if sel == "loss" else None)
        if score < best_score:
            best_score = score
            best_val_mae = float(vm["MAE"])
            best_val_mae_veg = float(vm["MAE_veg"])
            best_sd = copy.deepcopy(model.state_dict())
            patience_ctr = 0
        else:
            patience_ctr += 1

        if patience_ctr >= patience_eff:
            stopped_epoch = ep + 1
            _say(log, f"Early stop at epoch {stopped_epoch} (patience={patience_eff})")
            break
    else:
        stopped_epoch = epochs

    history["stopped_epoch"] = stopped_epoch
    total_time = time.time() - t_start
    picked = (
        f"val_loss={best_score:.4f}"
        if sel == "loss"
        else f"{sel}={best_score:.4f}"
    )
    _say(
        log,
        f"Training complete in {total_time / 60:.1f} min. Picked by {sel}: {picked} | "
        f"at that epoch val_MAE={best_val_mae:.4f} val_MAE_veg={best_val_mae_veg:.4f}",
    )

    if best_sd is not None:
        model.load_state_dict(best_sd)

    # ── Test evaluation ───────────────────────────────────────────────────────
    _say(log, "Evaluating on test set (including + excluding building pixels) ...")
    test_metrics = evaluate(model, dl_te, device)
    mask_for_report = load_building_mask(run.gt_suffix)
    test_residuals, test_excl = evaluate_residuals_style_and_building_excluded(
        model, dl_te, device, test_tiles, mask_for_report,
    )
    g15_incl: dict = {}
    for k, v in test_residuals.items():
        if k == "mae_by_gt_floor":
            continue
        if isinstance(v, (int, np.integer)):
            g15_incl[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            g15_incl[k] = float(v) if np.isfinite(v) else None
        else:
            g15_incl[k] = v
    if "mae_by_gt_floor" in test_residuals:
        g15_incl["mae_by_gt_floor"] = {
            int(kt): float(vt)
            for kt, vt in test_residuals["mae_by_gt_floor"].items()
        }
    test_report: dict = {
        "including_building_pixels": {
            "all_gt_ge_0": {k: float(v) for k, v in test_metrics.items()},
            "gt_ge1_5m": g15_incl,
        },
        "excluding_building_pixels": test_excl,
    }

    _say(
        log,
        f"TEST incl. buildings — all GT≥0: MAE={test_metrics['MAE']:.3f} "
        f"RMSE={test_metrics['RMSE']:.3f} R2={test_metrics['R2']:.4f} "
        f"MAE_veg@GT≥2m={test_metrics['MAE_veg']:.3f}",
    )
    _say(
        log,
        f"TEST incl. buildings — GT≥1.5m: MAE={test_residuals['MAE']:.3f} "
        f"RMSE={test_residuals['RMSE']:.3f} ME={test_residuals['ME']:+.3f} "
        f"n={test_residuals['n_pixels_ge_veg_min']:,}",
    )
    if test_excl and test_excl.get("all_gt_ge_0"):
        ex0 = test_excl["all_gt_ge_0"]
        ex15 = test_excl.get("gt_ge1_5m", {})
        _say(
            log,
            f"TEST excl. buildings — all GT≥0: MAE={ex0.get('MAE', float('nan')):.3f} "
            f"RMSE={ex0.get('RMSE', float('nan')):.3f} n={ex0.get('n_pixels', 0):,}",
        )
        if ex15 and ex15.get("n_pixels", 0) > 0:
            mbf = ex15.get("mae_by_gt_floor", {}) or {}
            parts = [f">{k}m:{float(v):.3f}" for k, v in sorted(mbf.items()) if np.isfinite(v)]
            bstr = " ".join(parts[:6])
            _say(
                log,
                f"TEST excl. buildings — GT≥1.5m: MAE={ex15.get('MAE', float('nan')):.3f} "
                f"n={ex15.get('n_pixels', 0):,}  bins: {bstr} ...",
            )
    else:
        _say(log, "TEST excl. buildings: (no v2 building mask on disk — skipped)")

    (out_dir / "test_report.json").write_text(
        json.dumps(test_report, indent=2, default=str), encoding="utf-8"
    )
    _say(log, f"Wrote {out_dir / 'test_report.json'}")

    # ── Save checkpoint ───────────────────────────────────────────────────────
    train_cfg_for_artifacts = {
        "variants": [run.variant],
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": float(cfg.weight_decay),
        "loss_fn": str(cfg.loss_fn),
        "use_bin_weights": bool(cfg.use_bin_weights),
        "patience": int(patience_eff),
        "scheduler": "cosine",
        "scheduler_min_lr_frac": float(cfg.scheduler_min_lr_frac),
        "lr_warmup_frac": 0.0,
        "scheduler_step_size": 15,
        "scheduler_step_gamma": 0.5,
        "scheduler_exp_gamma": 0.95,
        "scheduler_plateau_patience": 3,
        "scheduler_plateau_factor": 0.5,
        "use_gradient_loss": False,
        "grad_lambda": 0.0,
        "use_bias_penalty": False,
        "bias_lambda": 0.0,
        "base_filters": base_filters,
        "depth": depth,
        "dropout": dropout,
        "use_augmentation": False,
        "embed_year": int(cfg.embed_year),
        "prediction_year": int(cfg.prediction_year),
        "gt_suffix": run.gt_suffix,
        "gt_grid_size": gt_grid_size(run.gt_suffix),
        "n_folds": 0,
        "fold_index": 0,
        "ae_bands": list(AE_BANDS),
        "s1_use_multiday": s1_multiday,
        "s1_dir": s1_dir,
        "ae_unit_range": bool(cfg.ae_unit_range),
        "mixed_precision": mixed_precision,
        "gradient_clip": float(cfg.gradient_clip),
        "num_workers": num_workers,
    }

    payload = {
        **train_cfg_for_artifacts,
        "variant": run.variant,
        "in_channels": in_channels,
        "state_dict": model.state_dict(),
        "test_metrics": test_metrics,
        "test_metrics_residuals": test_residuals,
        "test_report": test_report,
        "epochs_run": len(history["loss"]),
        "stopped_epoch": int(history.get("stopped_epoch", epochs)),
        "v2": True,
        "building_mask": not args.no_mask,
        "building_mask_tiles": len(building_mask_dict),
        "val_selection": sel,
        "best_val_score": float(best_score),
        "best_val_mae": float(best_val_mae),
        "best_val_mae_veg": float(best_val_mae_veg),
        "run_id": args.run_id,
        "architecture": run.architecture,
        "training_time_s": int(total_time),
    }
    torch.save(payload, out_dir / ckpt_filename)
    _say(log, f"Checkpoint saved: {out_dir / ckpt_filename}")

    # ── Artifacts ─────────────────────────────────────────────────────────────
    save_training_history_csv(history, out_dir / "training_history.csv")
    save_learning_curves_png(history, run.variant, out_dir / "learning_curves.png",
                             max_epochs_cfg=epochs)
    save_prediction_panel_png(model, run.variant, test_tiles, train_cfg_for_artifacts,
                              device, out_dir / "prediction_panel.png")

    config_md = build_variant_config_markdown(
        run.variant, train_cfg_for_artifacts, device, test_metrics, history,
        in_channels=in_channels,
        n_train_tiles=len(train_tiles),
        n_val_tiles=len(val_tiles),
        n_test_tiles=len(test_tiles),
        architecture_name=arch_name,
        checkpoint_filename=ckpt_filename,
        val_selection=sel,
    )
    (out_dir / "CONFIG.md").write_text(config_md, encoding="utf-8")

    # Write quick JSON summary for easy programmatic access
    summary = {
        "run_id": args.run_id,
        "architecture": run.architecture,
        "variant": run.variant,
        "gt_suffix": run.gt_suffix,
        "in_channels": in_channels,
        "depth": depth,
        "base_filters": base_filters,
        "dropout": dropout,
        "s1_multiday": s1_multiday,
        "building_mask": not args.no_mask,
        "epochs_run": len(history["loss"]),
        "val_selection": sel,
        "best_val_score": float(best_score),
        "best_val_mae": float(best_val_mae),
        "best_val_mae_veg": float(best_val_mae_veg),
        "test_mae": float(test_metrics["MAE"]),
        "test_mae_ge1_5m": float(test_residuals["MAE"]),
        "test_rmse": float(test_metrics["RMSE"]),
        "test_r2": float(test_metrics["R2"]),
        "test_me": float(test_residuals["ME"]),
        "test_mae_veg": float(test_metrics["MAE_veg"]),
        "n_pixels_ge1_5m": int(test_residuals["n_pixels_ge_veg_min"]),
        "training_time_s": int(total_time),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "train_lr": lr,
        "early_stop_patience": patience_eff,
    }
    if parent_id:
        summary["finetune_parent_run_id"] = parent_id
    if loaded_init:
        summary["init_checkpoint"] = loaded_init
    if sel == "loss":
        summary["best_val_loss"] = float(best_score)
    if test_excl and test_excl.get("gt_ge1_5m"):
        ex = test_excl["gt_ge1_5m"]
        m = ex.get("MAE")
        summary["test_mae_ge1_5m_excl_buildings"] = (
            float(m) if m is not None and np.isfinite(m) else None
        )
    if test_excl and test_excl.get("all_gt_ge_0"):
        m0 = test_excl["all_gt_ge_0"].get("MAE")
        summary["test_mae_all_ge0_excl_buildings"] = (
            float(m0) if m0 is not None and np.isfinite(m0) else None
        )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ── Done sentinel ──────────────────────────────────────────────────────────
    done_file.write_text(
        f"Completed: {datetime.now(timezone.utc).isoformat()}\n"
        f"test_mae={test_metrics['MAE']:.4f}\n"
        f"test_mae_ge1.5m={test_residuals['MAE']:.4f}\n",
        encoding="utf-8",
    )
    _say(log, f"DONE file written: {done_file}")

    # ── S3 upload ─────────────────────────────────────────────────────────────
    if args.s3_bucket:
        _say(log, f"Uploading to S3 bucket: {args.s3_bucket}")
        upload_run_to_s3(out_dir, args.s3_bucket, args.run_id)
        _say(log, "S3 upload complete.")

    _say(log, f"Run '{args.run_id}' finished successfully.")


if __name__ == "__main__":
    main()
