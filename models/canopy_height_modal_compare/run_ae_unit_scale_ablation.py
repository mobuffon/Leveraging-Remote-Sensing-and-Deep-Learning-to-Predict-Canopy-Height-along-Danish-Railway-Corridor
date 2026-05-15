#!/usr/bin/env python3
"""Train/val comparison: ae_s1_s2 with pipeline default (AE → [0,1]) vs legacy ([-2,2] only).

Uses the same temporal split and hyper-parameters for both runs; only tile AE scaling differs.
``build_all_tiles`` defaults to ``ae_unit_range=True``; pass ``False`` for legacy tiles only.

Example (repo root, canopy-height conda env):

    conda run -n canopy-height python models/canopy_height_modal_compare/run_ae_unit_scale_ablation.py \\
        --epochs 12 --max-tiles 40 --batch-size 8
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "models") not in sys.path:
    sys.path.insert(0, str(REPO / "models"))

from canopy_height_modal_compare.data_pipeline import (  # noqa: E402
    HeightBinWeighter,
    ModalDataset,
    assign_train_val_split,
    build_all_tiles,
    evaluate,
    make_loss,
    train_epoch,
)
from canopy_height_modal_compare.model_unet import LightUNet  # noqa: E402


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _train_one_run(
    *,
    label: str,
    train_tiles: list,
    val_tiles: list,
    test_tiles: list,
    n_ae: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    seed: int,
    base_filters: int,
    depth: int,
    kernel_size: int,
    loss_fn: str,
    use_bin_weights: bool,
    scheduler: str,
    mixed_precision: bool,
    gradient_clip: float,
    num_workers: int,
    device: torch.device,
) -> dict:
    variant = "ae_s1_s2"
    ds_tr = ModalDataset(train_tiles, variant, n_ae=n_ae, augment=False)
    ds_val = ModalDataset(val_tiles, variant, n_ae=n_ae, augment=False)
    ds_te = ModalDataset(test_tiles, variant, n_ae=n_ae, augment=False)

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=num_workers)
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = LightUNet(
        ds_tr.in_channels, base_filters=base_filters, depth=depth, kernel_size=kernel_size
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    sch = None
    if scheduler == "cosine":
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr * 0.01)
    elif scheduler == "step":
        sch = torch.optim.lr_scheduler.StepLR(opt, 15, 0.5)
    elif scheduler == "none":
        pass
    else:
        raise ValueError(scheduler)

    scaler = torch.amp.GradScaler(enabled=mixed_precision and device.type == "cuda")
    lfn = make_loss(loss_fn)

    bw = HeightBinWeighter()
    if use_bin_weights:
        bw.fit_tiles(train_tiles)

    best_mae = float("inf")
    best_sd = None
    patience_ctr = 0
    stopped = epochs

    print(f"\n--- {label} ---")
    for ep in range(epochs):
        t0 = time.time()
        loss = train_epoch(
            model, dl_tr, opt, scaler, lfn, device,
            bw=bw if use_bin_weights else None,
            mixed_precision=mixed_precision,
            gradient_clip=gradient_clip,
        )
        vm = evaluate(model, dl_val, device)
        if sch is not None:
            sch.step()
        print(
            f"  ep {ep+1:>3}/{epochs} | loss={loss:.4f} | val MAE={vm['MAE']:.4f} "
            f"RMSE={vm['RMSE']:.4f} R2={vm['R2']:.4f} | {time.time()-t0:.0f}s"
        )
        if vm["MAE"] < best_mae:
            best_mae = vm["MAE"]
            best_sd = copy.deepcopy(model.state_dict())
            patience_ctr = 0
        else:
            patience_ctr += 1
        if patience_ctr >= patience:
            stopped = ep + 1
            print(f"  >> early stop @ {stopped}")
            break

    if best_sd is not None:
        model.load_state_dict(best_sd)
    test_m = evaluate(model, dl_te, device)
    print(f"  >> TEST  MAE={test_m['MAE']:.4f}  RMSE={test_m['RMSE']:.4f}  R2={test_m['R2']:.4f}")
    return {"label": label, "val_best_mae": best_mae, "test": test_m, "stopped_epoch": stopped}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max-tiles", type=int, default=50, help="Per block cap (same as marimo max tiles)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-filters", type=int, default=32)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--kernel-size", type=int, default=3)
    ap.add_argument("--loss-fn", default="mse", choices=["mse", "huber", "mae"])
    ap.add_argument("--scheduler", default="cosine", choices=["cosine", "step", "none"])
    ap.add_argument("--no-bin-weights", action="store_true")
    ap.add_argument("--mixed-precision", action="store_true")
    ap.add_argument("--gradient-clip", type=float, default=1.0)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=1)
    ap.add_argument("--fold-index", type=int, default=0)
    ap.add_argument("--gt-suffix", default="10m")
    ap.add_argument("--embed-year", type=int, default=2024, help="Test split = tiles with this AE year")
    args = ap.parse_args()

    device = _device()
    ae_bands = ["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"]
    n_ae = len(ae_bands)

    s2_dir = str(REPO / "data" / "s2_1km")
    s1_dir = str(REPO / "data" / "s1_1km")
    gt_dir = str(REPO / "data" / "gt_1km")
    ae_dir = str(REPO / "data" / "ae_embeddings_10px")

    variants = ["ae_s1_s2"]
    results = []

    for ae_unit_range, label in [
        (True, "AE → [0,1] (build_all_tiles default)"),
        (False, "Legacy: AE in [-2,2] only"),
    ]:
        print(f"\n{'='*70}\nBuilding tiles: {label}\n{'='*70}")
        all_tiles, _ = build_all_tiles(
            s2_dir=s2_dir,
            s1_dir=s1_dir,
            gt_dir=gt_dir,
            ae_dir=ae_dir,
            gt_suffix=args.gt_suffix,
            ae_bands=ae_bands,
            embed_year=args.embed_year,
            variants=variants,
            max_tiles_per_block=args.max_tiles,
            seed=args.seed,
            ae_unit_range=ae_unit_range,
        )

        test_year = args.embed_year
        test_tiles = [t for t in all_tiles if t["ae_year"] == test_year]
        trainval_tiles = [t for t in all_tiles if t["ae_year"] != test_year]
        train_tiles, val_tiles, split_desc = assign_train_val_split(
            trainval_tiles,
            seed=args.seed,
            n_folds=args.n_folds,
            fold_index=args.fold_index,
        )
        print(f"Split: {split_desc} | train={len(train_tiles)} val={len(val_tiles)} test={len(test_tiles)}")

        r = _train_one_run(
            label=label,
            train_tiles=train_tiles,
            val_tiles=val_tiles,
            test_tiles=test_tiles,
            n_ae=n_ae,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            seed=args.seed,
            base_filters=args.base_filters,
            depth=args.depth,
            kernel_size=args.kernel_size,
            loss_fn=args.loss_fn,
            use_bin_weights=not args.no_bin_weights,
            scheduler=args.scheduler,
            mixed_precision=args.mixed_precision,
            gradient_clip=args.gradient_clip,
            num_workers=args.num_workers,
            device=device,
        )
        results.append(r)

    print("\n" + "=" * 70)
    print("Summary (test MAE / RMSE / R²)")
    print("=" * 70)
    for r in results:
        t = r["test"]
        print(f"  {r['label']}: MAE={t['MAE']:.4f}  RMSE={t['RMSE']:.4f}  R2={t['R2']:.4f}")


if __name__ == "__main__":
    main()
