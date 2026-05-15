#!/usr/bin/env python3
"""Train SwinMultiModalCanopyModel on 5 m GT data (1-km parquet pipeline).

S2 branch : 9 Satlas bands (drops nir08 at index 7 of S2_KEEP_BANDS).
Aux branch: AE 10 ch + S1 2 ch = 12 ch.
Input tensor order: [S2(9) | AE(10) | S1(2)] = 21 channels.
GT grid   : 200×200 per 1-km tile (5 m resolution).

The Swin encoder requires spatial dims divisible by 7×4=28.  200 is not
divisible by 28 (closest are 196, 224) so each tile is padded to 224×224 with
reflect-padding before the forward pass and the output is cropped back to the
GT size (200×200) afterwards.

Saves to data/models/swin_multimodal_ae_s1_5m/:
  best.pt                — model_state_dict + config + history + metrics
  config.json            — plain JSON of all run settings
  CONFIG.md              — human-readable run card
  training_history.csv   — per-epoch metrics
  learning_curves.png    — loss / val MAE curves
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "models"))

import satlaspretrain_models as spm  # noqa: E402

from canopy_height_modal_compare.data_pipeline import (  # noqa: E402
    S2_KEEP_BANDS,
    assign_train_val_split,
    build_all_tiles,
    lr_scheduler_step,
    make_lr_scheduler,
)
from canopy_height_modal_compare.swin_multimodal import (  # noqa: E402
    SwinMultiModalCanopyModel,
    SwinMultiModalConfig,
    swin_multimodal_summary,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
GT_SUFFIX = "5m"
EMBED_YEAR = 2024
SEED = 42
MAX_TILES_PER_BLOCK = 0      # 0 = no cap, use all tiles
N_FOLDS = 0                  # random tile split
EPOCHS = 40
PATIENCE = 5
BATCH_SIZE = 2
LR = 1e-3
WEIGHT_DECAY = 1e-4
SCHEDULER = "cosine"
GRADIENT_CLIP = 1.0
NUM_WORKERS = 0

DATA_ROOT = REPO_ROOT / "data"
S2_DIR = str(DATA_ROOT / "s2_1km")
S1_DIR = str(DATA_ROOT / "s1_1km")
GT_DIR = str(DATA_ROOT / "gt_1km")
AE_DIR = str(DATA_ROOT / "ae_embeddings_10px")
OUT_DIR = DATA_ROOT / "models" / "swin_multimodal_ae_s1_5m"

# Satlas uses 9 S2 bands (no nir08); drop index 7 from S2_KEEP_BANDS
SATLAS_S2_IDX = [i for i, b in enumerate(S2_KEEP_BANDS) if b != "nir08"]
N_S2 = len(SATLAS_S2_IDX)   # 9
N_AE = 10
N_S1 = 2
N_AUX = N_AE + N_S1          # 12
N_IN = N_S2 + N_AUX           # 21

# Swin-B requires H, W divisible by 7*4=28; pad 200→224 then crop output
SWIN_PAD_SIZE = 224


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SwinMultiModal5mDataset(Dataset):
    """Yields (x, gt) from pre-built 5 m tiles.

    x : float32 (21, H, W)  [S2(9 Satlas) | AE(10) | S1(2)]
    gt: float32 (1,  H, W)
    """

    def __init__(self, tiles: list[dict]) -> None:
        self.tiles = tiles

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, idx: int):
        t = self.tiles[idx]
        s2 = t["s2"].astype(np.float32)
        ae = t["ae"].astype(np.float32)
        s1 = t["s1"].astype(np.float32)
        s2_satlas = s2[SATLAS_S2_IDX]
        x = np.concatenate([s2_satlas, ae, s1], axis=0)
        gt = t["gt"].astype(np.float32)[None, :, :]
        return torch.from_numpy(x), torch.from_numpy(gt)


# ---------------------------------------------------------------------------
# Forward with padding / crop
# ---------------------------------------------------------------------------

def pad_to(x: torch.Tensor, target: int) -> tuple[torch.Tensor, int, int]:
    h, w = x.shape[-2], x.shape[-1]
    pad_h = max(0, target - h)
    pad_w = max(0, target - w)
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x, h, w


def forward_with_pad(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    xp, h, w = pad_to(x, SWIN_PAD_SIZE)
    out = model(xp)
    return out[..., :h, :w]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_loop(
    model: nn.Module,
    dl: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    preds, gts = [], []
    for x, gt in dl:
        p = forward_with_pad(model, x.to(device))
        if p.shape != gt.shape:
            p = F.interpolate(p, gt.shape[-2:], mode="bilinear", align_corners=False)
        preds.append(p.cpu().numpy().ravel())
        gts.append(gt.numpy().ravel())
    if not preds:
        nan = float("nan")
        return {k: nan for k in ("MAE", "RMSE", "ME", "R2", "MAE_veg", "MAE_gt1.5", "MAE_gt2")}
    pf = np.concatenate(preds)
    gf = np.concatenate(gts)
    m = gf >= 0
    p, g = pf[m], gf[m]
    err = p - g
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    me = float(np.mean(err))
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((g - g.mean()) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    veg2 = g >= 2.0
    mae_veg = float(np.mean(np.abs(err[veg2]))) if veg2.any() else float("nan")
    gt15 = g > 1.5
    mae_gt15 = float(np.mean(np.abs(err[gt15]))) if gt15.any() else float("nan")
    gt2 = g > 2.0
    mae_gt2 = float(np.mean(np.abs(err[gt2]))) if gt2.any() else float("nan")
    return {
        "MAE": mae, "RMSE": rmse, "ME": me, "R2": r2,
        "MAE_veg": mae_veg, "MAE_gt1.5": mae_gt15, "MAE_gt2": mae_gt2,
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_epoch(
    model: nn.Module,
    dl: DataLoader,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp: bool,
) -> float:
    model.train()
    model.swin.eval()
    criterion = nn.L1Loss()
    losses: list[float] = []
    for x, gt in dl:
        x, gt = x.to(device), gt.to(device)
        with torch.amp.autocast(device.type, enabled=amp):
            pred = forward_with_pad(model, x)
            if pred.shape != gt.shape:
                pred = F.interpolate(pred, gt.shape[-2:], mode="bilinear", align_corners=False)
            loss = criterion(pred, gt)
        opt.zero_grad()
        if amp:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
            opt.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("nan")


# ---------------------------------------------------------------------------
# Checkpoint saving
# ---------------------------------------------------------------------------

def save_checkpoint(
    out_dir: Path,
    model: nn.Module,
    run_cfg: dict,
    history: dict,
    test_metrics: dict,
    n_train: int,
    n_val: int,
    n_test: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # best.pt
    torch.save(
        {
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "config": run_cfg,
            "history": history,
            "metrics": test_metrics,
            "gt_resolution": GT_SUFFIX,
            "gt_tile_px": 200,
            "s2_tile_px": 100,
            "architecture": "SwinMultiModalCanopyModel",
        },
        out_dir / "best.pt",
    )

    # config.json
    (out_dir / "config.json").write_text(
        json.dumps(run_cfg, indent=2, default=str), encoding="utf-8"
    )

    # training_history.csv
    ep_keys = ["loss", "val_MAE", "val_RMSE", "val_ME", "val_R2",
               "val_MAE_veg", "val_MAE_gt1.5", "val_MAE_gt2", "lr"]
    n_ep = len(history["loss"])
    with (out_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoch"] + ep_keys)
        w.writeheader()
        for i in range(n_ep):
            w.writerow({"epoch": i + 1, **{k: history[k][i] for k in ep_keys}})

    # learning_curves.png
    epochs = np.arange(1, n_ep + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(epochs, history["loss"], color="tab:blue", label="train loss")
    ax[0].set(xlabel="epoch", ylabel="L1 loss")
    ax[0].legend()
    ax[1].plot(epochs, history["val_MAE"], color="tab:orange", label="val MAE")
    ax[1].set(xlabel="epoch", ylabel="MAE (m)")
    ax[1].legend()
    stopped = int(history.get("stopped_epoch", EPOCHS))
    if stopped < EPOCHS:
        for a in ax:
            a.axvline(stopped, ls="--", color="grey", alpha=0.6)
        fig.text(0.5, 0.02, f"Early stop @ epoch {stopped}", ha="center", fontsize=9, color="grey")
    fig.suptitle("SwinMultiModal ae_s1 — 5 m")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.18)
    fig.savefig(out_dir / "learning_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # CONFIG.md
    best_val_ep = int(np.argmin(history["val_MAE"])) + 1
    best_val_mae = min(history["val_MAE"])
    stopped_ep = history.get("stopped_epoch", n_ep)
    md_lines = [
        "# Checkpoint: `swin_multimodal_ae_s1_5m`",
        "",
        "## Architecture",
        "",
        "- **Model:** SwinMultiModalCanopyModel",
        "- **S2 branch (frozen):** Satlas `Sentinel2_SwinB_SI_MS`, 9 bands (no nir08)",
        "- **Aux branch (trainable):** AE 10 ch + S1 2 ch = 12 ch",
        "- **Input channels:** 21  [S2(9) | AE(10) | S1(2)]",
        "- **GT resolution:** `_5m` · 200×200 px per 1 km tile",
        "- **Pad strategy:** reflect-pad 200→224 for Swin window alignment, crop output",
        "",
        "## Run configuration",
        "",
        f"- **epochs (max):** {EPOCHS} · **early-stop patience:** {PATIENCE} · **epochs trained:** {n_ep}",
        f"- **early stop:** epoch {stopped_ep}" + (" (hit patience)" if stopped_ep < EPOCHS else " (ran full schedule)"),
        f"- **batch_size:** {run_cfg['batch_size']} · **lr:** {run_cfg['lr']} · **weight_decay:** {run_cfg['weight_decay']}",
        f"- **loss:** L1 · **scheduler:** {run_cfg['scheduler']}",
        f"- **device:** `{run_cfg['device']}`",
        "",
        "## Data split",
        "",
        f"- **Train:** {n_train:,} · **Val:** {n_val:,} · **Test:** {n_test:,}",
        "",
        "## Validation (best epoch)",
        "",
        f"- **Best val MAE:** {best_val_mae:.4f} m (epoch {best_val_ep})",
        "",
        "## Test set metrics",
        "",
        f"- **MAE:** {test_metrics['MAE']:.4f} m",
        f"- **RMSE:** {test_metrics['RMSE']:.4f} m",
        f"- **ME (bias):** {test_metrics['ME']:+.4f} m",
        f"- **R²:** {test_metrics['R2']:.4f}",
        f"- **MAE veg (≥2 m):** {test_metrics['MAE_veg']:.4f} m",
        f"- **MAE GT >1.5 m:** {test_metrics['MAE_gt1.5']:.4f} m",
        f"- **MAE GT >2 m:** {test_metrics['MAE_gt2']:.4f} m",
        "",
        "## Saved files",
        "",
        "- `best.pt` — weights + metadata",
        "- `config.json` — run settings",
        "- `CONFIG.md` — this file",
        "- `training_history.csv` — per-epoch metrics",
        "- `learning_curves.png` — loss / val MAE curves",
        "",
    ]
    (out_dir / "CONFIG.md").write_text("\n".join(md_lines), encoding="utf-8")

    print(f"\nCheckpoint saved to {out_dir}/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== SwinMultiModal 5 m run ===\n")

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )
    amp = device.type == "cuda"
    print(f"device: {device}  amp: {amp}")

    # ------------------------------------------------------------------
    # Load tiles
    # ------------------------------------------------------------------
    ae_npz = next(Path(AE_DIR).glob("AEEmb_*_patch10.npz"), None)
    if ae_npz is None:
        print("ERROR: no AEEmb NPZ files found in", AE_DIR)
        sys.exit(1)
    _z = np.load(ae_npz)
    ae_bands = [str(b) for b in _z["embed_bands"]] if "embed_bands" in _z else [str(i) for i in range(N_AE)]
    print(f"AE bands ({len(ae_bands)}): {ae_bands}")
    assert len(ae_bands) == N_AE, f"Expected {N_AE} AE bands, got {len(ae_bands)}"

    print(f"\nBuilding tiles (gt_suffix={GT_SUFFIX!r}, max_per_block={MAX_TILES_PER_BLOCK or 'all'}) …")
    all_tiles, _ = build_all_tiles(
        s2_dir=S2_DIR, s1_dir=S1_DIR, gt_dir=GT_DIR, ae_dir=AE_DIR,
        gt_suffix=GT_SUFFIX, ae_bands=ae_bands,
        embed_year=EMBED_YEAR, variants=["ae_s1_s2"],
        max_tiles_per_block=MAX_TILES_PER_BLOCK, seed=SEED,
        ae_unit_range=True,
    )
    if not all_tiles:
        print("ERROR: no tiles found. Check data paths.")
        sys.exit(1)

    t0 = all_tiles[0]
    assert t0["ae"] is not None, "AE array is None; check ae_dir and variants"
    print(f"Sample tile: gt_grid={t0['gt_grid']}, s2={t0['s2'].shape}, ae={t0['ae'].shape}, s1={t0['s1'].shape}, gt={t0['gt'].shape}")

    # ------------------------------------------------------------------
    # Split  (15 % blocks as test, rest random-tile train/val)
    # ------------------------------------------------------------------
    blocks = sorted({t["block"] for t in all_tiles}, key=lambda b: tuple(int(x) for x in b.split("_")))
    rng = np.random.default_rng(SEED)
    rng.shuffle(blocks)
    n_test_blocks = max(1, int(0.15 * len(blocks)))
    trainval_blocks = set(blocks[:-n_test_blocks])
    test_blocks = set(blocks[-n_test_blocks:])

    trainval_tiles = [t for t in all_tiles if t["block"] in trainval_blocks]
    test_tiles     = [t for t in all_tiles if t["block"] in test_blocks]

    train_tiles, val_tiles, split_desc = assign_train_val_split(
        trainval_tiles, seed=SEED, n_folds=N_FOLDS, fold_index=0
    )
    print(f"\n{split_desc}")
    print(f"Test tiles: {len(test_tiles)} (from {len(test_blocks)} blocks)")

    # ------------------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------------------
    ds_tr = SwinMultiModal5mDataset(train_tiles)
    ds_va = SwinMultiModal5mDataset(val_tiles)
    ds_te = SwinMultiModal5mDataset(test_tiles)

    xb, yb = ds_tr[0]
    print(f"\nSample: x {tuple(xb.shape)}  y {tuple(yb.shape)}")

    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True,
                       drop_last=len(ds_tr) >= BATCH_SIZE, num_workers=NUM_WORKERS)
    dl_va = DataLoader(ds_va, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    dl_te = DataLoader(ds_te, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    print("\nLoading frozen Swin-B encoder …")
    enc = spm.Weights().get_pretrained_model("Sentinel2_SwinB_SI_MS", device="cpu")
    for p in enc.parameters():
        p.requires_grad = False
    enc.eval()

    dummy = torch.randn(1, N_S2, SWIN_PAD_SIZE, SWIN_PAD_SIZE)
    with torch.no_grad():
        feats = enc(dummy)
    print("Encoder dummy:", [tuple(f.shape) for f in feats])

    cfg = SwinMultiModalConfig(n_s2=N_S2, n_aux=N_AUX)
    model = SwinMultiModalCanopyModel(enc, cfg).to(device)
    print("\n" + swin_multimodal_summary(model))

    xd = torch.randn(1, N_IN, 200, 200)
    with torch.no_grad():
        yd = forward_with_pad(model.cpu(), xd)
    print(f"Full model dummy: (1,{N_IN},200,200) → {tuple(yd.shape)}")
    model = model.to(device)

    # ------------------------------------------------------------------
    # Optimiser & scheduler
    # ------------------------------------------------------------------
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
    sch = make_lr_scheduler(
        opt,
        {"scheduler": SCHEDULER, "epochs": EPOCHS, "lr": LR, "scheduler_min_lr_frac": 0.01},
    )
    scaler = torch.amp.GradScaler(enabled=amp)

    run_cfg = dict(
        gt_suffix=GT_SUFFIX, embed_year=EMBED_YEAR, seed=SEED,
        max_tiles_per_block=MAX_TILES_PER_BLOCK, n_folds=N_FOLDS,
        epochs=EPOCHS, patience=PATIENCE, batch_size=BATCH_SIZE,
        lr=LR, weight_decay=WEIGHT_DECAY, scheduler=SCHEDULER,
        gradient_clip=GRADIENT_CLIP, num_workers=NUM_WORKERS,
        n_s2=N_S2, n_ae=N_AE, n_s1=N_S1, n_aux=N_AUX, n_in=N_IN,
        ae_bands=ae_bands, swin_pad_size=SWIN_PAD_SIZE,
        device=str(device), amp=amp,
    )

    # ------------------------------------------------------------------
    # Training with early stopping
    # ------------------------------------------------------------------
    print(f"\n--- training up to {EPOCHS} epochs (early-stop patience={PATIENCE}) ---\n")

    history: dict = {
        "loss": [], "val_MAE": [], "val_RMSE": [], "val_ME": [], "val_R2": [],
        "val_MAE_veg": [], "val_MAE_gt1.5": [], "val_MAE_gt2": [], "lr": [],
    }
    best_val_mae = float("inf")
    best_state: dict | None = None
    no_improve = 0
    stopped_epoch = EPOCHS

    for ep in range(EPOCHS):
        t_start = time.time()
        current_lr = opt.param_groups[0]["lr"]
        train_loss = train_epoch(model, dl_tr, opt, scaler, device, amp)
        vm = eval_loop(model, dl_va, device)
        lr_scheduler_step(sch, val_mae=vm["MAE"])

        history["loss"].append(train_loss)
        history["val_MAE"].append(vm["MAE"])
        history["val_RMSE"].append(vm["RMSE"])
        history["val_ME"].append(vm["ME"])
        history["val_R2"].append(vm["R2"])
        history["val_MAE_veg"].append(vm["MAE_veg"])
        history["val_MAE_gt1.5"].append(vm["MAE_gt1.5"])
        history["val_MAE_gt2"].append(vm["MAE_gt2"])
        history["lr"].append(current_lr)

        improved = vm["MAE"] < best_val_mae
        if improved:
            best_val_mae = vm["MAE"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        print(
            f"ep {ep + 1}/{EPOCHS}  loss={train_loss:.4f}  "
            f"val MAE={vm['MAE']:.4f}  RMSE={vm['RMSE']:.4f}  R²={vm['R2']:.4f}  "
            f"MAE>1.5={vm['MAE_gt1.5']:.4f}  MAE>2={vm['MAE_gt2']:.4f}  "
            f"{'*' if improved else f'no-imp {no_improve}/{PATIENCE}'}  "
            f"{time.time() - t_start:.1f}s"
        )

        if no_improve >= PATIENCE:
            stopped_epoch = ep + 1
            history["stopped_epoch"] = stopped_epoch
            print(f"\nEarly stop at epoch {stopped_epoch}.")
            break
    else:
        history["stopped_epoch"] = EPOCHS

    # ------------------------------------------------------------------
    # Test
    # ------------------------------------------------------------------
    if best_state is not None:
        model.load_state_dict(best_state)
        model = model.to(device)

    tm = eval_loop(model, dl_te, device)
    print(
        f"\n=== TEST ===  MAE={tm['MAE']:.4f}  RMSE={tm['RMSE']:.4f}  "
        f"ME={tm['ME']:+.4f}  R²={tm['R2']:.4f}  "
        f"MAE_veg={tm['MAE_veg']:.4f}  MAE>1.5={tm['MAE_gt1.5']:.4f}  MAE>2={tm['MAE_gt2']:.4f}"
    )

    # ------------------------------------------------------------------
    # Save checkpoint
    # ------------------------------------------------------------------
    save_checkpoint(
        OUT_DIR, model, run_cfg, history, tm,
        n_train=len(train_tiles), n_val=len(val_tiles), n_test=len(test_tiles),
    )
    print("\n=== done ===")


if __name__ == "__main__":
    main()
