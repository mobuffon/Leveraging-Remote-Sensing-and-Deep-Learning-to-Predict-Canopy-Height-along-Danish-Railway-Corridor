"""Generate checkpoint extras: learning-curve PNG, prediction panel PNG, training CSV, rich CONFIG."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data_pipeline import ModalDataset


def save_learning_curves_png(
    history: dict[str, Any],
    variant: str,
    out_path: Path,
    *,
    max_epochs_cfg: int,
) -> None:
    epochs = np.arange(1, len(history["loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(epochs, history["loss"], label="train loss", color="tab:blue")
    vl = history.get("val_loss")
    if vl and any(np.isfinite(v) for v in vl):
        ax[0].plot(epochs, vl, label="val loss", color="tab:orange", ls="--")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("loss")
    ax[0].legend()
    ax[1].plot(epochs, history["val_MAE"], label="val MAE (m)", color="tab:orange")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("MAE (m)")
    ax[1].legend()
    stopped = int(history.get("stopped_epoch", max_epochs_cfg))
    if stopped < max_epochs_cfg:
        for a in ax:
            a.axvline(stopped, ls="--", color="grey", alpha=0.6)
        fig.text(0.5, 0.02, f"Early stop @ epoch {stopped}", ha="center", fontsize=9, color="grey")
    fig.suptitle(f"Learning curves — {variant}")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.18)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_prediction_panel_png(
    model: torch.nn.Module,
    variant: str,
    test_tiles: list[dict],
    cfg: dict[str, Any],
    device: torch.device,
    out_path: Path,
) -> None:
    if not test_tiles:
        fig, ax = plt.subplots(figsize=(7, 2.2))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "No test tiles — skipped (empty temporal test split).\n"
            "Weights in the checkpoint are still valid.",
            ha="center",
            va="center",
            fontsize=11,
        )
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    n_ae = len(cfg["ae_bands"])
    ds = ModalDataset(test_tiles, variant, n_ae=n_ae, augment=False)
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    x_batch, gt_batch = next(iter(dl))
    g0 = gt_batch[0, 0].numpy()
    model.eval()
    with torch.no_grad():
        pred_batch = model(x_batch.to(device))
        if pred_batch.shape != gt_batch.shape:
            pred_batch = F.interpolate(pred_batch, gt_batch.shape[-2:], mode="bilinear", align_corners=False)
    p0 = pred_batch[0, 0].cpu().numpy()
    tile = ds.tiles[0]
    s2_rgb = tile["s2"][[2, 1, 0]].astype(np.float32).transpose(1, 2, 0)
    rgb = np.zeros_like(s2_rgb)
    for c in range(3):
        band = s2_rgb[..., c]
        lo, hi = np.percentile(band, [2, 98])
        rgb[..., c] = np.clip((band - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    rgb = np.clip(rgb, 0.0, 1.0) ** 0.7
    ae_img = None
    ae_title = "AE (none)"
    if tile.get("ae") is not None:
        ae_img = tile["ae"].astype(np.float32).mean(axis=0)
        lo2, hi2 = np.percentile(ae_img, [2, 98])
        ae_img = np.clip((ae_img - lo2) / max(hi2 - lo2, 1e-6), 0.0, 1.0)
        ae_title = f"AE mean (y{tile.get('ae_year', '?')})"
    fig, ax = plt.subplots(1, 5, figsize=(22, 4))
    ax[0].imshow(g0, cmap="viridis")
    ax[0].set_title("GT height")
    ax[0].axis("off")
    ax[1].imshow(p0, cmap="viridis")
    ax[1].set_title(f"Pred ({variant})")
    ax[1].axis("off")
    ax[2].imshow(p0 - g0, cmap="RdBu_r", vmin=-10, vmax=10)
    ax[2].set_title("Error")
    ax[2].axis("off")
    ax[3].imshow(rgb)
    ax[3].set_title("S2 RGB")
    ax[3].axis("off")
    if ae_img is not None:
        ax[4].imshow(ae_img, cmap="magma")
    else:
        ax[4].text(0.5, 0.5, "N/A", ha="center", va="center")
    ax[4].set_title(ae_title)
    ax[4].axis("off")
    fig.suptitle(
        f"Block {tile['block']}  tile ({tile['tile_row']},{tile['tile_col']})",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_training_history_csv(history: dict[str, Any], out_path: Path) -> None:
    n = len(history["loss"])
    veg = history.get("val_MAE_veg")
    vl = history.get("val_loss")
    fieldnames = [
        "epoch",
        "train_loss",
        "lr",
        "val_MAE",
        "val_RMSE",
        "val_R2",
        "val_MAE_veg",
        "val_loss",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i in range(n):
            w.writerow(
                {
                    "epoch": i + 1,
                    "train_loss": history["loss"][i],
                    "lr": history["lr"][i],
                    "val_MAE": history["val_MAE"][i],
                    "val_RMSE": history["val_RMSE"][i],
                    "val_R2": history["val_R2"][i],
                    "val_MAE_veg": (
                        float(veg[i])
                        if veg is not None and i < len(veg) and veg[i] is not None
                        else ""
                    ),
                    "val_loss": (
                        float(vl[i])
                        if vl is not None and i < len(vl) and np.isfinite(vl[i])
                        else ""
                    ),
                }
            )


def build_variant_config_markdown(
    variant: str,
    cfg: dict[str, Any],
    device: torch.device,
    test_metrics: dict[str, float],
    history: dict[str, Any],
    *,
    in_channels: int,
    n_train_tiles: int,
    n_val_tiles: int,
    n_test_tiles: int,
    architecture_name: str = "LightUNet",
    checkpoint_filename: str = "light_unet.pt",
    val_selection: str = "mae",
) -> str:
    stopped = int(history.get("stopped_epoch", cfg["epochs"]))
    vl_hist = history.get("val_loss") or []
    if (
        val_selection == "loss"
        and vl_hist
        and any(np.isfinite(v) for v in vl_hist)
    ):
        arr = np.array(vl_hist, dtype=float)
        fin = np.isfinite(arr)
        idx = int(np.nanargmin(np.where(fin, arr, np.inf)))
        best_val_loss = float(arr[idx])
        best_val_ep_loss = idx + 1
        mae_at = (
            float(history["val_MAE"][idx])
            if history.get("val_MAE") and idx < len(history["val_MAE"])
            else float("nan")
        )
        val_best_lines = [
            f"- **Early-stop metric:** validation **loss** (masked; training objective)",
            f"- **Best val loss:** {best_val_loss:.4f} (epoch {best_val_ep_loss})",
            f"- **Val MAE at that epoch:** {mae_at:.4f} m",
        ]
    else:
        best_val_mae = min(history["val_MAE"]) if history.get("val_MAE") else float("nan")
        best_val_ep = (
            int(np.argmin(history["val_MAE"])) + 1 if history.get("val_MAE") else 0
        )
        val_best_lines = [
            f"- **Best val MAE:** {best_val_mae:.4f} m (epoch {best_val_ep})",
        ]
    lines = [
        f"# Checkpoint: `{variant}`",
        "",
        "## Run configuration",
        "",
        f"- **Variants in this run:** {', '.join(repr(v) for v in cfg['variants'])}",
        f"- **This variant:** `{variant}` · **in_channels:** {in_channels}",
        f"- **epochs (max):** {cfg['epochs']} · **early-stop patience:** {cfg['patience']} · **epochs trained:** {len(history['loss'])}",
        f"- **early stop:** epoch {stopped}" + (" (hit patience)" if stopped < cfg["epochs"] else " (ran full schedule)"),
        f"- **batch_size:** {cfg['batch_size']} · **lr:** {cfg['lr']} · **weight_decay:** {cfg['weight_decay']}",
        f"- **loss:** {cfg['loss_fn']} · **bin-weighted loss:** {cfg['use_bin_weights']}",
        (
            f"- **aux losses:** gradient={cfg.get('use_gradient_loss', False)}"
            f" (λ={cfg.get('grad_lambda', 0.0)})"
            f" · bias={cfg.get('use_bias_penalty', False)}"
            f" (λ={cfg.get('bias_lambda', 0.0)})"
        ),
        (
            "- **LR schedule:** "
            + cfg['scheduler']
            + (
                f" · min_lr={cfg.get('scheduler_min_lr_frac', 0.01)}×lr"
                if cfg['scheduler'] in ('cosine', 'cosine_warmup', 'plateau')
                else ""
            )
            + (
                f" · warmup={cfg.get('lr_warmup_frac', 0.1)}"
                if cfg['scheduler'] == 'cosine_warmup'
                else ""
            )
            + (
                f" · step {cfg.get('scheduler_step_size', 15)} ep, γ={cfg.get('scheduler_step_gamma', 0.5)}"
                if cfg['scheduler'] == 'step'
                else ""
            )
            + (
                f" · exp γ={cfg.get('scheduler_exp_gamma', 0.95)}"
                if cfg['scheduler'] == 'exponential'
                else ""
            )
            + (
                f" · plateau patience={cfg.get('scheduler_plateau_patience', 3)}, "
                f"factor={cfg.get('scheduler_plateau_factor', 0.5)}"
                if cfg['scheduler'] == 'plateau'
                else ""
            )
        ),
        f"- **augmentation:** {cfg['use_augmentation']}",
        (
            f"- **model:** {architecture_name} · **base_filters:** {cfg['base_filters']} · "
            f"**depth:** {cfg['depth']} · **dropout:** {cfg.get('dropout', 0.0)} · **device:** `{device}`"
        ),
        f"- **embed_year / prediction_year:** {cfg['embed_year']} / {cfg['prediction_year']}",
        f"- **GT resolution:** `_{cfg['gt_suffix']}` · **{cfg['gt_grid_size']}×{cfg['gt_grid_size']}** px per 1 km tile",
        (
            "- **S1 inventory:** multi-day · **stacked d1–d4** (8 ch: `vv_d*` / `vh_d*` per date)"
            if cfg.get("s1_use_multiday")
            else "- **S1 inventory:** single-day (`vv` / `vh`)"
        ),
        f"- **Validation:** "
        + (
            f"**{cfg['n_folds']}-fold** block CV, **fold {cfg['fold_index'] + 1}** (index {cfg['fold_index']})"
            if cfg.get("n_folds", 1) > 1
            else "random holdout (~15% of train+val tiles)"
        ),
        "",
        "## Data split (tile counts)",
        "",
        f"- **Train:** {n_train_tiles:,} · **Val:** {n_val_tiles:,} · **Test:** {n_test_tiles:,}",
        "",
        "## Validation (best epoch)",
        "",
        *val_best_lines,
        "",
        "## Test set (final weights)",
        "",
        f"- **MAE:** {test_metrics['MAE']:.4f} m",
        f"- **RMSE:** {test_metrics['RMSE']:.4f} m",
        f"- **R²:** {test_metrics['R2']:.4f}",
        f"- **MAE_veg (≥2 m):** {test_metrics['MAE_veg']:.4f} m",
        f"- **ME (bias):** {test_metrics['ME']:+.4f} m",
        "",
        "## Saved files (this folder)",
        "",
        f"- `{checkpoint_filename}` — weights + metadata",
        "- `CONFIG.md` — this file",
        "- `training_history.csv` — per-epoch train loss, lr, val metrics",
        "- `learning_curves.png` — same plots as the notebook learning-curve section",
        "- `prediction_panel.png` — same 5-panel figure as the notebook prediction section",
        "",
    ]
    return "\n".join(lines)


def write_run_summary_markdown(
    run_dir: Path,
    cfg: dict[str, Any],
    device: torch.device,
    results: dict[str, dict[str, float]],
    *,
    n_train: int,
    n_val: int,
    n_test: int,
) -> None:
    rows = "\n".join(
        f"| `{v}` | {m['MAE']:.3f} | {m['RMSE']:.3f} | {m['R2']:.4f} | {m['MAE_veg']:.3f} |"
        for v, m in sorted(results.items())
    )
    best = min(results, key=lambda v: results[v]["MAE"])
    text = "\n".join(
        [
            "# Run summary",
            "",
            "Compare all variants saved in subfolders of this run.",
            "",
            "## Global settings",
            "",
            f"- **device:** `{device}`",
            f"- **GT:** `_{cfg['gt_suffix']}` ({cfg['gt_grid_size']}²) · **loss:** {cfg['loss_fn']} · **bin weights:** {cfg['use_bin_weights']}",
            f"- **Validation:** "
            + (
                f"{cfg['n_folds']}-fold CV · **fold {cfg['fold_index'] + 1}**"
                if cfg.get("n_folds", 1) > 1
                else "random holdout"
            ),
            f"- **tiles:** train {n_train:,} · val {n_val:,} · test {n_test:,}",
            "",
            "## Test metrics by variant",
            "",
            "| Variant | MAE (m) | RMSE (m) | R² | MAE_veg |",
            "|---------|--------:|---------:|------:|--------:|",
            rows,
            "",
            f"**Best (lowest test MAE):** `{best}`",
            "",
        ]
    )
    (run_dir / "RUN_SUMMARY.md").write_text(text, encoding="utf-8")
