"""
Run the Lang et al. (2023) Global Canopy Height Model (GCHM) on local 224×224 S2 + CHM.

**S2 sources** (``--s2-input``):
  * ``mosaic`` (default): ``data/s2_mosaic/S2_mosaic_<block>.parquet`` (12 S2 bands), paired
    to ``data/gt_height_<res>/CHM_*_{res}_224.tif`` using the same window key as
    ``S2_mosaic`` / ``gt_mosaic`` in ``DATA_LAYOUT_REFERENCE.md`` (§1 + mosaic pairing).
  * ``npz``: ``data/s2_patches_224_ml/*_S2_12bands_224.npz`` (legacy SatMAE export).

Saves predictions, uncertainty GeoTIFFs, figures, and ``run_summary.json`` under
``outputs/lang2023_gchm/`` by default.

Prerequisites:
  - ``global-canopy-height-model`` at repo root (cloned automatically if missing).
  - Weights in ``data/lang2023_gchm/trained_models/`` (downloaded on first run).

``conda run -n canopy-height python models/run_lang2023_gchm.py`` from the repo root.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from pyproj import Transformer
from torch.hub import download_url_to_file
from tqdm.auto import tqdm

# Repo layout: models/run_lang2023_gchm.py -> parent is models/, parent.parent is root
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "lang2023_gchm"
GCHM_REPO = REPO_ROOT / "global-canopy-height-model"
WEIGHTS_URL = (
    "https://github.com/langnico/global-canopy-height-model/releases/download/"
    "v1.0-trained-model-weights/trained_models_GLOBAL_GEDI_2019_2020.zip"
)
TRAINED_MODELS_DIR = REPO_ROOT / "data" / "lang2023_gchm" / "trained_models"
WEIGHTS_PARENT = TRAINED_MODELS_DIR / "GLOBAL_GEDI_2019_2020"
WEIGHTS_ZIP = TRAINED_MODELS_DIR / "trained_models_GLOBAL_GEDI_2019_2020.zip"
NUM_ENSEMBLE_MODELS = 5
FINETUNE = "FT_Lm_SRCB"

# 12 S2 L2A channels as stored in ``data/s2_mosaic/S2_mosaic_<block>.parquet`` (GCHM input width).
LANG_S2_COLS = [
    "coastal", "blue", "green", "red", "rededge1", "rededge2", "rededge3",
    "nir", "nir08", "nir09", "swir16", "swir22",
]


@dataclass
class LangTileSpec:
    """One 224×224 evaluation tile: CHM GeoTIFF + S2 (NPZ *or* mosaic parquet row)."""

    gt_path: Path
    prefix: str
    s2_npz: Path | None = None
    s2_mosaic_parquet: Path | None = None
    mosaic_source_key: str | None = None


def pick_device(preferred: str | None) -> torch.device:
    if preferred in ("mps", "cuda", "cpu"):
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ensure_gchm_repo() -> None:
    if GCHM_REPO.is_dir() and (GCHM_REPO / "gchm").is_dir():
        return
    print(f"Cloning {GCHM_REPO.name} into {GCHM_REPO} ...")
    subprocess.run(
        [
            "git",
            "clone",
            "https://github.com/langnico/global-canopy-height-model.git",
            str(GCHM_REPO),
        ],
        check=True,
    )


def download_weights(num_models: int) -> None:
    if WEIGHTS_PARENT.is_dir() and all(
        (WEIGHTS_PARENT / f"model_{i}" / FINETUNE / "checkpoint.pt").is_file()
        for i in range(num_models)
    ):
        return
    TRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading pretrained model weights (~600 MB) ...")
    download_url_to_file(url=WEIGHTS_URL, dst=str(WEIGHTS_ZIP))
    print("Unzipping ...")
    with zipfile.ZipFile(WEIGHTS_ZIP, "r") as z:
        z.extractall(TRAINED_MODELS_DIR)
    WEIGHTS_ZIP.unlink(missing_ok=True)
    for i in range(num_models):
        ckpt = WEIGHTS_PARENT / f"model_{i}" / FINETUNE / "checkpoint.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing checkpoint after download: {ckpt}")
    print("Weights ready.")


def load_ensemble(
    device: torch.device, num_models: int
) -> tuple[list[torch.nn.Module], list[dict[str, np.ndarray]]]:
    if str(GCHM_REPO) not in sys.path:
        sys.path.insert(0, str(GCHM_REPO))

    from gchm.models.xception_sentinel2 import XceptionS2

    models: list[torch.nn.Module] = []
    norm_stats: list[dict[str, np.ndarray]] = []
    for i in range(num_models):
        model_dir = WEIGHTS_PARENT / f"model_{i}" / FINETUNE
        model = XceptionS2(
            in_channels=15,
            out_channels=1,
            num_sepconv_blocks=8,
            num_sepconv_filters=256,
            returns="variances_exp",
            long_skip=True,
        )
        ckpt_path = model_dir / "checkpoint.pt"
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device)
        if device.type == "mps":
            model = model.to(dtype=torch.float32)
        model.eval()
        stats: dict[str, np.ndarray] = {}
        for name in [
            "train_input_mean",
            "train_input_std",
            "train_target_mean",
            "train_target_std",
        ]:
            fpath = model_dir / f"{name}.npy"
            if fpath.is_file():
                stats[name] = np.load(fpath)
            else:
                stats[name] = np.array(0.0 if "mean" in name else 1.0)
        models.append(model)
        norm_stats.append(stats)
        print(f"  Loaded model_{i}/{FINETUNE}")
    return models, norm_stats


transformer_utm_to_wgs84 = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)


def get_latlon_from_geotiff(gt_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with rasterio.open(gt_path) as src:
        transform = src.transform
        h, w = src.height, src.width
    x_tl = transform.c
    y_tl = transform.f
    x_br = x_tl + w * transform.a
    y_br = y_tl + h * transform.e
    lon_tl, lat_tl = transformer_utm_to_wgs84.transform(x_tl, y_tl)
    lon_br, lat_br = transformer_utm_to_wgs84.transform(x_br, y_br)
    lat_col = np.linspace(lat_tl, lat_br, 224, dtype=np.float32)
    lon_row = np.linspace(lon_tl, lon_br, 224, dtype=np.float32)
    lat_grid = np.repeat(lat_col[:, None], 224, axis=1)
    lon_grid = np.repeat(lon_row[None, :], 224, axis=0)
    return lat_grid, lon_grid


def encode_latlon(lat_grid: np.ndarray, lon_grid: np.ndarray) -> np.ndarray:
    lon_sin = np.sin(2 * np.pi * lon_grid / 360.0)
    lon_cos = np.cos(2 * np.pi * lon_grid / 360.0)
    return np.stack([lat_grid, lon_sin, lon_cos], axis=0).astype(np.float32)


def extract_base_prefix(filename: str) -> str:
    name = Path(filename).stem
    for suffix in ["_S2_12bands_224", "_10m_224", "_5m_448", "_2_5m_896"]:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def chm_block_id_from_prefix(prefix: str) -> str | None:
    """Parse ``612_68`` from ``CHM_612_68_...`` (224-window or 1 km naming)."""
    if not prefix.startswith("CHM_"):
        return None
    m = re.match(r"^CHM_(\d+_\d+)", prefix)
    return m.group(1) if m else None


def v2_test_block_ids() -> set[str]:
    """Blocks that appear in the v2 **temporal test** set (``ae_year == embed_year``).

    Same inventory as ``train_unet.py`` / ``eval_v2_stage_metrics.py`` (1 km parquets
    + AE at ``embed_year`` = 2024 in :class:`V2UNetConfig`).
    """
    v2_path = REPO_ROOT / "models" / "v2_clean_retrain"
    if str(v2_path.parent) not in sys.path:
        sys.path.insert(0, str(v2_path.parent))
    from v2_clean_retrain.v2_config import AE_BANDS, AE_DIR, GT_DIR, S1_DIR, S2_DIR, V2UNetConfig
    from canopy_height_modal_compare.data_pipeline import build_all_tiles

    cfg = V2UNetConfig()
    all_tiles, _ = build_all_tiles(
        s2_dir=str(S2_DIR),
        s1_dir=str(S1_DIR),
        gt_dir=str(GT_DIR),
        ae_dir=str(AE_DIR),
        gt_suffix="10m",
        ae_bands=list(AE_BANDS),
        embed_year=int(cfg.embed_year),
        variants=["ae_s1"],
        max_tiles_per_block=0,
        seed=int(cfg.seed),
        ae_unit_range=bool(cfg.ae_unit_range),
        s1_use_multiday=False,
        verbose=False,
    )
    y = int(cfg.embed_year)
    return {str(t["block"]) for t in all_tiles if t.get("ae_year") == y}


def build_paired_dataset_npz(s2_dir: Path, gt_dir: Path) -> list[LangTileSpec]:
    gt_by_prefix = {extract_base_prefix(f.name): f for f in sorted(gt_dir.glob("*.tif"))}
    out: list[LangTileSpec] = []
    unmatched: list[str] = []
    for s2_f in sorted(s2_dir.glob("*.npz")):
        prefix = extract_base_prefix(s2_f.name)
        if prefix in gt_by_prefix:
            out.append(
                LangTileSpec(
                    gt_path=gt_by_prefix[prefix],
                    prefix=prefix,
                    s2_npz=s2_f,
                )
            )
        else:
            unmatched.append(s2_f.name)
    print(f"Paired (NPZ S2 + GT tif): {len(out)} tiles")
    if unmatched:
        print(f"Unmatched S2 files (no GT): {len(unmatched)}")
    return out


def build_paired_dataset_mosaic(s2_mosaic_dir: Path, gt_dir: Path) -> list[LangTileSpec]:
    """Pair each ``gt_height_*`` 224 tif to the matching row in ``S2_mosaic_<block>.parquet``."""
    out: list[LangTileSpec] = []
    for gt_f in sorted(gt_dir.glob("*.tif")):
        prefix = extract_base_prefix(gt_f.name)
        bid = chm_block_id_from_prefix(prefix)
        if not bid:
            continue
        s2p = s2_mosaic_dir / f"S2_mosaic_{bid}.parquet"
        if not s2p.is_file():
            continue
        key = prefix[4:] if prefix.startswith("CHM_") else prefix
        out.append(
            LangTileSpec(
                gt_path=gt_f,
                prefix=prefix,
                s2_mosaic_parquet=s2p,
                mosaic_source_key=key,
            )
        )
    print(f"Paired (mosaic S2 parquet + GT tif): {len(out)} tiles")
    return out


def filter_tiles_v2_test(specs: list[LangTileSpec], test_blocks: set[str]) -> list[LangTileSpec]:
    keep: list[LangTileSpec] = []
    for spec in specs:
        bid = chm_block_id_from_prefix(spec.prefix)
        if bid is not None and bid in test_blocks:
            keep.append(spec)
    print(
        f"After v2 temporal test filter: {len(keep)}/{len(specs)} tiles "
        f"(blocks with AE year = embed_year in 1 km inventory)",
    )
    return keep


def _ensure_canopy_height_models_path() -> None:
    p = str(REPO_ROOT / "models")
    if p not in sys.path:
        sys.path.insert(0, p)


def load_s2_patch(npz_path: Path) -> np.ndarray:
    data = np.load(npz_path)
    return data["data"].astype(np.float32)


def load_s2_from_mosaic(
    parquet: Path,
    source_key: str,
    cache: dict[Path, pd.DataFrame],
    *,
    legacy_modal_s2_norm: bool = False,
) -> np.ndarray:
    """(12, 224, 224) float32 in **Lang/GCHM input space** by default.

    Official weights use ``train_input_mean`` / ``std`` that were fit on
    **raw L2A-style reflectance** (Sen2Cor uint16 range ~0–1e4), *not* on
    :func:`normalize_s2` 0–1 mapping — see
    ``global-canopy-height-model/gchm/utils/gdal_process.py`` (``read_sentinel2_bands``)
    and ``model_i/.../train_input_mean.npy`` (first S2 means ~1e2–1e3).

    With ``legacy_modal_s2_norm=True``, restores the old (incorrect) path that
    applied ``normalize_s2`` from the U-Net / modal pipeline before checkpoint
    normalization (degrades metrics for GCHM).
    """
    _ensure_canopy_height_models_path()
    from canopy_height_modal_compare.data_pipeline import (
        normalize_s2,
        reconstruct_bands_from_df,
    )

    if parquet not in cache:
        cache[parquet] = pd.read_parquet(parquet)
    df = cache[parquet]
    sub = df[df["source_file"] == source_key]
    if sub.empty:
        raise FileNotFoundError(
            f"No S2 rows for source_file={source_key!r} in {parquet}"
        )
    s2 = reconstruct_bands_from_df(sub, list(LANG_S2_COLS), grid_size=224)
    s2 = s2.astype(np.float32)
    if legacy_modal_s2_norm:
        s2 = normalize_s2(s2)
    return s2


def load_gt(gt_path: Path, target_size: int = 224) -> np.ndarray:
    with rasterio.open(gt_path) as src:
        gt = src.read(1).astype(np.float32)
    if gt.shape[0] != target_size:
        factor = gt.shape[0] // target_size
        gt = gt.reshape(target_size, factor, target_size, factor).mean(axis=(1, 3))
    return gt


def prepare_input(
    s2_patch: np.ndarray, lat_grid: np.ndarray, lon_grid: np.ndarray
) -> np.ndarray:
    latlon_enc = encode_latlon(lat_grid, lon_grid)
    return np.concatenate([s2_patch, latlon_enc], axis=0)


def normalize_input(
    x: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    if mean.ndim == 1:
        mean = mean[:, None, None]
        std = std[:, None, None]
    return (x - mean) / std


def denormalize_predictions(
    pred: np.ndarray, target_mean: np.ndarray, target_std: np.ndarray
) -> np.ndarray:
    return pred * target_std + target_mean


@torch.no_grad()
def predict_ensemble(
    tiles: list[LangTileSpec],
    models: list[torch.nn.Module],
    norm_stats: list[dict[str, np.ndarray]],
    device: torch.device,
    *,
    legacy_modal_s2_norm: bool = False,
) -> list[dict]:
    results: list[dict] = []
    parquet_cache: dict[Path, pd.DataFrame] = {}
    for spec in tqdm(tiles, desc="Predicting"):
        gt_path = spec.gt_path
        prefix = spec.prefix
        if spec.s2_npz is not None:
            s2_patch = load_s2_patch(spec.s2_npz)
            s2_ref: Path | str = spec.s2_npz
        else:
            assert spec.s2_mosaic_parquet is not None and spec.mosaic_source_key
            s2_patch = load_s2_from_mosaic(
                spec.s2_mosaic_parquet,
                spec.mosaic_source_key,
                parquet_cache,
                legacy_modal_s2_norm=legacy_modal_s2_norm,
            )
            s2_ref = spec.s2_mosaic_parquet
        if s2_patch.shape[0] != 12:
            raise ValueError(
                f"Need 12 S2 channels for GCHM, got shape {s2_patch.shape} for {gt_path.name}"
            )
        gt = load_gt(gt_path, target_size=224)
        lat_grid, lon_grid = get_latlon_from_geotiff(gt_path)
        x_raw = prepare_input(s2_patch, lat_grid, lon_grid)
        ensemble_preds: list[np.ndarray] = []
        ensemble_stds: list[np.ndarray] = []
        for model, stats in zip(models, norm_stats):
            x_norm = normalize_input(
                x_raw.copy(), stats["train_input_mean"], stats["train_input_std"]
            )
            x_tensor = torch.from_numpy(x_norm[None]).to(device=device, dtype=torch.float32)
            pred, var = model(x_tensor)
            pred = pred.float().cpu().numpy().squeeze()
            var = var.float().cpu().numpy().squeeze()
            pred = denormalize_predictions(
                pred, stats["train_target_mean"], stats["train_target_std"]
            )
            std = np.sqrt(var) * stats["train_target_std"]
            ensemble_preds.append(pred)
            ensemble_stds.append(std)
        ep = np.stack(ensemble_preds, axis=0)
        es = np.stack(ensemble_stds, axis=0)
        results.append(
            {
                "prefix": prefix,
                "pred_mean": ep.mean(axis=0),
                "pred_std_alea": es.mean(axis=0),
                "pred_std_epis": ep.std(axis=0),
                "gt": gt,
                "s2_path": s2_ref,
                "gt_path": gt_path,
            }
        )
    return results


def compute_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    min_height: float = 0.0,
    valid_mask: np.ndarray | None = None,
) -> dict:
    if valid_mask is None:
        valid_mask = gt > min_height
    valid_mask = valid_mask & np.isfinite(pred) & np.isfinite(gt)
    p = pred[valid_mask]
    g = gt[valid_mask]
    n = len(p)
    if n == 0:
        return {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan"), "Bias": float("nan"), "n": 0}
    errors = p - g
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    bias = float(np.mean(errors))
    ss_res = float(np.sum(errors**2))
    ss_tot = float(np.sum((g - g.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "Bias": bias, "n": n}


def save_prediction_geotiff(result: dict, output_dir: Path) -> None:
    with rasterio.open(result["gt_path"]) as src:
        profile = src.profile.copy()
    gt_h, gt_w = int(profile["height"]), int(profile["width"])
    if gt_h != 224:
        scale_factor = gt_h / 224
        t = profile["transform"]
        profile["transform"] = rasterio.Affine(
            t.a * scale_factor, t.b, t.c, t.d, t.e * scale_factor, t.f
        )
        profile["height"] = 224
        profile["width"] = 224
    profile.update(dtype="float32", count=1, compress="deflate")
    prefix = result["prefix"]
    pred_path = output_dir / f"{prefix}_pred_lang2023.tif"
    with rasterio.open(pred_path, "w", **profile) as dst:
        dst.write(np.clip(result["pred_mean"], 0, None).astype(np.float32), 1)
    with rasterio.open(output_dir / f"{prefix}_std_aleatoric.tif", "w", **profile) as dst:
        dst.write(result["pred_std_alea"].astype(np.float32), 1)
    with rasterio.open(output_dir / f"{prefix}_std_epistemic.tif", "w", **profile) as dst:
        dst.write(result["pred_std_epis"].astype(np.float32), 1)


def run_plots(
    output_dir: Path,
    all_pred: np.ndarray,
    all_gt: np.ndarray,
    agg: dict,
    results: list[dict],
) -> None:
    # Scatter
    max_plot = 200_000
    if len(all_pred) > max_plot:
        idx = np.random.choice(len(all_pred), max_plot, replace=False)
        plot_p, plot_g = all_pred[idx], all_gt[idx]
    else:
        plot_p, plot_g = all_pred, all_gt
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    max_val = max(float(plot_g.max()), float(plot_p.max())) if len(plot_g) else 1.0
    ax.hexbin(plot_g, plot_p, gridsize=100, cmap="YlOrRd", mincnt=1)
    ax.plot([0, max_val], [0, max_val], "k--", lw=1.5, label="1:1 line")
    ax.set_xlabel("LiDAR Ground Truth (m)", fontsize=13)
    ax.set_ylabel("Lang et al. Prediction (m)", fontsize=13)
    ax.set_title(
        f"Lang et al. (2023) Global Model\n"
        f"MAE={agg['MAE']:.2f}m  RMSE={agg['RMSE']:.2f}m  R²={agg['R2']:.3f}  Bias={agg['Bias']:+.2f}m",
        fontsize=12,
    )
    ax.set_xlim(0, max_val * 1.05)
    ax.set_ylim(0, max_val * 1.05)
    ax.set_aspect("equal")
    ax.legend(fontsize=12)
    if ax.collections:
        plt.colorbar(ax.collections[0], ax=ax, label="Pixel count")
    plt.tight_layout()
    fig.savefig(output_dir / "scatter_lang2023_vs_lidar.png", dpi=150)
    plt.close(fig)

    # Tile comparison
    n_show = min(4, len(results))
    sorted_r = sorted(results, key=lambda r: (r["gt"] > 0.5).sum(), reverse=True)
    if n_show < 1:
        return
    fig, axes = plt.subplots(n_show, 4, figsize=(20, 5 * n_show))
    if n_show == 1:
        axes = np.array([axes])
    height_cmap = "YlGn"
    vmax_height = 35.0
    for i, r in enumerate(sorted_r[:n_show]):
        pred = np.clip(r["pred_mean"], 0, None)
        gt = r["gt"]
        diff = pred - gt
        total_std = np.sqrt(r["pred_std_alea"] ** 2 + r["pred_std_epis"] ** 2)
        m = compute_metrics(pred, gt, min_height=0.5)
        im0 = axes[i, 0].imshow(pred, cmap=height_cmap, vmin=0, vmax=vmax_height)
        axes[i, 0].set_title("Prediction (m)")
        plt.colorbar(im0, ax=axes[i, 0], fraction=0.046)
        im1 = axes[i, 1].imshow(gt, cmap=height_cmap, vmin=0, vmax=vmax_height)
        axes[i, 1].set_title("LiDAR GT (m)")
        plt.colorbar(im1, ax=axes[i, 1], fraction=0.046)
        im2 = axes[i, 2].imshow(diff, cmap="RdBu_r", vmin=-15, vmax=15)
        axes[i, 2].set_title(f"Pred − GT (m)\nMAE={m['MAE']:.1f}m")
        plt.colorbar(im2, ax=axes[i, 2], fraction=0.046)
        im3 = axes[i, 3].imshow(total_std, cmap="magma", vmin=0, vmax=10)
        axes[i, 3].set_title("Total Uncertainty (m)")
        plt.colorbar(im3, ax=axes[i, 3], fraction=0.046)
        short = r["prefix"][-20:]
        axes[i, 0].set_ylabel(short, fontsize=10, rotation=0, labelpad=120)
        for a in axes[i]:
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle("Lang et al. (2023) Predictions on Danish Tiles", fontsize=16, y=1.01)
    plt.tight_layout()
    fig.savefig(output_dir / "tile_comparison_lang2023.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Error histograms
    errors = all_pred - all_gt
    fig, pl_axes = plt.subplots(1, 2, figsize=(14, 5))
    pl_axes[0].hist(errors, bins=100, range=(-20, 20), color="steelblue", edgecolor="none", alpha=0.8)
    pl_axes[0].axvline(0, color="k", ls="--", lw=1)
    pl_axes[0].axvline(agg["Bias"], color="red", ls="-", lw=1.5, label=f"Bias = {agg['Bias']:+.2f} m")
    pl_axes[0].set_xlabel("Prediction Error (m)", fontsize=12)
    pl_axes[0].set_ylabel("Pixel Count", fontsize=12)
    pl_axes[0].set_title("Error Distribution", fontsize=13)
    pl_axes[0].legend(fontsize=11)
    height_bins = np.arange(0, 35, 2)
    bin_indices = np.digitize(all_gt, height_bins)
    mae_by_height: list[float] = []
    height_centers: list[float] = []
    for b in range(1, len(height_bins)):
        mask = bin_indices == b
        if mask.sum() > 50:
            mae_by_height.append(float(np.mean(np.abs(errors[mask]))))
            height_centers.append((height_bins[b - 1] + height_bins[b]) / 2.0)
    if height_centers:
        pl_axes[1].bar(height_centers, mae_by_height, width=1.8, color="coral", edgecolor="white")
    pl_axes[1].set_xlabel("Ground Truth Height (m)", fontsize=12)
    pl_axes[1].set_ylabel("MAE (m)", fontsize=12)
    pl_axes[1].set_title("MAE by Height Class", fontsize=13)
    plt.tight_layout()
    fig.savefig(output_dir / "error_analysis_lang2023.png", dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Lang et al. 2023 GCHM baseline with MPS/CPU/CUDA.")
    p.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data",
        help="Project data root (default contains gt_height_*; S2 224 see --s2-dir).",
    )
    p.add_argument(
        "--s2-input",
        choices=["mosaic", "npz"],
        default="mosaic",
        help="mosaic: data/s2_mosaic parquets; npz: 224 S2 from s2_patches_224_ml.",
    )
    p.add_argument(
        "--s2-mosaic-dir",
        type=Path,
        default=None,
        help="Mosaic S2 parquets (default: <data-root>/s2_mosaic).",
    )
    p.add_argument(
        "--s2-dir",
        type=Path,
        default=None,
        help="With --s2-input npz: directory with *_S2_12bands_224.npz (default: <data-root>/s2_patches_224_ml).",
    )
    p.add_argument(
        "--gt-resolution",
        choices=["10m", "5m", "2_5m"],
        default="10m",
        help="GT directory name suffix: gt_height_<res>.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Where to write GeoTIFFs, figures, and run_summary.json.",
    )
    p.add_argument("--max-tiles", type=int, default=None, help="Limit tiles (default: all paired).")
    p.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
        help="auto prefers MPS on Apple Silicon, then CUDA, then CPU.",
    )
    p.add_argument("--no-plots", action="store_true", help="Skip matplotlib figures.")
    p.add_argument("--no-geotiff", action="store_true", help="Skip writing prediction GeoTIFFs.")
    p.add_argument(
        "--skip-weights-download",
        action="store_true",
        help="Assume weights are already at data/lang2023_gchm/trained_models/...",
    )
    p.add_argument(
        "--v2-temporal-test",
        action="store_true",
        help="Keep only 224 windows whose block id is in the v2 temporal test set (AE 2024).",
    )
    p.add_argument(
        "--legacy-modal-s2-norm",
        action="store_true",
        help="For mosaic S2 only: apply normalize_s2 (0–1) before GCHM stats — wrong for Lang "
        "weights but useful for A/B against the old pipeline.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    data_root: Path = args.data_root
    s2_mosaic_dir = args.s2_mosaic_dir or (data_root / "s2_mosaic")
    s2_npz_dir = args.s2_dir or (data_root / "s2_patches_224_ml")
    gt_sub = {
        "10m": "gt_height_10m",
        "5m": "gt_height_5m",
        "2_5m": "gt_height_2_5m",
    }[args.gt_resolution]
    gt_dir = data_root / gt_sub
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = pick_device(None if args.device == "auto" else args.device)
    _m = (
        "legacy modal 0-1"
        if (args.s2_input == "mosaic" and args.legacy_modal_s2_norm)
        else ("Lang L2A scale (raw)" if args.s2_input == "mosaic" else "n/a (NPZ)")
    )
    print(
        f"PyTorch {torch.__version__}  |  device: {device}  |  s2_input={args.s2_input}  |  "
        f"mosaic_s2={_m}"
    )

    if args.s2_input == "mosaic" and not s2_mosaic_dir.is_dir():
        print(f"Missing mosaic S2 directory: {s2_mosaic_dir}", file=sys.stderr)
        return 1
    if args.s2_input == "npz" and not s2_npz_dir.is_dir():
        print(f"Missing S2 NPZ directory: {s2_npz_dir}", file=sys.stderr)
        return 1
    if not gt_dir.is_dir():
        print(f"Missing GT directory: {gt_dir}", file=sys.stderr)
        return 1

    ensure_gchm_repo()
    if not args.skip_weights_download:
        download_weights(NUM_ENSEMBLE_MODELS)
    else:
        for i in range(NUM_ENSEMBLE_MODELS):
            ck = WEIGHTS_PARENT / f"model_{i}" / FINETUNE / "checkpoint.pt"
            if not ck.is_file():
                print(
                    f"Missing {ck}; run without --skip-weights-download first.",
                    file=sys.stderr,
                )
                return 1

    try:
        models, norm_stats = load_ensemble(device, NUM_ENSEMBLE_MODELS)
    except Exception as e:
        print(f"Failed to load ensemble: {e}", file=sys.stderr)
        if device.type == "mps":
            print(
                "If this is an MPS compatibility issue, rerun with: --device cpu",
                file=sys.stderr,
            )
        return 1

    if args.s2_input == "mosaic":
        specs = build_paired_dataset_mosaic(s2_mosaic_dir, gt_dir)
    else:
        specs = build_paired_dataset_npz(s2_npz_dir, gt_dir)
    v2_test_blocks: set[str] | None = None
    if args.v2_temporal_test:
        v2_test_blocks = v2_test_block_ids()
        print(
            f"v2 temporal test blocks (n={len(v2_test_blocks)}): "
            f"{', '.join(sorted(v2_test_blocks)[:8])}{'...' if len(v2_test_blocks) > 8 else ''}"
        )
        specs = filter_tiles_v2_test(specs, v2_test_blocks)
    if not specs:
        print("No S2–GT pairs found (after optional v2 filter).", file=sys.stderr)
        return 1
    # Stable order (GT filename), then --max-tiles
    specs = sorted(specs, key=lambda s: s.gt_path.name)
    if args.max_tiles is not None and args.max_tiles > 0:
        specs = specs[: args.max_tiles]
        print(f"Using {len(specs)} tiles (--max-tiles)")

    try:
        results = predict_ensemble(
            specs,
            models,
            norm_stats,
            device,
            legacy_modal_s2_norm=bool(args.legacy_modal_s2_norm),
        )
    except Exception as e:
        print(f"Prediction failed: {e}", file=sys.stderr)
        if device.type == "mps":
            print("Try again with --device cpu if MPS raised an op error.", file=sys.stderr)
        return 1
    print(f"Predicted {len(results)} tiles.")

    all_metrics: list[dict] = []
    for r in results:
        m = compute_metrics(r["pred_mean"], r["gt"], min_height=0.5)
        m["prefix"] = r["prefix"]
        all_metrics.append(m)

    all_pred = np.concatenate([r["pred_mean"][r["gt"] > 0.5] for r in results])
    all_gt = np.concatenate([r["gt"][r["gt"] > 0.5] for r in results])
    valid = np.isfinite(all_pred) & np.isfinite(all_gt)
    all_pred, all_gt = all_pred[valid], all_gt[valid]
    agg = compute_metrics(
        all_pred, all_gt, min_height=-np.inf, valid_mask=np.ones(len(all_pred), dtype=bool)
    )

    print("=" * 60)
    print(f"AGGREGATE METRICS  (n = {agg['n']:,} pixels, GT > 0.5 m)")
    print(f"  MAE  : {agg['MAE']:.2f} m")
    print(f"  RMSE : {agg['RMSE']:.2f} m")
    print(f"  R²   : {agg['R2']:.4f}")
    print(f"  Bias : {agg['Bias']:+.2f} m")
    print("=" * 60)

    mae_ok = [m["MAE"] for m in all_metrics if not np.isnan(m["MAE"])]
    if mae_ok:
        print(f"Per-tile MAE range: {min(mae_ok):.2f} – {max(mae_ok):.2f} m")

    if not args.no_plots and len(all_pred) > 0:
        run_plots(out_dir, all_pred, all_gt, agg, results)

    if not args.no_geotiff:
        for r in tqdm(results, desc="Saving GeoTIFFs"):
            save_prediction_geotiff(r, out_dir)
        print(f"Wrote {len(results) * 3} GeoTIFFs under {out_dir}/")

    summary: dict = {
        "device": str(device),
        "s2_input": str(args.s2_input),
        "mosaic_s2_preprocessing": (
            "modal_pipeline_0_1" if args.legacy_modal_s2_norm else "lang_l2a_raw_scale"
        ),
        "gt_resolution": args.gt_resolution,
        "n_tiles": len(results),
        "aggregate": agg,
        "per_tile": all_metrics,
        "v2_temporal_test": bool(args.v2_temporal_test),
    }
    if v2_test_blocks is not None:
        summary["v2_test_block_count"] = len(v2_test_blocks)
        summary["v2_test_blocks"] = sorted(v2_test_blocks)
    (out_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Wrote {out_dir / 'run_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
