#!/usr/bin/env python3
"""Evaluate a frozen Swin-B + decoder checkpoint with the **same metrics** as
``testset_residuals_by_resolution`` / ``data_pipeline.evaluate_residuals_style``.

Loads ``swin_decoder.pt`` (or a run directory containing it), restores
``mosaic_data_cfg`` from the payload, rebuilds the mosaic **test** tile list
(70/15/15 block split — same seed as training), and prints legacy + residuals-style
tables.

Usage (repo root, ``canopy-height`` env)::

    conda run -n canopy-height python models/analysis/swin_eval_residuals.py \\
        models/canopy_height_checkpoints/swin_run_20260416_140331/swin_decoder.pt

    conda run -n canopy-height python models/analysis/swin_eval_residuals.py \\
        models/canopy_height_checkpoints/swin_run_20260416_140331 --split val
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Repo imports (metrics match modal U-Net diagnostics)
# ---------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from canopy_height_modal_compare.data_pipeline import (  # noqa: E402
    evaluate,
    evaluate_residuals_style,
)


# ---------------------------------------------------------------------------
# Mosaic key + 70/15/15 split (same as ``03_swin_canopy_height.py``)
# ---------------------------------------------------------------------------


def mosaic_canonical_source_file(val: str | object) -> str:
    s = str(val).strip()
    if not s.startswith("CHM_"):
        return s
    i = 0
    while True:
        idx = s.find("_d", i)
        if idx < 0:
            return s[4:]
        if len(s) >= idx + 10 and s[idx + 2 : idx + 10].isdigit():
            return s[4:idx]
        i = idx + 1


def discover_mosaic_tile_keys(
    *,
    s2_mosaic_dir: Path,
    gt_mosaic_dir: Path,
    gt_suffix: str,
    seed: int,
    max_tiles_per_block: int,
    split: str,
) -> tuple[dict[str, Path], dict[str, Path], list[tuple[str, str]]]:
    """Return ``(s2_paths, gt_paths, tile_keys)`` for train / val / test."""
    s2_paths: dict[str, Path] = {}
    for p in s2_mosaic_dir.glob("S2_mosaic_*.parquet"):
        s2_paths[p.stem.replace("S2_mosaic_", "")] = p

    gt_paths: dict[str, Path] = {}
    suf = f"_{gt_suffix}"
    for p in gt_mosaic_dir.glob(f"CHM_*_{gt_suffix}.parquet"):
        stem = p.stem
        if stem.endswith(suf):
            gt_paths[stem[4 : -len(suf)]] = p

    common = sorted(set(s2_paths.keys()) & set(gt_paths.keys()))
    if len(common) < 3:
        raise RuntimeError(f"Need ≥3 overlapping mosaic blocks, got {len(common)}")

    rng = random.Random(seed)
    rng.shuffle(common)
    n = len(common)
    idx_tr = max(1, min(int(0.70 * n), n - 2))
    idx_va = max(idx_tr + 1, min(int(0.85 * n), n - 1))
    train_blocks = common[:idx_tr]
    val_blocks = common[idx_tr:idx_va]
    test_blocks = common[idx_va:]

    if split == "train":
        use_blocks = train_blocks
    elif split == "val":
        use_blocks = val_blocks
    else:
        use_blocks = test_blocks

    cap = max_tiles_per_block

    def tile_keys_for_blocks(block_ids: list[str]) -> list[tuple[str, str]]:
        keys: list[tuple[str, str]] = []
        for bid in block_ids:
            s2_col = pd.read_parquet(s2_paths[bid], columns=["source_file"])["source_file"]
            gt_col = pd.read_parquet(gt_paths[bid], columns=["source_file"])["source_file"]
            s2_sf = set(s2_col.map(mosaic_canonical_source_file))
            gt_sf = set(gt_col.map(mosaic_canonical_source_file))
            ufs = sorted(s2_sf & gt_sf)
            if not ufs:
                print(f"warning: no overlapping S2/GT tiles for block {bid} — skipped", file=sys.stderr)
                continue
            rng.shuffle(ufs)
            if cap and cap > 0:
                ufs = ufs[:cap]
            for ck in ufs:
                keys.append((bid, ck))
        return keys

    tile_keys = tile_keys_for_blocks(use_blocks)
    return s2_paths, gt_paths, tile_keys


# ---------------------------------------------------------------------------
# Dataset (copy of marimo notebook)
# ---------------------------------------------------------------------------

MOSAIC_S2_BANDS_SATLAS = [
    "blue", "green", "red",
    "rededge1", "rededge2", "rededge3",
    "nir", "swir16", "swir22",
]
SATLAS_DN_SCALE = 8160.0


class MosaicS2CHMDataset(Dataset):
    def __init__(
        self,
        tile_keys: list[tuple[str, str]],
        s2_paths: dict[str, Path],
        gt_paths: dict[str, Path],
        seed_offset: int = 0,
    ):
        self.tile_keys = list(tile_keys)
        self.s2_paths = s2_paths
        self.gt_paths = gt_paths
        self._s2_cache: dict = {}
        self._gt_cache: dict = {}
        self._rng = np.random.default_rng(seed_offset)

    def _fill_raster(self, sub_df: pd.DataFrame, value_col: str, h: int, w: int) -> np.ndarray:
        arr = np.zeros((h, w), dtype=np.float32)
        ri = sub_df["row_index"].to_numpy()
        ci = sub_df["col_index"].to_numpy()
        vals = sub_df[value_col].to_numpy(dtype=np.float32)
        # GT may be at finer native resolution than S2; drop out-of-grid indices.
        mask = (ri >= 0) & (ri < h) & (ci >= 0) & (ci < w)
        if not mask.all():
            ri = ri[mask]
            ci = ci[mask]
            vals = vals[mask]
        arr[ri, ci] = vals
        return arr

    def __len__(self) -> int:
        return len(self.tile_keys)

    def __getitem__(self, idx: int):
        bid, ck = self.tile_keys[idx]
        if bid not in self._s2_cache:
            self._s2_cache[bid] = pd.read_parquet(self.s2_paths[bid])
        if bid not in self._gt_cache:
            self._gt_cache[bid] = pd.read_parquet(self.gt_paths[bid])
        s2_df = self._s2_cache[bid]
        gt_df = self._gt_cache[bid]
        ck_s = str(ck).strip()
        s2_sub = s2_df[s2_df["source_file"].map(mosaic_canonical_source_file) == ck_s]
        gt_sub = gt_df[gt_df["source_file"].map(mosaic_canonical_source_file) == ck_s]
        if s2_sub.empty or gt_sub.empty:
            raise KeyError(f"Missing tile {bid} canonical={ck_s}")

        h = int(s2_sub["row_index"].max()) + 1
        w = int(s2_sub["col_index"].max()) + 1
        bands = [self._fill_raster(s2_sub, b, h, w) for b in MOSAIC_S2_BANDS_SATLAS]
        s2 = np.stack(bands, axis=0)
        s2 = np.clip(s2 / SATLAS_DN_SCALE, 0.0, 1.0).astype(np.float32)
        gt = self._fill_raster(gt_sub, "canopy_height_m", h, w)
        gt = np.clip(gt, 0.0, None)
        x = torch.from_numpy(s2)
        y = torch.from_numpy(gt[None, :, :])
        return x, y


# ---------------------------------------------------------------------------
# Swin model (copy of marimo notebook)
# ---------------------------------------------------------------------------


class MosaicSwinDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dec1 = nn.Sequential(
            nn.Conv2d(1024 + 512, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=False),
            nn.Conv2d(512, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=False),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(512 + 256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=False),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=False),
        )
        self.dec3 = nn.Sequential(
            nn.Conv2d(256 + 128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=False),
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=False),
        )
        self.dec4 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
        )
        self.dec5 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
        )
        self.out_conv = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, feats):
        f1, f2, f3, f4 = feats
        x = f4
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = torch.cat([x, f3], dim=1).contiguous()
        x = self.dec1(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = torch.cat([x, f2], dim=1).contiguous()
        x = self.dec2(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = torch.cat([x, f1], dim=1).contiguous()
        x = self.dec3(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec4(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec5(x)
        x = self.out_conv(x)
        return F.relu(x)


class MosaicSwinCanopyModel(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: MosaicSwinDecoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feats = self.encoder(x)
        feats = [t.detach().contiguous() for t in feats]
        return self.decoder(feats)


def load_encoder_cpu() -> nn.Module:
    import satlaspretrain_models as spm

    wm = spm.Weights()
    enc = wm.get_pretrained_model("Sentinel2_SwinB_SI_MS", device="cpu")
    for p in enc.parameters():
        p.requires_grad = False
    enc.eval()
    return enc


def load_model_from_checkpoint(pt_path: Path, device: torch.device) -> nn.Module:
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    if "decoder_state_dict" not in payload:
        raise KeyError(f"No decoder_state_dict in {pt_path}")
    enc = load_encoder_cpu()
    dec = MosaicSwinDecoder()
    dec.load_state_dict(payload["decoder_state_dict"], strict=True)
    model = MosaicSwinCanopyModel(enc, dec).to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_metrics(legacy: dict, res: dict, split: str, n_tiles: int) -> None:
    print()
    print(f"=== Split: {split}  |  tiles: {n_tiles} ===")
    print()
    print("--- Residuals-style (GT ≥ 1.5 m headline; MAE_veg GT ≥ 2 m) ---")
    print(f"  MAE           {res['MAE']:.4f} m")
    print(f"  RMSE          {res['RMSE']:.4f} m")
    print(f"  ME            {res['ME']:+.4f} m")
    print(f"  R²            {res['R2']:.4f}")
    print(f"  MAE_veg       {res['MAE_veg']:.4f} m")
    print(f"  n (GT≥1.5m)   {res['n_pixels_ge_veg_min']:,}")
    for t in sorted(res["mae_by_gt_floor"].keys()):
        v = res["mae_by_gt_floor"][t]
        s = f"{v:.4f}" if np.isfinite(v) else "—"
        print(f"  MAE (GT>{t}m)  {s}")
    print()
    print("--- Legacy evaluate() (GT ≥ 0) ---")
    print(f"  MAE           {legacy['MAE']:.4f} m")
    print(f"  RMSE          {legacy['RMSE']:.4f} m")
    print(f"  ME            {legacy['ME']:+.4f} m")
    print(f"  R²            {legacy['R2']:.4f}")
    print(f"  MAE_veg       {legacy['MAE_veg']:.4f} m")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "checkpoint",
        type=Path,
        help="Path to swin_decoder.pt or a run directory containing it",
    )
    p.add_argument(
        "--split",
        choices=("test", "val", "train"),
        default="test",
        help="Which 70/15/15 fold to evaluate (default: test)",
    )
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto)")
    args = p.parse_args()

    pt = args.checkpoint
    if pt.is_dir():
        pt = pt / "swin_decoder.pt"
    if not pt.is_file():
        sys.exit(f"Checkpoint not found: {pt}")

    payload = torch.load(pt, map_location="cpu", weights_only=False)
    cfg = payload.get("mosaic_data_cfg")
    if not isinstance(cfg, dict):
        sys.exit("Checkpoint missing mosaic_data_cfg; cannot rebuild mosaic split.")

    repo = Path(__file__).resolve().parents[2]
    s2_dir = Path(cfg["s2_mosaic_dir"])
    gt_dir = Path(cfg["gt_mosaic_dir"])
    if not s2_dir.is_absolute():
        s2_dir = repo / s2_dir
    if not gt_dir.is_absolute():
        gt_dir = repo / gt_dir

    s2_paths, gt_paths, tile_keys = discover_mosaic_tile_keys(
        s2_mosaic_dir=s2_dir,
        gt_mosaic_dir=gt_dir,
        gt_suffix=str(cfg["gt_suffix"]),
        seed=int(cfg["seed"]),
        max_tiles_per_block=int(cfg.get("max_tiles_per_block") or 0),
        split=args.split,
    )
    if not tile_keys:
        sys.exit(f"No tiles for split {args.split!r}")

    ds = MosaicS2CHMDataset(
        tile_keys,
        s2_paths,
        gt_paths,
        seed_offset=int(cfg["seed"]) + {"train": 0, "val": 1, "test": 2}[args.split],
    )

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            else "cpu"
        )

    model = load_model_from_checkpoint(pt, device)
    pin = device.type == "cuda"
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=args.num_workers > 0,
    )

    leg = evaluate(model, dl, device)
    res = evaluate_residuals_style(model, dl, device)
    _print_metrics(leg, res, args.split, len(tile_keys))


if __name__ == "__main__":
    main()
