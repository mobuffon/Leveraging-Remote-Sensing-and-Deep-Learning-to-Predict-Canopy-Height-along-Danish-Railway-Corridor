#!/usr/bin/env python3
"""One-shot run of the Swin mosaic pipeline (same logic as 03_swin_canopy_height.py). For CLI output."""

from __future__ import annotations

import copy
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "models"))

import satlaspretrain_models as spm  # noqa: E402

from canopy_height_modal_compare.data_pipeline import evaluate  # noqa: E402
from canopy_height_modal_compare.data_pipeline import lr_scheduler_step  # noqa: E402
from canopy_height_modal_compare.data_pipeline import make_lr_scheduler  # noqa: E402

MOSAIC_S2_BANDS = [
    "blue",
    "green",
    "red",
    "rededge1",
    "rededge2",
    "rededge3",
    "nir",
    "swir16",
    "swir22",
]
SATLAS_DN_SCALE = 8160.0


def mosaic_canonical_source_file(val: object) -> str:
    """Pair S2 short `source_file` with GT `CHM_<...>_d<YYYYMMDD>_10m_224` names."""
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


class MosaicS2CHMDataset(Dataset):
    def __init__(self, tile_keys, s2_paths, gt_paths, seed_offset: int = 0):
        self.tile_keys = list(tile_keys)
        self.s2_paths = s2_paths
        self.gt_paths = gt_paths
        self._s2_cache = {}
        self._gt_cache = {}
        self._rng = np.random.default_rng(seed_offset)

    def _fill_raster(self, sub_df, value_col, h: int, w: int):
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

    def __len__(self):
        return len(self.tile_keys)

    def __getitem__(self, idx):
        bid, sf = self.tile_keys[idx]
        if bid not in self._s2_cache:
            self._s2_cache[bid] = pd.read_parquet(self.s2_paths[bid])
            self._gt_cache[bid] = pd.read_parquet(self.gt_paths[bid])
        s2_df = self._s2_cache[bid]
        gt_df = self._gt_cache[bid]
        ck_s = str(sf).strip()
        s2_sub = s2_df[s2_df["source_file"].map(mosaic_canonical_source_file) == ck_s]
        gt_sub = gt_df[gt_df["source_file"].map(mosaic_canonical_source_file) == ck_s]
        if s2_sub.empty or gt_sub.empty:
            raise KeyError(f"Missing tile {bid} canonical={ck_s}")

        h = int(s2_sub["row_index"].max()) + 1
        w = int(s2_sub["col_index"].max()) + 1
        bands = [self._fill_raster(s2_sub, b, h, w) for b in MOSAIC_S2_BANDS]
        s2 = np.clip(np.stack(bands, axis=0) / SATLAS_DN_SCALE, 0.0, 1.0).astype(np.float32)
        gt = np.clip(self._fill_raster(gt_sub, "canopy_height_m", h, w), 0.0, None)
        x = torch.from_numpy(s2)
        y = torch.from_numpy(gt[None, :, :])
        return x, y


class MosaicSwinDecoder(nn.Module):
    def __init__(self):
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
        F1, F2, F3, F4 = feats
        x = F4
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = torch.cat([x, F3], dim=1).contiguous()
        x = self.dec1(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = torch.cat([x, F2], dim=1).contiguous()
        x = self.dec2(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = torch.cat([x, F1], dim=1).contiguous()
        x = self.dec3(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec4(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec5(x)
        x = self.out_conv(x)
        return F.relu(x)


class MosaicSwinCanopyModel(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x):
        with torch.no_grad():
            feats = self.encoder(x)
        feats = [f.detach().contiguous() for f in feats]
        return self.decoder(feats)


def main() -> None:
    print("=== Swin mosaic demo (matches marimo 03_swin_canopy_height) ===\n")

    gt_suffix = "10m"
    seed = 42
    max_tiles_per_block = 4
    epochs = 3
    batch_size = 2
    lr = 1e-3
    weight_decay = 1e-4
    patience = 99
    scheduler_kind = "cosine"

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"device: {device}")

    s2_dir = REPO_ROOT / "data" / "s2_mosaic"
    gt_dir = REPO_ROOT / "data" / "gt_mosaic"

    s2_paths = {}
    for p in s2_dir.glob("S2_mosaic_*.parquet"):
        s2_paths[p.stem.replace("S2_mosaic_", "")] = p

    gt_paths = {}
    for p in gt_dir.glob(f"CHM_*_{gt_suffix}.parquet"):
        stem = p.stem
        if stem.endswith(f"_{gt_suffix}"):
            bid = stem[4 : -len(f"_{gt_suffix}")]
            gt_paths[bid] = p

    common = sorted(set(s2_paths.keys()) & set(gt_paths.keys()))
    print(f"overlapping blocks (S2+GT): {len(common)}")
    if len(common) < 3:
        print("ERROR: need >= 3 blocks")
        sys.exit(1)

    rng = random.Random(seed)
    rng.shuffle(common)
    n = len(common)
    idx_tr = max(1, min(int(0.70 * n), n - 2))
    idx_va = max(idx_tr + 1, min(int(0.85 * n), n - 1))
    train_blocks = common[:idx_tr]
    val_blocks = common[idx_tr:idx_va]
    test_blocks = common[idx_va:]

    def tile_keys(block_ids: list[str]) -> list[tuple[str, str]]:
        keys = []
        for bid in block_ids:
            s2_col = pd.read_parquet(s2_paths[bid], columns=["source_file"])["source_file"]
            gt_col = pd.read_parquet(gt_paths[bid], columns=["source_file"])["source_file"]
            s2_sf = set(s2_col.map(mosaic_canonical_source_file))
            gt_sf = set(gt_col.map(mosaic_canonical_source_file))
            ufs = sorted(s2_sf & gt_sf)
            if not ufs:
                print(f"warning: no overlap for block {bid}")
                continue
            rng.shuffle(ufs)
            if max_tiles_per_block > 0:
                ufs = ufs[:max_tiles_per_block]
            for sf in ufs:
                keys.append((bid, sf))
        return keys

    train_keys = tile_keys(train_blocks)
    val_keys = tile_keys(val_blocks)
    test_keys = tile_keys(test_blocks)
    print(
        f"split: train {len(train_blocks)} bl / {len(train_keys)} tiles | "
        f"val {len(val_blocks)} bl / {len(val_keys)} | test {len(test_blocks)} bl / {len(test_keys)}"
    )

    ds_tr = MosaicS2CHMDataset(train_keys, s2_paths, gt_paths, seed_offset=seed)
    ds_va = MosaicS2CHMDataset(val_keys, s2_paths, gt_paths, seed_offset=seed + 1)
    ds_te = MosaicS2CHMDataset(test_keys, s2_paths, gt_paths, seed_offset=seed + 2)

    x0, y0 = ds_tr[0]
    print(f"sample batch shapes: x {tuple(x0.shape)}  y {tuple(y0.shape)}")

    print("loading encoder (CPU checkpoint) …")
    enc = spm.Weights().get_pretrained_model("Sentinel2_SwinB_SI_MS", device="cpu")
    for p in enc.parameters():
        p.requires_grad = False
    enc.eval()

    dev_enc = next(enc.parameters()).device
    dummy = torch.randn(1, 9, 224, 224, device=dev_enc)
    with torch.no_grad():
        feats = enc(dummy)
    print("encoder dummy 224² →", [tuple(t.shape) for t in feats])

    dec = MosaicSwinDecoder()
    model = MosaicSwinCanopyModel(enc, dec).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params (decoder only): {n_train:,}")

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=len(ds_tr) >= batch_size, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False, num_workers=0)

    opt = torch.optim.AdamW(model.decoder.parameters(), lr=lr, weight_decay=weight_decay)
    sch = make_lr_scheduler(
        opt,
        {"scheduler": scheduler_kind, "epochs": epochs, "lr": lr, "min_lr": 1e-6},
    )
    criterion = torch.nn.L1Loss()
    model.train()
    model.encoder.eval()

    print(f"\n--- training {epochs} epochs (demo) ---\n")
    for ep in range(epochs):
        t0 = time.time()
        run_loss = 0.0
        nb = 0
        for xb, yb in dl_tr:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            if pred.shape != yb.shape:
                pred = F.interpolate(pred, yb.shape[-2:], mode="bilinear", align_corners=False)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1.0)
            opt.step()
            run_loss += float(loss.item())
            nb += 1
        avg = run_loss / max(nb, 1)
        vm = evaluate(model, dl_va, device)
        lr_scheduler_step(sch, val_mae=vm["MAE"])
        print(
            f"ep {ep+1}/{epochs} | train_loss={avg:.4f} | val MAE={vm['MAE']:.4f} "
            f"RMSE={vm['RMSE']:.4f} R2={vm['R2']:.4f} | {time.time()-t0:.1f}s"
        )

    tm = evaluate(model, dl_te, device)
    print("\n=== TEST ===")
    print(f"MAE={tm['MAE']:.4f}  RMSE={tm['RMSE']:.4f}  R2={tm['R2']:.4f}  MAE_veg={tm['MAE_veg']:.4f}")

    model.eval()
    with torch.no_grad():
        x1, g1 = next(iter(dl_te))
        p1 = model(x1.to(device)).cpu()
        if p1.shape != g1.shape:
            p1 = F.interpolate(p1, g1.shape[-2:], mode="bilinear", align_corners=False)
        err = (p1[0, 0] - g1[0, 0]).numpy()
    print(f"\nfirst test tile: pred mean={float(p1.mean()):.3f} m  gt mean={float(g1.mean()):.3f} m  err mean={float(err.mean()):.3f} m")

    print("\n=== done ===")


if __name__ == "__main__":
    main()
