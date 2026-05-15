"""Frozen Satlas Sentinel-2 Swin-B encoder + trainable U-Net decoder (marimo).

Uses **mosaic parquets** (`data/s2_mosaic/`, `data/gt_mosaic/`) at **224²** (10 m GT)
or other resolutions. Encoder weights are **frozen**; only the decoder trains.

Run interactively:

    marimo edit notebooks/marimo/03_swin_canopy_height.py
"""

import marimo

__generated_with = "0.22.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # Canopy height — **frozen Swin-B** (Satlas) + **trainable decoder**

    **Data:** mosaic tiles `S2_mosaic_<block>.parquet` + `CHM_<block>_<res>.parquet` (paired by `source_file`).
    **Input:** 9 S2 bands in Satlas order, normalized `dn / 8160` → clip `[0,1]`.
    **Encoder:** `Sentinel2_SwinB_SI_MS` (frozen). **Decoder:** 5× upsample with skip connections.
    """)
    return


@app.cell
def _():
    import subprocess
    import sys as _sys

    _satlas_ok = False
    try:
        import satlaspretrain_models as _spm  # noqa: F401

        _satlas_ok = True
        _install_msg = "satlaspretrain_models: OK"
    except ImportError:
        _install_msg = "Installing satlaspretrain-models …"
        # --no-deps: do not let pip replace conda-installed torch/torchvision.
        subprocess.check_call(
            [
                _sys.executable,
                "-m",
                "pip",
                "install",
                "satlaspretrain-models",
                "--no-deps",
                "-q",
            ],
        )
        import satlaspretrain_models as _spm  # noqa: F401

        _satlas_ok = True
        _install_msg = "satlaspretrain_models: installed"

    print(_install_msg, "| satlas_ok =", _satlas_ok)
    return


@app.cell
def _():
    import sys
    from pathlib import Path

    REPO_ROOT = Path(__file__).resolve().parents[2]
    _models_parent = REPO_ROOT / "models"
    if str(_models_parent) not in sys.path:
        sys.path.insert(0, str(_models_parent))
    return (REPO_ROOT,)


@app.cell
def _(mo):
    mosaic_data_form = (
        mo.md(
            """
    **Mosaic data configuration**

    | | |
    |-|-|
    | GT resolution (`gt_mosaic` suffix) | {gt_res} |
    | Random seed (block split + subsample) | {seed} |
    | Max mosaic tiles / block (cap; 0 = all) | {max_tiles} |
    | DataLoader workers | {num_workers} |
    """
        )
        .batch(
            gt_res=mo.ui.dropdown(
                options={
                    "10 m — 224² labels": "10m",
                    "5 m — 448² labels": "5m",
                    "2.5 m — 896² labels": "2_5m",
                },
                value="10 m — 224² labels",
                label="",
            ),
            seed=mo.ui.number(start=0, stop=99999, value=42, step=1, label=""),
            max_tiles=mo.ui.number(start=0, stop=500, value=0, step=1, label=""),
            num_workers=mo.ui.slider(0, 8, value=0, step=1, show_value=True),
        )
        .form(submit_button_label="Apply mosaic config", show_clear_button=True, clear_on_submit=False)
    )
    mosaic_data_form
    return (mosaic_data_form,)


@app.cell
def _(REPO_ROOT, mo, mosaic_data_form):
    import torch
    _v = mosaic_data_form.value
    _applied = _v is not None
    _GT_MAP = {
        "10 m — 224² labels": "10m",
        "5 m — 448² labels": "5m",
        "2.5 m — 896² labels": "2_5m",
    }
    _raw = None if not _applied else _v["gt_res"]
    _gt_suffix = _GT_MAP.get(_raw, _raw) if _raw is not None else "10m"

    mosaic_data_cfg = (
        dict(
            gt_suffix=_gt_suffix,
            seed=int(_v["seed"]),
            max_tiles_per_block=int(_v["max_tiles"]),
            num_workers=int(_v["num_workers"]),
            s2_mosaic_dir=str(REPO_ROOT / "data" / "s2_mosaic"),
            gt_mosaic_dir=str(REPO_ROOT / "data" / "gt_mosaic"),
        )
        if _applied
        else None
    )

    mosaic_device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )

    _st = (
        mo.md(
            f"Config applied — GT **`_{mosaic_data_cfg['gt_suffix']}`**, "
            f"seed **{mosaic_data_cfg['seed']}**, "
            f"max tiles/block **{mosaic_data_cfg['max_tiles_per_block'] or 'all'}**, "
            f"workers **{mosaic_data_cfg['num_workers']}**, device `{mosaic_device}`"
        )
        if _applied
        else mo.md("Submit **Apply mosaic config** to continue.")
    )
    _st
    print("torch device:", mosaic_device)
    return mosaic_data_cfg, mosaic_device, torch


@app.cell
def _():
    def mosaic_canonical_source_file(val):
        """Pair S2 short `source_file` with GT long `CHM_<...>_d<YYYYMMDD>_10m_224` style names."""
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

    _c = mosaic_canonical_source_file("CHM_614_66_pos2_i0_j1_d20260310_10m_224")
    print("mosaic key canonical example:", _c, "(expect 614_66_pos2_i0_j1)")
    return (mosaic_canonical_source_file,)


@app.cell
def _(mo):
    mo.md("""
    ## 1 — Discover blocks and split (70 / 15 / 15)
    """)
    return


@app.cell
def _(mo):
    mosaic_idx_btn = mo.ui.run_button(label="Load mosaic index & split")
    mosaic_idx_btn
    return (mosaic_idx_btn,)


@app.cell
def _(mo, mosaic_canonical_source_file, mosaic_data_cfg, mosaic_idx_btn):
    import random
    from pathlib import Path as _Path

    import pandas as _pd

    mo.stop(mosaic_data_cfg is None, mo.md("Apply the mosaic config first."))
    mo.stop(not mosaic_idx_btn.value, mo.md("Click **Load mosaic index & split**."))

    _s2_dir = _Path(mosaic_data_cfg["s2_mosaic_dir"])
    _gt_dir = _Path(mosaic_data_cfg["gt_mosaic_dir"])
    _suf = mosaic_data_cfg["gt_suffix"]

    mosaic_s2_paths = {}
    for _p in _s2_dir.glob("S2_mosaic_*.parquet"):
        _bid = _p.stem.replace("S2_mosaic_", "")
        mosaic_s2_paths[_bid] = _p

    mosaic_gt_paths = {}
    for _p in _gt_dir.glob(f"CHM_*_{_suf}.parquet"):
        _stem = _p.stem
        _suffix = f"_{_suf}"
        if _stem.endswith(_suffix):
            _bid = _stem[4 : -len(_suffix)]
            mosaic_gt_paths[_bid] = _p

    _common = sorted(set(mosaic_s2_paths.keys()) & set(mosaic_gt_paths.keys()))
    mo.stop(
        len(_common) == 0,
        mo.md("No overlapping S2/GT mosaic blocks — check `data/s2_mosaic` and `data/gt_mosaic`."),
    )
    print(f"Blocks with both S2 and GT mosaic: {len(_common)}")

    mo.stop(
        len(_common) < 3,
        mo.md("Need **≥3** overlapping mosaic blocks for train / val / test split."),
    )

    _rng = random.Random(mosaic_data_cfg["seed"])
    _rng.shuffle(_common)
    _n = len(_common)
    _idx_tr = max(1, min(int(0.70 * _n), _n - 2))
    _idx_va = max(_idx_tr + 1, min(int(0.85 * _n), _n - 1))
    mosaic_train_blocks = _common[:_idx_tr]
    mosaic_val_blocks = _common[_idx_tr:_idx_va]
    mosaic_test_blocks = _common[_idx_va:]

    _cap = mosaic_data_cfg["max_tiles_per_block"]

    def _tile_keys_for_block_list(block_ids):
        """Intersect on canonical keys (S2 short form vs GT CHM_..._dDATE_...)."""
        _keys = []
        for _bid in block_ids:
            _s2_col = _pd.read_parquet(mosaic_s2_paths[_bid], columns=["source_file"])["source_file"]
            _gt_col = _pd.read_parquet(mosaic_gt_paths[_bid], columns=["source_file"])["source_file"]
            _s2_sf = set(_s2_col.map(mosaic_canonical_source_file))
            _gt_sf = set(_gt_col.map(mosaic_canonical_source_file))
            _ufs = sorted(_s2_sf & _gt_sf)
            if not _ufs:
                print(f"warning: no overlapping S2/GT tiles for block {_bid} — skipped")
                continue
            _rng.shuffle(_ufs)
            if _cap and _cap > 0:
                _ufs = _ufs[:_cap]
            for _ck in _ufs:
                _keys.append((_bid, _ck))
        return _keys

    mosaic_train_tile_keys = _tile_keys_for_block_list(mosaic_train_blocks)
    mosaic_val_tile_keys = _tile_keys_for_block_list(mosaic_val_blocks)
    mosaic_test_tile_keys = _tile_keys_for_block_list(mosaic_test_blocks)

    print(
        f"Split: train={len(mosaic_train_blocks)} bl / {len(mosaic_train_tile_keys)} tiles | "
        f"val={len(mosaic_val_blocks)} bl / {len(mosaic_val_tile_keys)} tiles | "
        f"test={len(mosaic_test_blocks)} bl / {len(mosaic_test_tile_keys)} tiles"
    )
    return (
        mosaic_gt_paths,
        mosaic_s2_paths,
        mosaic_test_tile_keys,
        mosaic_train_tile_keys,
        mosaic_val_tile_keys,
    )


@app.cell
def _(mo):
    mo.md("""
    ## 2 — Dataset (mosaic parquets → tensors)
    """)
    return


@app.cell
def _(mosaic_canonical_source_file, np, torch):
    import numpy as _np
    import pandas as _pd
    from torch.utils.data import Dataset

    MOSAIC_S2_BANDS_SATLAS = [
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

    class MosaicS2CHMDataset(Dataset):
        """Lazy-load parquet per block; reconstruct one mosaic tile per `source_file`."""

        def __init__(self, tile_keys, s2_paths, gt_paths, seed_offset: int = 0):
            self.tile_keys = list(tile_keys)
            self.s2_paths = s2_paths
            self.gt_paths = gt_paths
            self._s2_cache = {}
            self._gt_cache = {}
            self._rng = _np.random.default_rng(seed_offset)

        def _fill_raster(self, sub_df, value_col, h: int, w: int):
            _arr = _np.zeros((h, w), dtype=_np.float32)
            _ri = sub_df["row_index"].to_numpy()
            _ci = sub_df["col_index"].to_numpy()
            _vals = sub_df[value_col].to_numpy(dtype=np.float32)
            # GT can be at finer native resolution than S2; drop out-of-grid indices.
            _mask = (_ri >= 0) & (_ri < h) & (_ci >= 0) & (_ci < w)
            if not _mask.all():
                _ri = _ri[_mask]
                _ci = _ci[_mask]
                _vals = _vals[_mask]
            _arr[_ri, _ci] = _vals
            return _arr

        def __len__(self):
            return len(self.tile_keys)

        def __getitem__(self, idx):
            _bid, _ck = self.tile_keys[idx]
            if _bid not in self._s2_cache:
                self._s2_cache[_bid] = _pd.read_parquet(self.s2_paths[_bid])
            if _bid not in self._gt_cache:
                self._gt_cache[_bid] = _pd.read_parquet(self.gt_paths[_bid])
            _s2_df = self._s2_cache[_bid]
            _gt_df = self._gt_cache[_bid]
            _ck_s = str(_ck).strip()
            _s2_sub = _s2_df[_s2_df["source_file"].map(mosaic_canonical_source_file) == _ck_s]
            _gt_sub = _gt_df[_gt_df["source_file"].map(mosaic_canonical_source_file) == _ck_s]
            if _s2_sub.empty or _gt_sub.empty:
                raise KeyError(f"Missing tile {_bid} canonical={_ck_s}")

            # S2 defines the (10 m) grid; any GT pixels outside it are filtered in _fill_raster.
            _h = int(_s2_sub["row_index"].max()) + 1
            _w = int(_s2_sub["col_index"].max()) + 1
            _bands = []
            for _b in MOSAIC_S2_BANDS_SATLAS:
                _bands.append(self._fill_raster(_s2_sub, _b, _h, _w))
            _s2 = _np.stack(_bands, axis=0)
            _s2 = _np.clip(_s2 / SATLAS_DN_SCALE, 0.0, 1.0).astype(_np.float32)

            _gt = self._fill_raster(_gt_sub, "canopy_height_m", _h, _w)
            _gt = _np.clip(_gt, 0.0, None)

            _x = torch.from_numpy(_s2)
            _y = torch.from_numpy(_gt[None, :, :])
            return _x, _y

    print(
        "MosaicS2CHMDataset defined | Satlas bands:",
        len(MOSAIC_S2_BANDS_SATLAS),
        "| dn scale",
        SATLAS_DN_SCALE,
    )
    return (MosaicS2CHMDataset,)


@app.cell
def _(
    MosaicS2CHMDataset,
    mo,
    mosaic_data_cfg,
    mosaic_gt_paths,
    mosaic_s2_paths,
    mosaic_test_tile_keys,
    mosaic_train_tile_keys,
    mosaic_val_tile_keys,
):
    mo.stop(mosaic_data_cfg is None, mo.md("Apply mosaic config first."))

    _nw = mosaic_data_cfg["num_workers"]
    _ds_tr = MosaicS2CHMDataset(
        mosaic_train_tile_keys,
        mosaic_s2_paths,
        mosaic_gt_paths,
        seed_offset=mosaic_data_cfg["seed"],
    )
    _ds_va = MosaicS2CHMDataset(
        mosaic_val_tile_keys,
        mosaic_s2_paths,
        mosaic_gt_paths,
        seed_offset=mosaic_data_cfg["seed"] + 1,
    )
    _ds_te = MosaicS2CHMDataset(
        mosaic_test_tile_keys,
        mosaic_s2_paths,
        mosaic_gt_paths,
        seed_offset=mosaic_data_cfg["seed"] + 2,
    )

    mo.stop(
        len(_ds_tr) == 0,
        mo.md("Train tile list is empty — increase data or check mosaic files."),
    )
    _xb, _yb = _ds_tr[0]
    print(
        "datasets | train",
        len(_ds_tr),
        "val",
        len(_ds_va),
        "test",
        len(_ds_te),
        "| sample x",
        tuple(_xb.shape),
        "y",
        tuple(_yb.shape),
    )
    mosaic_ds_train = _ds_tr
    mosaic_ds_val = _ds_va
    mosaic_ds_test = _ds_te
    return mosaic_ds_test, mosaic_ds_train, mosaic_ds_val


@app.cell
def _():
    import numpy as np

    return (np,)


@app.cell
def _(mo):
    mo.md("""
    ## 3 — Load frozen Swin-B encoder (Satlas)
    """)
    return


@app.cell
def _():
    import satlaspretrain_models as _spm

    _wm = _spm.Weights()
    # Weights checkpoint is CUDA-serialized; load on CPU then move to device.
    mosaic_encoder = _wm.get_pretrained_model("Sentinel2_SwinB_SI_MS", device="cpu")
    for _p in mosaic_encoder.parameters():
        _p.requires_grad = False
    mosaic_encoder.eval()
    _n_enc = sum(p.numel() for p in mosaic_encoder.parameters())
    _n_tr = sum(p.numel() for p in mosaic_encoder.parameters() if p.requires_grad)
    print(f"Encoder loaded (frozen). Total params {_n_enc:,} | trainable {_n_tr:,}")
    return (mosaic_encoder,)


@app.cell
def _(mo, mosaic_encoder, torch):
    # Match encoder device (CPU after load, or MPS/CUDA after `.to(mosaic_device)` on full model).
    _dev_enc = next(mosaic_encoder.parameters()).device
    _dummy = torch.randn(1, 9, 224, 224, device=_dev_enc)
    mosaic_encoder.eval()
    with torch.no_grad():
        _feats = mosaic_encoder(_dummy)
    _shapes = [tuple(t.shape) for t in _feats]
    print("Encoder dummy 224² → feature map shapes:", _shapes)
    mo.md(f"**Encoder check (224² dummy):** `{_shapes}`")
    return


@app.cell
def _(mo):
    mo.md("""
    ## 4 — Trainable decoder + full model
    """)
    return


@app.cell
def _(torch):
    import torch.nn as nn
    import torch.nn.functional as F_nn

    class MosaicSwinDecoder(nn.Module):
        """Progressive 2× upsample with skips at the three finest Swin stages."""

        def __init__(self):
            super().__init__()
            # inplace=False: avoids MPS backward errors ("view size is not compatible…") with BN+ReLU.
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
            x = F_nn.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = torch.cat([x, F3], dim=1).contiguous()
            x = self.dec1(x)
            x = F_nn.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = torch.cat([x, F2], dim=1).contiguous()
            x = self.dec2(x)
            x = F_nn.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = torch.cat([x, F1], dim=1).contiguous()
            x = self.dec3(x)
            x = F_nn.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = self.dec4(x)
            x = F_nn.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = self.dec5(x)
            x = self.out_conv(x)
            return F_nn.relu(x)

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

    print("MosaicSwinDecoder + MosaicSwinCanopyModel classes defined.")
    return MosaicSwinCanopyModel, MosaicSwinDecoder


@app.cell
def _(
    MosaicSwinCanopyModel,
    MosaicSwinDecoder,
    mo,
    mosaic_device,
    mosaic_encoder,
):
    mosaic_decoder = MosaicSwinDecoder()
    mosaic_swin_model = MosaicSwinCanopyModel(mosaic_encoder, mosaic_decoder).to(mosaic_device)
    _n_tot = sum(p.numel() for p in mosaic_swin_model.parameters())
    _n_dec = sum(p.numel() for p in mosaic_decoder.parameters())
    _n_train = sum(p.numel() for p in mosaic_swin_model.parameters() if p.requires_grad)
    print(f"Full model params: {_n_tot:,} | decoder: {_n_dec:,} | trainable: {_n_train:,}")
    mo.md(
        f"**Params:** total {_n_tot:,} · decoder {_n_dec:,} · **trainable** {_n_train:,} (encoder frozen)"
    )
    return mosaic_decoder, mosaic_swin_model


@app.cell
def _(mo):
    mosaic_train_form = (
        mo.md(
            """
    **Training**

    | | |
    |-|-|
    | Epochs | {epochs} |
    | Batch size | {batch} |
    | Learning rate | {lr} |
    | Weight decay | {wd} |
    | Patience (val MAE) | {patience} |
    | Loss | {loss} |
    | Scheduler | {sched} |
    | Mixed precision (AMP on CUDA/MPS) | {mp} |
    | Val batches per epoch (0 = full val; cap for speed) | {val_batches} |
    | Gradient clip (0 = off) | {gclip} |
    """
        )
        .batch(
            epochs=mo.ui.slider(1, 200, value=40, step=1, show_value=True),
            batch=mo.ui.slider(1, 16, value=4, step=1, show_value=True),
            lr=mo.ui.number(start=1e-6, stop=1e-1, value=1e-3, step=1e-6, label=""),
            wd=mo.ui.number(start=0.0, stop=1e-1, value=1e-4, step=1e-6, label=""),
            patience=mo.ui.slider(1, 50, value=8, step=1, show_value=True),
            loss=mo.ui.dropdown(
                options={"L1 (MAE)": "l1", "Smooth L1 (Huber)": "smooth_l1"},
                value="L1 (MAE)",
                label="",
            ),
            sched=mo.ui.dropdown(
                options={"none": "none", "cosine": "cosine", "plateau": "plateau"},
                value="cosine",
                label="",
            ),
            mp=mo.ui.checkbox(
                label="AMP (faster train on CUDA/MPS; turn off if unstable)",
                value=True,
            ),
            val_batches=mo.ui.slider(0, 128, value=32, step=1, show_value=True),
            gclip=mo.ui.number(start=0.0, stop=10.0, value=1.0, step=0.1, label=""),
        )
        .form(submit_button_label="Apply training config", show_clear_button=True, clear_on_submit=False)
    )
    mosaic_train_form
    return (mosaic_train_form,)


@app.cell
def _(mo, mosaic_train_form):
    _tv = mosaic_train_form.value
    _ok = _tv is not None
    _LOSS_MAP = {"L1 (MAE)": "l1", "Smooth L1 (Huber)": "smooth_l1"}
    mosaic_train_cfg = (
        dict(
            epochs=int(_tv["epochs"]),
            batch_size=int(_tv["batch"]),
            lr=float(_tv["lr"]),
            weight_decay=float(_tv["wd"]),
            patience=int(_tv["patience"]),
            loss_fn=_LOSS_MAP.get(_tv["loss"], "l1"),
            scheduler=str(_tv["sched"]),
            mixed_precision=bool(_tv["mp"]),
            val_max_batches=int(_tv["val_batches"]),
            gradient_clip=float(_tv["gclip"]),
        )
        if _ok
        else None
    )
    _msg = (
        mo.md(
            f"Training config: **{mosaic_train_cfg['epochs']}** epochs, "
            f"batch **{mosaic_train_cfg['batch_size']}**, "
            f"loss `{mosaic_train_cfg['loss_fn']}`, "
            f"sched `{mosaic_train_cfg['scheduler']}`"
        )
        if _ok
        else mo.md("Submit **Apply training config**.")
    )
    _msg
    return (mosaic_train_cfg,)


@app.cell
def _(mo):
    mo.md("""
    ## 5 — Train decoder (encoder frozen)
    """)
    return


@app.cell
def _(mo):
    mosaic_train_btn = mo.ui.run_button(label="Start training")
    mosaic_train_btn
    return (mosaic_train_btn,)


@app.cell
def _(
    mo,
    mosaic_data_cfg,
    mosaic_device,
    mosaic_ds_test,
    mosaic_ds_train,
    mosaic_ds_val,
    mosaic_swin_model,
    mosaic_train_btn,
    mosaic_train_cfg,
    torch,
):
    import copy
    import time

    import torch.nn.functional as F_mosaic_train

    from canopy_height_modal_compare.data_pipeline import evaluate as mosaic_evaluate
    from canopy_height_modal_compare.data_pipeline import (
        evaluate_residuals_style as mosaic_evaluate_residuals_style,
    )
    from canopy_height_modal_compare.data_pipeline import make_lr_scheduler as mosaic_make_lr_scheduler
    from canopy_height_modal_compare.data_pipeline import lr_scheduler_step as mosaic_lr_scheduler_step
    from torch.utils.data import DataLoader as MosaicDataLoader

    mo.stop(mosaic_train_cfg is None, mo.md("Apply training config first."))

    mosaic_train_history = None
    mosaic_test_metrics = None
    mosaic_test_metrics_residuals = None

    if not mosaic_train_btn.value:
        print("Click **Start training** to fit the decoder.")
    else:
        _cfg = mosaic_train_cfg
        _bs = _cfg["batch_size"]
        _nw = mosaic_data_cfg["num_workers"]
        _pin = mosaic_device.type == "cuda"
        _dl_tr = MosaicDataLoader(
            mosaic_ds_train,
            batch_size=_bs,
            shuffle=True,
            drop_last=len(mosaic_ds_train) >= _bs,
            num_workers=_nw,
            pin_memory=_pin,
            persistent_workers=_nw > 0,
        )
        _dl_va = MosaicDataLoader(
            mosaic_ds_val,
            batch_size=_bs,
            shuffle=False,
            num_workers=_nw,
            pin_memory=_pin,
            persistent_workers=_nw > 0,
        )
        _dl_te = MosaicDataLoader(
            mosaic_ds_test,
            batch_size=_bs,
            shuffle=False,
            num_workers=_nw,
            pin_memory=_pin,
            persistent_workers=_nw > 0,
        )

        if _cfg["loss_fn"] == "smooth_l1":
            _criterion = torch.nn.SmoothL1Loss()
        else:
            _criterion = torch.nn.L1Loss()

        _opt = torch.optim.AdamW(
            mosaic_swin_model.decoder.parameters(),
            lr=_cfg["lr"],
            weight_decay=_cfg["weight_decay"],
        )
        _sched = mosaic_make_lr_scheduler(
            _opt,
            {
                "scheduler": _cfg["scheduler"],
                "epochs": _cfg["epochs"],
                "lr": _cfg["lr"],
                "min_lr": 1e-6,
            },
        )
        _use_amp_cuda = _cfg["mixed_precision"] and mosaic_device.type == "cuda"
        _use_autocast = _cfg["mixed_precision"] and mosaic_device.type in ("cuda", "mps")
        _ac_dt = mosaic_device.type if mosaic_device.type in ("cuda", "mps") else "cpu"
        _scaler = torch.amp.GradScaler(enabled=_use_amp_cuda)
        _gclip = _cfg["gradient_clip"] or 0.0
        _vmax = _cfg.get("val_max_batches") or 0
        _val_mb = None if int(_vmax) == 0 else int(_vmax)

        mosaic_swin_model.train()
        mosaic_swin_model.encoder.eval()
        print(
            f"speed: AMP autocast={_use_autocast} ({_ac_dt})  GradScaler={_use_amp_cuda}  "
            f"val_batches={'all' if _val_mb is None else _val_mb}  num_workers={_nw}"
        )

        _hist = {k: [] for k in ["loss", "val_MAE", "val_RMSE", "val_R2", "lr"]}
        _best_mae = float("inf")
        _best_sd = None
        _pat = 0
        _stopped = _cfg["epochs"]

        for _ep in range(_cfg["epochs"]):
            _t0 = time.time()
            _run_loss = 0.0
            _n_batches = 0
            for _xb, _yb in _dl_tr:
                _xb = _xb.to(mosaic_device)
                _yb = _yb.to(mosaic_device)
                _opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=_ac_dt, enabled=_use_autocast):
                    _pred = mosaic_swin_model(_xb)
                    if _pred.shape != _yb.shape:
                        _pred = F_mosaic_train.interpolate(
                            _pred, _yb.shape[-2:], mode="bilinear", align_corners=False
                        )
                    _loss = _criterion(_pred, _yb)
                if _use_amp_cuda:
                    _scaler.scale(_loss).backward()
                    if _gclip > 0:
                        _scaler.unscale_(_opt)
                        torch.nn.utils.clip_grad_norm_(mosaic_swin_model.decoder.parameters(), _gclip)
                    _scaler.step(_opt)
                    _scaler.update()
                else:
                    _loss.backward()
                    if _gclip > 0:
                        torch.nn.utils.clip_grad_norm_(mosaic_swin_model.decoder.parameters(), _gclip)
                    _opt.step()
                _run_loss += float(_loss.item())
                _n_batches += 1

            _avg_loss = _run_loss / max(_n_batches, 1)
            _vm = mosaic_evaluate(
                mosaic_swin_model,
                _dl_va,
                mosaic_device,
                max_batches=_val_mb,
            )
            _lr_now = _opt.param_groups[0]["lr"]
            mosaic_lr_scheduler_step(_sched, val_mae=_vm["MAE"])

            _hist["loss"].append(_avg_loss)
            _hist["val_MAE"].append(_vm["MAE"])
            _hist["val_RMSE"].append(_vm["RMSE"])
            _hist["val_R2"].append(_vm["R2"])
            _hist["lr"].append(_lr_now)

            if _vm["MAE"] < _best_mae:
                _best_mae = _vm["MAE"]
                _best_sd = copy.deepcopy(mosaic_swin_model.decoder.state_dict())
                _pat = 0
            else:
                _pat += 1

            print(
                f"ep {_ep+1:>3}/{_cfg['epochs']} | loss={_avg_loss:.4f} | "
                f"val MAE={_vm['MAE']:.3f} | no_improve {_pat}/{_cfg['patience']} | {time.time()-_t0:.0f}s"
            )

            if _pat >= _cfg["patience"]:
                _stopped = _ep + 1
                print(f"early stop @ epoch {_stopped}")
                break

        if _best_sd is not None:
            mosaic_swin_model.decoder.load_state_dict(_best_sd)
        _hist["stopped_epoch"] = _stopped

        mosaic_test_metrics = mosaic_evaluate(mosaic_swin_model, _dl_te, mosaic_device)
        mosaic_test_metrics_residuals = mosaic_evaluate_residuals_style(
            mosaic_swin_model, _dl_te, mosaic_device
        )
        print(
            f"TEST (all GT≥0)  MAE={mosaic_test_metrics['MAE']:.3f}  RMSE={mosaic_test_metrics['RMSE']:.3f}  "
            f"R2={mosaic_test_metrics['R2']:.4f}"
        )
        _mr = mosaic_test_metrics_residuals
        print(
            f"TEST (residuals app — GT≥1.5 m)  MAE={_mr['MAE']:.3f}  RMSE={_mr['RMSE']:.3f}  "
            f"ME={_mr['ME']:+.3f}  MAE_veg={_mr['MAE_veg']:.3f}  n={_mr['n_pixels_ge_veg_min']:,}"
        )

        mosaic_train_history = _hist
    return mosaic_test_metrics, mosaic_test_metrics_residuals, mosaic_train_history


@app.cell
def _(mo):
    mo.md("""
    ## 6 — Learning curves
    """)
    return


@app.cell
def _(mo, mosaic_train_cfg, mosaic_train_history):
    import matplotlib.pyplot as _plt
    import numpy as _np

    mo.stop(mosaic_train_cfg is None, mo.md("Train first."))
    mo.stop(mosaic_train_history is None, mo.md("No history."))

    _h = mosaic_train_history
    _ep = _np.arange(1, len(_h["loss"]) + 1)
    _fig, _ax = _plt.subplots(1, 2, figsize=(11, 3.5))
    _ax[0].plot(_ep, _h["loss"], label="train loss")
    _ax[0].set_xlabel("epoch")
    _ax[0].set_ylabel("loss")
    _ax[0].legend()
    _ax[1].plot(_ep, _h["val_MAE"], color="tab:orange", label="val MAE (m)")
    _ax[1].set_xlabel("epoch")
    _ax[1].set_ylabel("MAE (m)")
    _ax[1].legend()
    _st = int(_h.get("stopped_epoch", mosaic_train_cfg["epochs"]))
    if _st < mosaic_train_cfg["epochs"]:
        for _a in _ax:
            _a.axvline(_st, ls="--", color="grey", alpha=0.6)
    _fig.suptitle("Frozen Swin-B + decoder")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## 7 — Prediction panel (first test batch)
    """)
    return


@app.cell
def _(mo, mosaic_device, mosaic_ds_test, mosaic_swin_model, torch):
    import matplotlib.pyplot as _plt
    import numpy as _np
    import torch.nn.functional as F_mosaic_pred

    from torch.utils.data import DataLoader as _DL

    mo.stop(len(mosaic_ds_test) == 0, mo.md("No test tiles."))

    _dl = _DL(mosaic_ds_test, batch_size=1, shuffle=False, num_workers=0)
    _x, _gt = next(iter(_dl))
    mosaic_swin_model.eval()
    with torch.no_grad():
        _pred = mosaic_swin_model(_x.to(mosaic_device))
    if _pred.shape != _gt.shape:
        _pred = F_mosaic_pred.interpolate(_pred, _gt.shape[-2:], mode="bilinear", align_corners=False)
    _g0 = _gt[0, 0].cpu().numpy()
    _p0 = _pred[0, 0].cpu().numpy()

    _rgb = _x[0, [2, 1, 0]].cpu().numpy().transpose(1, 2, 0)
    _vis = _np.zeros_like(_rgb)
    for _c in range(3):
        _b = _rgb[..., _c]
        _lo, _hi = _np.percentile(_b, [2, 98])
        _vis[..., _c] = _np.clip((_b - _lo) / max(_hi - _lo, 1e-6), 0.0, 1.0)
    _vis = _np.clip(_vis, 0.0, 1.0) ** 0.7

    _fig, _ax = _plt.subplots(1, 4, figsize=(16, 3.5))
    _ax[0].imshow(_g0, cmap="viridis")
    _ax[0].set_title("GT height (m)")
    _ax[0].axis("off")
    _ax[1].imshow(_p0, cmap="viridis")
    _ax[1].set_title("Prediction")
    _ax[1].axis("off")
    _ax[2].imshow(_p0 - _g0, cmap="RdBu_r", vmin=-10, vmax=10)
    _ax[2].set_title("Error")
    _ax[2].axis("off")
    _ax[3].imshow(_vis)
    _ax[3].set_title("S2 RGB (Satlas norm)")
    _ax[3].axis("off")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo, mosaic_data_cfg, mosaic_device, mosaic_ds_test, mosaic_swin_model, torch):
    """Full test metrics inline (no `canopy_height_modal_compare` import). Outputs one markdown table."""
    import warnings

    import numpy as _np
    import torch.nn.functional as _F
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from torch.utils.data import DataLoader

    mo.stop(mosaic_data_cfg is None, mo.md("Apply mosaic config first."))
    mo.stop(len(mosaic_ds_test) == 0, mo.md("No test tiles."))

    def _ev(model, dl, device, max_batches=None):
        model.eval()
        preds, gts = [], []
        with torch.no_grad():
            for bi, (x, gt) in enumerate(dl):
                if max_batches is not None and bi >= max_batches:
                    break
                p = model(x.to(device))
                if p.shape != gt.shape:
                    p = _F.interpolate(p, gt.shape[-2:], mode="bilinear", align_corners=False)
                preds.append(p.cpu().numpy())
                gts.append(gt.numpy())
        if not preds:
            warnings.warn("eval: no batches", stacklevel=2)
            z = float("nan")
            return dict(MAE=z, RMSE=z, ME=z, R2=z, MAE_veg=z)
        pf = _np.concatenate([a.ravel() for a in preds])
        gf = _np.concatenate([a.ravel() for a in gts])
        m = gf >= 0
        p, g = pf[m], gf[m]
        vm = g >= 2
        return dict(
            MAE=float(mean_absolute_error(g, p)),
            RMSE=float(np.sqrt(mean_squared_error(g, p))),
            ME=float(np.mean(p - g)),
            R2=float(r2_score(g, p)) if len(g) > 1 else float("nan"),
            MAE_veg=float(mean_absolute_error(g[vm], p[vm])) if vm.sum() > 0 else float("nan"),
        )

    def _ev_res(model, dl, device, max_batches=None, veg_min=1.5, floors=(5, 10, 15, 20, 25, 30)):
        model.eval()
        preds, gts = [], []
        with torch.no_grad():
            for bi, (x, gt) in enumerate(dl):
                if max_batches is not None and bi >= max_batches:
                    break
                p = model(x.to(device))
                if p.shape != gt.shape:
                    p = _F.interpolate(p, gt.shape[-2:], mode="bilinear", align_corners=False)
                preds.append(p.cpu().numpy().ravel())
                gts.append(gt.numpy().ravel())
        if not preds:
            z = float("nan")
            return dict(
                MAE=z,
                RMSE=z,
                ME=z,
                R2=z,
                MAE_veg=z,
                n_pixels_ge_veg_min=0,
                mae_by_gt_floor={t: z for t in floors},
            )
        p = _np.concatenate(preds)
        g = _np.concatenate(gts)
        m_all = _np.isfinite(g) & _np.isfinite(p) & (g >= 0.0)
        m = m_all & (g >= veg_min)
        p_f, g_f = p[m], g[m]
        residual = p_f - g_f
        if residual.size == 0:
            z = float("nan")
            return dict(
                MAE=z,
                RMSE=z,
                ME=z,
                R2=z,
                MAE_veg=z,
                n_pixels_ge_veg_min=0,
                mae_by_gt_floor={t: z for t in floors},
            )
        rmse = float(_np.sqrt(_np.mean(residual**2)))
        mae = float(_np.mean(_np.abs(residual)))
        me = float(_np.mean(residual))
        r2 = float(r2_score(g_f, p_f)) if g_f.size > 1 else float("nan")
        veg2 = g_f >= 2.0
        mae_veg = (
            float(_np.mean(_np.abs(residual[veg2])))
            if _np.any(veg2)
            else float("nan")
        )
        mae_by_gt_floor = {}
        for t in floors:
            fm = g_f > float(t)
            mae_by_gt_floor[t] = (
                float(_np.mean(_np.abs(residual[fm])))
                if _np.any(fm)
                else float("nan")
            )
        return dict(
            MAE=mae,
            RMSE=rmse,
            ME=me,
            R2=r2,
            MAE_veg=mae_veg,
            n_pixels_ge_veg_min=int(residual.size),
            mae_by_gt_floor=mae_by_gt_floor,
        )

    _nw = int(mosaic_data_cfg["num_workers"])
    _pin = mosaic_device.type == "cuda"
    _dl = DataLoader(
        mosaic_ds_test,
        batch_size=4,
        shuffle=False,
        num_workers=_nw,
        pin_memory=_pin,
        persistent_workers=_nw > 0,
    )
    mosaic_swin_model.eval()
    _m0 = _ev(mosaic_swin_model, _dl, mosaic_device)
    _mr = _ev_res(mosaic_swin_model, _dl, mosaic_device)
    _fl = _mr["mae_by_gt_floor"]
    _floor_rows = "\n".join(
        (
            f"| MAE (GT > {t} m) | {_fl[t]:.4f} |"
            if _np.isfinite(_fl[t])
            else f"| MAE (GT > {t} m) | — |"
        )
        for t in (5, 10, 15, 20, 25, 30)
    )
    mo.md(
        f"""
### Test metrics (`testset_residuals_by_resolution` style)

| Metric | Value |
|--------|------:|
| MAE (m), GT ≥ 1.5 m | {_mr['MAE']:.4f} |
| RMSE (m) | {_mr['RMSE']:.4f} |
| ME (m) | {_mr['ME']:+.4f} |
| R² | {_mr['R2']:.4f} |
| MAE veg (GT ≥ 2 m) | {_mr['MAE_veg']:.4f} |
| # pixels (GT ≥ 1.5 m) | {_mr['n_pixels_ge_veg_min']:,} |

{_floor_rows}

---

### Legacy (all GT ≥ 0)

| Metric | Value |
|--------|------:|
| MAE (m) | {_m0['MAE']:.4f} |
| RMSE (m) | {_m0['RMSE']:.4f} |
| R² | {_m0['R2']:.4f} |
| MAE veg (≥2 m) | {_m0['MAE_veg']:.4f} |
"""
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## 8 — Save checkpoint (decoder weights)
    """)
    return


@app.cell
def _(
    REPO_ROOT,
    mo,
    mosaic_data_cfg,
    mosaic_decoder,
    mosaic_test_metrics,
    mosaic_test_metrics_residuals,
    mosaic_train_cfg,
    mosaic_train_history,
    torch,
):
    import csv
    from datetime import datetime
    from pathlib import Path as _Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt
    import numpy as _np

    mo.stop(mosaic_train_cfg is None, mo.md("Nothing to save."))
    mo.stop(mosaic_train_history is None, mo.md("Train before saving."))
    mo.stop(mosaic_test_metrics_residuals is None, mo.md("Train to completion so residuals-style metrics exist."))

    _root = REPO_ROOT / "models" / "canopy_height_checkpoints"
    _run = _root / f"swin_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    _run.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "decoder_state_dict": mosaic_decoder.state_dict(),
            "test_metrics": mosaic_test_metrics,
            "test_metrics_residuals_style": mosaic_test_metrics_residuals,
            "mosaic_data_cfg": mosaic_data_cfg,
            "train_cfg": mosaic_train_cfg,
        },
        _run / "swin_decoder.pt",
    )

    _h = mosaic_train_history
    _rows = list(
        zip(
            range(1, len(_h["loss"]) + 1),
            _h["loss"],
            _h["val_MAE"],
            _h["val_RMSE"],
            _h["val_R2"],
            _h["lr"],
        )
    )
    with open(_run / "training_history.csv", "w", newline="") as _f:
        _w = csv.writer(_f)
        _w.writerow(["epoch", "train_loss", "val_MAE", "val_RMSE", "val_R2", "lr"])
        _w.writerows(_rows)

    _ep = _np.arange(1, len(_h["loss"]) + 1)
    _fig, _ax = _plt.subplots(1, 2, figsize=(11, 3.5))
    _ax[0].plot(_ep, _h["loss"])
    _ax[0].set_title("Train loss")
    _ax[1].plot(_ep, _h["val_MAE"], color="tab:orange")
    _ax[1].set_title("Val MAE")
    _fig.tight_layout()
    _fig.savefig(_run / "learning_curves.png", dpi=150, bbox_inches="tight")
    _plt.close(_fig)

    _cfg_txt = f"""# Swin-B frozen + decoder run

    ## Data
    - gt_suffix: {mosaic_data_cfg["gt_suffix"]}
    - seed: {mosaic_data_cfg["seed"]}

    ## Training
    {mosaic_train_cfg}

    ## Test metrics (legacy `evaluate`, GT≥0)
    {mosaic_test_metrics}

    ## Test metrics (same as `testset_residuals_by_resolution`: GT≥1.5 m headline; MAE_veg GT≥2 m; per-floor MAE)
    {mosaic_test_metrics_residuals}
    """
    (_run / "CONFIG.md").write_text(_cfg_txt, encoding="utf-8")

    print("Saved:", _run)
    mo.md(f"Checkpoint directory: `{_run}`")
    return


if __name__ == "__main__":
    app.run()
