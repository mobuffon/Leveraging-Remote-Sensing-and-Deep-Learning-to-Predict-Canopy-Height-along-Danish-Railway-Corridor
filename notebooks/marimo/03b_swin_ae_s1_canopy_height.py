"""Swin-B (S2, frozen) + AE + S1 auxiliary encoder → fused decoder (marimo).

Pairs the Satlas ``Sentinel2_SwinB_SI_MS`` encoder (frozen, 9 S2 bands in Satlas
order) with a HeavyUNet-style residual CNN encoder fed with **AlphaEarth (10 ch)
+ Sentinel-1 VV/VH (2 ch)**. Features are fused per-scale and decoded by the same
progressive U-Net decoder used in ``03_swin_canopy_height.py``.

Inputs are **mosaic** parquets (``data/s2_mosaic``, ``data/s1_mosaic``,
``data/gt_mosaic``) aligned at 224² on a 10 m grid, plus AlphaEarth
``AEEmb_<block>_y<year>_patch10.npz`` cropped by UTM to each 224² tile.

Run interactively:

    marimo edit notebooks/marimo/03b_swin_ae_s1_canopy_height.py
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
    # Canopy height — **frozen Swin-B (S2)** + **trainable AE + S1 encoder**

    **S2 branch (frozen):** 9 Satlas-order bands, `dn / 8160` → clip `[0, 1]`.
    **Aux branch (trainable):** AE (10 ch, clip `[-2, 2]` → `[0, 1]`) + S1 VV/VH
    (2 ch, `(dB + 50) / 55` → clip `[0, 1]`).
    **Fusion:** per-scale `1×1 conv` on `concat(F_swin, F_aux)`.
    **Decoder:** progressive 2× upsample with skip connections.
    """)
    return


@app.cell
def _():
    import subprocess
    import sys as _sys

    try:
        import satlaspretrain_models as _spm  # noqa: F401

        _install_msg = "satlaspretrain_models: OK"
    except ImportError:
        _install_msg = "Installing satlaspretrain-models …"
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

        _install_msg = "satlaspretrain_models: installed"

    print(_install_msg)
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
    mm_data_form = (
        mo.md(
            """
    **Data configuration (mosaic)**

    | | |
    |-|-|
    | GT resolution | {gt_res} |
    | Auxiliary modalities | {aux_sel} |
    | Random seed | {seed} |
    | Max mosaic tiles / block (cap; 0 = all) | {max_tiles} |
    | DataLoader workers | {num_workers} |
    | AE embedding year (prefer; fallback to latest) | {embed_year} |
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
            aux_sel=mo.ui.dropdown(
                options={
                    "AE + S1 (10 + 2 = 12 ch)": "ae_s1",
                    "AE only (10 ch)": "ae",
                    "S1 only (2 ch)": "s1",
                },
                value="AE + S1 (10 + 2 = 12 ch)",
                label="",
            ),
            seed=mo.ui.number(start=0, stop=99999, value=42, step=1, label=""),
            max_tiles=mo.ui.number(start=0, stop=500, value=0, step=1, label=""),
            num_workers=mo.ui.slider(0, 8, value=0, step=1, show_value=True),
            embed_year=mo.ui.number(start=2017, stop=2035, value=2024, step=1, label=""),
        )
        .form(submit_button_label="Apply data config", show_clear_button=True, clear_on_submit=False)
    )
    mm_data_form
    return (mm_data_form,)


@app.cell
def _(REPO_ROOT, mm_data_form, mo):
    import torch

    _v = mm_data_form.value
    _applied = _v is not None
    _GT_MAP = {
        "10 m — 224² labels": "10m",
        "5 m — 448² labels": "5m",
        "2.5 m — 896² labels": "2_5m",
    }
    _raw = None if not _applied else _v["gt_res"]
    _gt_suffix = _GT_MAP.get(_raw, _raw) if _raw is not None else "10m"
    _aux_raw = None if not _applied else _v["aux_sel"]
    _AUX_MAP = {
        "AE + S1 (10 + 2 = 12 ch)": "ae_s1",
        "AE only (10 ch)": "ae",
        "S1 only (2 ch)": "s1",
    }
    _aux_sel = _AUX_MAP.get(_aux_raw, _aux_raw) if _aux_raw is not None else "ae_s1"

    mm_data_cfg = (
        dict(
            gt_suffix=_gt_suffix,
            aux_sel=_aux_sel,
            seed=int(_v["seed"]),
            max_tiles_per_block=int(_v["max_tiles"]),
            num_workers=int(_v["num_workers"]),
            embed_year=int(_v["embed_year"]),
            s2_mosaic_dir=str(REPO_ROOT / "data" / "s2_mosaic"),
            s1_mosaic_dir=str(REPO_ROOT / "data" / "s1_mosaic"),
            gt_mosaic_dir=str(REPO_ROOT / "data" / "gt_mosaic"),
            ae_dir=str(REPO_ROOT / "data" / "ae_embeddings_10px"),
        )
        if _applied
        else None
    )

    mm_device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )

    _st = (
        mo.md(
            f"Applied — GT `_{mm_data_cfg['gt_suffix']}`, aux `{mm_data_cfg['aux_sel']}`, "
            f"seed {mm_data_cfg['seed']}, cap {mm_data_cfg['max_tiles_per_block'] or 'all'}, "
            f"workers {mm_data_cfg['num_workers']}, device `{mm_device}`"
        )
        if _applied
        else mo.md("Submit **Apply data config** to continue.")
    )
    _st
    print("torch device:", mm_device)
    return mm_data_cfg, mm_device, torch


@app.cell
def _():
    def mm_canonical_source_file(val):
        """Pair mosaic S2/S1 short `source_file` with GT long `CHM_<..>_dYYYYMMDD_<res>` style."""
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

    def mm_parse_block_from_key(canon: str) -> str:
        """Block id = first two underscore-separated tokens of e.g. `612_68_pos1_i0_j0`."""
        parts = str(canon).split("_")
        return f"{parts[0]}_{parts[1]}"

    _c = mm_canonical_source_file("CHM_614_66_pos2_i0_j1_d20260310_10m_224")
    print("canonical example:", _c, "→ block", mm_parse_block_from_key(_c))
    return mm_canonical_source_file, mm_parse_block_from_key


@app.cell
def _(mo):
    mo.md("""
    ## 1 — Discover blocks (S2 ∩ S1 ∩ GT ∩ AE) and split 70 / 15 / 15
    """)
    return


@app.cell
def _(mo):
    mm_idx_btn = mo.ui.run_button(label="Load mosaic index & split")
    mm_idx_btn
    return (mm_idx_btn,)


@app.cell
def _(mm_canonical_source_file, mm_data_cfg, mm_idx_btn, mo):
    import random
    import re
    from pathlib import Path as _Path

    import pandas as _pd

    mo.stop(mm_data_cfg is None, mo.md("Apply the data config first."))
    mo.stop(not mm_idx_btn.value, mo.md("Click **Load mosaic index & split**."))

    _s2_dir = _Path(mm_data_cfg["s2_mosaic_dir"])
    _s1_dir = _Path(mm_data_cfg["s1_mosaic_dir"])
    _gt_dir = _Path(mm_data_cfg["gt_mosaic_dir"])
    _ae_dir = _Path(mm_data_cfg["ae_dir"])
    _suf = mm_data_cfg["gt_suffix"]
    _emb_year = int(mm_data_cfg["embed_year"])

    mm_s2_paths = {p.stem.replace("S2_mosaic_", ""): p for p in _s2_dir.glob("S2_mosaic_*.parquet")}
    mm_s1_paths = {p.stem.replace("S1_mosaic_", ""): p for p in _s1_dir.glob("S1_mosaic_*.parquet")}

    mm_gt_paths = {}
    for _p in _gt_dir.glob(f"CHM_*_{_suf}.parquet"):
        _stem = _p.stem
        _suffix = f"_{_suf}"
        if _stem.endswith(_suffix):
            _bid = _stem[4 : -len(_suffix)]
            mm_gt_paths[_bid] = _p

    _AE_RX = re.compile(r"^AEEmb_(\d+_\d+)_y(\d+)_patch10\.npz$")
    _ae_by_block: dict[str, list[tuple[int, _Path]]] = {}
    for _p in _ae_dir.glob("AEEmb_*_patch10.npz"):
        _m = _AE_RX.match(_p.name)
        if not _m:
            continue
        _ae_by_block.setdefault(_m.group(1), []).append((int(_m.group(2)), _p))
    mm_ae_paths: dict[str, dict] = {}
    for _bid, _items in _ae_by_block.items():
        _items = sorted(_items)
        _preferred = [it for it in _items if it[0] == _emb_year]
        _year, _path = _preferred[-1] if _preferred else _items[-1]
        mm_ae_paths[_bid] = {"year": _year, "path": _path}

    _common = sorted(
        set(mm_s2_paths) & set(mm_s1_paths) & set(mm_gt_paths) & set(mm_ae_paths),
        key=lambda b: tuple(int(x) for x in b.split("_")),
    )
    mo.stop(
        len(_common) < 3,
        mo.md(
            f"Need ≥3 blocks with S2 + S1 + GT + AE present; found {len(_common)}."
        ),
    )
    print(f"Blocks with all four modalities: {len(_common)}")

    _rng = random.Random(mm_data_cfg["seed"])
    _rng.shuffle(_common)
    _n = len(_common)
    _idx_tr = max(1, min(int(0.70 * _n), _n - 2))
    _idx_va = max(_idx_tr + 1, min(int(0.85 * _n), _n - 1))
    mm_train_blocks = _common[:_idx_tr]
    mm_val_blocks = _common[_idx_tr:_idx_va]
    mm_test_blocks = _common[_idx_va:]

    _cap = mm_data_cfg["max_tiles_per_block"]

    def _tile_keys_for_block_list(block_ids):
        _keys = []
        for _bid in block_ids:
            _s2_col = _pd.read_parquet(mm_s2_paths[_bid], columns=["source_file"])["source_file"]
            _s1_col = _pd.read_parquet(mm_s1_paths[_bid], columns=["source_file"])["source_file"]
            _gt_col = _pd.read_parquet(mm_gt_paths[_bid], columns=["source_file"])["source_file"]
            _s2 = set(_s2_col.map(mm_canonical_source_file))
            _s1 = set(_s1_col.map(mm_canonical_source_file))
            _gt = set(_gt_col.map(mm_canonical_source_file))
            _ufs = sorted(_s2 & _s1 & _gt)
            if not _ufs:
                print(f"warning: no overlapping S2/S1/GT tiles for block {_bid} — skipped")
                continue
            _rng.shuffle(_ufs)
            if _cap and _cap > 0:
                _ufs = _ufs[:_cap]
            for _ck in _ufs:
                _keys.append((_bid, _ck))
        return _keys

    mm_train_tile_keys = _tile_keys_for_block_list(mm_train_blocks)
    mm_val_tile_keys = _tile_keys_for_block_list(mm_val_blocks)
    mm_test_tile_keys = _tile_keys_for_block_list(mm_test_blocks)
    print(
        f"Split: train {len(mm_train_blocks)} bl / {len(mm_train_tile_keys)} tiles | "
        f"val {len(mm_val_blocks)} bl / {len(mm_val_tile_keys)} tiles | "
        f"test {len(mm_test_blocks)} bl / {len(mm_test_tile_keys)} tiles"
    )
    return (
        mm_ae_paths,
        mm_gt_paths,
        mm_s1_paths,
        mm_s2_paths,
        mm_test_tile_keys,
        mm_train_tile_keys,
        mm_val_tile_keys,
    )


@app.cell
def _(mo):
    mo.md("""
    ## 2 — Dataset (S2 + S1 mosaics + AE crops + GT mosaic → tensors)
    """)
    return


@app.cell
def _(mm_canonical_source_file, torch):
    import numpy as _np
    import pandas as _pd
    from torch.utils.data import Dataset

    MM_S2_BANDS_SATLAS = [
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
    MM_S1_BANDS = ["vv", "vh"]
    MM_SATLAS_DN_SCALE = 8160.0

    class MosaicMultiModalDataset(Dataset):
        """Per-tile stack: ``[S2 (9), AE (n_ae), S1 (2)]`` depending on ``aux_sel``.

        Channel order in the returned tensor is **always** ``S2 first``, then the
        auxiliary block in the order ``AE → S1`` (if both selected). That matches
        :class:`SwinMultiModalCanopyModel`, which splits the first ``n_s2``
        channels for the frozen Swin branch and feeds the remainder to the
        trainable aux CNN.
        """

        def __init__(
            self,
            tile_keys,
            s2_paths,
            s1_paths,
            gt_paths,
            ae_paths,
            aux_sel: str = "ae_s1",
            seed_offset: int = 0,
        ):
            assert aux_sel in ("ae_s1", "ae", "s1"), f"aux_sel {aux_sel!r}"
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
            self._rng = _np.random.default_rng(seed_offset)

        def _fill(self, sub_df, value_col, h, w):
            arr = _np.zeros((h, w), dtype=_np.float32)
            _ri = sub_df["row_index"].to_numpy()
            _ci = sub_df["col_index"].to_numpy()
            # GT can be at finer native resolution than S2 (e.g. 5m GT on a 10m S2 grid);
            # drop any rows whose indices fall outside the (S2-derived) h×w raster.
            _mask = (_ri >= 0) & (_ri < h) & (_ci >= 0) & (_ci < w)
            if not _mask.all():
                _ri = _ri[_mask]
                _ci = _ci[_mask]
                _vals = sub_df[value_col].to_numpy(dtype=_np.float32)[_mask]
            else:
                _vals = sub_df[value_col].to_numpy(dtype=_np.float32)
            arr[_ri, _ci] = _vals
            return arr

        def _load_ae_block(self, bid: str):
            """Return ``(ae_full (H=1000, W=1000, C), meta)`` for this block (cached)."""
            if bid in self._ae_cache:
                return self._ae_cache[bid]
            info = self.ae_paths[bid]
            z = _np.load(info["path"])
            patches = z["patches"]
            assert patches.ndim == 5 and patches.shape[:2] == (100, 100) and patches.shape[2:4] == (10, 10)
            n_ae = int(patches.shape[4])
            ae_full = patches.transpose(0, 2, 1, 3, 4).reshape(1000, 1000, n_ae).astype(_np.float32)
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
        def _ae_crop(ae_full, meta, x_min: float, y_max: float, h: int, w: int):
            """Crop ``(h, w, C)`` AE slab whose top-left pixel center is at ``(x_min, y_max)``.

            AE array index convention: ``row = (top - 5 - y_utm) / res`` (``top`` is
            UTM y of the northern edge; y decreases as row increases).
            ``col = (x_utm - left - 5) / res`` (res = pixel size in m).
            """
            res = meta["res"]
            col_start = int(round((x_min - meta["left"] - res / 2) / res))
            row_start = int(round((meta["top"] - res / 2 - y_max) / res))
            if col_start < 0 or row_start < 0:
                raise ValueError(
                    f"AE crop out of bounds: row_start={row_start}, col_start={col_start}"
                )
            if row_start + h > ae_full.shape[0] or col_start + w > ae_full.shape[1]:
                raise ValueError(
                    f"AE crop exceeds block ({ae_full.shape[:2]}): need "
                    f"[{row_start}:{row_start + h}, {col_start}:{col_start + w}]"
                )
            return ae_full[row_start : row_start + h, col_start : col_start + w, :]

        def __len__(self) -> int:
            return len(self.tile_keys)

        def __getitem__(self, idx):
            bid, ck = self.tile_keys[idx]
            if bid not in self._s2_cache:
                self._s2_cache[bid] = _pd.read_parquet(self.s2_paths[bid])
            if bid not in self._s1_cache:
                self._s1_cache[bid] = _pd.read_parquet(self.s1_paths[bid])
            if bid not in self._gt_cache:
                self._gt_cache[bid] = _pd.read_parquet(self.gt_paths[bid])
            s2_df = self._s2_cache[bid]
            s1_df = self._s1_cache[bid]
            gt_df = self._gt_cache[bid]
            ck_s = str(ck).strip()
            s2_sub = s2_df[s2_df["source_file"].map(mm_canonical_source_file) == ck_s]
            s1_sub = s1_df[s1_df["source_file"].map(mm_canonical_source_file) == ck_s]
            gt_sub = gt_df[gt_df["source_file"].map(mm_canonical_source_file) == ck_s]
            if s2_sub.empty or s1_sub.empty or gt_sub.empty:
                raise KeyError(f"Missing tile {bid} canonical={ck_s}")

            # S2 defines the (10 m) grid that AE/S1/GT share; GT pixels outside are filtered in _fill.
            h = int(max(s2_sub["row_index"].max(), s1_sub["row_index"].max())) + 1
            w = int(max(s2_sub["col_index"].max(), s1_sub["col_index"].max())) + 1

            s2_bands = [self._fill(s2_sub, b, h, w) for b in MM_S2_BANDS_SATLAS]
            s2 = _np.stack(s2_bands, axis=0)
            s2 = _np.clip(s2 / MM_SATLAS_DN_SCALE, 0.0, 1.0).astype(_np.float32)

            s1_bands = [self._fill(s1_sub, b, h, w) for b in MM_S1_BANDS]
            s1 = _np.stack(s1_bands, axis=0)
            s1 = _np.clip((s1 + 50.0) / 55.0, 0.0, 1.0).astype(_np.float32)

            x_min = float(s2_sub["x_utm"].min())
            y_max = float(s2_sub["y_utm"].max())
            ae_full, meta = self._load_ae_block(bid)
            ae_slab = self._ae_crop(ae_full, meta, x_min, y_max, h, w)
            ae = _np.transpose(ae_slab, (2, 0, 1))
            ae = _np.clip(ae, -2.0, 2.0)
            ae = ((ae + 2.0) / 4.0).astype(_np.float32)

            aux_parts = []
            if "ae" in self.aux_sel:
                aux_parts.append(ae)
            if "s1" in self.aux_sel:
                aux_parts.append(s1)
            aux = (
                _np.concatenate(aux_parts, axis=0)
                if len(aux_parts) > 1
                else aux_parts[0]
            )

            x = _np.concatenate([s2, aux], axis=0).astype(_np.float32)

            gt = self._fill(gt_sub, "canopy_height_m", h, w)
            gt = _np.clip(gt, 0.0, None).astype(_np.float32)

            return torch.from_numpy(x), torch.from_numpy(gt[None, :, :])

    print("MosaicMultiModalDataset defined.")
    return (
        MM_S1_BANDS,
        MM_S2_BANDS_SATLAS,
        MosaicMultiModalDataset,
    )


@app.cell
def _(
    MM_S1_BANDS,
    MM_S2_BANDS_SATLAS,
    MosaicMultiModalDataset,
    mm_ae_paths,
    mm_data_cfg,
    mm_gt_paths,
    mm_s1_paths,
    mm_s2_paths,
    mm_test_tile_keys,
    mm_train_tile_keys,
    mm_val_tile_keys,
    mo,
):
    mo.stop(mm_data_cfg is None, mo.md("Apply data config first."))

    _aux_sel = mm_data_cfg["aux_sel"]
    mm_ds_train = MosaicMultiModalDataset(
        mm_train_tile_keys, mm_s2_paths, mm_s1_paths, mm_gt_paths, mm_ae_paths,
        aux_sel=_aux_sel, seed_offset=mm_data_cfg["seed"],
    )
    mm_ds_val = MosaicMultiModalDataset(
        mm_val_tile_keys, mm_s2_paths, mm_s1_paths, mm_gt_paths, mm_ae_paths,
        aux_sel=_aux_sel, seed_offset=mm_data_cfg["seed"] + 1,
    )
    mm_ds_test = MosaicMultiModalDataset(
        mm_test_tile_keys, mm_s2_paths, mm_s1_paths, mm_gt_paths, mm_ae_paths,
        aux_sel=_aux_sel, seed_offset=mm_data_cfg["seed"] + 2,
    )
    mo.stop(len(mm_ds_train) == 0, mo.md("Train tile list is empty."))

    _xb, _yb = mm_ds_train[0]
    _n_s2 = len(MM_S2_BANDS_SATLAS)
    _n_aux = int(_xb.shape[0]) - _n_s2
    mm_channel_cfg = dict(n_s2=int(_n_s2), n_aux=int(_n_aux))
    print(
        "datasets | train",
        len(mm_ds_train),
        "val",
        len(mm_ds_val),
        "test",
        len(mm_ds_test),
        "| sample x",
        tuple(_xb.shape),
        "y",
        tuple(_yb.shape),
        "| channels",
        mm_channel_cfg,
    )
    return mm_channel_cfg, mm_ds_test, mm_ds_train, mm_ds_val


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
    mm_encoder = _wm.get_pretrained_model("Sentinel2_SwinB_SI_MS", device="cpu")
    for _p in mm_encoder.parameters():
        _p.requires_grad = False
    mm_encoder.eval()
    _n_enc = sum(p.numel() for p in mm_encoder.parameters())
    print(f"Encoder loaded (frozen). Total params {_n_enc:,}")
    return (mm_encoder,)


@app.cell
def _(mo):
    mo.md("""
    ## 4 — Build multimodal model (Swin + aux encoder + fusion + decoder)
    """)
    return


@app.cell
def _(mm_channel_cfg, mm_device, mm_encoder, mo):
    from canopy_height_modal_compare.swin_multimodal import (
        SwinMultiModalCanopyModel,
        SwinMultiModalConfig,
        swin_multimodal_summary,
    )

    mm_cfg = SwinMultiModalConfig(
        n_s2=int(mm_channel_cfg["n_s2"]),
        n_aux=int(mm_channel_cfg["n_aux"]),
    )
    mm_model = SwinMultiModalCanopyModel(mm_encoder, mm_cfg).to(mm_device)
    print(swin_multimodal_summary(mm_model))
    mo.md(f"```\n{swin_multimodal_summary(mm_model)}\n```")
    return (mm_model,)


@app.cell
def _(mm_channel_cfg, mm_model, torch):
    _n_in = int(mm_channel_cfg["n_s2"] + mm_channel_cfg["n_aux"])
    _dev = next(mm_model.parameters()).device
    _dummy = torch.randn(1, _n_in, 224, 224, device=_dev)
    mm_model.eval()
    with torch.no_grad():
        _out = mm_model(_dummy)
    print("dummy forward:", tuple(_dummy.shape), "→", tuple(_out.shape))
    return


@app.cell
def _(mo):
    mo.md("""
    ## 5 — Training configuration
    """)
    return


@app.cell
def _(mo):
    mm_train_form = (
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
    | Mixed precision (CUDA/MPS autocast) | {mp} |
    | Val batches per epoch (0 = full val) | {val_batches} |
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
            mp=mo.ui.checkbox(label="AMP autocast", value=True),
            val_batches=mo.ui.slider(0, 128, value=32, step=1, show_value=True),
            gclip=mo.ui.number(start=0.0, stop=10.0, value=1.0, step=0.1, label=""),
        )
        .form(submit_button_label="Apply training config", show_clear_button=True, clear_on_submit=False)
    )
    mm_train_form
    return (mm_train_form,)


@app.cell
def _(mm_train_form, mo):
    _tv = mm_train_form.value
    _ok = _tv is not None
    _LOSS_MAP = {"L1 (MAE)": "l1", "Smooth L1 (Huber)": "smooth_l1"}
    mm_train_cfg = (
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
            f"Training config: **{mm_train_cfg['epochs']}** epochs, "
            f"batch **{mm_train_cfg['batch_size']}**, "
            f"loss `{mm_train_cfg['loss_fn']}`, sched `{mm_train_cfg['scheduler']}`"
        )
        if _ok
        else mo.md("Submit **Apply training config**.")
    )
    _msg
    return (mm_train_cfg,)


@app.cell
def _(mo):
    mo.md("""
    ## 6 — Train (aux encoder + fusion + decoder; Swin stays frozen)
    """)
    return


@app.cell
def _(mo):
    mm_train_btn = mo.ui.run_button(label="Start training")
    mm_train_btn
    return (mm_train_btn,)


@app.cell
def _(
    mm_data_cfg,
    mm_device,
    mm_ds_test,
    mm_ds_train,
    mm_ds_val,
    mm_model,
    mm_train_btn,
    mm_train_cfg,
    mo,
    torch,
):
    import copy
    import time

    import torch.nn.functional as F_mm

    from canopy_height_modal_compare.data_pipeline import evaluate as mm_evaluate
    from canopy_height_modal_compare.data_pipeline import (
        evaluate_residuals_style as mm_evaluate_residuals_style,
    )
    from canopy_height_modal_compare.data_pipeline import (
        lr_scheduler_step as mm_lr_scheduler_step,
    )
    from canopy_height_modal_compare.data_pipeline import (
        make_lr_scheduler as mm_make_lr_scheduler,
    )
    from torch.utils.data import DataLoader as MMDataLoader

    mo.stop(mm_train_cfg is None, mo.md("Apply training config first."))

    mm_history = None
    mm_test_metrics = None
    mm_test_metrics_residuals = None

    if not mm_train_btn.value:
        print("Click **Start training** to fit the aux encoder + fusion + decoder.")
    else:
        _cfg = mm_train_cfg
        _bs = _cfg["batch_size"]
        _nw = mm_data_cfg["num_workers"]
        _pin = mm_device.type == "cuda"
        _dl_tr = MMDataLoader(
            mm_ds_train,
            batch_size=_bs,
            shuffle=True,
            drop_last=len(mm_ds_train) >= _bs,
            num_workers=_nw,
            pin_memory=_pin,
            persistent_workers=_nw > 0,
        )
        _dl_va = MMDataLoader(
            mm_ds_val,
            batch_size=_bs,
            shuffle=False,
            num_workers=_nw,
            pin_memory=_pin,
            persistent_workers=_nw > 0,
        )
        _dl_te = MMDataLoader(
            mm_ds_test,
            batch_size=_bs,
            shuffle=False,
            num_workers=_nw,
            pin_memory=_pin,
            persistent_workers=_nw > 0,
        )

        _criterion = (
            torch.nn.SmoothL1Loss() if _cfg["loss_fn"] == "smooth_l1" else torch.nn.L1Loss()
        )
        _trainable = [p for p in mm_model.parameters() if p.requires_grad]
        _opt = torch.optim.AdamW(
            _trainable, lr=_cfg["lr"], weight_decay=_cfg["weight_decay"]
        )
        _sched = mm_make_lr_scheduler(
            _opt,
            {
                "scheduler": _cfg["scheduler"],
                "epochs": _cfg["epochs"],
                "lr": _cfg["lr"],
                "min_lr": 1e-6,
            },
        )
        _use_amp_cuda = _cfg["mixed_precision"] and mm_device.type == "cuda"
        _use_autocast = _cfg["mixed_precision"] and mm_device.type in ("cuda", "mps")
        _ac_dt = mm_device.type if mm_device.type in ("cuda", "mps") else "cpu"
        _scaler = torch.amp.GradScaler(enabled=_use_amp_cuda)
        _gclip = _cfg["gradient_clip"] or 0.0
        _vmax = int(_cfg.get("val_max_batches") or 0)
        _val_mb = None if _vmax == 0 else _vmax

        mm_model.train()
        mm_model.swin.eval()

        _hist = {k: [] for k in ["loss", "val_MAE", "val_RMSE", "val_R2", "lr"]}
        _best_mae = float("inf")
        _best_sd = None
        _pat = 0
        _stopped = _cfg["epochs"]

        for _ep in range(_cfg["epochs"]):
            _t0 = time.time()
            _run_loss = 0.0
            _nb = 0
            for _xb, _yb in _dl_tr:
                _xb = _xb.to(mm_device)
                _yb = _yb.to(mm_device)
                _opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=_ac_dt, enabled=_use_autocast):
                    _pred = mm_model(_xb)
                    if _pred.shape != _yb.shape:
                        _pred = F_mm.interpolate(
                            _pred, _yb.shape[-2:], mode="bilinear", align_corners=False
                        )
                    _loss = _criterion(_pred, _yb)
                if _use_amp_cuda:
                    _scaler.scale(_loss).backward()
                    if _gclip > 0:
                        _scaler.unscale_(_opt)
                        torch.nn.utils.clip_grad_norm_(_trainable, _gclip)
                    _scaler.step(_opt)
                    _scaler.update()
                else:
                    _loss.backward()
                    if _gclip > 0:
                        torch.nn.utils.clip_grad_norm_(_trainable, _gclip)
                    _opt.step()
                _run_loss += float(_loss.item())
                _nb += 1

            _avg_loss = _run_loss / max(_nb, 1)
            _vm = mm_evaluate(mm_model, _dl_va, mm_device, max_batches=_val_mb)
            _lr_now = _opt.param_groups[0]["lr"]
            mm_lr_scheduler_step(_sched, val_mae=_vm["MAE"])

            _hist["loss"].append(_avg_loss)
            _hist["val_MAE"].append(_vm["MAE"])
            _hist["val_RMSE"].append(_vm["RMSE"])
            _hist["val_R2"].append(_vm["R2"])
            _hist["lr"].append(_lr_now)

            if _vm["MAE"] < _best_mae:
                _best_mae = _vm["MAE"]
                _best_sd = {
                    "aux": copy.deepcopy(mm_model.aux.state_dict()),
                    "fusions": copy.deepcopy(mm_model.fusions.state_dict()),
                    "decoder": copy.deepcopy(mm_model.decoder.state_dict()),
                }
                _pat = 0
            else:
                _pat += 1
            print(
                f"ep {_ep + 1:>3}/{_cfg['epochs']} | loss={_avg_loss:.4f} | "
                f"val MAE={_vm['MAE']:.3f} | no_improve {_pat}/{_cfg['patience']} | "
                f"{time.time() - _t0:.0f}s"
            )
            if _pat >= _cfg["patience"]:
                _stopped = _ep + 1
                print(f"early stop @ epoch {_stopped}")
                break

        if _best_sd is not None:
            mm_model.aux.load_state_dict(_best_sd["aux"])
            mm_model.fusions.load_state_dict(_best_sd["fusions"])
            mm_model.decoder.load_state_dict(_best_sd["decoder"])
        _hist["stopped_epoch"] = _stopped

        mm_test_metrics = mm_evaluate(mm_model, _dl_te, mm_device)
        mm_test_metrics_residuals = mm_evaluate_residuals_style(mm_model, _dl_te, mm_device)
        print(
            f"TEST (all GT≥0)  MAE={mm_test_metrics['MAE']:.3f}  "
            f"RMSE={mm_test_metrics['RMSE']:.3f}  R2={mm_test_metrics['R2']:.4f}"
        )
        _mr = mm_test_metrics_residuals
        print(
            f"TEST (residuals app — GT≥1.5 m)  MAE={_mr['MAE']:.3f}  "
            f"RMSE={_mr['RMSE']:.3f}  ME={_mr['ME']:+.3f}  MAE_veg={_mr['MAE_veg']:.3f}  "
            f"n={_mr['n_pixels_ge_veg_min']:,}"
        )
        mm_history = _hist
    return mm_history, mm_test_metrics, mm_test_metrics_residuals


@app.cell
def _(mo):
    mo.md("""
    ## 7 — Learning curves
    """)
    return


@app.cell
def _(mm_history, mm_train_cfg, mo):
    import matplotlib.pyplot as _plt
    import numpy as _np

    mo.stop(mm_train_cfg is None, mo.md("Train first."))
    mo.stop(mm_history is None, mo.md("No history."))

    _h = mm_history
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
    _st = int(_h.get("stopped_epoch", mm_train_cfg["epochs"]))
    if _st < mm_train_cfg["epochs"]:
        for _a in _ax:
            _a.axvline(_st, ls="--", color="grey", alpha=0.6)
    _fig.suptitle("Swin-B (frozen) + AE+S1 aux encoder + decoder")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## 8 — Prediction panel (first test tile)
    """)
    return


@app.cell
def _(mm_channel_cfg, mm_device, mm_ds_test, mm_model, mo, torch):
    import matplotlib.pyplot as _plt
    import numpy as _np
    import torch.nn.functional as F_mm_pred
    from torch.utils.data import DataLoader as _DL

    mo.stop(len(mm_ds_test) == 0, mo.md("No test tiles."))
    _dl = _DL(mm_ds_test, batch_size=1, shuffle=False, num_workers=0)
    _x, _gt = next(iter(_dl))
    mm_model.eval()
    with torch.no_grad():
        _pred = mm_model(_x.to(mm_device))
    if _pred.shape != _gt.shape:
        _pred = F_mm_pred.interpolate(_pred, _gt.shape[-2:], mode="bilinear", align_corners=False)
    _g0 = _gt[0, 0].cpu().numpy()
    _p0 = _pred[0, 0].cpu().numpy()

    _n_s2 = int(mm_channel_cfg["n_s2"])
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
def _(mo):
    mo.md("""
    ## 9 — Save checkpoint (aux + fusion + decoder)
    """)
    return


@app.cell
def _(
    REPO_ROOT,
    mm_data_cfg,
    mm_history,
    mm_model,
    mm_test_metrics,
    mm_test_metrics_residuals,
    mm_train_cfg,
    mo,
    torch,
):
    import csv
    from datetime import datetime
    from pathlib import Path as _Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt
    import numpy as _np

    mo.stop(mm_train_cfg is None, mo.md("Nothing to save."))
    mo.stop(mm_history is None, mo.md("Train before saving."))
    mo.stop(
        mm_test_metrics_residuals is None,
        mo.md("Train to completion so residuals-style metrics exist."),
    )

    _root = REPO_ROOT / "models" / "canopy_height_checkpoints"
    _run = _root / f"swin_mm_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    _run.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "aux_state_dict": mm_model.aux.state_dict(),
            "fusions_state_dict": mm_model.fusions.state_dict(),
            "decoder_state_dict": mm_model.decoder.state_dict(),
            "cfg": dict(n_s2=mm_model.cfg.n_s2, n_aux=mm_model.cfg.n_aux),
            "mm_data_cfg": mm_data_cfg,
            "train_cfg": mm_train_cfg,
            "test_metrics": mm_test_metrics,
            "test_metrics_residuals_style": mm_test_metrics_residuals,
        },
        _run / "swin_mm.pt",
    )

    _h = mm_history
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

    _cfg_txt = f"""# Swin-B frozen + AE+S1 aux encoder + decoder run

## Data
- gt_suffix: {mm_data_cfg["gt_suffix"]}
- aux_sel: {mm_data_cfg["aux_sel"]}
- seed: {mm_data_cfg["seed"]}
- embed_year: {mm_data_cfg["embed_year"]}

## Model channels
- n_s2: {mm_model.cfg.n_s2}
- n_aux: {mm_model.cfg.n_aux}

## Training
{mm_train_cfg}

## Test metrics (legacy `evaluate`, GT≥0)
{mm_test_metrics}

## Test metrics (residuals-style: GT≥1.5 m headline; MAE_veg GT≥2 m; per-floor MAE)
{mm_test_metrics_residuals}
"""
    (_run / "CONFIG.md").write_text(_cfg_txt, encoding="utf-8")

    print("Saved:", _run)
    mo.md(f"Checkpoint directory: `{_run}`")
    return


if __name__ == "__main__":
    app.run()
