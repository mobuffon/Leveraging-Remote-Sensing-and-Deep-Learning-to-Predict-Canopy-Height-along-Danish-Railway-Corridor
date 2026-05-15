"""Canopy height — modality comparison with **Heavy U-Net (02_02)** (marimo notebook).

Same workflow as ``canopy_height_explore.py``, using ``HeavyUNet`` from
``models/canopy_height_modal_compare/heavy_unet_02_02.py`` (aligned with
``mokr_playground/02_02_HeavyUNnet_Implementation.py``). Tiles are built at
label resolution, so ``heavy_upsample_factor=1`` (no extra in-model SR).

**GT resolution:** 10 m, 5 m, or 2.5 m labels. **Validation:** random or K-fold on train+val.

Start the UI (from repo root):

    marimo edit notebooks/marimo/02_02_canopy_height_explore_heavy.py

https://github.com/marimo-team/marimo
"""

import marimo

__generated_with = "0.22.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import sys
    from pathlib import Path

    REPO_ROOT = Path(__file__).resolve().parents[2]
    _pkg = REPO_ROOT / "models" / "canopy_height_modal_compare"
    if str(_pkg.parent) not in sys.path:
        sys.path.insert(0, str(_pkg.parent))
    return (REPO_ROOT,)


@app.cell
def _(mo):
    mo.md(r"""
    # Canopy Height — Modality Comparison (**Heavy U-Net 02_02**)

    Uses **HeavyUNet** (residual blocks, bottleneck, attention skips). Configure below,
    **Apply config**, then **Load tiles** and **Start training**. The Light U-Net UI is
    ``canopy_height_explore.py`` (unchanged).
    """)
    return


@app.cell
def _(mo):
    data_form = (
        mo.md(
            """
    **Data configuration**

    | | |
    |-|-|
    | GT resolution (label grid) | {gt_resolution} |
    | K-fold (train/val); 1 = random val split | {n_folds} |
    | Fold index (0-based; when K>1) | {fold_index} |
    | Max tiles / block | {max_tiles} |
    | Random seed | {seed} |
    | AE preprocessing | {ae_legacy_symmetric} |
    | S1 parquet inventory | {s1_inventory} |
    """
        )
        .batch(
            gt_resolution=mo.ui.dropdown(
                options={
                    "10 m — 100² (native S2)": "10m",
                    "5 m — 200² (bilinear inputs)": "5m",
                    "2.5 m — 400² (bilinear inputs)": "2_5m",
                },
                # Dict `value=` must be the option *key* (label), not the mapped suffix.
                value="10 m — 100² (native S2)",
                label="",
            ),
            n_folds=mo.ui.slider(1, 10, value=1, step=1, show_value=True),
            fold_index=mo.ui.slider(0, 9, value=0, step=1, show_value=True),
            max_tiles=mo.ui.slider(10, 100, value=100, step=10, show_value=True),
            seed=mo.ui.number(start=0, stop=9999, value=0, step=1, label=""),
            ae_legacy_symmetric=mo.ui.checkbox(
                label="Legacy: AE in [-2,2] only (disable affine to [0,1]; for pre-screening)",
                value=False,
            ),
            s1_inventory=mo.ui.dropdown(
                options={
                    "Single-day — `data/s1_1km` (2 SAR ch: `vv` / `vh`)": "single",
                    "Multi-day — `data/s1_multiday_1km` (stack **4 dates** → 8 SAR ch)": "multiday",
                },
                value="Single-day — `data/s1_1km` (2 SAR ch: `vv` / `vh`)",
                label="",
            ),
        )
        .form(submit_button_label="Apply data config", show_clear_button=True, clear_on_submit=False)
    )
    data_form
    return (data_form,)


@app.cell
def _(REPO_ROOT, data_form, mo):
    import torch

    from canopy_height_modal_compare.data_pipeline import gt_grid_size as _gt_grid_size

    _v = data_form.value
    _applied = _v is not None
    _GT_RES_MAP = {
        "10 m — 100² (native S2)": "10m",
        "5 m — 200² (bilinear inputs)": "5m",
        "2.5 m — 400² (bilinear inputs)": "2_5m",
    }
    _gt_raw = None if not _applied else _v["gt_resolution"]
    _gt_suffix = (
        _GT_RES_MAP.get(_gt_raw, _gt_raw)
        if _gt_raw is not None
        else "10m"
    )

    _S1_INV_LABELS = {
        "Single-day — `data/s1_1km` (2 SAR ch: `vv` / `vh`)": "single",
        "Multi-day — `data/s1_multiday_1km` (stack **4 dates** → 8 SAR ch)": "multiday",
    }

    def _parse_s1_inv(raw):
        if raw in ("single", "multiday"):
            return raw
        return _S1_INV_LABELS.get(raw, "single")

    _s1_inv = _parse_s1_inv(_v["s1_inventory"]) if _applied else "single"

    data_cfg = (
        dict(
            max_tiles_per_block=_v["max_tiles"],
            seed=_v["seed"],
            ae_unit_range=not _v["ae_legacy_symmetric"],
            gt_suffix=_gt_suffix,
            gt_grid_size=_gt_grid_size(_gt_suffix),
            n_folds=int(_v["n_folds"]),
            fold_index=int(_v["fold_index"]),
            s2_dir=str(REPO_ROOT / "data" / "s2_1km"),
            s1_dir=str(
                REPO_ROOT / "data" / ("s1_multiday_1km" if _s1_inv == "multiday" else "s1_1km")
            ),
            s1_use_multiday=_s1_inv == "multiday",
            gt_dir=str(REPO_ROOT / "data" / "gt_1km"),
            ae_dir=str(REPO_ROOT / "data" / "ae_embeddings_10px"),
            ae_bands=["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"],
            prediction_year=2025,
            embed_year=2024,
            mixed_precision=False,
            gradient_clip=1.0,
            num_workers=0,
            heavy_upsample_factor=1,
        )
        if _applied
        else None
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )

    _kf = (
        f" **K-fold** {data_cfg['n_folds']} (fold idx {data_cfg['fold_index']})"
        if _applied and data_cfg["n_folds"] > 1
        else ""
    )
    _s1_note = (
        " · S1 **multiday** (8 SAR ch, d1–d4 stack)"
        if _applied and data_cfg["s1_use_multiday"]
        else ""
    )
    _status = (
        mo.md(
            f"Data config applied — GT **{data_cfg['gt_grid_size']}²** (`_{data_cfg['gt_suffix']}`), "
            f"max tiles/block **{data_cfg['max_tiles_per_block']}**, "
            f"device `{device}`{_kf}{_s1_note}"
        )
        if _applied
        else mo.md("Submit the data form above to continue.")
    )
    _status
    return data_cfg, device, torch


@app.cell
def _(mo):
    mo.md("""
    ## 2 — Load data and temporal split
    """)
    return


@app.cell
def _(mo):
    load_btn = mo.ui.run_button(label="Load tiles")
    load_btn
    return (load_btn,)


@app.cell
def _(data_cfg, device, load_btn, mo):
    mo.stop(data_cfg is None, mo.md("Apply the data config first."))
    mo.stop(not load_btn.value, mo.md("Click **Load tiles** to discover blocks and build tile arrays."))

    from canopy_height_modal_compare.data_pipeline import ALL_VARIANTS, assign_train_val_split, build_all_tiles

    print("Discovering blocks and reading parquets …")
    all_tiles, _ae_map = build_all_tiles(
        s2_dir=data_cfg["s2_dir"],
        s1_dir=data_cfg["s1_dir"],
        gt_dir=data_cfg["gt_dir"],
        ae_dir=data_cfg["ae_dir"],
        gt_suffix=data_cfg["gt_suffix"],
        ae_bands=data_cfg["ae_bands"],
        embed_year=data_cfg["embed_year"],
        variants=list(ALL_VARIANTS),
        max_tiles_per_block=data_cfg["max_tiles_per_block"],
        seed=data_cfg["seed"],
        ae_unit_range=data_cfg["ae_unit_range"],
        s1_use_multiday=data_cfg["s1_use_multiday"],
    )

    # ── temporal split: test = AE y2024 blocks, rest = train + val ──
    test_year = data_cfg["embed_year"]  # 2024
    test_tiles = [t for t in all_tiles if t["ae_year"] == test_year]
    trainval_tiles = [t for t in all_tiles if t["ae_year"] != test_year]

    try:
        train_tiles, val_tiles, split_desc = assign_train_val_split(
            trainval_tiles,
            seed=data_cfg["seed"],
            n_folds=data_cfg["n_folds"],
            fold_index=data_cfg["fold_index"],
        )
    except ValueError as _e:
        mo.stop(True, mo.md(f"Could not build train/val split — {_e}"))

    ae_years = sorted({t["ae_year"] for t in all_tiles if t["ae_year"] is not None})
    _n_all = len(all_tiles)
    _pct = lambda k: f"{100 * k / _n_all:.1f}%" if _n_all else "—"
    split_info = (
        f"**GT:** `_{data_cfg['gt_suffix']}` → **{data_cfg['gt_grid_size']}×{data_cfg['gt_grid_size']}** px per tile  ·  "
        f"{split_desc}\n\n"
        f"| Split | Tiles | % of all |\n"
        f"|-------|------:|-----:|\n"
        f"| Train | {len(train_tiles):,} | {_pct(len(train_tiles))} |\n"
        f"| Val   | {len(val_tiles):,} | {_pct(len(val_tiles))} |\n"
        f"| Test  | {len(test_tiles):,} | {_pct(len(test_tiles))} |\n"
        f"| **Total** | **{len(all_tiles):,}** | |\n\n"
        f"AE years: {ae_years}  ·  **Test** = AE year **{test_year}**  ·  device: `{device}`"
    )
    mo.md(split_info)
    return test_tiles, train_tiles, val_tiles


@app.cell
def _(mo):
    mo.md("""
    ## 3 — Model and Training Config
    """)
    return


@app.cell
def _(mo):
    train_cfg_form = (
        mo.md(
            """
    **Modality variants**

    {variants}

    ---

    **Optimisation**

    | | |
    |-|-|
    | Epochs | {epochs} |
    | Batch size | {batch_size} |
    | Learning rate | {lr} |
    | Weight decay | {weight_decay} |
    | Loss function | {loss_fn} |
    | Bin-weighted loss | {use_bin_weights} |
    | Early-stop patience | {patience} |
    | Scheduler | {scheduler} |
    | Min LR (× base lr) | {scheduler_min_lr_frac} |
    | Warmup fraction (cosine+warmup) | {lr_warmup_frac} |
    | Step: period / γ | {scheduler_step_size} / {scheduler_step_gamma} |
    | Exponential γ | {scheduler_exp_gamma} |
    | Plateau: patience / factor | {scheduler_plateau_patience} / {scheduler_plateau_factor} |

    ---

    **Auxiliary losses**

    | | |
    |-|-|
    | Gradient auxiliary loss | {use_gradient_loss} |
    | `grad_lambda` | {grad_lambda} |
    | Bias penalty | {use_bias_penalty} |
    | `bias_lambda` | {bias_lambda} |

    ---

    **Augmentation**

    {use_augmentation}

    ---

    **Model architecture (Heavy 02_02)**

    | | |
    |-|-|
    | Base filters | {base_filters} |
    | Depth | {depth} |
    | Dropout (feature 2D) | {dropout} |
    """
        )
        .batch(
            variants=mo.ui.multiselect(
                options=["s2_only", "s1_only", "s1_s2", "ae_only", "ae_s1", "ae_s2", "ae_s1_s2"],
                value=["ae_s1"],
                label="Select modality combinations",
            ),
            epochs=mo.ui.slider(5, 100, value=40, step=5, show_value=True),
            batch_size=mo.ui.dropdown(options={"4": 4, "8": 8, "16": 16, "32": 32}, value="8"),
            lr=mo.ui.number(start=1e-4, stop=1e-1, value=2e-3, step=1e-4, label=""),
            weight_decay=mo.ui.number(start=0.0, stop=1e-2, value=1e-4, step=1e-5, label=""),
            loss_fn=mo.ui.dropdown(options=["mse", "huber", "mae"], value="mse"),
            use_bin_weights=mo.ui.checkbox(label="Enable", value=True),
            patience=mo.ui.slider(2, 30, value=5, show_value=True),
            scheduler=mo.ui.dropdown(
                options=["none", "cosine", "cosine_warmup", "step", "exponential", "plateau"],
                value="cosine",
            ),
            scheduler_min_lr_frac=mo.ui.number(
                start=0.0, stop=0.2, value=0.01, step=0.005, label=""
            ),
            lr_warmup_frac=mo.ui.number(
                start=0.0, stop=0.5, value=0.1, step=0.02, label=""
            ),
            scheduler_step_size=mo.ui.number(start=1, stop=50, value=15, step=1, label=""),
            scheduler_step_gamma=mo.ui.number(start=0.1, stop=1.0, value=0.5, step=0.05, label=""),
            scheduler_exp_gamma=mo.ui.number(start=0.85, stop=0.999, value=0.95, step=0.005, label=""),
            scheduler_plateau_patience=mo.ui.number(start=1, stop=15, value=3, step=1, label=""),
            scheduler_plateau_factor=mo.ui.number(start=0.1, stop=0.9, value=0.5, step=0.05, label=""),
            use_gradient_loss=mo.ui.checkbox(label="Enable edge-aware gradient loss", value=False),
            grad_lambda=mo.ui.number(start=0.0, stop=2.0, value=0.1, step=0.01, label=""),
            use_bias_penalty=mo.ui.checkbox(label="Enable mean-error bias penalty", value=False),
            bias_lambda=mo.ui.number(start=0.0, stop=2.0, value=0.1, step=0.01, label=""),
            use_augmentation=mo.ui.checkbox(label="Enable augmentation (flip / rot / brightness / noise)", value=False),
            base_filters=mo.ui.dropdown(options={"16": 16, "32": 32, "64": 64}, value="32"),
            depth=mo.ui.dropdown(options={"3": 3, "4": 4, "5": 5}, value="4"),
            dropout=mo.ui.number(start=0.0, stop=0.5, value=0.0, step=0.05, label=""),
        )
        .form(submit_button_label="Apply model/training config", show_clear_button=True, clear_on_submit=False)
    )
    train_cfg_form
    return (train_cfg_form,)


@app.cell
def _(data_cfg, device, mo, train_cfg_form):
    _v = train_cfg_form.value
    _applied = _v is not None
    cfg = (
        dict(
            **data_cfg,
            variants=_v["variants"],
            epochs=_v["epochs"],
            batch_size=_v["batch_size"],
            lr=_v["lr"],
            weight_decay=_v["weight_decay"],
            loss_fn=_v["loss_fn"],
            use_bin_weights=_v["use_bin_weights"],
            patience=_v["patience"],
            scheduler=_v["scheduler"],
            scheduler_min_lr_frac=_v["scheduler_min_lr_frac"],
            lr_warmup_frac=_v["lr_warmup_frac"],
            scheduler_step_size=_v["scheduler_step_size"],
            scheduler_step_gamma=_v["scheduler_step_gamma"],
            scheduler_exp_gamma=_v["scheduler_exp_gamma"],
            scheduler_plateau_patience=_v["scheduler_plateau_patience"],
            scheduler_plateau_factor=_v["scheduler_plateau_factor"],
            use_gradient_loss=_v["use_gradient_loss"],
            grad_lambda=_v["grad_lambda"],
            use_bias_penalty=_v["use_bias_penalty"],
            bias_lambda=_v["bias_lambda"],
            use_augmentation=_v["use_augmentation"],
            base_filters=_v["base_filters"],
            depth=_v["depth"],
            dropout=_v["dropout"],
            kernel_size=3,
        )
        if _applied and data_cfg is not None
        else None
    )

    _aux = []
    if _applied and _v["use_gradient_loss"]:
        _aux.append(f"grad λ={_v['grad_lambda']}")
    if _applied and _v["use_bias_penalty"]:
        _aux.append(f"bias λ={_v['bias_lambda']}")
    _aux_txt = " · " + ", ".join(_aux) if _aux else ""
    _status = (
        mo.md(
            f"Model/training config applied — **{len(cfg['variants'])}** variant(s), "
            f"**{cfg['epochs']}** epochs, patience **{cfg['patience']}**, "
            f"device `{device}`{_aux_txt}"
        )
        if _applied and data_cfg is not None
        else mo.md("Load tiles first, then apply the model/training form.")
    )
    _status
    return (cfg,)


@app.cell
def _(mo):
    mo.md("""
    ## 4 — Model architecture (Heavy 02_02)
    """)
    return


@app.cell
def _(cfg, device, mo, train_tiles):
    mo.stop(cfg is None, mo.md("Apply the model/training config first."))
    from canopy_height_modal_compare.data_pipeline import ModalDataset as _MDS0

    _variant = cfg["variants"][0]
    _ds = _MDS0(train_tiles[:1], _variant, n_ae=len(cfg["ae_bands"]))
    _d = cfg["dropout"]
    if _d and float(_d) > 0:
        from canopy_height_modal_compare.heavy_unet_02_02_dropout import (
            HeavyUNetConfigDropout,
            HeavyUNetDropout,
            heavy_model_summary_dropout,
        )

        HeavyModelCls = HeavyUNetDropout
        HeavyCfgCls = HeavyUNetConfigDropout
        _summ = heavy_model_summary_dropout
        _hcfg = HeavyUNetConfigDropout(
            in_channels=_ds.in_channels,
            base_filters=cfg["base_filters"],
            depth=cfg["depth"],
            kernel_size=cfg["kernel_size"],
            dropout=float(_d),
        )
        _model = HeavyUNetDropout(_hcfg, upsample_factor=cfg["heavy_upsample_factor"]).to(device)
    else:
        from canopy_height_modal_compare.heavy_unet_02_02 import (
            HeavyUNet,
            HeavyUNetConfig,
            heavy_model_summary,
        )

        HeavyModelCls = HeavyUNet
        HeavyCfgCls = HeavyUNetConfig
        _summ = heavy_model_summary
        _hcfg = HeavyUNetConfig(
            in_channels=_ds.in_channels,
            base_filters=cfg["base_filters"],
            depth=cfg["depth"],
            kernel_size=cfg["kernel_size"],
        )
        _model = HeavyUNet(_hcfg, upsample_factor=cfg["heavy_upsample_factor"]).to(device)

    _ch_lines = []
    for v in cfg["variants"]:
        _tmp = _MDS0(train_tiles[:1], v, n_ae=len(cfg["ae_bands"]))
        _ch_lines.append(f"| `{v}` | {_tmp.in_channels} |")
    _ch_table = "| Variant | Input channels |\n|---------|---------------:|\n" + "\n".join(_ch_lines)

    mo.md(
        f"```\n{_summ(_model)}\n```\n\n{_ch_table}"
    )
    return HeavyModelCls, HeavyCfgCls


@app.cell
def _(mo):
    mo.md("""
    ## 5 — Training
    """)
    return


@app.cell
def _(mo):
    train_btn = mo.ui.run_button(label="Start training")
    train_btn
    return


@app.cell
def _(
    HeavyModelCls,
    HeavyCfgCls,
    cfg,
    device,
    mo,
    test_tiles,
    torch,
    train_btn,
    train_tiles,
    val_tiles,
):
    mo.stop(cfg is None, mo.md("Apply the model/training config first."))
    mo.stop(not train_btn.value, mo.md("Click **Start training** to fit the selected variants."))

    import copy as _copy
    import time as _time
    from torch.utils.data import DataLoader as _DataLoader

    from canopy_height_modal_compare.data_pipeline import (
        HeightBinWeighter as _HBW,
        ModalDataset as _ModalDataset,
        evaluate as _evaluate,
        lr_scheduler_step as _lr_scheduler_step,
        make_loss as _make_loss,
        make_lr_scheduler as _make_lr_scheduler,
        train_epoch as _train_epoch,
    )

    _n_ae = len(cfg["ae_bands"])
    _aug_kwargs = dict(
        hflip=True, vflip=True, rot90=True,
        brightness=0.1, noise_std=0.01, channel_drop_prob=0.0,
    )

    # Fit bin weighter on training tiles
    _bw = _HBW()
    if cfg["use_bin_weights"]:
        _bw_summary = _bw.fit_tiles(train_tiles)
        print("Bin weights:\n" + _bw_summary)

    models: dict = {}
    results: dict = {}
    histories: dict = {}

    for _variant in cfg["variants"]:
        print("=" * 70)
        print(f"Training variant: {_variant}")

        _ds_tr = _ModalDataset(train_tiles, _variant, n_ae=_n_ae, augment=cfg["use_augmentation"], aug_kwargs=_aug_kwargs)
        _ds_val = _ModalDataset(val_tiles, _variant, n_ae=_n_ae, augment=False)
        _ds_te = _ModalDataset(test_tiles, _variant, n_ae=_n_ae, augment=False)

        _dl_tr = _DataLoader(_ds_tr, batch_size=cfg["batch_size"], shuffle=True, drop_last=True, num_workers=cfg["num_workers"])
        _dl_val = _DataLoader(_ds_val, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])
        _dl_te = _DataLoader(_ds_te, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

        _dr = cfg["dropout"]
        if _dr and float(_dr) > 0:
            _hcfg = HeavyCfgCls(
                in_channels=_ds_tr.in_channels,
                base_filters=cfg["base_filters"],
                depth=cfg["depth"],
                kernel_size=cfg["kernel_size"],
                dropout=float(_dr),
            )
        else:
            _hcfg = HeavyCfgCls(
                in_channels=_ds_tr.in_channels,
                base_filters=cfg["base_filters"],
                depth=cfg["depth"],
                kernel_size=cfg["kernel_size"],
            )
        _model = HeavyModelCls(_hcfg, upsample_factor=cfg["heavy_upsample_factor"]).to(device)
        _opt = torch.optim.AdamW(_model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

        _sch = _make_lr_scheduler(_opt, cfg)

        _scaler = torch.amp.GradScaler(enabled=cfg["mixed_precision"] and device.type == "cuda")
        _lfn = _make_loss(cfg["loss_fn"])

        _history = {k: [] for k in ["loss", "val_MAE", "val_RMSE", "val_R2", "val_MAE_veg", "lr"]}
        _best_mae = float("inf")
        _best_sd = None
        _patience_ctr = 0
        _stopped_epoch = cfg["epochs"]

        for _ep in range(cfg["epochs"]):
            _t0 = _time.time()
            _loss = _train_epoch(
                _model, _dl_tr, _opt, _scaler, _lfn, device,
                bw=_bw if cfg["use_bin_weights"] else None,
                mixed_precision=cfg["mixed_precision"],
                gradient_clip=cfg["gradient_clip"],
                grad_lambda=cfg["grad_lambda"] if cfg["use_gradient_loss"] else 0.0,
                bias_lambda=cfg["bias_lambda"] if cfg["use_bias_penalty"] else 0.0,
            )
            _vm = _evaluate(_model, _dl_val, device)
            _lr = _opt.param_groups[0]["lr"]
            _lr_scheduler_step(_sch, val_mae=_vm["MAE"])

            _history["loss"].append(_loss)
            _history["lr"].append(_lr)
            for _k in ["val_MAE", "val_RMSE", "val_R2", "val_MAE_veg"]:
                _history[_k].append(_vm[_k.replace("val_", "")])

            print(
                f"  ep {_ep+1:>3d}/{cfg['epochs']} | loss={_loss:.4f} | "
                f"val MAE={_vm['MAE']:.3f} RMSE={_vm['RMSE']:.3f} R2={_vm['R2']:.4f} | "
                f"lr={_lr:.1e} | {_time.time()-_t0:.0f}s"
            )

            if _vm["MAE"] < _best_mae:
                _best_mae = _vm["MAE"]
                _best_sd = _copy.deepcopy(_model.state_dict())
                _patience_ctr = 0
            else:
                _patience_ctr += 1

            if _patience_ctr >= cfg["patience"]:
                _stopped_epoch = _ep + 1
                print(f"  >> early stop at epoch {_stopped_epoch} (patience={cfg['patience']})")
                break

        if _best_sd is not None:
            _model.load_state_dict(_best_sd)
        _test_m = _evaluate(_model, _dl_te, device)
        print(f"  >> test MAE={_test_m['MAE']:.3f}  RMSE={_test_m['RMSE']:.3f}  R2={_test_m['R2']:.4f}")

        _history["stopped_epoch"] = _stopped_epoch
        models[_variant] = _model
        results[_variant] = _test_m
        histories[_variant] = _history
    return histories, models, results


@app.cell
def _(mo):
    mo.md("""
    ## 6 — Prediction panels
    """)
    return


@app.cell
def _(cfg, device, mo, models: dict, test_tiles, torch):
    import matplotlib.pyplot as _plt
    import numpy as _np
    import torch.nn.functional as _F
    from torch.utils.data import DataLoader as _DL

    from canopy_height_modal_compare.data_pipeline import ModalDataset as _MDS

    mo.stop(
        not test_tiles,
        mo.md(
            "**No test tiles** — the temporal test split is empty (no tiles with `ae_year == embed_year`). "
            "Check data / years. Training can still finish; test metrics will be NaN."
        ),
    )

    _n_ae = len(cfg["ae_bands"])
    _tabs: dict[str, object] = {}

    for _v, _model in models.items():
        _ds = _MDS(test_tiles, _v, n_ae=_n_ae, augment=False)
        _dl = _DL(_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
        _x_batch, _gt_batch = next(iter(_dl))
        _g0 = _gt_batch[0, 0].numpy()
        _model.eval()
        with torch.no_grad():
            _pred_batch = _model(_x_batch.to(device))
            if _pred_batch.shape != _gt_batch.shape:
                _pred_batch = _F.interpolate(_pred_batch, _gt_batch.shape[-2:], mode="bilinear", align_corners=False)
        _p0 = _pred_batch[0, 0].cpu().numpy()

        _tile = _ds.tiles[0]
        _s2_rgb = _tile["s2"][[2, 1, 0]].astype(_np.float32).transpose(1, 2, 0)
        _rgb = _np.zeros_like(_s2_rgb)
        for _c in range(3):
            _band = _s2_rgb[..., _c]
            _lo, _hi = _np.percentile(_band, [2, 98])
            _rgb[..., _c] = _np.clip((_band - _lo) / max(_hi - _lo, 1e-6), 0.0, 1.0)
        _rgb = _np.clip(_rgb, 0.0, 1.0) ** 0.7

        _ae_img, _ae_title = None, "AE (none)"
        if _tile.get("ae") is not None:
            _ae_img = _tile["ae"].astype(_np.float32).mean(axis=0)
            _lo2, _hi2 = _np.percentile(_ae_img, [2, 98])
            _ae_img = _np.clip((_ae_img - _lo2) / max(_hi2 - _lo2, 1e-6), 0.0, 1.0)
            _ae_title = f"AE mean (y{_tile.get('ae_year', '?')})"

        _fig, _ax = _plt.subplots(1, 5, figsize=(22, 4))
        _ax[0].imshow(_g0, cmap="viridis"); _ax[0].set_title("GT height"); _ax[0].axis("off")
        _ax[1].imshow(_p0, cmap="viridis"); _ax[1].set_title(f"Pred ({_v})"); _ax[1].axis("off")
        _ax[2].imshow(_p0 - _g0, cmap="RdBu_r", vmin=-10, vmax=10); _ax[2].set_title("Error"); _ax[2].axis("off")
        _ax[3].imshow(_rgb); _ax[3].set_title("S2 RGB"); _ax[3].axis("off")
        if _ae_img is not None:
            _ax[4].imshow(_ae_img, cmap="magma")
        else:
            _ax[4].text(0.5, 0.5, "N/A", ha="center", va="center")
        _ax[4].set_title(_ae_title); _ax[4].axis("off")
        _fig.suptitle(f"Block {_tile['block']}  tile ({_tile['tile_row']},{_tile['tile_col']})", fontsize=10)
        _fig.tight_layout()

        _tabs[_v] = _fig

    mo.ui.tabs(_tabs) if len(_tabs) > 1 else list(_tabs.values())[0]
    return


@app.cell
def _(mo):
    mo.md("""
    ## 7 — Learning curves
    """)
    return


@app.cell
def _(cfg, histories: dict, mo):
    import matplotlib.pyplot as _plt
    import numpy as _np

    _figs = {}
    for _v, _h in histories.items():
        _epochs_arr = _np.arange(1, len(_h["loss"]) + 1)
        _fig, _ax = _plt.subplots(1, 2, figsize=(11, 3.5))

        _ax[0].plot(_epochs_arr, _h["loss"], label="train loss")
        _ax[0].set_xlabel("epoch"); _ax[0].set_ylabel("loss"); _ax[0].legend()

        _ax[1].plot(_epochs_arr, _h["val_MAE"], label="val MAE (m)", color="tab:orange")
        _ax[1].set_xlabel("epoch"); _ax[1].set_ylabel("MAE (m)"); _ax[1].legend()

        _stopped = _h.get("stopped_epoch", cfg["epochs"])
        if _stopped < cfg["epochs"]:
            for _a in _ax:
                _a.axvline(_stopped, ls="--", color="grey", alpha=0.6, label=f"early stop @ {_stopped}")
                _a.legend()

        _fig.suptitle(f"Learning curves — {_v}")
        _fig.tight_layout()
        _figs[_v] = _fig

    mo.ui.tabs(_figs) if len(_figs) > 1 else list(_figs.values())[0]
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 8 — Test-set performance

    Held-out **test** tiles (temporal AE split; see load step). Lower error is better;
    **R²** is explained variance on the test set (1.0 = perfect, 0 = mean baseline).
    """)
    return


@app.cell
def _(mo, results: dict, test_tiles):
    mo.stop(
        not results,
        mo.md("Run **Start training** first; test metrics appear here after training finishes."),
    )

    _n = len(test_tiles) if test_tiles else 0
    _rows = "\n".join(
        f"| `{v}` | {m['MAE']:.3f} | {m['RMSE']:.3f} | {m['R2']:.4f} | "
        f"{m['MAE_veg']:.3f} | {m['ME']:+.3f} |"
        for v, m in results.items()
    )
    _best = min(results, key=lambda v: results[v]["MAE"])
    _best_r2 = results[_best]["R2"]

    mo.md(
        f"""
    ### Test metrics (full held-out set)

    *Test split: **{_n:,}** tiles.*

    | Variant | MAE (m) | RMSE (m) | R² | MAE_veg (≥2 m) | ME (bias, m) |
    |---------|--------:|---------:|------:|--------:|--------------:|
    {_rows}

    **Best by test MAE:** `{_best}` (test R²={_best_r2:.4f})
    """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 9 — Save trained models

    Each variant folder includes **`heavy_unet.pt`**, **`CONFIG.md`** (full training + test summary),
    **`training_history.csv`**, **`learning_curves.png`**, and **`prediction_panel.png`**
    (matching the notebook plots). The run root also gets **`RUN_SUMMARY.md`** across variants.
    """)
    return


@app.cell
def _(
    REPO_ROOT,
    cfg,
    device,
    histories: dict,
    mo,
    models: dict,
    results: dict,
    test_tiles,
    torch,
    train_tiles,
    val_tiles,
):

    from datetime import datetime, timezone

    from canopy_height_modal_compare.checkpoint_artifacts import (
        build_variant_config_markdown,
        save_learning_curves_png,
        save_prediction_panel_png,
        save_training_history_csv,
        write_run_summary_markdown,
    )

    _root = REPO_ROOT / "models" / "canopy_height_checkpoints"
    _sub = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    _run_dir = _root / _sub
    _run_dir.mkdir(parents=True, exist_ok=True)

    _nt = len(train_tiles) if train_tiles else 0
    _nv = len(val_tiles) if val_tiles else 0
    _nte = len(test_tiles) if test_tiles else 0

    _paths: dict[str, str] = {}
    for _v, _model in models.items():
        _vdir = _run_dir / _v
        _vdir.mkdir(parents=True, exist_ok=True)

        _hist = histories[_v]
        _in_ch = int(_model.enc0.net[0].in_channels)
        _payload = {
            "variant": _v,
            "in_channels": _in_ch,
            "state_dict": _model.state_dict(),
            "test_metrics": results[_v],
            "epochs_run": len(_hist["loss"]),
            "stopped_epoch": int(_hist.get("stopped_epoch", cfg["epochs"])),
            "gt_suffix": cfg["gt_suffix"],
            "gt_grid_size": cfg["gt_grid_size"],
            "n_folds": cfg["n_folds"],
            "fold_index": cfg["fold_index"],
            "use_gradient_loss": cfg["use_gradient_loss"],
            "grad_lambda": cfg["grad_lambda"],
            "use_bias_penalty": cfg["use_bias_penalty"],
            "bias_lambda": cfg["bias_lambda"],
            "scheduler": cfg["scheduler"],
            "scheduler_min_lr_frac": cfg["scheduler_min_lr_frac"],
            "lr_warmup_frac": cfg["lr_warmup_frac"],
            "scheduler_step_size": cfg["scheduler_step_size"],
            "scheduler_step_gamma": cfg["scheduler_step_gamma"],
            "scheduler_exp_gamma": cfg["scheduler_exp_gamma"],
            "scheduler_plateau_patience": cfg["scheduler_plateau_patience"],
            "scheduler_plateau_factor": cfg["scheduler_plateau_factor"],
            "dropout": cfg["dropout"],
            "ae_unit_range": cfg["ae_unit_range"],
            "s1_dir": cfg["s1_dir"],
            "s1_use_multiday": cfg["s1_use_multiday"],
            "s1_multiday_stack_all": cfg["s1_use_multiday"],
            "s1_n_channels": 8 if cfg["s1_use_multiday"] else 2,
        }
        torch.save(_payload, _vdir / "heavy_unet.pt")

        save_training_history_csv(_hist, _vdir / "training_history.csv")
        save_learning_curves_png(
            _hist, _v, _vdir / "learning_curves.png", max_epochs_cfg=cfg["epochs"]
        )
        save_prediction_panel_png(_model, _v, test_tiles, cfg, device, _vdir / "prediction_panel.png")

        _arch_nm = (
            "HeavyUNetDropout (02_02)"
            if (cfg.get("dropout") and float(cfg["dropout"]) > 0)
            else "HeavyUNet (02_02)"
        )
        _md = build_variant_config_markdown(
            _v,
            cfg,
            device,
            results[_v],
            _hist,
            in_channels=_in_ch,
            n_train_tiles=_nt,
            n_val_tiles=_nv,
            n_test_tiles=_nte,
            architecture_name=_arch_nm,
            checkpoint_filename="heavy_unet.pt",
        )
        (_vdir / "CONFIG.md").write_text(_md, encoding="utf-8")
        _paths[_v] = str(_vdir.resolve())

    write_run_summary_markdown(
        _run_dir,
        cfg,
        device,
        results,
        n_train=_nt,
        n_val=_nv,
        n_test=_nte,
    )

    _listing = "\n".join(f"- `{v}` → `{p}`" for v, p in sorted(_paths.items()))
    mo.md(
        f"""### Checkpoints saved

    **Run directory:** `{_run_dir.resolve()}`

    Per variant: `heavy_unet.pt`, `CONFIG.md`, `training_history.csv`, `learning_curves.png`, `prediction_panel.png`.

    **Run root:** `RUN_SUMMARY.md`

    {_listing}
    """
    )
    return


if __name__ == "__main__":
    app.run()
