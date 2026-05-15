# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "torch",
#     "matplotlib",
# ]
# ///

"""Band-level input attribution — runs **all** checkpoints (capped), summary table + one cell per model."""

import marimo

__generated_with = "0.22.0"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import sys
    from pathlib import Path

    REPO_ROOT = Path(__file__).resolve().parents[2]
    models_dir = REPO_ROOT / "models"
    if str(models_dir) not in sys.path:
        sys.path.insert(0, str(models_dir))

    from canopy_height_modal_compare.band_focus_utils import (
        BAND_FOCUS_MAX_MODELS,
        plot_band_importance_figure,
    )

    return BAND_FOCUS_MAX_MODELS, REPO_ROOT, plot_band_importance_figure


@app.cell
def _():
    import torch

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )
    return (device,)


@app.cell
def _(BAND_FOCUS_MAX_MODELS, mo):
    mo.md(f"""
    # Band focus (input-channel attribution)

    Configure data below, then **Compute attribution for all checkpoints** — up to **{BAND_FOCUS_MAX_MODELS}** models,
    each in its **own cell** below.

    *Higher bar ⇒ more loss sensitivity (gradient × |input| proxy).*
    """)
    return


@app.cell
def _(mo):
    is_script_mode = mo.app_meta().mode == "script"
    return (is_script_mode,)


@app.cell
def _(mo):
    # Do not use `.form()` — it leaves `.value` as None until submit, so attribution never unlocks.
    data_form = (
        mo.md(
            """
    **Data** (match training runs)

    GT **resolution is taken per checkpoint** from `CONFIG.md` / saved payload (not chosen here).

    | | |
    |-|-|
    | Max tiles / block | {max_tiles} |
    | Random seed | {seed} |
    | AE embed year (test split) | {embed_year} |
    | AE band names (comma-separated) | {ae_bands_csv} |
    | Tiles for attribution | {split_choice} |
    """
        )
        .batch(
            max_tiles=mo.ui.slider(10, 120, value=80, step=10, show_value=True),
            seed=mo.ui.number(start=0, stop=9999, value=0, step=1, label="seed"),
            embed_year=mo.ui.number(start=2018, stop=2030, value=2024, step=1, label="embed_year"),
            ae_bands_csv=mo.ui.text(
                value="A58,A57,A35,A55,A15,A07,A45,A42,A49,A20",
                label="ae_bands_csv",
                full_width=True,
            ),
            split_choice=mo.ui.dropdown(
                options=["val", "test"],
                value="val",
                label="split",
                full_width=True,
            ),
        )
    )

    form_panel = mo.vstack(
        [mo.md("### 1. Data"), data_form],
        align="start",
        gap=0.5,
    )
    form_panel
    return (data_form,)


@app.cell
def _(data_form, is_script_mode, mo):
    form_v = data_form.value
    if is_script_mode and form_v is None:
        ae_bands = ["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"]
        split_attribution = "val"
        tiles_ready = False
    elif form_v is None:
        ae_bands = []
        split_attribution = "val"
        tiles_ready = False
    else:
        ae_bands = [s.strip() for s in form_v["ae_bands_csv"].split(",") if s.strip()]
        split_attribution = str(form_v["split_choice"])
        tiles_ready = len(ae_bands) > 0

    load_msg = mo.md(
        f"**Ready.** Per-checkpoint GT + tile pools are built when you run attribution (cached per GT suffix).  \n"
        f"**Split for attribution:** `{split_attribution}` · **AE bands:** {len(ae_bands)}"
    )
    load_msg
    return ae_bands, split_attribution, tiles_ready


@app.cell
def _(BAND_FOCUS_MAX_MODELS, REPO_ROOT, mo):
    from canopy_height_modal_compare.band_focus_utils import discover_checkpoint_files

    ckpt_root = REPO_ROOT / "models" / "canopy_height_checkpoints"
    found_ckpts = discover_checkpoint_files(ckpt_root)
    checkpoint_labels = [a for a, _ in found_ckpts]
    label_to_path = {a: b for a, b in found_ckpts}

    scan_msg = mo.md(
        f"**Checkpoints:** `{ckpt_root}` → **{len(found_ckpts)}** file(s) (all run, max {BAND_FOCUS_MAX_MODELS})."
        if found_ckpts
        else f"**No** `.pt` files under `{ckpt_root}`."
    )
    scan_msg
    return (label_to_path,)


@app.cell
def _(BAND_FOCUS_MAX_MODELS, mo):
    batch_size = mo.ui.slider(1, 16, value=4, step=1, show_value=True, label="Batch size", full_width=True)
    max_batches = mo.ui.slider(1, 40, value=8, step=1, show_value=True, label="Batches to average per model", full_width=True)
    go = mo.ui.run_button(label="Compute attribution for ALL checkpoints", full_width=True)

    run_panel = mo.vstack(
        [
            mo.md("### 2. Run (all models)"),
            mo.md(
                f"Sorted order, up to **{BAND_FOCUS_MAX_MODELS}**. Raise cap in `band_focus_utils.BAND_FOCUS_MAX_MODELS` "
                "and add slot cells in this file if needed."
            ),
            batch_size,
            max_batches,
            go,
        ],
        align="stretch",
        gap=0.75,
    )
    run_panel
    return batch_size, go, max_batches


@app.cell
def _(
    BAND_FOCUS_MAX_MODELS,
    REPO_ROOT,
    ae_bands,
    batch_size,
    data_form,
    device,
    go,
    is_script_mode,
    label_to_path,
    max_batches,
    mo,
    split_attribution,
    tiles_ready,
):
    import numpy as _np
    from torch.utils.data import DataLoader

    from canopy_height_modal_compare.band_focus_utils import (
        aggregate_importance,
        channel_labels,
        load_model_from_checkpoint,
        read_gt_suffix_for_checkpoint,
    )
    from canopy_height_modal_compare.data_pipeline import (
        ALL_VARIANTS,
        assign_train_val_split,
        build_all_tiles,
        ModalDataset,
    )

    mo.stop(
        not go.value and not is_script_mode,
        mo.md("Press **Compute attribution for ALL checkpoints**."),
    )

    mo.stop(
        not tiles_ready and not is_script_mode,
        mo.md("Load tiles first (submit the form with valid AE bands)."),
    )

    if split_attribution == "test":
        split_name = "test"
    else:
        split_name = "val"

    all_keys = sorted(
        k for k in label_to_path if not str(k).startswith("(no checkpoints")
    )

    if is_script_mode:
        attribution_results = [
            {
                "label": "(script placeholder)",
                "variant": "s2_only",
                "gt_suffix": "10m",
                "names": ["blue", "green", "red"],
                "scores": _np.array([0.2, 0.3, 0.5]),
            }
        ]
    else:
        mo.stop(
            len(all_keys) == 0,
            mo.md("No checkpoint `.pt` files found."),
        )
        _form_v = data_form.value
        mo.stop(
            _form_v is None,
            mo.md("Form value missing — submit **Load tiles** first."),
        )
        attribution_results = []
        n_ae = len(ae_bands)
        tile_cache: dict[str, tuple[list, list, list]] = {}

        def pools_for_gt(gt_suffix: str) -> tuple[list, list, list]:
            if gt_suffix in tile_cache:
                return tile_cache[gt_suffix]
            assert _form_v is not None
            embed_year = int(_form_v["embed_year"])
            all_tiles, _ae_map = build_all_tiles(
                s2_dir=str(REPO_ROOT / "data" / "s2_1km"),
                s1_dir=str(REPO_ROOT / "data" / "s1_1km"),
                gt_dir=str(REPO_ROOT / "data" / "gt_1km"),
                ae_dir=str(REPO_ROOT / "data" / "ae_embeddings_10px"),
                gt_suffix=gt_suffix,
                ae_bands=ae_bands,
                embed_year=embed_year,
                variants=list(ALL_VARIANTS),
                max_tiles_per_block=int(_form_v["max_tiles"]),
                seed=int(_form_v["seed"]),
                ae_unit_range=True,
            )
            test_tiles = [t for t in all_tiles if t.get("ae_year") == embed_year]
            trainval = [t for t in all_tiles if t.get("ae_year") != embed_year]
            train_tiles, val_tiles, _split_desc = assign_train_val_split(
                trainval,
                seed=int(_form_v["seed"]),
                n_folds=1,
                fold_index=0,
            )
            tile_cache[gt_suffix] = (train_tiles, val_tiles, test_tiles)
            return train_tiles, val_tiles, test_tiles

        for ck_label in all_keys[:BAND_FOCUS_MAX_MODELS]:
            ckpt = label_to_path[ck_label]
            gt_suffix = read_gt_suffix_for_checkpoint(ckpt)
            train_tiles, val_tiles, test_tiles = pools_for_gt(gt_suffix)
            if split_name == "test":
                tile_pool = test_tiles
            else:
                tile_pool = val_tiles
            mo.stop(
                len(tile_pool) == 0,
                mo.md(
                    f"No tiles in **{split_name}** for GT `_{gt_suffix}` "
                    f"(checkpoint `{ck_label}`). Check data paths / embed year."
                ),
            )
            variant = ckpt.parent.name
            model, meta = load_model_from_checkpoint(ckpt, device)
            ds = ModalDataset(tile_pool, variant, n_ae=n_ae, augment=False)
            dl = DataLoader(
                ds,
                batch_size=int(batch_size.value),
                shuffle=True,
                num_workers=0,
                drop_last=False,
            )
            imp = aggregate_importance(
                model,
                dl,
                device,
                max_batches=int(max_batches.value),
            )
            scores = imp.detach().float().cpu().numpy()
            band_names = channel_labels(variant, n_ae, ae_bands)
            if len(band_names) != scores.shape[0]:
                raise RuntimeError(
                    f"Channel count mismatch for {ck_label}: labels={len(band_names)} scores={scores.shape[0]}"
                )
            attribution_results.append(
                {
                    "label": ck_label,
                    "variant": variant,
                    "gt_suffix": gt_suffix,
                    "names": band_names,
                    "scores": scores,
                    "meta": meta,
                }
            )
    return attribution_results, split_name


@app.cell
def _(BAND_FOCUS_MAX_MODELS, attribution_results, label_to_path, mo):
    import numpy as np

    n_ckpt = len([k for k in label_to_path if not str(k).startswith("(no checkpoints")])
    overflow = max(0, n_ckpt - BAND_FOCUS_MAX_MODELS)

    if not attribution_results:
        summary_md = mo.md("_(No attribution results yet.)_")
        overflow_out = 0
    else:
        lines = [
            "| # | variant | GT | top-3 bands (normalized) |",
            "|---|---------|----|---------------------------|",
        ]
        for i, one in enumerate(attribution_results):
            s = np.asarray(one["scores"], dtype=np.float64)
            s = s / (s.sum() + 1e-12)
            names = one["names"]
            top = np.argsort(s)[-3:][::-1]
            top_s = ", ".join(f"`{names[j]}` {s[j]:.3f}" for j in top)
            gt = one.get("gt_suffix", "")
            lines.append(f"| {i + 1} | `{one['variant']}` | `{gt}` | {top_s} |")

        extra = ""
        if overflow:
            extra = f"\n\n**Note:** {overflow} checkpoint(s) not run (cap `BAND_FOCUS_MAX_MODELS` = {BAND_FOCUS_MAX_MODELS})."

        summary_md = mo.md(
            "### Summary (all models in this run)\n\n"
            + "\n".join(lines)
            + extra
        )
        overflow_out = overflow

    summary_md
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 0:
        slot0_panel = mo.md("")
    else:
        run0 = attribution_results[0]
        slot0_panel = mo.vstack(
            [
                mo.md(f"### Model 1 — `{run0['variant']}`  \n`{run0['label']}`"),
                plot_band_importance_figure(run0, split_name),
            ],
            gap=0.5,
        )
    slot0_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 1:
        slot1_panel = mo.md("")
    else:
        run1 = attribution_results[1]
        slot1_panel = mo.vstack(
            [
                mo.md(f"### Model 2 — `{run1['variant']}`  \n`{run1['label']}`"),
                plot_band_importance_figure(run1, split_name),
            ],
            gap=0.5,
        )
    slot1_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 2:
        slot2_panel = mo.md("")
    else:
        run2 = attribution_results[2]
        slot2_panel = mo.vstack(
            [
                mo.md(f"### Model 3 — `{run2['variant']}`  \n`{run2['label']}`"),
                plot_band_importance_figure(run2, split_name),
            ],
            gap=0.5,
        )
    slot2_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 3:
        slot3_panel = mo.md("")
    else:
        run3 = attribution_results[3]
        slot3_panel = mo.vstack(
            [
                mo.md(f"### Model 4 — `{run3['variant']}`  \n`{run3['label']}`"),
                plot_band_importance_figure(run3, split_name),
            ],
            gap=0.5,
        )
    slot3_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 4:
        slot4_panel = mo.md("")
    else:
        run4 = attribution_results[4]
        slot4_panel = mo.vstack(
            [
                mo.md(f"### Model 5 — `{run4['variant']}`  \n`{run4['label']}`"),
                plot_band_importance_figure(run4, split_name),
            ],
            gap=0.5,
        )
    slot4_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 5:
        slot5_panel = mo.md("")
    else:
        run5 = attribution_results[5]
        slot5_panel = mo.vstack(
            [
                mo.md(f"### Model 6 — `{run5['variant']}`  \n`{run5['label']}`"),
                plot_band_importance_figure(run5, split_name),
            ],
            gap=0.5,
        )
    slot5_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 6:
        slot6_panel = mo.md("")
    else:
        run6 = attribution_results[6]
        slot6_panel = mo.vstack(
            [
                mo.md(f"### Model 7 — `{run6['variant']}`  \n`{run6['label']}`"),
                plot_band_importance_figure(run6, split_name),
            ],
            gap=0.5,
        )
    slot6_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 7:
        slot7_panel = mo.md("")
    else:
        run7 = attribution_results[7]
        slot7_panel = mo.vstack(
            [
                mo.md(f"### Model 8 — `{run7['variant']}`  \n`{run7['label']}`"),
                plot_band_importance_figure(run7, split_name),
            ],
            gap=0.5,
        )
    slot7_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 8:
        slot8_panel = mo.md("")
    else:
        run8 = attribution_results[8]
        slot8_panel = mo.vstack(
            [
                mo.md(f"### Model 9 — `{run8['variant']}`  \n`{run8['label']}`"),
                plot_band_importance_figure(run8, split_name),
            ],
            gap=0.5,
        )
    slot8_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 9:
        slot9_panel = mo.md("")
    else:
        run9 = attribution_results[9]
        slot9_panel = mo.vstack(
            [
                mo.md(f"### Model 10 — `{run9['variant']}`  \n`{run9['label']}`"),
                plot_band_importance_figure(run9, split_name),
            ],
            gap=0.5,
        )
    slot9_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 10:
        slot10_panel = mo.md("")
    else:
        run10 = attribution_results[10]
        slot10_panel = mo.vstack(
            [
                mo.md(f"### Model 11 — `{run10['variant']}`  \n`{run10['label']}`"),
                plot_band_importance_figure(run10, split_name),
            ],
            gap=0.5,
        )
    slot10_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 11:
        slot11_panel = mo.md("")
    else:
        run11 = attribution_results[11]
        slot11_panel = mo.vstack(
            [
                mo.md(f"### Model 12 — `{run11['variant']}`  \n`{run11['label']}`"),
                plot_band_importance_figure(run11, split_name),
            ],
            gap=0.5,
        )
    slot11_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 12:
        slot12_panel = mo.md("")
    else:
        run12 = attribution_results[12]
        slot12_panel = mo.vstack(
            [
                mo.md(f"### Model 13 — `{run12['variant']}`  \n`{run12['label']}`"),
                plot_band_importance_figure(run12, split_name),
            ],
            gap=0.5,
        )
    slot12_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 13:
        slot13_panel = mo.md("")
    else:
        run13 = attribution_results[13]
        slot13_panel = mo.vstack(
            [
                mo.md(f"### Model 14 — `{run13['variant']}`  \n`{run13['label']}`"),
                plot_band_importance_figure(run13, split_name),
            ],
            gap=0.5,
        )
    slot13_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 14:
        slot14_panel = mo.md("")
    else:
        run14 = attribution_results[14]
        slot14_panel = mo.vstack(
            [
                mo.md(f"### Model 15 — `{run14['variant']}`  \n`{run14['label']}`"),
                plot_band_importance_figure(run14, split_name),
            ],
            gap=0.5,
        )
    slot14_panel
    return


@app.cell
def _(attribution_results, mo, plot_band_importance_figure, split_name):
    if len(attribution_results) <= 15:
        slot15_panel = mo.md("")
    else:
        run15 = attribution_results[15]
        slot15_panel = mo.vstack(
            [
                mo.md(f"### Model 16 — `{run15['variant']}`  \n`{run15['label']}`"),
                plot_band_importance_figure(run15, split_name),
            ],
            gap=0.5,
        )
    slot15_panel
    return


@app.cell
def _(attribution_results, mo):
    from canopy_height_modal_compare.band_focus_utils import attribution_wide_markdown_table

    tbl = attribution_wide_markdown_table(attribution_results)
    full_table_panel = mo.md(
        "### Full table (all channels, ranked)\n\n"
        "Rows are models; **factor_k** is the k-th most important channel, **value_k** its normalized share.\n\n"
        + tbl
    )
    full_table_panel
    return


@app.cell
def _(mo):
    residual_max_batches = mo.ui.slider(
        1,
        80,
        value=20,
        step=1,
        show_value=True,
        label="Test batches per model (residual diagnostics)",
        full_width=True,
    )
    residual_go = mo.ui.run_button(
        label="Compute test residual diagnostics by GT resolution",
        full_width=True,
    )
    panel = mo.vstack(
        [
            mo.md("### Test diagnostics"),
            mo.md(
                "Grouped residual boxplots by **GT resolution** on the **test split**. "
                "Each color is one trained checkpoint."
            ),
            residual_max_batches,
            residual_go,
        ],
        align="stretch",
        gap=0.75,
    )
    panel
    return residual_go, residual_max_batches


@app.cell
def _(
    BAND_FOCUS_MAX_MODELS,
    REPO_ROOT,
    ae_bands,
    attribution_results,
    data_form,
    device,
    is_script_mode,
    label_to_path,
    mo,
    residual_go,
    residual_max_batches,
):
    import matplotlib.pyplot as _plt
    import numpy as _np2
    import torch as _torch2
    import torch.nn.functional as _F2
    from torch.utils.data import DataLoader as _DataLoader2

    from canopy_height_modal_compare.band_focus_utils import (
        load_model_from_checkpoint as _load_model_from_checkpoint2,
        read_gt_suffix_for_checkpoint as _read_gt_suffix_for_checkpoint2,
    )
    from canopy_height_modal_compare.data_pipeline import (
        ALL_VARIANTS as _ALL_VARIANTS2,
        ModalDataset as _ModalDataset2,
        assign_train_val_split as _assign_train_val_split2,
        build_all_tiles as _build_all_tiles2,
    )

    mo.stop(
        not residual_go.value and not is_script_mode,
        mo.md("Press **Compute test residual diagnostics by GT resolution**."),
    )

    if is_script_mode:
        diagnostics_panel = mo.md("_(Script mode placeholder)_")
    else:
        _form_v2 = data_form.value
        mo.stop(
            _form_v2 is None,
            mo.md("Config form not ready — set data options first."),
        )

        _all_keys2 = sorted(k for k in label_to_path if not str(k).startswith("(no checkpoints"))
        if attribution_results:
            _selected_labels2 = [x["label"] for x in attribution_results]
        else:
            _selected_labels2 = _all_keys2[:BAND_FOCUS_MAX_MODELS]

        mo.stop(
            len(_selected_labels2) == 0,
            mo.md("No checkpoints available for diagnostics."),
        )

        _n_ae2 = len(ae_bands)
        _tile_cache2: dict[str, tuple[list, list, list]] = {}

        def _pools_for_gt2(_gt_suffix2: str) -> tuple[list, list, list]:
            if _gt_suffix2 in _tile_cache2:
                return _tile_cache2[_gt_suffix2]
            assert _form_v2 is not None
            _embed_year2 = int(_form_v2["embed_year"])
            _all_tiles2, _ae_map2 = _build_all_tiles2(
                s2_dir=str(REPO_ROOT / "data" / "s2_1km"),
                s1_dir=str(REPO_ROOT / "data" / "s1_1km"),
                gt_dir=str(REPO_ROOT / "data" / "gt_1km"),
                ae_dir=str(REPO_ROOT / "data" / "ae_embeddings_10px"),
                gt_suffix=_gt_suffix2,
                ae_bands=ae_bands,
                embed_year=_embed_year2,
                variants=list(_ALL_VARIANTS2),
                max_tiles_per_block=int(_form_v2["max_tiles"]),
                seed=int(_form_v2["seed"]),
                ae_unit_range=True,
            )
            _test_tiles2 = [t for t in _all_tiles2 if t.get("ae_year") == _embed_year2]
            _trainval2 = [t for t in _all_tiles2 if t.get("ae_year") != _embed_year2]
            _train_tiles2, _val_tiles2, _split_desc2 = _assign_train_val_split2(
                _trainval2,
                seed=int(_form_v2["seed"]),
                n_folds=1,
                fold_index=0,
            )
            _tile_cache2[_gt_suffix2] = (_train_tiles2, _val_tiles2, _test_tiles2)
            return _train_tiles2, _val_tiles2, _test_tiles2

        _bins2 = _np2.arange(0.0, 55.0, 5.0, dtype=_np2.float32)
        _bin_centers2 = 0.5 * (_bins2[:-1] + _bins2[1:])
        _by_gt2: dict[str, list[dict]] = {}

        for _ck_label2 in _selected_labels2:
            _ckpt2 = label_to_path.get(_ck_label2)
            if _ckpt2 is None:
                continue
            _gt_suffix_model2 = _read_gt_suffix_for_checkpoint2(_ckpt2)
            _train_tiles2, _val_tiles2, _test_tiles2 = _pools_for_gt2(_gt_suffix_model2)
            if len(_test_tiles2) == 0:
                continue

            _variant2 = _ckpt2.parent.name
            _model2, _meta2 = _load_model_from_checkpoint2(_ckpt2, device)
            _ds2 = _ModalDataset2(_test_tiles2, _variant2, n_ae=_n_ae2, augment=False)
            _dl2 = _DataLoader2(
                _ds2,
                batch_size=8,
                shuffle=False,
                num_workers=0,
                drop_last=False,
            )

            _pred_parts2: list[_np2.ndarray] = []
            _gt_parts2: list[_np2.ndarray] = []
            with _torch2.no_grad():
                for _i2, (_xb2, _yb2) in enumerate(_dl2):
                    if _i2 >= int(residual_max_batches.value):
                        break
                    _xb2 = _xb2.to(device)
                    _pred2 = _model2(_xb2)
                    if _pred2.shape != _yb2.shape:
                        _pred2 = _F2.interpolate(_pred2, _yb2.shape[-2:], mode="bilinear", align_corners=False)
                    _pred_parts2.append(_pred2.cpu().numpy().ravel())
                    _gt_parts2.append(_yb2.numpy().ravel())

            if not _pred_parts2:
                continue

            _p2 = _np2.concatenate(_pred_parts2)
            _g2 = _np2.concatenate(_gt_parts2)
            _m2 = _np2.isfinite(_g2) & (_g2 >= 0.0)
            _p2 = _p2[_m2]
            _g2 = _g2[_m2]
            _residual2 = _p2 - _g2

            _rmse2 = float(_np2.sqrt(_np2.mean(_residual2 ** 2)))
            _mae2 = float(_np2.mean(_np2.abs(_residual2)))
            _me2 = float(_np2.mean(_residual2))

            _per_bin2: list[_np2.ndarray] = []
            for _lo2, _hi2 in zip(_bins2[:-1], _bins2[1:]):
                _bm2 = (_g2 >= _lo2) & (_g2 < _hi2)
                _vals2 = _residual2[_bm2]
                if _vals2.size > 20000:
                    _vals2 = _vals2[:20000]
                _per_bin2.append(_vals2)

            _by_gt2.setdefault(_gt_suffix_model2, []).append(
                {
                    "label": _ck_label2,
                    "variant": _variant2,
                    "rmse": _rmse2,
                    "mae": _mae2,
                    "me": _me2,
                    "per_bin": _per_bin2,
                }
            )

        _sections2 = [mo.md("### Residual boxplots by resolution (test split)")]
        _cmap2 = _plt.get_cmap("tab20")

        for _gt_suffix_plot2 in sorted(
            _by_gt2.keys(),
            key=lambda x: {"2_5m": 0, "5m": 1, "10m": 2}.get(x, 99),
        ):
            _runs2 = _by_gt2[_gt_suffix_plot2]
            if not _runs2:
                continue
            _fig2, _ax2 = _plt.subplots(1, 1, figsize=(13, 5))
            _n2 = len(_runs2)
            _spread2 = 1.6
            _offsets2 = _np2.linspace(-_spread2, _spread2, _n2) if _n2 > 1 else _np2.array([0.0])
            _width2 = 0.7 * (4.0 / max(4, _n2))
            _legend_labels2 = []

            for _k2, _run2 in enumerate(_runs2):
                _c2 = _cmap2(_k2 % 20)
                _positions2 = _bin_centers2 + _offsets2[_k2]
                _data2 = [_v2 if _v2.size > 0 else _np2.array([_np2.nan]) for _v2 in _run2["per_bin"]]
                _bp2 = _ax2.boxplot(
                    _data2,
                    positions=_positions2,
                    widths=_width2,
                    patch_artist=True,
                    showfliers=False,
                    manage_ticks=False,
                )
                for _box2 in _bp2["boxes"]:
                    _box2.set_facecolor(_c2)
                    _box2.set_alpha(0.65)
                    _box2.set_edgecolor(_c2)
                for _median2 in _bp2["medians"]:
                    _median2.set_color("black")
                    _median2.set_linewidth(1.2)
                for _wk2 in _bp2["whiskers"] + _bp2["caps"]:
                    _wk2.set_color(_c2)
                    _wk2.set_linewidth(1.0)

                _legend_labels2.append(
                    f"{_run2['variant']} ({_run2['label'].split('/')[-1]}) "
                    f"(RMSE: {_run2['rmse']:.2f}, MAE: {_run2['mae']:.2f}, ME: {_run2['me']:+.2f})"
                )

            _ax2.axhline(0.0, color="gray", linewidth=1.0)
            _ax2.set_xlim(0, 50)
            _ax2.set_ylim(-25, 25)
            _ax2.set_xticks(_np2.arange(0, 51, 5))
            _ax2.set_xlabel("GEDI reference height [m]")
            _ax2.set_ylabel("Residuals [m]")
            _ax2.set_title(f"Residuals by reference height — GT `_{_gt_suffix_plot2}`")
            _ax2.grid(True, linestyle="-", alpha=0.25)

            _handles2 = [
                _plt.Line2D([0], [0], color=_cmap2(_j2 % 20), lw=6, alpha=0.65)
                for _j2 in range(_n2)
            ]
            _ax2.legend(_handles2, _legend_labels2, loc="upper right", fontsize=8, frameon=True)
            _fig2.tight_layout()
            _sections2.append(
                mo.vstack([mo.md(f"#### GT `_{_gt_suffix_plot2}`"), _fig2], gap=0.4)
            )

        if len(_sections2) == 1:
            _sections2.append(mo.md("No diagnostics generated (missing test tiles or checkpoints)."))

        diagnostics_panel = mo.vstack(_sections2, gap=0.8)

    diagnostics_panel
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
