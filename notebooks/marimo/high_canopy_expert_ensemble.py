"""Base + high-canopy expert ensemble on the test set (Marimo).

Loads a **base** checkpoint (e.g. from ``canopy_height_checkpoints``) and an **expert** checkpoint from
``high_canopy_expert_checkpoints``, runs MC Dropout on the expert, and reports merged metrics.

Split into two stages so the expensive data + model loading is cached:

1. **Load data + models** — click once to build the test DataLoader (capped at
   ``Max test blocks``, default 9) and load both checkpoints onto the device.
2. **Run ensemble** — evaluate with the selected certainty threshold / blend
   margin / sweep. Re-click to re-evaluate without reloading data.

From repo root::

    marimo edit notebooks/marimo/high_canopy_expert_ensemble.py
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
    _models = REPO_ROOT / "models"
    if str(_models) not in sys.path:
        sys.path.insert(0, str(_models))

    import torch

    from high_canopy_expert.ensemble_inference import evaluate_ensemble, prepare_ensemble

    return Path, REPO_ROOT, evaluate_ensemble, prepare_ensemble, torch


@app.cell
def _(mo):
    mo.md(r"""
    # High-canopy expert — ensemble inference

    Point **base** at any ``light_unet.pt`` / ``heavy_unet.pt`` under ``models/canopy_height_checkpoints/…`` and
    **expert** at the expert run under ``models/high_canopy_expert_checkpoints/…``.

    Uses MC Dropout on the expert and gates merges by height + certainty.

    **AlphaEarth scaling:** many older checkpoints omit ``ae_unit_range`` in the ``.pt`` payload. Use **AE inputs**
    below to match training: **[0, 1]** (default pipeline) vs **legacy [-2, 2]** in the tensor. A wrong choice
    ruins the base model even if weights load.
    """)
    return


@app.cell
def _(REPO_ROOT, mo):
    _default_base = REPO_ROOT / "models/canopy_height_checkpoints/run_20260404_111007/ae_s1/heavy_unet.pt"
    _default_expert = REPO_ROOT / "models/canopy_height_checkpoints/high_canopy_expert_checkpoints/run_20260416_174109_ae_s1_heavy_unet.pt"
    form = (
        mo.md(
            """
    ## 1) Data + model loading

    | | |
    |-|-|
    | Base checkpoint | {base_ckpt} |
    | Expert checkpoint | {expert_ckpt} |
    | Height threshold override (m, blank=from expert) | {h_thr} |
    | MC passes | {mc_passes} |
    | Batch size | {batch_size} |
    | Max test blocks | {max_blocks} |
    | Max tiles per block | {max_tiles_per_block} |
    | AE inputs (match training) | {ae_scaling} |
    """
        )
        .batch(
            base_ckpt=mo.ui.text(label="", value=str(_default_base)),
            expert_ckpt=mo.ui.text(label="", value=str(_default_expert)),
            h_thr=mo.ui.text(label="", value=""),
            mc_passes=mo.ui.slider(5, 50, value=20, step=1, show_value=True),
            batch_size=mo.ui.dropdown(options={"4": 4, "8": 8, "16": 16}, value="8"),
            max_blocks=mo.ui.number(start=1, stop=200, value=9, step=1, label=""),
            max_tiles_per_block=mo.ui.number(start=1, stop=200, value=100, step=1, label=""),
            ae_scaling=mo.ui.dropdown(
                options={
                    "Auto (read .pt if present; else [0,1] + warn)": "auto",
                    "Force AE → [0, 1]": "unit",
                    "Force legacy AE in [-2, 2]": "legacy",
                },
                value="Auto (read .pt if present; else [0,1] + warn)",
            ),
        )
        .form(submit_button_label="Apply loading options", show_clear_button=True, clear_on_submit=False)
    )
    form
    return (form,)


@app.cell
def _(mo):
    load_btn = mo.ui.run_button(label="Load data + models")
    load_btn
    return (load_btn,)


@app.cell
def _(Path, REPO_ROOT, form, load_btn, mo, prepare_ensemble, torch):
    mo.stop(form.value is None, mo.md("Apply the form above (paths must exist on disk)."))
    mo.stop(not load_btn.value, mo.md("Click **Load data + models** to prepare the ensemble."))

    _v = form.value
    _base = Path(_v["base_ckpt"].strip())
    _exp = Path(_v["expert_ckpt"].strip())
    _ht = _v["h_thr"].strip()
    _h_thr = float(_ht) if _ht else None

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )

    _ae = _v["ae_scaling"]
    _ae_override: bool | None
    if _ae == "auto":
        _ae_override = None
    elif _ae == "unit":
        _ae_override = True
    else:
        _ae_override = False

    ctx = prepare_ensemble(
        repo=REPO_ROOT,
        base_ckpt=_base,
        expert_ckpt=_exp,
        device=device,
        batch_size=int(_v["batch_size"]),
        mc_passes=int(_v["mc_passes"]),
        height_threshold=_h_thr,
        data_root=None,
        seed=0,
        max_tiles_per_block=int(_v["max_tiles_per_block"]),
        max_test_blocks=int(_v["max_blocks"]),
        base_arch="auto",
        expert_arch="auto",
        dropout_fallback=0.1,
        ae_unit_range_override=_ae_override,
    )

    mo.md(
        f"**Loaded.** variant=`{ctx.variant}` · test blocks=**{ctx.n_test_blocks}** · "
        f"test tiles=**{ctx.n_test_tiles}** · height threshold=**{ctx.height_threshold:.1f} m** · "
        f"MC passes=**{ctx.mc_passes}** · device=`{device}`."
    )
    return (ctx,)


@app.cell
def _(mo):
    run_form = (
        mo.md(
            """
    ## 2) Evaluation

    | | |
    |-|-|
    | Certainty threshold (MC std) | {cert} |
    | Blend margin (m, 0=hard) | {blend_margin} |
    | Sweep certainty values | {sweep} |
    | Panel PNG path (optional) | {panel} |
    """
        )
        .batch(
            cert=mo.ui.number(start=0.01, stop=2.0, value=0.1, step=0.01, label=""),
            blend_margin=mo.ui.number(start=0.0, stop=10.0, value=0.0, step=0.5, label=""),
            sweep=mo.ui.checkbox(label="", value=False),
            panel=mo.ui.text(label="", value=""),
        )
        .form(submit_button_label="Apply eval options", show_clear_button=True, clear_on_submit=False)
    )
    run_form
    return (run_form,)


@app.cell
def _(mo):
    run_btn = mo.ui.run_button(label="Run ensemble on test set")
    run_btn
    return (run_btn,)


@app.cell
def _(Path, ctx, evaluate_ensemble, mo, run_btn, run_form):
    mo.stop(run_form.value is None, mo.md("Apply the evaluation form."))
    mo.stop(not run_btn.value, mo.md("Click **Run ensemble**."))

    _rv = run_form.value
    _panel = _rv["panel"].strip()

    evaluate_ensemble(
        ctx,
        certainty_threshold=float(_rv["cert"]),
        blend_margin=float(_rv["blend_margin"]),
        sweep=bool(_rv["sweep"]),
        panel_out=Path(_panel) if _panel else None,
    )
    mo.md("**Done.** See printed metrics above.")
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
