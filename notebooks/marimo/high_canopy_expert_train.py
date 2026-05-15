"""High-canopy expert training (Marimo).

Weights save under ``models/high_canopy_expert_checkpoints/run_* /<variant>/`` (separate from
``canopy_height_checkpoints``).

From repo root::

    marimo edit notebooks/marimo/high_canopy_expert_train.py
"""

from __future__ import annotations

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
    from argparse import Namespace
    from pathlib import Path

    REPO_ROOT = Path(__file__).resolve().parents[2]
    _models = REPO_ROOT / "models"
    if str(_models) not in sys.path:
        sys.path.insert(0, str(_models))

    from high_canopy_expert.training import build_arg_parser, expert_checkpoint_root, run_expert_training

    return Path, REPO_ROOT, Namespace, build_arg_parser, expert_checkpoint_root, run_expert_training, sys


@app.cell
def _(mo):
    mo.md(
        r"""
# High-canopy expert — training

Specialises the U-Net on pixels with tall canopy (configurable height threshold). **Dropout > 0** is required
so MC Dropout works at ensemble time.

**Checkpoints:** `models/high_canopy_expert_checkpoints/run_<UTC>/<variant>/` (not `canopy_height_checkpoints`).
"""
    )
    return


@app.cell
def _(mo):
    form = (
        mo.md(
            """
| | |
|-|-|
| Variant | {variant} |
| Arch | {arch} |
| Height threshold (m) | {height_threshold} |
| Tall loss weight ratio | {tall_ratio} |
| Min tall frac (train tiles) | {min_tall_frac} |
| Dropout | {dropout} |
| Epochs | {epochs} |
| Batch size | {batch_size} |
| LR | {lr} |
| Loss | {loss} |
| GT suffix | {gt_suffix} |
| Embed year (test) | {embed_year} |
| Seed | {seed} |
| K-fold / fold index | {n_folds} / {fold_index} |
| Max tiles / block | {max_tiles} |
| S1 multiday | {s1_multiday} |
| AE legacy [-2,2] only | {ae_legacy} |
| Augmentation | {use_aug} |
| Bin weights (extra) | {use_bin} |
"""
        )
        .batch(
            variant=mo.ui.dropdown(
                options=[
                    "s2_only",
                    "s1_only",
                    "s1_s2",
                    "ae_only",
                    "ae_s1",
                    "ae_s2",
                    "ae_s1_s2",
                ],
                value="ae_s1",
                label="",
            ),
            arch=mo.ui.dropdown(options=["heavy", "light"], value="heavy", label=""),
            height_threshold=mo.ui.number(start=5.0, stop=40.0, value=20.0, step=0.5, label=""),
            tall_ratio=mo.ui.number(start=2.0, stop=20.0, value=8.0, step=0.5, label=""),
            min_tall_frac=mo.ui.number(start=0.0, stop=0.2, value=0.01, step=0.005, label=""),
            dropout=mo.ui.number(start=0.05, stop=0.5, value=0.15, step=0.05, label=""),
            epochs=mo.ui.slider(5, 120, value=60, step=5, show_value=True),
            batch_size=mo.ui.dropdown(options={"4": 4, "8": 8, "16": 16, "32": 32}, value="16"),
            lr=mo.ui.number(start=1e-5, stop=1e-1, value=1e-3, step=1e-4, label=""),
            loss=mo.ui.dropdown(options=["huber", "mse", "mae"], value="huber", label=""),
            gt_suffix=mo.ui.dropdown(
                options={"10m": "10m", "5m": "5m", "2_5m": "2_5m"},
                value="10m",
                label="",
            ),
            embed_year=mo.ui.number(start=2018, stop=2030, value=2024, step=1, label=""),
            seed=mo.ui.number(start=0, stop=9999, value=0, step=1, label=""),
            n_folds=mo.ui.slider(1, 10, value=1, step=1, show_value=True),
            fold_index=mo.ui.slider(0, 9, value=0, step=1, show_value=True),
            max_tiles=mo.ui.slider(10, 100, value=100, step=10, show_value=True),
            s1_multiday=mo.ui.checkbox(label="", value=False),
            ae_legacy=mo.ui.checkbox(label="", value=False),
            use_aug=mo.ui.checkbox(label="", value=False),
            use_bin=mo.ui.checkbox(label="", value=False),
        )
        .form(submit_button_label="Apply config", show_clear_button=True, clear_on_submit=False)
    )
    form
    return (form,)


@app.cell
def _(mo):
    train_btn = mo.ui.run_button(label="Train expert (writes to models/high_canopy_expert_checkpoints/)")
    train_btn
    return (train_btn,)


@app.cell
def _(
    REPO_ROOT,
    Namespace,
    build_arg_parser,
    expert_checkpoint_root,
    form,
    mo,
    run_expert_training,
    train_btn,
):
    mo.stop(form.value is None, mo.md("Apply the config form above."))
    mo.stop(not train_btn.value, mo.md("Click **Train expert** to start (long run)."))

    _v = form.value
    _p = build_arg_parser()
    # Defaults from parser, then override from form
    args = _p.parse_args([])
    args.variant = _v["variant"]
    args.arch = _v["arch"]
    args.height_threshold = float(_v["height_threshold"])
    args.tall_weight_ratio = float(_v["tall_ratio"])
    args.min_tall_frac = float(_v["min_tall_frac"])
    args.dropout = float(_v["dropout"])
    args.epochs = int(_v["epochs"])
    args.batch_size = int(_v["batch_size"])
    args.lr = float(_v["lr"])
    args.loss = str(_v["loss"])
    args.gt_suffix = str(_v["gt_suffix"])
    args.embed_year = int(_v["embed_year"])
    args.seed = int(_v["seed"])
    args.n_folds = int(_v["n_folds"])
    args.fold_index = int(_v["fold_index"])
    args.max_tiles_per_block = int(_v["max_tiles"])
    args.s1_multiday = bool(_v["s1_multiday"])
    args.ae_legacy_symmetric = bool(_v["ae_legacy"])
    args.use_augmentation = bool(_v["use_aug"])
    args.use_bin_weights = bool(_v["use_bin"])
    args.repo_root = REPO_ROOT

    print(f"Expert checkpoint root: {expert_checkpoint_root(REPO_ROOT)}")
    run_expert_training(args, repo=REPO_ROOT)
    mo.md("**Training finished.** Check `models/high_canopy_expert_checkpoints/` for the new `run_*` folder.")
    return


if __name__ == "__main__":
    app.run()
    
