# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "torch",
#     "matplotlib",
# ]
# ///

"""Checkpoint test-set residual diagnostics by GT resolution."""

import marimo

__generated_with = "0.22.0"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import os
    import sys
    from pathlib import Path

    def _resolve_repo_root() -> Path:
        """Marimo runs cells from a temp ``__file__``; do not rely on parents of that path."""
        marker = Path("models") / "canopy_height_modal_compare" / "band_focus_utils.py"
        env = os.environ.get("CANOPY_HEIGHT_REPO", "").strip()
        if env:
            root = Path(env).expanduser().resolve()
            if (root / marker).is_file():
                return root
        cwd = Path.cwd().resolve()
        for base in [cwd, *cwd.parents]:
            if (base / marker).is_file():
                return base
        here = Path(__file__).resolve()
        for base in here.parents:
            if (base / marker).is_file():
                return base
        raise RuntimeError(
            "Cannot find repo root (need models/canopy_height_modal_compare/band_focus_utils.py). "
            "Run marimo from the project directory or set CANOPY_HEIGHT_REPO."
        )

    def _purge_canopy_modules_not_from_repo(repo_root: Path) -> None:
        """Drop cached ``canopy_height_modal_compare`` if it came from site-packages.

        Otherwise a stale import wins even after ``sys.path`` points at this repo
        (Marimo / notebook cells often import before path fixes apply).
        """
        root_res = repo_root.resolve()
        for name in list(sys.modules):
            if name != "canopy_height_modal_compare" and not name.startswith(
                "canopy_height_modal_compare."
            ):
                continue
            mod = sys.modules.get(name)
            if mod is None:
                continue
            fn = getattr(mod, "__file__", None)
            if not fn:
                continue
            try:
                Path(fn).resolve().relative_to(root_res)
            except ValueError:
                del sys.modules[name]

    def setup_repo_models_imports(repo_root: Path) -> None:
        """Prefer this repo's ``models/`` on ``sys.path`` and drop foreign cached imports."""
        models_dir = str(repo_root / "models")
        if models_dir in sys.path:
            try:
                sys.path.remove(models_dir)
            except ValueError:
                pass
        sys.path.insert(0, models_dir)
        _purge_canopy_modules_not_from_repo(repo_root)

    REPO_ROOT = _resolve_repo_root()
    setup_repo_models_imports(REPO_ROOT)

    from canopy_height_modal_compare.band_focus_utils import (
        discover_checkpoint_files,
        load_checkpoint_training_meta,
        load_model_from_checkpoint,
        read_gt_suffix_for_checkpoint,
    )

    return (
        Path,
        REPO_ROOT,
        discover_checkpoint_files,
        load_checkpoint_training_meta,
        load_model_from_checkpoint,
        read_gt_suffix_for_checkpoint,
        setup_repo_models_imports,
    )


@app.cell
def _(mo):
    mo.md("""
    # Test-set residual diagnostics

    Evaluate saved checkpoints on their corresponding **test split** and plot
    residual boxplots by reference-height bins, grouped by GT resolution.

    **Test split** loads only blocks whose AlphaEarth stack matches the run’s
    **embed year** (no train/val-year blocks). **Val** still loads the full
    train+val pool so the K-fold / holdout split can be reproduced.

    **Vegetation / comparable metrics:** Overall **MAE**, **RMSE**, and **ME**
    use only pixels with **GT ≥ 1.5 m** (literature-style exclusion of very low
    vegetation / bare). Residual boxplots use the same mask. **MAE (GT ≥ 2 m)**
    is still reported for alignment with ``data_pipeline.evaluate`` /
    ``CONFIG.md``. **Per-floor MAE** reports mean absolute error where **GT is
    strictly above** 5, 10, 15, 20, 25, and 30 m (taller canopy strata). GT resolutions
    follow training: **10 m** (``10m``), **5 m** (``5m``), **2.5 m** (``2_5m``,
    400×400 px per 1 km tile). Sub-meter scores in notes often refer to
    **MAE_veg**, **best val MAE**, or coarser GT; finer labels (5 m, 2.5 m)
    add more edge/detail pixels (overall MAE often higher than 10 m for the
    same model family).

    **AlphaEarth scaling:** Checkpoints saved from the training notebooks now
    store ``ae_unit_range`` in the ``.pt`` payload. This app uses that value
    when present (legacy **[-2, 2]** vs affine **[0, 1]**). Otherwise the
    checkbox applies (older runs trained with *AE legacy symmetric* / no
    [0,1] map need **unchecked**).
    """)
    return


@app.cell
def _(REPO_ROOT, discover_checkpoint_files):
    ckpt_root = REPO_ROOT / "models" / "canopy_height_checkpoints"
    found_ckpts = discover_checkpoint_files(ckpt_root)
    label_to_path = {lab: path for lab, path in found_ckpts}
    return ckpt_root, found_ckpts, label_to_path


@app.cell
def _(ckpt_root, found_ckpts, mo):
    all_labels = [lab for lab, _ in found_ckpts]
    # Pre-select every checkpoint (10 m / 5 m / 2.5 m). A short list hid later
    # ``run_*`` dirs (e.g. 2_5m-only runs) unless you manually added them.
    default_labels = list(all_labels)

    controls = mo.md(
        """
    | | |
    |-|-|
    | Checkpoints | {ckpts} |
    | Data split for diagnostics | {split} |
    | Max test tiles per model (0 = all) | {max_test_tiles} |
    | Max tiles / block (match training) | {max_tiles_per_block} |
    | Random seed (train/val shuffle; default 0) | {seed} |
    | AE → [0,1] if no payload flag (else from checkpoint) | {ae_unit_range} |
    | Batch size | {batch_size} |
    | Max batches per model (0 = all) | {max_batches} |
    | Checkpoint architecture | {ckpt_arch} |
    | Dropout p fallback (if dropout ckpt, payload missing) | {dropout_fb} |
    """
    ).batch(
        ckpts=mo.ui.multiselect(
            options=all_labels,
            value=default_labels,
            label="",
            full_width=True,
        ),
        split=mo.ui.dropdown(
            options=["test", "val"],
            value="test",
            label="",
            full_width=True,
        ),
        max_test_tiles=mo.ui.number(
            start=0,
            stop=5000,
            value=0,
            step=50,
            label="",
            full_width=True,
        ),
        max_tiles_per_block=mo.ui.number(
            start=1,
            stop=500,
            value=100,
            step=1,
            label="",
            full_width=True,
        ),
        seed=mo.ui.number(
            start=0,
            stop=99999,
            value=0,
            step=1,
            label="",
            full_width=True,
        ),
        ae_unit_range=mo.ui.checkbox(
            value=False,
            label="",
        ),
        batch_size=mo.ui.slider(
            1,
            32,
            value=8,
            step=1,
            show_value=True,
            label="",
            full_width=True,
        ),
        max_batches=mo.ui.number(
            start=0,
            stop=2000,
            value=0,
            step=10,
            label="",
            full_width=True,
        ),
        ckpt_arch=mo.ui.dropdown(
            options=["auto", "base", "dropout"],
            value="auto",
            label="",
            full_width=True,
        ),
        dropout_fb=mo.ui.number(
            start=0.01,
            stop=0.5,
            value=0.1,
            step=0.01,
            label="",
            full_width=True,
        ),
    )

    run_btn = mo.ui.run_button(label="Run diagnostics", full_width=True)
    msg = (
        f"Found **{len(all_labels)}** checkpoints under `{ckpt_root}` (all pre-selected; "
        f"trim the multiselect if runs are slow — **2.5 m** tiles are largest)."
        if all_labels
        else f"No checkpoints found under `{ckpt_root}`."
    )
    panel = mo.vstack([mo.md(msg), controls, run_btn], gap=0.7, align="stretch")
    panel
    return controls, run_btn


@app.cell
def _(
    Path,
    REPO_ROOT,
    controls,
    label_to_path,
    load_checkpoint_training_meta,
    load_model_from_checkpoint,
    mo,
    read_gt_suffix_for_checkpoint,
    run_btn,
    setup_repo_models_imports,
):
    setup_repo_models_imports(REPO_ROOT)

    import ast
    import re

    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from canopy_height_modal_compare.data_pipeline import (
        ModalDataset,
        assign_train_val_split,
        build_all_tiles,
    )

    _RX_EMBED = re.compile(
        r"\*\*embed_year\s*/\s*prediction_year:\*\*\s*(\d+)\s*/",
        re.IGNORECASE,
    )
    _RX_VARIANTS = re.compile(
        r"\*\*Variants in this run:\*\*\s*(.+)$",
        re.MULTILINE,
    )
    _RX_VAL_KFOLD = re.compile(
        r"\*\*Validation:\*\*\s*\*\*(\d+)-fold\*\*\s+block CV,\s+\*\*fold\s+\d+\*\*\s+\(index\s+(\d+)\)",
        re.IGNORECASE,
    )
    _RX_SPLIT_COUNTS = re.compile(
        r"\*\*Train:\*\*\s*([\d,]+)\s*·\s*\*\*Val:\*\*\s*([\d,]+)\s*·\s*\*\*Test:\*\*\s*([\d,]+)",
    )

    mo.stop(not run_btn.value, mo.md("Press **Run diagnostics**."))
    mo.stop(len(controls.value["ckpts"]) == 0, mo.md("Select at least one checkpoint."))

    selected_labels = [str(x) for x in controls.value["ckpts"]]
    split_name = str(controls.value["split"])
    max_test_tiles = int(controls.value["max_test_tiles"])
    max_tiles_per_block = int(controls.value["max_tiles_per_block"])
    seed_ui = int(controls.value["seed"])
    ae_unit_range_fallback = bool(controls.value["ae_unit_range"])
    batch_size = int(controls.value["batch_size"])
    max_batches = int(controls.value["max_batches"])
    ckpt_arch = str(controls.value["ckpt_arch"])
    dropout_fb = float(controls.value["dropout_fb"])

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )

    # Cache: bucket by AE-vs-not for block discovery (``ae_s1`` vs ``ae_s2`` share the same block ∩).
    tile_cache: dict[tuple, tuple[list, list]] = {}

    def _parse_cfg_md(
        ckpt_path: Path,
    ) -> tuple[
        int,
        tuple[str, ...],
        int,
        int,
        int | None,
        int | None,
        int | None,
    ]:
        cfg_md = ckpt_path.parent / "CONFIG.md"
        embed_year = 2024
        variants: tuple[str, ...] = (ckpt_path.parent.name,)
        n_folds = 1
        fold_index = 0
        train_count: int | None = None
        test_count: int | None = None
        val_count: int | None = None
        if cfg_md.is_file():
            txt = cfg_md.read_text(encoding="utf-8", errors="replace")
            m_embed = _RX_EMBED.search(txt)
            if m_embed:
                embed_year = int(m_embed.group(1))
            m_variants = _RX_VARIANTS.search(txt)
            if m_variants:
                raw = m_variants.group(1).strip()
                try:
                    wrapped = raw if raw.startswith("[") else f"[{raw}]"
                    vals = ast.literal_eval(wrapped)
                    if isinstance(vals, list) and vals:
                        variants = tuple(str(v) for v in vals)
                except (SyntaxError, ValueError):
                    pass
            m_k = _RX_VAL_KFOLD.search(txt)
            if m_k:
                n_folds = max(1, int(m_k.group(1)))
                fold_index = max(0, int(m_k.group(2)))
            m_split = _RX_SPLIT_COUNTS.search(txt)
            if m_split:
                train_count = int(m_split.group(1).replace(",", ""))
                val_count = int(m_split.group(2).replace(",", ""))
                test_count = int(m_split.group(3).replace(",", ""))
        return (
            embed_year,
            variants,
            n_folds,
            fold_index,
            train_count,
            val_count,
            test_count,
        )

    def _tile_sort_key(t: dict) -> tuple:
        return (str(t.get("block", "")), int(t.get("tile_row", 0)), int(t.get("tile_col", 0)))

    def _get_split_tiles(
        split_kind: str,
        gt_suffix: str,
        embed_year: int,
        variants: tuple[str, ...],
        seed: int,
        n_folds: int,
        fold_index: int,
        max_tb: int,
        ae_ur: bool,
    ) -> tuple[list, list]:
        if split_kind == "test":
            # Inline (same as ``data_pipeline._variants_need_ae``): marimo breaks nested
            # refs to imports inside this cell.
            need_ae = any("ae" in v for v in variants)
            k = ("test", gt_suffix, embed_year, seed, max_tb, need_ae, ae_ur)
            if k in tile_cache:
                return tile_cache[k]
            all_tiles, _ = build_all_tiles(
                s2_dir=str(REPO_ROOT / "data" / "s2_1km"),
                s1_dir=str(REPO_ROOT / "data" / "s1_1km"),
                gt_dir=str(REPO_ROOT / "data" / "gt_1km"),
                ae_dir=str(REPO_ROOT / "data" / "ae_embeddings_10px"),
                gt_suffix=gt_suffix,
                ae_bands=["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"],
                embed_year=embed_year,
                variants=list(variants),
                max_tiles_per_block=max_tb,
                seed=seed,
                ae_unit_range=ae_ur,
                only_ae_year=embed_year,
            )
            tile_cache[k] = (all_tiles, [])
            return all_tiles, []

        need_ae = any("ae" in v for v in variants)
        k = ("val", gt_suffix, embed_year, seed, n_folds, fold_index, max_tb, need_ae, ae_ur)
        if k in tile_cache:
            return tile_cache[k]
        all_tiles, _ = build_all_tiles(
            s2_dir=str(REPO_ROOT / "data" / "s2_1km"),
            s1_dir=str(REPO_ROOT / "data" / "s1_1km"),
            gt_dir=str(REPO_ROOT / "data" / "gt_1km"),
            ae_dir=str(REPO_ROOT / "data" / "ae_embeddings_10px"),
            gt_suffix=gt_suffix,
            ae_bands=["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"],
            embed_year=embed_year,
            variants=list(variants),
            max_tiles_per_block=max_tb,
            seed=seed,
            ae_unit_range=ae_ur,
        )
        test_tiles = [t for t in all_tiles if t.get("ae_year") == embed_year]
        trainval_tiles = [t for t in all_tiles if t.get("ae_year") != embed_year]
        _, val_tiles, _ = assign_train_val_split(
            trainval_tiles,
            seed=seed,
            n_folds=n_folds,
            fold_index=fold_index,
        )
        tile_cache[k] = (test_tiles, val_tiles)
        return test_tiles, val_tiles

    # Headline metrics & boxplots: GT ≥ 1.5 m (comparable to papers excluding low veg).
    VEG_HEIGHT_MIN_M = 1.5
    # Strata: MAE computed where GT is strictly above each threshold.
    HIGH_GT_THRESHOLDS = (5, 10, 15, 20, 25, 30)

    # Height bins for boxplots (5 m wide); [0,5) after ≥1.5 m mask → [1.5,5) effectively.
    bins = np.arange(0.0, 55.0, 5.0, dtype=np.float32)
    centers = 0.5 * (bins[:-1] + bins[1:])
    by_gt: dict[str, list[dict]] = {}
    count_warnings: list[str] = []

    for lab in selected_labels:
        ckpt = label_to_path.get(lab)
        if ckpt is None:
            continue

        ckpt_path = Path(ckpt)
        meta = load_checkpoint_training_meta(ckpt_path)
        gt_suffix = read_gt_suffix_for_checkpoint(ckpt_path)
        if isinstance(meta.get("gt_suffix"), str) and meta["gt_suffix"]:
            gt_suffix = str(meta["gt_suffix"])

        embed_year, variants, n_folds_cfg, fold_idx_cfg, cfg_train_n, cfg_val_n, cfg_test_n = _parse_cfg_md(
            ckpt_path
        )
        n_folds = int(meta.get("n_folds", n_folds_cfg))
        fold_index = int(meta.get("fold_index", fold_idx_cfg))
        seed = seed_ui

        if isinstance(meta.get("ae_unit_range"), bool):
            ae_ur = bool(meta["ae_unit_range"])
        else:
            ae_ur = ae_unit_range_fallback

        test_tiles, val_tiles = _get_split_tiles(
            split_name,
            gt_suffix,
            embed_year,
            variants,
            seed,
            n_folds,
            fold_index,
            max_tiles_per_block,
            ae_ur,
        )
        split_tiles = test_tiles if split_name == "test" else val_tiles
        split_tiles = sorted(split_tiles, key=_tile_sort_key)
        n_before_cfg = len(split_tiles)
        exp_n = cfg_test_n if split_name == "test" else cfg_val_n
        if exp_n is not None and n_before_cfg != exp_n:
            count_warnings.append(
                f"`{lab}` — **{split_name}** tiles **{n_before_cfg}** vs CONFIG **{exp_n}** "
                f"(try seed **{seed}**, max/block **{max_tiles_per_block}**, "
                f"**{n_folds}**-fold idx **{fold_index}**)."
            )

        # Match CONFIG.md tile counts when available (stable order via sort above).
        if split_name == "test" and cfg_test_n is not None:
            split_tiles = split_tiles[:cfg_test_n]
        if split_name == "val" and cfg_val_n is not None:
            split_tiles = split_tiles[:cfg_val_n]

        if max_test_tiles > 0:
            split_tiles = split_tiles[: max_test_tiles]
        if len(split_tiles) == 0:
            continue

        variant = ckpt_path.parent.name
        model, _meta = load_model_from_checkpoint(
            ckpt,
            device,
            architecture=ckpt_arch,
            dropout_fallback=dropout_fb,
        )
        ds = ModalDataset(split_tiles, variant, n_ae=10, augment=False)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)

        pred_parts: list[np.ndarray] = []
        gt_parts: list[np.ndarray] = []
        with torch.no_grad():
            for i, (xb, yb) in enumerate(dl):
                if max_batches > 0 and i >= max_batches:
                    break
                pred = model(xb.to(device))
                if pred.shape != yb.shape:
                    pred = F.interpolate(pred, yb.shape[-2:], mode="bilinear", align_corners=False)
                pred_parts.append(pred.cpu().numpy().ravel())
                gt_parts.append(yb.numpy().ravel())

        if not pred_parts:
            continue

        p = np.concatenate(pred_parts)
        g = np.concatenate(gt_parts)
        m_all = np.isfinite(g) & np.isfinite(p) & (g >= 0.0)
        # Comparable metrics: GT ≥ 1.5 m
        m = m_all & (g >= VEG_HEIGHT_MIN_M)
        p_f = p[m]
        g_f = g[m]
        residual = p_f - g_f

        rmse = float(np.sqrt(np.mean(residual**2))) if residual.size else float("nan")
        mae = float(np.mean(np.abs(residual))) if residual.size else float("nan")
        me = float(np.mean(residual)) if residual.size else float("nan")
        veg2 = g_f >= 2.0
        mae_veg = (
            float(np.mean(np.abs(residual[veg2])))
            if np.any(veg2)
            else float("nan")
        )
        mae_by_gt_floor: dict[int, float] = {}
        for t in HIGH_GT_THRESHOLDS:
            floor_m = g_f > float(t)
            mae_by_gt_floor[t] = (
                float(np.mean(np.abs(residual[floor_m])))
                if np.any(floor_m)
                else float("nan")
            )

        per_bin: list[np.ndarray] = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            bm = (g_f >= lo) & (g_f < hi)
            vals = residual[bm]
            # Keep plotting responsive on huge arrays.
            if vals.size > 25000:
                vals = vals[:25000]
            per_bin.append(vals)

        by_gt.setdefault(gt_suffix, []).append(
            {
                "label": lab,
                "ckpt_filename": ckpt_path.name,
                "variant": variant,
                "rmse": rmse,
                "mae": mae,
                "mae_veg": mae_veg,
                "me": me,
                "n_px_ge_1p5": int(residual.size),
                "mae_by_gt_floor": mae_by_gt_floor,
                "n_tiles": len(split_tiles),
                "per_bin": per_bin,
            }
        )

    sections = [mo.md(f"## Residual plots ({split_name} split only)")]
    if count_warnings:
        sections.append(
            mo.md(
                "### Tile count vs CONFIG\n\n"
                + "\n\n".join(f"- {w}" for w in count_warnings)
            )
        )
    cmap = plt.get_cmap("tab20")

    for gt_suffix in sorted(by_gt.keys(), key=lambda x: {"2_5m": 0, "5m": 1, "10m": 2}.get(x, 99)):
        runs = by_gt[gt_suffix]
        if not runs:
            continue
        fig, ax = plt.subplots(1, 1, figsize=(13, 5.3))
        n = len(runs)
        spread = 1.5
        offsets = np.linspace(-spread, spread, n) if n > 1 else np.array([0.0])
        width = 0.7 * (4.0 / max(4, n))

        legend_labels: list[str] = []
        for j, run in enumerate(runs):
            c = cmap(j % 20)
            pos = centers + offsets[j]
            data = [v if v.size > 0 else np.array([np.nan]) for v in run["per_bin"]]
            bp = ax.boxplot(
                data,
                positions=pos,
                widths=width,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
            )
            for box in bp["boxes"]:
                box.set_facecolor(c)
                box.set_alpha(0.65)
                box.set_edgecolor(c)
            for med in bp["medians"]:
                med.set_color("black")
                med.set_linewidth(1.1)
            for wk in bp["whiskers"] + bp["caps"]:
                wk.set_color(c)
                wk.set_linewidth(0.95)

            short_name = run["label"].split("/")[-1]
            mv = run["mae_veg"]
            mv_s = f"{mv:.2f}" if np.isfinite(mv) else "—"
            npx = run.get("n_px_ge_1p5", 0)
            legend_labels.append(
                f"{run['variant']} ({short_name}) "
                f"(RMSE: {run['rmse']:.2f}, MAE: {run['mae']:.2f} [GT≥{VEG_HEIGHT_MIN_M}m], "
                f"MAE≥2m: {mv_s}, ME: {run['me']:+.2f}, "
                f"n_pix={npx:,}, tiles={run['n_tiles']})"
            )

        ax.axhline(0.0, color="gray", linewidth=1.0)
        ax.set_xlim(0, 50)
        ax.set_ylim(-40, 40)
        ax.set_xticks(np.arange(0, 51, 5))
        ax.set_xlabel("Reference height [m]")
        ax.set_ylabel("Residuals [m]")
        ax.set_title(f"Residuals by reference-height bin — GT `_{gt_suffix}`")
        ax.grid(True, linestyle="-", alpha=0.25)

        handles = [plt.Line2D([0], [0], color=cmap(j % 20), lw=6, alpha=0.65) for j in range(n)]
        ax.legend(handles, legend_labels, loc="upper right", fontsize=8, frameon=True)
        fig.tight_layout()
        sections.append(
            mo.vstack(
                [
                    mo.md(
                        f"### GT `_{gt_suffix}` — residual boxplots (pixels with GT ≥ {VEG_HEIGHT_MIN_M} m)"
                    ),
                    fig,
                ],
                gap=0.35,
            )
        )

        # MAE by tall-canopy floor (GT > t m), same runs
        fig2, ax2 = plt.subplots(1, 1, figsize=(11, 5.0))
        n_thr = len(HIGH_GT_THRESHOLDS)
        x0 = np.arange(n_thr, dtype=np.float64)
        bar_w = 0.7 / max(1, n)
        for j, run in enumerate(runs):
            offs = (j - (n - 1) / 2.0) * bar_w
            ys = [
                run["mae_by_gt_floor"][t]
                for t in HIGH_GT_THRESHOLDS
            ]
            c = cmap(j % 20)
            ax2.bar(
                x0 + offs,
                ys,
                width=bar_w * 0.95,
                label=run["label"].split("/")[-1],
                color=c,
                alpha=0.75,
                edgecolor=c,
            )
        ax2.set_xticks(x0)
        ax2.set_xticklabels([f"GT > {t} m" for t in HIGH_GT_THRESHOLDS])
        ax2.set_ylabel("MAE [m]")
        ax2.set_title(
            f"MAE on pixels with GT above threshold — `{split_name}` — GT `_{gt_suffix}` "
            f"(subset: GT ≥ {VEG_HEIGHT_MIN_M} m pool for consistency)"
        )
        ax2.grid(True, axis="y", linestyle="-", alpha=0.25)
        ax2.legend(loc="upper right", fontsize=8, frameon=True)
        fig2.tight_layout()

        # Table of MAE by floor for this resolution
        _rows = []
        _rows.append(
            "| Run | " + " | ".join(f"MAE (GT>{t}m)" for t in HIGH_GT_THRESHOLDS) + " |"
        )
        _rows.append("|" + "|".join(["---"] * (1 + len(HIGH_GT_THRESHOLDS))) + "|")
        for run in runs:
            short = run["label"].split("/")[-1]
            cells = [f"`{short}`"]
            for t in HIGH_GT_THRESHOLDS:
                v = run["mae_by_gt_floor"][t]
                cells.append(f"{v:.3f}" if np.isfinite(v) else "—")
            _rows.append("| " + " | ".join(cells) + " |")
        table_md = "\n".join(_rows)

        sections.append(
            mo.vstack(
                [
                    mo.md(
                        f"### GT `_{gt_suffix}` — MAE by height floor (test pixels in GT ≥ {VEG_HEIGHT_MIN_M} m mask; "
                        f"each column is MAE over pixels with **GT strictly above** the threshold)"
                    ),
                    mo.md(table_md),
                    fig2,
                ],
                gap=0.35,
            )
        )

    diagnostics_plot_ui = mo.vstack(sections, gap=0.8)
    return VEG_HEIGHT_MIN_M, by_gt, split_name


@app.cell
def _(VEG_HEIGHT_MIN_M, by_gt: dict[str, list[dict]], mo, split_name):
    import numpy as _np

    combined_table_ui = None
    if isinstance(by_gt, dict) and any(by_gt.values()):
        flat: list[tuple[str, dict]] = []
        for _gt in sorted(
            by_gt.keys(),
            key=lambda x: {"2_5m": 0, "5m": 1, "10m": 2}.get(x, 99),
        ):
            for _run in by_gt[_gt]:
                flat.append((_gt, _run))
        flat.sort(
            key=lambda t: (
                {"2_5m": 0, "5m": 1, "10m": 2}.get(t[0], 99),
                t[1]["mae"] if _np.isfinite(t[1]["mae"]) else float("inf"),
            )
        )
        _hdr = (
            "| `_GT_` | Checkpoint | Run file | Variant | "
            f"MAE (GT≥{VEG_HEIGHT_MIN_M} m) [m] | RMSE [m] | MAE (GT≥2 m) [m] | ME [m] | "
            "#pixels | #tiles |"
        )
        _sep = "|---|---|:---:|---|---|---:|---:|---:|---:|---:|---:|"
        _lines = [_hdr, _sep]
        for _gt, _run in flat:
            _short = _run["label"].split("/")[-1]
            _ckpt_fn = _run.get("ckpt_filename") or "—"
            _mv = _run["mae_veg"]
            _mv_s = f"{_mv:.3f}" if _np.isfinite(_mv) else "—"
            _lines.append(
                "| "
                + " | ".join(
                    [
                        f"`_{_gt}`",
                        f"`{_short}`",
                        f"`{_ckpt_fn}`",
                        f"`{_run['variant']}`",
                        f"{_run['mae']:.3f}",
                        f"{_run['rmse']:.3f}",
                        _mv_s,
                        f"{_run['me']:+.3f}",
                        f"{_run['n_px_ge_1p5']:,}",
                        str(_run["n_tiles"]),
                    ]
                )
                + " |"
            )
        _combined_md = "\n".join(_lines)
        combined_table_ui = mo.vstack(
            [
                mo.md(
                    f"## Combined — all models (`{split_name}` split)\n\n"
                    f"**MAE (GT≥{VEG_HEIGHT_MIN_M} m)** is mean absolute error over pixels with "
                    f"**GT ≥ {VEG_HEIGHT_MIN_M} m** (same mask as the residual plots). "
                    "Rows sorted by GT resolution (2.5 m → 10 m), then by MAE."
                ),
                mo.md(_combined_md),
            ],
            gap=0.35,
        )
    else:
        combined_table_ui = mo.md(
            "### Combined MAE (GT ≥ 1.5 m)\n\n"
            "_Run **Run diagnostics** in the cell above. After a successful run, this table "
            "lists all selected models. While the run is stopped, the **last successful** "
            "``by_gt`` from marimo is kept until the diagnostics cell completes again._"
        )
    return (combined_table_ui,)


@app.cell
def _(combined_table_ui):
    combined_table_ui
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
