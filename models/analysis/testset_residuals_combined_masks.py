# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "pandas",
#     "torch",
#     "matplotlib",
#     "shapely",
#     "pyproj",
#     "requests",
# ]
# ///

"""Test-set residuals with NDVI + building masking.

**Building mask (aligned with** ``eval_v2_stage_metrics`` **):**
``models/v2_clean_retrain/masks/v2_building_mask_{gt_suffix}.npz`` —
per-pixel **True = building** (footprint to exclude from the “off building” metrics).
"""

import marimo

__generated_with = "0.22.0"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import os
    import re
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import requests
    import torch
    import torch.nn.functional as F
    from shapely import contains_xy
    from shapely.geometry import shape
    from shapely.ops import unary_union
    from torch.utils.data import DataLoader

    return DataLoader, F, Path, mo, np, os, pd, plt, sys, torch


@app.cell
def _(Path, os, sys):
    def _resolve_repo_root() -> Path:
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
        raise RuntimeError("Cannot find repo root.")

    def _purge_canopy_modules_not_from_repo(repo_root: Path) -> None:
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
        models_dir = str(repo_root / "models")
        if models_dir in sys.path:
            try:
                sys.path.remove(models_dir)
            except ValueError:
                pass
        sys.path.insert(0, models_dir)
        _purge_canopy_modules_not_from_repo(repo_root)

    repo_root = _resolve_repo_root()
    setup_repo_models_imports(repo_root)

    from canopy_height_modal_compare.band_focus_utils import (
        discover_checkpoint_files,
        load_checkpoint_training_meta,
        load_model_from_checkpoint,
        read_gt_suffix_for_checkpoint,
    )
    from canopy_height_modal_compare.data_pipeline import (
        ALL_VARIANTS,
        ModalDataset,
        S2_KEEP_BANDS,
        build_all_tiles,
    )

    return (
        ALL_VARIANTS,
        ModalDataset,
        S2_KEEP_BANDS,
        build_all_tiles,
        discover_checkpoint_files,
        load_checkpoint_training_meta,
        load_model_from_checkpoint,
        read_gt_suffix_for_checkpoint,
        repo_root,
    )


@app.cell
def _(mo):
    mo.md("""
    # Test residuals — NDVI + building masks

    Evaluates checkpoints on the **test split** (AE year = embed_year). Same building
    mask semantics as ``eval_v2_stage_metrics.py`` and v2 training:

    - `height_only`: GT >= 1.5 m, finite NDVI
    - `height_excl_building`: same as `height_only`, but pixels with **v2 building mask
      = True** removed (tall **off** building footprints — the usual “strip roofs” MAE)
    - `tall_on_building`: GT >= 1.5 m on pixels where the **building mask is True** (MAE
      *on* rooftops / footprints only — small ~5% subset on the test blocks)
    - `height_ndvi`: GT >= 1.5 m and NDVI >= threshold
    - `combined`: GT >= 1.5 m, NDVI >= threshold, building pixels removed

    Building mask: `v2_clean_retrain/masks/v2_building_mask_{10m,5m,2_5m}.npz` — **1 = building**.
    """)
    return


@app.cell
def _(discover_checkpoint_files, mo, read_gt_suffix_for_checkpoint, repo_root):
    ckpt_roots = [
        repo_root / "models" / "canopy_height_checkpoints",
        repo_root / "models" / "v2_clean_retrain" / "checkpoints",
        repo_root / "models" / "v3_retrain" / "checkpoints",
    ]
    found_ckpts = []
    for ckpt_root in ckpt_roots:
        if ckpt_root.is_dir():
            found_ckpts.extend(discover_checkpoint_files(ckpt_root))
    labels = [lab for lab, _ in found_ckpts]
    label_to_path = {lab: p for lab, p in found_ckpts}
    display_options = []
    display_to_label = {}
    for ck_label, ckpt_path in found_ckpts:
        gt_suffix_label = read_gt_suffix_for_checkpoint(ckpt_path)
        px_label = {"10m": "10 m", "5m": "5 m", "2_5m": "2.5 m"}.get(gt_suffix_label, gt_suffix_label)
        disp = f"{ck_label}  [GT: {px_label}]"
        display_options.append(disp)
        display_to_label[disp] = ck_label

    controls = mo.md(
        """
    | | |
    |-|-|
    | Checkpoints | {ckpts} |
    | GT min height (m) | {gt_min_m} |
    | NDVI threshold | {ndvi_threshold} |
    | Use NDVI mask | {use_ndvi} |
    | Use building mask | {use_buildings} |
    | AE → [0,1] fallback (if checkpoint has no flag) | {ae_unit_range} |
    | Max tiles / block | {max_tiles_per_block} |
    | Seed | {seed} |
    | Max tiles per model (0=all) | {max_tiles} |
    | Batch size | {batch_size} |
    | Max batches (0=all) | {max_batches} |
    | Checkpoint architecture | {ckpt_arch} |
    | Dropout fallback | {dropout_fb} |
    """
    ).batch(
        ckpts=mo.ui.multiselect(
            options=display_options,
            value=list(display_options),
            label="",
            full_width=True,
        ),
        gt_min_m=mo.ui.number(start=0.0, stop=10.0, value=1.5, step=0.1, label="", full_width=True),
        ndvi_threshold=mo.ui.number(start=-0.2, stop=1.0, value=0.3, step=0.01, label="", full_width=True),
        use_ndvi=mo.ui.checkbox(value=True, label=""),
        use_buildings=mo.ui.checkbox(value=True, label=""),
        ae_unit_range=mo.ui.checkbox(value=False, label=""),
        max_tiles_per_block=mo.ui.number(start=1, stop=500, value=100, step=1, label="", full_width=True),
        seed=mo.ui.number(start=0, stop=99999, value=0, step=1, label="", full_width=True),
        max_tiles=mo.ui.number(start=0, stop=5000, value=0, step=50, label="", full_width=True),
        batch_size=mo.ui.slider(1, 32, value=8, step=1, show_value=True, label="", full_width=True),
        max_batches=mo.ui.number(start=0, stop=5000, value=0, step=10, label="", full_width=True),
        ckpt_arch=mo.ui.dropdown(options=["auto", "base", "dropout"], value="auto", label="", full_width=True),
        dropout_fb=mo.ui.number(start=0.01, stop=0.5, value=0.1, step=0.01, label="", full_width=True),
    )
    run_btn = mo.ui.run_button(label="Run residuals", full_width=True)
    mo.vstack([controls, run_btn], gap=0.7, align="stretch")
    return controls, display_to_label, label_to_path, run_btn


@app.cell
def _(
    ALL_VARIANTS,
    DataLoader,
    F,
    ModalDataset,
    Path,
    S2_KEEP_BANDS,
    build_all_tiles,
    controls,
    display_to_label,
    label_to_path,
    load_checkpoint_training_meta,
    load_model_from_checkpoint,
    mo,
    np,
    pd,
    read_gt_suffix_for_checkpoint,
    repo_root,
    run_btn,
    torch,
):
    mo.stop(not run_btn.value, mo.md("Press **Run residuals**."))
    mo.stop(len(controls.value["ckpts"]) == 0, mo.md("Select at least one checkpoint."))

    gt_min_m = float(controls.value["gt_min_m"])
    ndvi_threshold = float(controls.value["ndvi_threshold"])
    use_ndvi = bool(controls.value["use_ndvi"])
    use_buildings = bool(controls.value["use_buildings"])
    ae_unit_range_fallback = bool(controls.value["ae_unit_range"])
    max_tiles_per_block = int(controls.value["max_tiles_per_block"])
    seed = int(controls.value["seed"])
    max_tiles = int(controls.value["max_tiles"])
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

    building_mask_cache_by_suffix: dict[str, dict[str, np.ndarray]] = {}
    building_source = "disabled"

    red_idx = S2_KEEP_BANDS.index("red")
    nir_idx = S2_KEEP_BANDS.index("nir")
    eps = np.float32(1e-6)
    bins = np.arange(0.0, 55.0, 5.0, dtype=np.float32)

    rows = []
    plot_rows = []
    bin_rows = []
    selected_labels = [display_to_label.get(str(x), str(x)) for x in controls.value["ckpts"]]

    for lab in selected_labels:
        print(f"[run] checkpoint: {lab}")
        ckpt = label_to_path.get(lab)
        if ckpt is None:
            print(f"[skip] checkpoint not found: {lab}")
            continue
        meta = load_checkpoint_training_meta(ckpt)
        gt_suffix = read_gt_suffix_for_checkpoint(ckpt)
        if isinstance(meta.get("gt_suffix"), str) and meta["gt_suffix"]:
            gt_suffix = str(meta["gt_suffix"])
        embed_year = int(meta.get("embed_year", 2024))
        variants = tuple(meta.get("variants", [Path(ckpt).parent.name]))
        if not variants:
            variants = (Path(ckpt).parent.name,)
        if isinstance(meta.get("ae_unit_range"), bool):
            ae_unit_range = bool(meta["ae_unit_range"])
        else:
            ae_unit_range = ae_unit_range_fallback

        tiles, _ = build_all_tiles(
            s2_dir=str(repo_root / "data" / "s2_1km"),
            s1_dir=str(repo_root / "data" / "s1_1km"),
            gt_dir=str(repo_root / "data" / "gt_1km"),
            ae_dir=str(repo_root / "data" / "ae_embeddings_10px"),
            gt_suffix=gt_suffix,
            ae_bands=["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"],
            embed_year=embed_year,
            variants=list(variants),
            max_tiles_per_block=max_tiles_per_block,
            seed=seed,
            ae_unit_range=ae_unit_range,
            only_ae_year=embed_year,
        )
        tiles = sorted(tiles, key=lambda t: (str(t["block"]), int(t["tile_row"]), int(t["tile_col"])))
        if max_tiles > 0:
            tiles = tiles[:max_tiles]
        if len(tiles) == 0:
            print(f"[skip] no tiles: {lab}")
            continue
        print(f"[data] tiles loaded: {len(tiles)} (gt_suffix={gt_suffix}, embed_year={embed_year})")

        precomputed_map = building_mask_cache_by_suffix.get(gt_suffix)
        if use_buildings and precomputed_map is None:
            pre_mask_npz = (
                repo_root
                / "models"
                / "v2_clean_retrain"
                / "masks"
                / f"v2_building_mask_{gt_suffix}.npz"
            )
            if pre_mask_npz.is_file():
                z = np.load(pre_mask_npz)
                # uint8: True = building footprint (same as v2 training / eval_v2)
                loaded_map = {k: np.asarray(z[k], dtype=bool) for k in z.files}
                building_mask_cache_by_suffix[gt_suffix] = loaded_map
                precomputed_map = loaded_map
                building_source = f"v2-npz:{pre_mask_npz.name}"
                print(f"[buildings] loaded mask: {pre_mask_npz.name} (True=building, {len(loaded_map)} tiles)")
        if use_buildings and (precomputed_map is None):
            mo.stop(
                True,
                mo.md(
                    "Building mask enabled but v2 NPZ is missing.\n\n"
                    f"Expected: `models/v2_clean_retrain/masks/v2_building_mask_{gt_suffix}.npz`\n\n"
                    "Sync from S3 or run `verify_v2_building_masks.py` / rebuild masks, then rerun."
                ),
            )

        model, _ = load_model_from_checkpoint(
            ckpt,
            device,
            architecture=ckpt_arch,
            dropout_fallback=dropout_fb,
        )
        print(f"[model] loaded on {device} (arch={ckpt_arch}, dropout_fb={dropout_fb:.2f})")
        _vn = meta.get("variant")
        if not (isinstance(_vn, str) and _vn in ALL_VARIANTS):
            _vn = str(Path(ckpt).parent.name)
            if _vn not in ALL_VARIANTS:
                _vn = "ae_s1"
        ds = ModalDataset(tiles, _vn, n_ae=10, augment=False)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)

        # Build mask arrays aligned with flattened tile order.
        m_h_parts = []
        m_ndvi_parts = []
        m_bld_parts = []
        for t in tiles:
            gt = np.asarray(t["gt"], dtype=np.float32)
            s2 = np.asarray(t["s2"], dtype=np.float32)
            ndvi = (s2[nir_idx] - s2[red_idx]) / np.maximum(s2[nir_idx] + s2[red_idx], eps)
            m_h = np.isfinite(gt) & np.isfinite(ndvi) & (gt >= gt_min_m)
            m_n = ndvi >= ndvi_threshold
            tile_id = f"{str(t['block'])}_{int(t['tile_row'])}_{int(t['tile_col'])}"
            if use_buildings and (precomputed_map is not None):
                m_on_bld = np.asarray(
                    precomputed_map.get(tile_id, np.zeros(gt.shape, dtype=bool)),
                    dtype=bool,
                )
                if m_on_bld.shape != gt.shape:
                    m_on_bld = np.zeros(gt.shape, dtype=bool)
            else:
                m_on_bld = np.zeros(gt.shape, dtype=bool)
            m_h_parts.append(m_h.ravel())
            m_ndvi_parts.append(m_n.ravel())
            m_bld_parts.append(m_on_bld.ravel())

        m_h_all = np.concatenate(m_h_parts)
        m_ndvi_all = np.concatenate(m_ndvi_parts)
        m_on_building = np.concatenate(m_bld_parts)

        pred_parts = []
        gt_parts = []
        total_batches = len(dl)
        print(f"[infer] batches: {total_batches}, batch_size={batch_size}")
        with torch.no_grad():
            for i, (xb, yb) in enumerate(dl):
                if max_batches > 0 and i >= max_batches:
                    break
                if i % 10 == 0:
                    print(f"[infer] {lab}: batch {i + 1}/{total_batches}")
                pred = model(xb.to(device))
                if pred.shape != yb.shape:
                    pred = F.interpolate(pred, yb.shape[-2:], mode="bilinear", align_corners=False)
                pred_parts.append(pred.cpu().numpy().ravel())
                gt_parts.append(yb.numpy().ravel())
        if not pred_parts:
            print(f"[skip] no predictions generated: {lab}")
            continue
        print(f"[infer] completed: {lab}, batches_used={len(pred_parts)}")
        p = np.concatenate(pred_parts)
        g = np.concatenate(gt_parts)
        n_min = min(len(p), len(g), len(m_h_all), len(m_ndvi_all), len(m_on_building))
        p = p[:n_min]
        g = g[:n_min]
        m_h_all = m_h_all[:n_min]
        m_ndvi_all = m_ndvi_all[:n_min]
        m_on_building = m_on_building[:n_min]

        def _metric(mask_name: str, mask: np.ndarray):
            r = p[mask] - g[mask]
            g_f = g[mask]
            mae = float(np.mean(np.abs(r))) if r.size else float("nan")
            rmse = float(np.sqrt(np.mean(r**2))) if r.size else float("nan")
            me = float(np.mean(r)) if r.size else float("nan")
            rows.append(
                {
                    "checkpoint": lab,
                    "mask": mask_name,
                    "n_pixels": int(mask.sum()),
                    "retained_vs_height_pct": (100.0 * mask.sum() / max(1, m_h_all.sum())),
                    "MAE": mae,
                    "RMSE": rmse,
                    "ME": me,
                    "gt_suffix": gt_suffix,
                }
            )
            per_bin = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                bm = (g_f >= lo) & (g_f < hi)
                vals = r[bm]
                if vals.size > 25000:
                    vals = vals[:25000]
                per_bin.append(vals)
                bin_rows.append(
                    {
                        "checkpoint": lab,
                        "mask": mask_name,
                        "gt_suffix": gt_suffix,
                        "bin_lo_m": float(lo),
                        "bin_hi_m": float(hi),
                        "n_pixels_bin": int(vals.size),
                        "mae_bin": float(np.mean(np.abs(vals))) if vals.size else float("nan"),
                        "rmse_bin": float(np.sqrt(np.mean(vals**2))) if vals.size else float("nan"),
                        "me_bin": float(np.mean(vals)) if vals.size else float("nan"),
                    }
                )
            plot_rows.append(
                {
                    "checkpoint": lab,
                    "mask": mask_name,
                    "gt_suffix": gt_suffix,
                    "per_bin": per_bin,
                    "rmse": rmse,
                    "mae": mae,
                    "me": me,
                    "n_pixels": int(mask.sum()),
                }
            )

        m_height_only = m_h_all
        m_height_ndvi = m_h_all & (m_ndvi_all if use_ndvi else np.ones_like(m_h_all, dtype=bool))
        m_height_excl_bld = m_h_all & (
            ~m_on_building if use_buildings else np.ones_like(m_h_all, dtype=bool)
        )
        m_tall_on_bld = m_h_all & m_on_building if use_buildings else np.zeros_like(m_h_all, dtype=bool)
        m_combined = m_h_all
        if use_ndvi:
            m_combined = m_combined & m_ndvi_all
        if use_buildings:
            m_combined = m_combined & (~m_on_building)

        _metric("height_only", m_height_only)
        _metric("height_ndvi", m_height_ndvi)
        _metric("height_excl_building", m_height_excl_bld)
        _metric("tall_on_building", m_tall_on_bld)
        _metric("combined", m_combined)
        print(f"[metrics] done: {lab}")

    df = pd.DataFrame(rows)
    mo.stop(df.empty, mo.md("No results produced. Check selected checkpoints and settings."))
    bin_df = pd.DataFrame(bin_rows)
    return (
        bin_df,
        building_source,
        df,
        gt_min_m,
        ndvi_threshold,
        plot_rows,
        use_buildings,
        use_ndvi,
    )


@app.cell
def _(building_source, gt_min_m, mo, ndvi_threshold, use_buildings, use_ndvi):
    summary_ui = mo.md(
        "## Combined residual results\n\n"
        f"- GT minimum: **{gt_min_m:.1f} m**\n"
        f"- NDVI mask enabled: **{use_ndvi}** (threshold **{ndvi_threshold:.2f}**)\n"
        f"- Building mask enabled: **{use_buildings}** (source **{building_source}**)"
    )
    summary_ui
    return


@app.cell
def _(df, mo):
    long_table_ui = mo.vstack(
        [
            mo.md("### Metrics table"),
            mo.ui.table(df.sort_values(["checkpoint", "mask"])),
        ],
        gap=0.3,
    )
    long_table_ui
    return


@app.cell
def _(df, mo):
    pivot = df.pivot_table(
        index=["checkpoint"],
        columns="mask",
        values=["MAE", "RMSE", "ME", "n_pixels", "retained_vs_height_pct"],
        aggfunc="first",
    ).reset_index()
    pivot_ui = mo.vstack(
        [
            mo.md("### Wide comparison table"),
            mo.ui.table(pivot),
        ],
        gap=0.3,
    )
    pivot_ui
    return


@app.cell
def _(bin_df, mo):
    if bin_df.empty:
        bin_ui = mo.md("### Per-bin diagnostics\n\n_No bin diagnostics available._")
    else:
        bin_summary = (
            bin_df.groupby(["mask", "bin_lo_m", "bin_hi_m"], as_index=False)
            .agg(
                n_pixels_bin=("n_pixels_bin", "sum"),
                mae_bin=("mae_bin", "mean"),
                rmse_bin=("rmse_bin", "mean"),
                me_bin=("me_bin", "mean"),
            )
            .sort_values(["mask", "bin_lo_m"])
        )
        bin_ui = mo.vstack(
            [
                mo.md(
                    "### Per-bin diagnostics (helps explain combined-mask behavior)\n\n"
                    "Use this to compare whether `combined` keeps a different sample composition "
                    "than `height_ndvi` or `height_excl_building` in the high bins."
                ),
                mo.ui.table(bin_summary),
            ],
            gap=0.3,
        )
    bin_ui
    return


@app.cell
def _(df, mo, np, plot_rows, plt):
    _ = df  # keep dependency explicit so plots recompute with latest run
    sections = []
    centers = 0.5 * (np.arange(0.0, 55.0, 5.0, dtype=np.float32)[:-1] + np.arange(0.0, 55.0, 5.0, dtype=np.float32)[1:])
    cmap = plt.get_cmap("tab20")
    for mask_name in [
        "height_only",
        "height_ndvi",
        "height_excl_building",
        "tall_on_building",
        "combined",
    ]:
        runs = [r for r in plot_rows if r["mask"] == mask_name]
        if not runs:
            continue
        fig, ax = plt.subplots(1, 1, figsize=(13, 5.2))
        n_runs = len(runs)
        spread = 1.5
        offsets = np.linspace(-spread, spread, n_runs) if n_runs > 1 else np.array([0.0], dtype=np.float32)
        width = 0.7 * (4.0 / max(4, n_runs))
        legend = []
        for k, run in enumerate(runs):
            c = cmap(k % 20)
            pos = centers + offsets[k]
            plot_data = [v if v.size > 0 else np.array([np.nan]) for v in run["per_bin"]]
            bp = ax.boxplot(
                plot_data,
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
            short = run["checkpoint"].split("/")[-1]
            legend.append(
                f"{short} (GT:{run['gt_suffix']}, RMSE:{run['rmse']:.2f}, MAE:{run['mae']:.2f}, "
                f"ME:{run['me']:+.2f}, n={run['n_pixels']:,})"
            )
        ax.axhline(0.0, color="gray", linewidth=1.0)
        ax.set_xlim(0, 50)
        ax.set_ylim(-40, 40)
        ax.set_xticks(np.arange(0, 51, 5))
        ax.set_xlabel("Reference height [m]")
        ax.set_ylabel("Residuals [m]")
        ax.set_title(f"Residual distribution by height bin — mask: {mask_name}")
        ax.grid(True, linestyle="-", alpha=0.25)
        handles = [plt.Line2D([0], [0], color=cmap(h % 20), lw=6, alpha=0.65) for h in range(n_runs)]
        ax.legend(handles, legend, loc="upper right", fontsize=8, frameon=True)
        fig.tight_layout()
        sections.append(mo.vstack([mo.md(f"### {mask_name}"), fig], gap=0.3))
    viz_ui = None
    if sections:
        viz_ui = mo.vstack([mo.md("## Residual boxplots by GT bins"), *sections], gap=0.6)
    else:
        viz_ui = mo.md("## Residual boxplots by GT bins\n\n_No plot data available for the current selection._")
    viz_ui
    return


def _run_headless_single_ckpt(ckpt: "Path", *, repo_root: "Path") -> None:
    """Same masks as the marimo notebook (v2 building NPZ), no UI."""
    import sys
    from pathlib import Path as P

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    sys.path.insert(0, str(repo_root / "models"))
    from canopy_height_modal_compare.band_focus_utils import (
        load_checkpoint_training_meta,
        load_model_from_checkpoint,
        read_gt_suffix_for_checkpoint,
    )
    from canopy_height_modal_compare.data_pipeline import (
        ALL_VARIANTS,
        ModalDataset,
        S2_KEEP_BANDS,
        build_all_tiles,
    )

    ckpt = P(ckpt).resolve()
    if not ckpt.is_file():
        print(f"ERROR: checkpoint not found: {ckpt}", file=sys.stderr)
        raise SystemExit(1)

    gt_min_m = 1.5
    ndvi_threshold = 0.3
    use_ndvi = True
    use_buildings = True
    ae_unit_range_fallback = False
    max_tiles_per_block = 100
    seed = 0
    max_tiles = 0
    batch_size = 8
    max_batches = 0
    ckpt_arch = "auto"
    dropout_fb = 0.1

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )
    red_idx = S2_KEEP_BANDS.index("red")
    nir_idx = S2_KEEP_BANDS.index("nir")
    eps = np.float32(1e-6)

    meta = load_checkpoint_training_meta(ckpt)
    gt_suffix = read_gt_suffix_for_checkpoint(ckpt)
    if isinstance(meta.get("gt_suffix"), str) and meta["gt_suffix"]:
        gt_suffix = str(meta["gt_suffix"])
    embed_year = int(meta.get("embed_year", 2024))
    variants = tuple(meta.get("variants", [P(ckpt).parent.name]))
    if not variants:
        variants = (P(ckpt).parent.name,)
    if isinstance(meta.get("ae_unit_range"), bool):
        ae_unit_range = bool(meta["ae_unit_range"])
    else:
        ae_unit_range = ae_unit_range_fallback

    tiles, _ = build_all_tiles(
        s2_dir=str(repo_root / "data" / "s2_1km"),
        s1_dir=str(repo_root / "data" / "s1_1km"),
        gt_dir=str(repo_root / "data" / "gt_1km"),
        ae_dir=str(repo_root / "data" / "ae_embeddings_10px"),
        gt_suffix=gt_suffix,
        ae_bands=["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"],
        embed_year=embed_year,
        variants=list(variants),
        max_tiles_per_block=max_tiles_per_block,
        seed=seed,
        ae_unit_range=ae_unit_range,
        only_ae_year=embed_year,
    )
    tiles = sorted(
        tiles, key=lambda t: (str(t["block"]), int(t["tile_row"]), int(t["tile_col"]))
    )
    if max_tiles > 0:
        tiles = tiles[:max_tiles]
    print(
        f"[data] test tiles: {len(tiles)}  gt_suffix={gt_suffix}  embed_year={embed_year}"
    )

    pre_mask_npz = (
        repo_root
        / "models"
        / "v2_clean_retrain"
        / "masks"
        / f"v2_building_mask_{gt_suffix}.npz"
    )
    if use_buildings and not pre_mask_npz.is_file():
        print(f"ERROR: v2 building mask missing: {pre_mask_npz}", file=sys.stderr)
        raise SystemExit(1)
    z = np.load(pre_mask_npz) if use_buildings else None
    precomputed_map = (
        {k: np.asarray(z[k], dtype=bool) for k in z.files} if z is not None else None
    )
    print(
        f"[buildings] {pre_mask_npz.name} (True=building, {len(precomputed_map or {})} keys)"
    )

    model, _ = load_model_from_checkpoint(
        ckpt, device, architecture=ckpt_arch, dropout_fallback=dropout_fb
    )
    _vn = meta.get("variant")
    if not (isinstance(_vn, str) and _vn in ALL_VARIANTS):
        _vn = str(P(ckpt).parent.name)
        if _vn not in ALL_VARIANTS:
            _vn = "ae_s1"
    ds = ModalDataset(tiles, _vn, n_ae=10, augment=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)

    m_h_parts, m_ndvi_parts, m_bld_parts = [], [], []
    for t in tiles:
        gt = np.asarray(t["gt"], dtype=np.float32)
        s2 = np.asarray(t["s2"], dtype=np.float32)
        ndvi = (s2[nir_idx] - s2[red_idx]) / np.maximum(
            s2[nir_idx] + s2[red_idx], eps
        )
        m_h = np.isfinite(gt) & np.isfinite(ndvi) & (gt >= gt_min_m)
        m_n = ndvi >= ndvi_threshold
        tile_id = f"{str(t['block'])}_{int(t['tile_row'])}_{int(t['tile_col'])}"
        if use_buildings and precomputed_map is not None:
            m_on_bld = np.asarray(
                precomputed_map.get(tile_id, np.zeros(gt.shape, dtype=bool)),
                dtype=bool,
            )
            if m_on_bld.shape != gt.shape:
                m_on_bld = np.zeros(gt.shape, dtype=bool)
        else:
            m_on_bld = np.zeros(gt.shape, dtype=bool)
        m_h_parts.append(m_h.ravel())
        m_ndvi_parts.append(m_n.ravel())
        m_bld_parts.append(m_on_bld.ravel())

    m_h_all = np.concatenate(m_h_parts)
    m_ndvi_all = np.concatenate(m_ndvi_parts)
    m_on_building = np.concatenate(m_bld_parts)

    pred_parts, gt_parts = [], []
    with torch.no_grad():
        for i, (xb, yb) in enumerate(dl):
            if max_batches > 0 and i >= max_batches:
                break
            pred = model(xb.to(device))
            if pred.shape != yb.shape:
                pred = F.interpolate(
                    pred, yb.shape[-2:], mode="bilinear", align_corners=False
                )
            pred_parts.append(pred.cpu().numpy().ravel())
            gt_parts.append(yb.numpy().ravel())
    p = np.concatenate(pred_parts)
    g = np.concatenate(gt_parts)
    n_min = min(len(p), len(g), len(m_h_all), len(m_ndvi_all), len(m_on_building))
    p, g = p[:n_min], g[:n_min]
    m_h_all = m_h_all[:n_min]
    m_ndvi_all = m_ndvi_all[:n_min]
    m_on_building = m_on_building[:n_min]

    rows = []

    def _one(name: str, mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        r = p[mask] - g[mask]
        rows.append(
            {
                "mask": name,
                "n_pixels": int(mask.sum()),
                "retained_vs_height_pct": 100.0
                * float(mask.sum())
                / max(1, int(m_h_all.sum())),
                "MAE": float(np.mean(np.abs(r))),
                "RMSE": float(np.sqrt(np.mean(r**2))),
                "ME": float(np.mean(r)),
            }
        )

    m_height_excl = m_h_all & (
        ~m_on_building if use_buildings else np.ones_like(m_h_all, dtype=bool)
    )
    m_tall_on = (m_h_all & m_on_building) if use_buildings else np.zeros_like(
        m_h_all, dtype=bool
    )
    m_height_ndvi = m_h_all & (m_ndvi_all if use_ndvi else np.ones_like(m_h_all, dtype=bool))
    m_combined = m_h_all
    if use_ndvi:
        m_combined = m_combined & m_ndvi_all
    if use_buildings:
        m_combined = m_combined & (~m_on_building)

    _one("height_only", m_h_all)
    _one("height_ndvi", m_height_ndvi)
    _one("height_excl_building", m_height_excl)
    _one("tall_on_building", m_tall_on)
    _one("combined", m_combined)

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"\ncheckpoint: {ckpt}")


if __name__ == "__main__":
    import os
    import sys
    from pathlib import Path

    if len(sys.argv) > 1 and sys.argv[1] in ("--ui", "edit", "marimo"):
        app.run()
    else:
        here = Path(__file__).resolve()
        repo_root = Path.cwd()
        for base in [here.parent, *here.parents]:
            if (base / "models" / "canopy_height_modal_compare" / "band_focus_utils.py").is_file():
                repo_root = base
                break
        else:
            env = os.environ.get("CANOPY_HEIGHT_REPO", "").strip()
            repo_root = Path(env).expanduser().resolve() if env else Path.cwd()
        ck = os.environ.get(
            "CANOPY_HEIGHT_RESIDUALS_CKPT",
            str(
                repo_root
                / "models"
                / "v2_clean_retrain"
                / "checkpoints"
                / "v2_light_ae_s1_10m"
                / "light_unet.pt"
            ),
        )
        for a in sys.argv[1:]:
            if a.startswith("ckpt="):
                ck = a.split("=", 1)[1]
        _run_headless_single_ckpt(Path(ck), repo_root=repo_root)
