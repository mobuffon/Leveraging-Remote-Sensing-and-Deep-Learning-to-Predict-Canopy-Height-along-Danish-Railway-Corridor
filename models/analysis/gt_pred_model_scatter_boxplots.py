# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "pandas",
#     "matplotlib",
#     "pyarrow",
# ]
# ///

"""Interactive GT-vs-pred diagnostics across prediction roots.

Builds:
- per-model scatter/hexbin plots (prediction vs GT)
- residual boxplots grouped by GT-height bins

Supports selecting any combination of model run folders discovered under:
- ``predictions/gt_predicted``
- ``models/v2_clean_retrain/gt_predicted``
"""

import marimo

__generated_with = "0.22.0"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from pathlib import Path
    import os
    import math

    return Path, math, mo, np, os, pd, plt


@app.cell
def _(Path, os):
    def resolve_repo_root() -> Path:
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
        return cwd

    repo_root = resolve_repo_root()
    return (repo_root,)


@app.cell
def _(mo):
    mo.md("""
    # GT vs prediction diagnostics (multi-model)

    1) Set roots and click **Scan model runs**
    2) Pick any run combination
    3) Click **Load selected models & plot**
    """)
    return


@app.cell
def _(mo, repo_root):
    root_a_default = str(repo_root / "predictions" / "gt_predicted")
    root_b_default = str(repo_root / "models" / "v2_clean_retrain" / "gt_predicted")
    gt_primary_default = str(repo_root / "data" / "gt_1km")
    gt_fallback_default = str(repo_root / "predictions" / "data" / "gt_1km")
    custom_mask_default = str(
        repo_root / "models" / "analysis" / "artifacts" / "custom_structure_mask_10m.npz"
    )

    config = mo.md(
        """
    | Setting | Value |
    |---|---|
    | Prediction root A | {pred_root_a} |
    | Prediction root B | {pred_root_b} |
    | GT root (primary) | {gt_root_primary} |
    | GT root (fallback) | {gt_root_fallback} |
    | Apply GT height mask | {apply_gt_height_mask} |
    | GT min height threshold (m) | {gt_min_height_m} |
    | Apply building mask | {apply_building_mask} |
    | Apply custom structure mask | {apply_custom_mask} |
    | Custom structure mask NPZ | {custom_mask_npz} |
    | Max points per model (0 = all) | {max_points_per_model} |
    | GT bin width (m) for residual boxplots | {gt_bin_width_m} |
    | GT max for bins (m) | {gt_bin_max_m} |
    """
    ).batch(
        pred_root_a=mo.ui.text(value=root_a_default, full_width=True),
        pred_root_b=mo.ui.text(value=root_b_default, full_width=True),
        gt_root_primary=mo.ui.text(value=gt_primary_default, full_width=True),
        gt_root_fallback=mo.ui.text(value=gt_fallback_default, full_width=True),
        apply_gt_height_mask=mo.ui.checkbox(value=True, label=""),
        gt_min_height_m=mo.ui.number(
            start=0.0, stop=10.0, step=0.1, value=1.5, full_width=True
        ),
        apply_building_mask=mo.ui.checkbox(value=True, label=""),
        apply_custom_mask=mo.ui.checkbox(value=True, label=""),
        custom_mask_npz=mo.ui.text(value=custom_mask_default, full_width=True),
        max_points_per_model=mo.ui.number(
            start=0, stop=5_000_000, step=50_000, value=500_000, full_width=True
        ),
        gt_bin_width_m=mo.ui.number(
            start=1.0, stop=20.0, step=1.0, value=5.0, full_width=True
        ),
        gt_bin_max_m=mo.ui.number(
            start=20.0, stop=100.0, step=5.0, value=50.0, full_width=True
        ),
    )
    scan_btn = mo.ui.run_button(label="Scan model runs", full_width=True)
    controls_ui = mo.vstack([config, scan_btn], gap=0.6)
    controls_ui
    return config, scan_btn


@app.cell
def _(Path, config, mo, repo_root, scan_btn):
    def discover_model_runs(root_dir: Path) -> list[Path]:
        if not root_dir.is_dir():
            return []
        parents = set()
        for pq in root_dir.rglob("GT_1km_*.parquet"):
            parents.add(pq.parent.resolve())
        return sorted(parents)

    if not scan_btn.value:
        catalog_ui = mo.callout(mo.md("Press **Scan model runs**."), kind="neutral")
        run_catalog = {}
    else:
        root_a = Path(str(config.value["pred_root_a"]).strip()).expanduser()
        root_b = Path(str(config.value["pred_root_b"]).strip()).expanduser()
        if not root_a.is_absolute():
            root_a = (repo_root / root_a).resolve()
        if not root_b.is_absolute():
            root_b = (repo_root / root_b).resolve()

        runs_a = discover_model_runs(root_a)
        runs_b = discover_model_runs(root_b)

        run_catalog = {}
        for _run_dir in runs_a:
            _run_key = f"A:{_run_dir.relative_to(root_a)}"
            run_catalog[_run_key] = str(_run_dir)
        for _run_dir in runs_b:
            _run_key = f"B:{_run_dir.relative_to(root_b)}"
            if _run_key in run_catalog:
                _run_key = f"B:{_run_dir.name}"
            run_catalog[_run_key] = str(_run_dir)

        catalog_ui = mo.callout(
            mo.md(
                f"Discovered **{len(runs_a)}** runs in A and **{len(runs_b)}** runs in B "
                f"(total selectable: **{len(run_catalog)}**)."
            ),
            kind="info",
        )

    option_labels = sorted(run_catalog.keys())
    initial_pick = option_labels[: min(6, len(option_labels))]
    run_picker = mo.ui.multiselect(
        options=option_labels,
        value=initial_pick,
        full_width=True,
        label="Model runs",
    )
    plot_btn = mo.ui.run_button(label="Load selected models & plot", full_width=True)
    select_ui = mo.vstack([catalog_ui, run_picker, plot_btn], gap=0.55)
    select_ui
    return plot_btn, run_catalog, run_picker


@app.cell
def _(Path, config, mo, np, pd, plot_btn, repo_root, run_catalog, run_picker):
    mo.stop(not plot_btn.value, mo.md("Click **Load selected models & plot**."))
    mo.stop(len(run_picker.value) == 0, mo.md("Select at least one model run."))

    max_points_per_model = int(config.value["max_points_per_model"])
    apply_gt_height_mask = bool(config.value["apply_gt_height_mask"])
    gt_min_height_m = float(config.value["gt_min_height_m"])
    apply_building_mask = bool(config.value["apply_building_mask"])
    apply_custom_mask = bool(config.value["apply_custom_mask"])
    gt_roots = []
    for _cfg_key in ["gt_root_primary", "gt_root_fallback"]:
        _root_path = Path(str(config.value[_cfg_key]).strip()).expanduser()
        if not _root_path.is_absolute():
            _root_path = (repo_root / _root_path).resolve()
        gt_roots.append(_root_path)

    custom_mask_path = Path(str(config.value["custom_mask_npz"]).strip()).expanduser()
    if not custom_mask_path.is_absolute():
        custom_mask_path = (repo_root / custom_mask_path).resolve()

    custom_mask_cache: dict[str, dict | None] = {}
    custom_removed_total = 0
    filter_notes: list[str] = []

    def resolve_gt_parquet(pred_name: str) -> Path | None:
        seen = set()
        for root in gt_roots:
            if root in seen:
                continue
            seen.add(root)
            cand = root / pred_name
            if cand.is_file():
                return cand
        return None

    def infer_gt_suffix(pred_name: str, pred_df: pd.DataFrame) -> str:
        if pred_name.endswith("_2_5m.parquet"):
            return "2_5m"
        if pred_name.endswith("_10m.parquet"):
            return "10m"
        if pred_name.endswith("_5m.parquet"):
            return "5m"
        if "resolution_m" in pred_df.columns and len(pred_df) > 0:
            _r = float(pred_df["resolution_m"].iloc[0])
            if abs(_r - 2.5) < 0.2:
                return "2_5m"
            if abs(_r - 5.0) < 0.2:
                return "5m"
        return "10m"

    def resolve_building_mask_path(gt_suffix: str) -> Path | None:
        candidates = [
            repo_root / "models" / "v2_clean_retrain" / "masks" / f"v2_building_mask_{gt_suffix}.npz",
            repo_root / "predictions" / "masks" / f"v2_building_mask_{gt_suffix}.npz",
        ]
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    def resolve_custom_mask_path(gt_suffix: str) -> Path:
        if gt_suffix == "10m":
            return custom_mask_path
        _name = custom_mask_path.name
        if "_10m.npz" in _name:
            return custom_mask_path.with_name(_name.replace("_10m.npz", f"_{gt_suffix}.npz"))
        return custom_mask_path.with_name(f"{custom_mask_path.stem}_{gt_suffix}.npz")

    mask_cache: dict[str, dict | None] = {}

    selected = list(run_picker.value)
    points_frames = []
    summary_rows = []

    with mo.status.spinner(title="Reading selected models and pairing GT files..."):
        for model_label in selected:
            run_dir = Path(run_catalog[model_label])
            pred_files = sorted(run_dir.glob("GT_1km_*.parquet"))
            if not pred_files:
                summary_rows.append(
                    {
                        "model": model_label,
                        "pairs": 0,
                        "n_points": 0,
                        "rmse_m": np.nan,
                        "mae_m": np.nan,
                        "me_m": np.nan,
                        "r2": np.nan,
                    }
                )
                continue

            model_parts = []
            paired = 0
            for pred_fp in pred_files:
                gt_fp = resolve_gt_parquet(pred_fp.name)
                if gt_fp is None:
                    continue
                try:
                    pred_df = pd.read_parquet(
                        pred_fp,
                        columns=[
                            "block_id",
                            "tile_row",
                            "tile_col",
                            "source_file",
                            "row_index",
                            "col_index",
                            "canopy_height_m",
                            "resolution_m",
                        ],
                    )
                except Exception:
                    try:
                        pred_df = pd.read_parquet(pred_fp)
                    except Exception:
                        continue
                try:
                    gt_df = pd.read_parquet(
                        gt_fp,
                        columns=["source_file", "row_index", "col_index", "canopy_height_m"],
                    )
                except Exception:
                    try:
                        gt_df = pd.read_parquet(gt_fp)
                    except Exception:
                        continue

                merged = pred_df.rename(columns={"canopy_height_m": "pred_m"}).merge(
                    gt_df.rename(columns={"canopy_height_m": "gt_m"}),
                    on=["source_file", "row_index", "col_index"],
                    how="inner",
                )
                if merged.empty:
                    continue

                merged["gt_m"] = pd.to_numeric(merged["gt_m"], errors="coerce")
                merged["pred_m"] = pd.to_numeric(merged["pred_m"], errors="coerce")
                merged = merged[np.isfinite(merged["gt_m"]) & np.isfinite(merged["pred_m"])]
                if merged.empty:
                    continue

                if apply_gt_height_mask:
                    merged = merged[merged["gt_m"] > gt_min_height_m]
                    if merged.empty:
                        continue

                if apply_building_mask:
                    needed = {"block_id", "tile_row", "tile_col", "row_index", "col_index"}
                    if needed.issubset(set(merged.columns)):
                        _suffix = infer_gt_suffix(pred_fp.name, pred_df)
                        _mask_key = f"mask::{_suffix}"
                        if _mask_key not in mask_cache:
                            _mask_path = resolve_building_mask_path(_suffix)
                            if _mask_path is None:
                                mask_cache[_mask_key] = None
                                filter_notes.append(f"Missing building mask for `{_suffix}`.")
                            else:
                                try:
                                    mask_cache[_mask_key] = dict(np.load(str(_mask_path)))
                                except Exception:
                                    mask_cache[_mask_key] = None
                                    filter_notes.append(f"Failed reading building mask `{_mask_path}`.")

                        _mask_dict = mask_cache.get(_mask_key)
                        if _mask_dict is not None:
                            _kept_groups = []
                            _group_cols = ["block_id", "tile_row", "tile_col"]
                            for (_bid, _tr, _tc), _sub in merged.groupby(_group_cols, sort=False):
                                try:
                                    _n_blk, _e_blk = [int(x) for x in str(_bid).split("_")]
                                    _wr = int(_tr) - _n_blk * 10
                                    _wc = int(_tc) - _e_blk * 10
                                    _mkey = f"{_bid}_{_wr}_{_wc}"
                                    if _mkey in _mask_dict:
                                        _mask_arr = _mask_dict[_mkey]
                                        _ri = _sub["row_index"].to_numpy(np.int32)
                                        _ci = _sub["col_index"].to_numpy(np.int32)
                                        _valid = (
                                            (_ri >= 0)
                                            & (_ci >= 0)
                                            & (_ri < _mask_arr.shape[0])
                                            & (_ci < _mask_arr.shape[1])
                                        )
                                        if np.any(_valid):
                                            _sub_valid = _sub[_valid].copy()
                                            _ri2 = _sub_valid["row_index"].to_numpy(np.int32)
                                            _ci2 = _sub_valid["col_index"].to_numpy(np.int32)
                                            _is_building = _mask_arr[_ri2, _ci2].astype(bool)
                                            _kept_groups.append(_sub_valid[~_is_building])
                                    else:
                                        _kept_groups.append(_sub)
                                except Exception:
                                    _kept_groups.append(_sub)
                            merged = (
                                pd.concat(_kept_groups, ignore_index=True)
                                if len(_kept_groups)
                                else merged.iloc[0:0]
                            )
                            if merged.empty:
                                continue
                    else:
                        filter_notes.append(
                            f"Skipping building mask for `{pred_fp.name}` (missing block/tile columns)."
                        )

                if apply_custom_mask:
                    needed = {"block_id", "tile_row", "tile_col", "row_index", "col_index"}
                    if needed.issubset(set(merged.columns)):
                        _suffix = infer_gt_suffix(pred_fp.name, pred_df)
                        _cm_key = f"custom::{_suffix}"
                        if _cm_key not in custom_mask_cache:
                            _cm_path = resolve_custom_mask_path(_suffix)
                            if _cm_path.is_file():
                                try:
                                    custom_mask_cache[_cm_key] = dict(np.load(str(_cm_path), allow_pickle=False))
                                except Exception:
                                    custom_mask_cache[_cm_key] = None
                                    filter_notes.append(f"Failed reading custom mask file: `{_cm_path}`.")
                            else:
                                custom_mask_cache[_cm_key] = None
                                filter_notes.append(f"Custom mask file not found: `{_cm_path}`.")

                        _custom_mask_data = custom_mask_cache.get(_cm_key)
                        if _custom_mask_data is not None:
                            _kept_groups = []
                            _group_cols = ["block_id", "tile_row", "tile_col"]
                            for (_bid, _tr, _tc), _sub in merged.groupby(_group_cols, sort=False):
                                try:
                                    _n_blk, _e_blk = [int(x) for x in str(_bid).split("_")]
                                    _wr = int(_tr) - _n_blk * 10
                                    _wc = int(_tc) - _e_blk * 10
                                    _mkey = f"{_bid}_{_wr}_{_wc}"
                                    if _mkey in _custom_mask_data:
                                        _mask_arr = _custom_mask_data[_mkey].astype(bool)
                                        _ri = _sub["row_index"].to_numpy(np.int32)
                                        _ci = _sub["col_index"].to_numpy(np.int32)
                                        _valid = (
                                            (_ri >= 0)
                                            & (_ci >= 0)
                                            & (_ri < _mask_arr.shape[0])
                                            & (_ci < _mask_arr.shape[1])
                                        )
                                        if np.any(_valid):
                                            _sub_valid = _sub[_valid].copy()
                                            _ri2 = _sub_valid["row_index"].to_numpy(np.int32)
                                            _ci2 = _sub_valid["col_index"].to_numpy(np.int32)
                                            _is_masked = _mask_arr[_ri2, _ci2]
                                            custom_removed_total += int(_is_masked.sum())
                                            _kept_groups.append(_sub_valid[~_is_masked])
                                    else:
                                        _kept_groups.append(_sub)
                                except Exception:
                                    _kept_groups.append(_sub)
                            merged = (
                                pd.concat(_kept_groups, ignore_index=True)
                                if len(_kept_groups)
                                else merged.iloc[0:0]
                            )
                            if merged.empty:
                                continue
                    else:
                        filter_notes.append(
                            f"Skipping custom mask for `{pred_fp.name}` (missing block/tile columns)."
                        )

                merged = merged[["gt_m", "pred_m"]].astype("float64")
                merged["residual_m"] = merged["pred_m"] - merged["gt_m"]
                model_parts.append(merged)
                paired += 1

            if len(model_parts) == 0:
                summary_rows.append(
                    {
                        "model": model_label,
                        "pairs": paired,
                        "n_points": 0,
                        "rmse_m": np.nan,
                        "mae_m": np.nan,
                        "me_m": np.nan,
                        "r2": np.nan,
                    }
                )
                continue

            model_df = pd.concat(model_parts, ignore_index=True)
            model_df = model_df[np.isfinite(model_df["gt_m"]) & np.isfinite(model_df["pred_m"])]
            if max_points_per_model > 0 and len(model_df) > max_points_per_model:
                model_df = model_df.sample(max_points_per_model, random_state=42)
            model_df["model"] = model_label
            points_frames.append(model_df)

            _gt = model_df["gt_m"].to_numpy()
            _pred = model_df["pred_m"].to_numpy()
            _resid = model_df["residual_m"].to_numpy()
            _rmse = float(np.sqrt(np.mean((_pred - _gt) ** 2))) if len(_gt) else np.nan
            _mae = float(np.mean(np.abs(_resid))) if len(_gt) else np.nan
            _me = float(np.mean(_resid)) if len(_gt) else np.nan
            if len(_gt) and np.var(_gt) > 0:
                _r2 = float(
                    1.0
                    - np.sum((_pred - _gt) ** 2) / np.sum((_gt - np.mean(_gt)) ** 2)
                )
            else:
                _r2 = np.nan
            summary_rows.append(
                {
                    "model": model_label,
                    "pairs": paired,
                    "n_points": int(len(model_df)),
                    "rmse_m": _rmse,
                    "mae_m": _mae,
                    "me_m": _me,
                    "r2": _r2,
                }
            )

    summary_df = pd.DataFrame(summary_rows).sort_values(["rmse_m", "mae_m"], na_position="last")
    points_df = (
        pd.concat(points_frames, ignore_index=True)
        if len(points_frames) > 0
        else pd.DataFrame(columns=["gt_m", "pred_m", "residual_m", "model"])
    )

    load_info = mo.callout(
        mo.md(
            f"Loaded **{len(points_df):,}** points across **{points_df['model'].nunique()}** selected models.\n\n"
            f"GT mask: **{'on' if apply_gt_height_mask else 'off'}**"
            + (f" (`gt > {gt_min_height_m:.2f} m`)" if apply_gt_height_mask else "")
            + f" · Building mask: **{'on' if apply_building_mask else 'off'}**."
            + f" · Custom mask: **{'on' if apply_custom_mask else 'off'}**."
            + (
                f" (removed **{custom_removed_total:,}** px)"
                if apply_custom_mask and custom_removed_total > 0
                else ""
            )
            + (
                f"\n\nNotes:\n- " + "\n- ".join(sorted(set(filter_notes))[:8])
                if len(filter_notes)
                else ""
            )
        ),
        kind="success" if len(points_df) else "warn",
    )
    load_info
    return points_df, summary_df


@app.cell
def _(config, mo, np, pd, points_df, summary_df):
    mo.stop(len(points_df) == 0, mo.md("No matched GT/prediction points to plot."))
    _bin_w = float(config.value["gt_bin_width_m"])
    _bin_max = float(config.value["gt_bin_max_m"])
    if _bin_w > 0 and _bin_max > _bin_w:
        _bins = np.arange(0.0, _bin_max + _bin_w, _bin_w, dtype="float64")
        if len(_bins) < 2:
            _bins = np.array([0.0, _bin_max], dtype="float64")
        _counts = []
        for _model_name, _dm in points_df.groupby("model", sort=True):
            _row = {"model": _model_name}
            for _b0, _b1 in zip(_bins[:-1], _bins[1:]):
                _label = f"{int(_b0)}-{int(_b1)}m"
                _n = int(((_dm["gt_m"] >= _b0) & (_dm["gt_m"] < _b1)).sum())
                _row[_label] = _n
            _counts.append(_row)
        _counts_df = summary_df[["model"]].merge(pd.DataFrame(_counts), on="model", how="left").fillna(0)
        for _c in _counts_df.columns:
            if _c != "model":
                _counts_df[_c] = _counts_df[_c].astype(int)
        _counts_ui = mo.vstack(
            [
                mo.md("### Pixels per GT-height bin (by model)"),
                mo.ui.table(_counts_df),
            ],
            gap=0.35,
        )
    else:
        _counts_ui = mo.callout(
            mo.md("Invalid GT bin settings; cannot compute per-bin pixel counts."),
            kind="warn",
        )
    stats_ui = mo.vstack(
        [
            mo.md("## Model metrics"),
            mo.ui.table(summary_df),
            _counts_ui,
        ],
        gap=0.45,
    )
    stats_ui
    return


@app.cell
def _(math, mo, np, plt, points_df):
    mo.stop(len(points_df) == 0, mo.md(""))
    _model_names = sorted(points_df["model"].unique())
    _n_models = len(_model_names)
    _n_cols = 2 if _n_models > 1 else 1
    _n_rows = int(math.ceil(_n_models / _n_cols))

    _fig_scatter, _axes = plt.subplots(
        _n_rows, _n_cols, figsize=(7.0 * _n_cols, 5.5 * _n_rows), squeeze=False
    )
    _axes_flat = _axes.flatten()

    for _i, _model_name in enumerate(_model_names):
        _ax_scatter = _axes_flat[_i]
        _model_df = points_df[points_df["model"] == _model_name]
        if len(_model_df) == 0:
            _ax_scatter.set_title(_model_name)
            _ax_scatter.text(
                0.5, 0.5, "No data", ha="center", va="center", transform=_ax_scatter.transAxes
            )
            continue

        _gt_vals = _model_df["gt_m"].to_numpy()
        _pred_vals = _model_df["pred_m"].to_numpy()
        _hb = _ax_scatter.hexbin(
            _gt_vals, _pred_vals, gridsize=65, bins="log", mincnt=1, cmap="YlGnBu"
        )
        _lim_lo = 0.0
        _lim_hi = 40.0
        _ax_scatter.plot([_lim_lo, _lim_hi], [_lim_lo, _lim_hi], "--", color="gray", linewidth=1.0)
        _ax_scatter.set_xlim(_lim_lo, _lim_hi)
        _ax_scatter.set_ylim(_lim_lo, _lim_hi)
        _ax_scatter.set_xlabel("GT height (m)")
        _ax_scatter.set_ylabel("Prediction (m)")
        _rmse_scatter = float(np.sqrt(np.mean((_pred_vals - _gt_vals) ** 2)))
        _me_scatter = float(np.mean(_pred_vals - _gt_vals))
        _ax_scatter.set_title(
            f"{_model_name}\nRMSE={_rmse_scatter:.2f}, ME={_me_scatter:+.2f}, n={len(_model_df):,}"
        )
        _fig_scatter.colorbar(_hb, ax=_ax_scatter, label="log10(count)")

    for _j in range(_n_models, len(_axes_flat)):
        _axes_flat[_j].axis("off")

    _fig_scatter.suptitle("Prediction vs GT scatter per model", y=1.01, fontsize=14)
    _fig_scatter.tight_layout()
    _fig_scatter
    return


@app.cell
def _(config, mo, np, plt, points_df):
    mo.stop(len(points_df) == 0, mo.md(""))
    _bin_w = float(config.value["gt_bin_width_m"])
    _bin_max = float(config.value["gt_bin_max_m"])
    mo.stop(_bin_w <= 0, mo.md("GT bin width must be > 0."))
    mo.stop(_bin_max <= _bin_w, mo.md("GT max must be larger than bin width."))

    _model_names = sorted(points_df["model"].unique())
    _bins = np.arange(0.0, _bin_max + _bin_w, _bin_w, dtype="float64")
    if len(_bins) < 2:
        _bins = np.array([0.0, _bin_max], dtype="float64")
    _labels = [f"{int(b0)}-{int(b1)}" for b0, b1 in zip(_bins[:-1], _bins[1:])]

    _fig_box, _ax_box = plt.subplots(figsize=(max(10, len(_labels) * 0.9), 6))
    _n_models = len(_model_names)
    _width = 0.8 / max(_n_models, 1)
    _cmap = plt.cm.get_cmap("tab10", _n_models)

    for _mi, _model_name in enumerate(_model_names):
        _dm = points_df[points_df["model"] == _model_name]
        _bucketed = []
        for _b0, _b1 in zip(_bins[:-1], _bins[1:]):
            _vals = _dm[(_dm["gt_m"] >= _b0) & (_dm["gt_m"] < _b1)]["residual_m"].to_numpy()
            if len(_vals) == 0:
                _vals = np.array([np.nan], dtype="float64")
            _bucketed.append(_vals)
        _pos = np.arange(len(_labels), dtype="float64") + (
            _mi - (_n_models - 1) / 2.0
        ) * _width
        _bp = _ax_box.boxplot(
            _bucketed,
            positions=_pos,
            widths=_width * 0.92,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
        )
        _color = _cmap(_mi)
        for _patch in _bp["boxes"]:
            _patch.set_facecolor(_color)
            _patch.set_alpha(0.55)
            _patch.set_edgecolor(_color)
        for k in ["whiskers", "caps", "medians"]:
            for _artist in _bp[k]:
                _artist.set_color(_color)
                _artist.set_linewidth(1.1)

    _ax_box.axhline(0.0, linestyle="--", linewidth=1.0, color="gray")
    _ax_box.set_xticks(np.arange(len(_labels)))
    _ax_box.set_xticklabels(_labels, rotation=40, ha="right")
    _ax_box.set_xlabel("GT height bin (m)")
    _ax_box.set_ylabel("Residual (pred - gt) [m]")
    _ax_box.set_title("Residual distributions by GT-height bin")
    _ax_box.grid(axis="y", alpha=0.25)
    _handles = [
        plt.Line2D([0], [0], color=_cmap(_i), lw=8, alpha=0.7, label=_model_names[_i])
        for _i in range(_n_models)
    ]
    _ax_box.legend(handles=_handles, loc="best", fontsize=9)
    _fig_box.tight_layout()
    _fig_box
    return


@app.cell
def _(repo_root):
    def _():
        from pathlib import Path
        import numpy as np
        import pandas as pd

        custom_mask_default = str(
            repo_root / "models" / "analysis" / "artifacts" / "custom_structure_mask_10m.npz"
        )

        mask_path = Path(custom_mask_default)
        mask_npz = np.load(mask_path, allow_pickle=False)

        rows = []
        for key in mask_npz.files:
            arr = mask_npz[key].astype(bool)
            rows.append(
                {
                    "mask_key": key,
                    "shape_h": arr.shape[0],
                    "shape_w": arr.shape[1],
                    "n_pixels": int(arr.size),
                    "n_masked": int(arr.sum()),
                    "pct_masked": float(arr.mean() * 100.0),
                }
            )

        mask_df = (
            pd.DataFrame(rows)
            .sort_values(["n_masked", "pct_masked"], ascending=False)
            .reset_index(drop=True)
        )
        return mask_df


    _()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
