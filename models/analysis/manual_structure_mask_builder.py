# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "pandas",
#     "matplotlib",
#     "folium",
#     "pyproj",
#     "pyarrow",
# ]
# ///

"""Manual mask builder for unusual-structure error regions.

Workflow:
1) Load one prediction run and matching GT parquet files.
2) Pick a tile and inspect error / GT / prediction maps.
3) Compare tile extent on Esri satellite.
4) Define rectangle regions in pixel coordinates.
5) Save tile mask into a custom NPZ (separate from building masks).
"""

import marimo

__generated_with = "0.22.0"
app = marimo.App(width="full")


@app.cell
def _():
    import os
    from pathlib import Path

    import folium
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from pyproj import Transformer

    return Path, Transformer, folium, mo, np, os, pd, plt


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
    # Manual unusual-structure mask builder

    Build a **custom exclusion mask** for places where errors come from unusual structures
    (not tree signal). You can inspect tile errors, compare against Esri satellite, and
    save a tile mask into your own NPZ file.
    """)
    return


@app.cell
def _(mo, repo_root):
    pred_root_a_default = str(repo_root / "predictions" / "gt_predicted")
    pred_root_b_default = str(repo_root / "models" / "v2_clean_retrain" / "gt_predicted")
    gt_primary_default = str(repo_root / "data" / "gt_1km")
    gt_fallback_default = str(repo_root / "predictions" / "data" / "gt_1km")
    out_mask_default = str(
        repo_root / "models" / "analysis" / "artifacts" / "custom_structure_mask_10m.npz"
    )

    load_form = mo.md(
        """
    | Setting | Value |
    |---|---|
    | Prediction root A | {pred_root_a} |
    | Prediction root B | {pred_root_b} |
    | GT root (primary) | {gt_root_primary} |
    | GT root (fallback) | {gt_root_fallback} |
    | Custom mask output NPZ | {mask_out_npz} |
    | GT min height filter (0 = disabled) | {gt_min_height_m} |
    """
    ).batch(
        pred_root_a=mo.ui.text(value=pred_root_a_default, full_width=True),
        pred_root_b=mo.ui.text(value=pred_root_b_default, full_width=True),
        gt_root_primary=mo.ui.text(value=gt_primary_default, full_width=True),
        gt_root_fallback=mo.ui.text(value=gt_fallback_default, full_width=True),
        mask_out_npz=mo.ui.text(value=out_mask_default, full_width=True),
        gt_min_height_m=mo.ui.number(start=0.0, stop=20.0, step=0.1, value=1.5, full_width=True),
    )
    scan_btn = mo.ui.run_button(label="Scan runs", full_width=True)
    _ui = mo.vstack([load_form, scan_btn], gap=0.55)
    _ui
    return load_form, scan_btn


@app.cell
def _(Path, load_form, mo, repo_root, scan_btn):
    def discover_model_runs(root_dir: Path) -> list[Path]:
        if not root_dir.is_dir():
            return []
        out = set()
        for pq in root_dir.rglob("GT_1km_*.parquet"):
            out.add(pq.parent.resolve())
        return sorted(out)

    if not scan_btn.value:
        run_catalog = {}
        run_ui = mo.callout(mo.md("Press **Scan runs**."), kind="neutral")
    else:
        root_a = Path(str(load_form.value["pred_root_a"]).strip()).expanduser()
        root_b = Path(str(load_form.value["pred_root_b"]).strip()).expanduser()
        if not root_a.is_absolute():
            root_a = (repo_root / root_a).resolve()
        if not root_b.is_absolute():
            root_b = (repo_root / root_b).resolve()

        runs_a = discover_model_runs(root_a)
        runs_b = discover_model_runs(root_b)

        run_catalog = {}
        for _r in runs_a:
            _k = f"A:{_r.relative_to(root_a)}"
            run_catalog[_k] = str(_r)
        for _r in runs_b:
            _k = f"B:{_r.relative_to(root_b)}"
            if _k in run_catalog:
                _k = f"B:{_r.name}"
            run_catalog[_k] = str(_r)

        run_ui = mo.callout(
            mo.md(
                f"Found **{len(runs_a)}** runs in A and **{len(runs_b)}** runs in B "
                f"(total **{len(run_catalog)}**)."
            ),
            kind="info",
        )

    run_options = sorted(run_catalog.keys())
    run_pick = mo.ui.dropdown(
        options=run_options,
        value=run_options[0] if run_options else None,
        full_width=True,
        label="Run",
    )
    load_btn = mo.ui.run_button(label="Load run tiles", full_width=True)
    _ui = mo.vstack([run_ui, run_pick, load_btn], gap=0.5)
    _ui
    return load_btn, run_catalog, run_pick


@app.cell
def _(Path, load_btn, load_form, mo, np, pd, repo_root, run_catalog, run_pick):
    mo.stop(not load_btn.value, mo.md("Choose run and click **Load run tiles**."))
    mo.stop(run_pick.value is None, mo.md("No run available. Check roots and scan again."))

    pred_run_dir = Path(run_catalog[run_pick.value]).resolve()
    gt_roots = []
    for _k in ["gt_root_primary", "gt_root_fallback"]:
        _p = Path(str(load_form.value[_k]).strip()).expanduser()
        if not _p.is_absolute():
            _p = (repo_root / _p).resolve()
        gt_roots.append(_p)
    gt_min_height_m = float(load_form.value["gt_min_height_m"])

    def resolve_gt(pred_name: str) -> Path | None:
        _seen = set()
        for _root in gt_roots:
            if _root in _seen:
                continue
            _seen.add(_root)
            _cand = _root / pred_name
            if _cand.is_file():
                return _cand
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

    tile_df_rows = []
    pixel_tables = {}
    pair_count = 0
    mask_cache: dict[str, dict | None] = {}

    with mo.status.spinner(title="Loading run parquets and computing tile statistics..."):
        for pred_fp in sorted(pred_run_dir.glob("GT_1km_*.parquet")):
            gt_fp = resolve_gt(pred_fp.name)
            if gt_fp is None:
                continue
            try:
                pr = pd.read_parquet(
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
                pr = pd.read_parquet(pred_fp)
            try:
                gt = pd.read_parquet(
                    gt_fp,
                    columns=["source_file", "row_index", "col_index", "canopy_height_m"],
                )
            except Exception:
                gt = pd.read_parquet(gt_fp)

            merged = pr.rename(columns={"canopy_height_m": "pred_m"}).merge(
                gt.rename(columns={"canopy_height_m": "gt_m"}),
                on=["source_file", "row_index", "col_index"],
                how="inner",
            )
            if merged.empty:
                continue

            merged["gt_m"] = pd.to_numeric(merged["gt_m"], errors="coerce")
            merged["pred_m"] = pd.to_numeric(merged["pred_m"], errors="coerce")
            merged = merged[np.isfinite(merged["gt_m"]) & np.isfinite(merged["pred_m"])]
            if gt_min_height_m > 0:
                merged = merged[merged["gt_m"] > gt_min_height_m]
            if merged.empty:
                continue

            merged["residual_m"] = merged["pred_m"] - merged["gt_m"]
            pair_count += 1
            _suffix = infer_gt_suffix(pred_fp.name, pr)
            _mask_key = f"mask::{_suffix}"
            if _mask_key not in mask_cache:
                _mask_path = resolve_building_mask_path(_suffix)
                if _mask_path is None:
                    mask_cache[_mask_key] = None
                else:
                    try:
                        mask_cache[_mask_key] = dict(np.load(str(_mask_path), allow_pickle=False))
                    except Exception:
                        mask_cache[_mask_key] = None
            _mask_dict = mask_cache.get(_mask_key)

            group_cols = ["block_id", "tile_row", "tile_col"]
            for (_bid, _tr, _tc), sub in merged.groupby(group_cols, sort=False):
                _sub = sub.copy()
                _is_building = np.zeros(len(_sub), dtype=bool)
                if _mask_dict is not None:
                    try:
                        _bid_n, _bid_e = [int(x) for x in str(_bid).split("_")]
                        _wr = int(_tr) - _bid_n * 10
                        _wc = int(_tc) - _bid_e * 10
                        _mkey = f"{_bid}_{_wr}_{_wc}"
                        if _mkey in _mask_dict:
                            _marr = _mask_dict[_mkey]
                            _ri = _sub["row_index"].to_numpy(np.int32)
                            _ci = _sub["col_index"].to_numpy(np.int32)
                            _valid = (
                                (_ri >= 0)
                                & (_ci >= 0)
                                & (_ri < _marr.shape[0])
                                & (_ci < _marr.shape[1])
                            )
                            if np.any(_valid):
                                _idx = np.where(_valid)[0]
                                _is_building[_idx] = _marr[_ri[_valid], _ci[_valid]].astype(bool)
                    except Exception:
                        pass
                _sub["is_building"] = _is_building

                _key = f"{_bid}|{int(_tr)}|{int(_tc)}"
                pixel_tables[_key] = _sub[
                    ["source_file", "row_index", "col_index", "gt_m", "pred_m", "residual_m", "is_building"]
                ].copy()
                _non = _sub.loc[~_sub["is_building"]]
                _n_non = int(len(_non))
                _mae_non = float(np.mean(np.abs(_non["residual_m"]))) if _n_non > 0 else np.nan
                _maxae = float(np.max(np.abs(_sub["residual_m"]))) if len(_sub) > 0 else np.nan
                _maxae_non = float(np.max(np.abs(_non["residual_m"]))) if _n_non > 0 else np.nan
                _max_gt = float(np.max(_sub["gt_m"])) if len(_sub) > 0 else np.nan

                tile_df_rows.append(
                    {
                        "tile_key": _key,
                        "block_id": str(_bid),
                        "tile_row": int(_tr),
                        "tile_col": int(_tc),
                        "n": int(len(_sub)),
                        "n_building": int(_sub["is_building"].sum()),
                        "n_non_building": _n_non,
                        "mae_m": float(np.mean(np.abs(_sub["residual_m"]))),
                        "mae_non_building_m": _mae_non,
                        "max_abs_err_m": _maxae,
                        "max_abs_err_non_building_m": _maxae_non,
                        "max_gt_m": _max_gt,
                        "rmse_m": float(np.sqrt(np.mean(_sub["residual_m"] ** 2))),
                        "me_m": float(np.mean(_sub["residual_m"])),
                        "resolution_m": float(_sub["resolution_m"].iloc[0])
                        if "resolution_m" in _sub.columns
                        else np.nan,
                    }
                )

    tile_stats_df = pd.DataFrame(tile_df_rows)
    if len(tile_stats_df) > 0:
        tile_stats_df = tile_stats_df.sort_values("max_gt_m", ascending=False)
    load_note = mo.callout(
        mo.md(
            f"Loaded **{len(tile_stats_df)}** tiles from **{pair_count}** matched parquet pairs "
            f"in `{pred_run_dir}`.\n\n"
            "Prioritization now uses **max GT height** per tile (descending)."
        ),
        kind="success" if len(tile_stats_df) else "warn",
    )
    load_note
    return pixel_tables, tile_stats_df


@app.cell
def _(mo, tile_stats_df):
    mo.stop(len(tile_stats_df) == 0, mo.md("No tiles loaded."))
    top_n = mo.ui.slider(
        start=10,
        stop=500,
        value=120,
        step=10,
        show_value=True,
        label="Top N tiles by max GT height",
    )
    manual_tile_key = mo.ui.text(
        value="614_65|6142|652",
        label="Manual tile key (block_id|tile_row|tile_col); clear to use only the ranked list below",
        full_width=True,
    )
    return manual_tile_key, top_n


@app.cell
def _(manual_tile_key, pixel_tables, tile_stats_df, top_n):
    ranked = tile_stats_df.sort_values("max_gt_m", ascending=False)
    base = list(ranked.head(int(top_n.value))["tile_key"])
    _manual_key = str(manual_tile_key.value).strip()
    if _manual_key:
        rest = [x for x in base if x != _manual_key]
        tile_options = [_manual_key] + rest
    else:
        tile_options = base
    return (tile_options,)


@app.cell
def _(mo, manual_tile_key, pixel_tables, tile_options, top_n):
    _opts = list(tile_options)
    _manual_key = str(manual_tile_key.value).strip()
    _warn = None
    if _manual_key and _manual_key not in pixel_tables:
        _warn = mo.callout(
            mo.md(
                f"Tile `{_manual_key}` is not in the loaded run (wrong run, typo, or tile missing from parquets). "
                "Pick another run or fix the key."
            ),
            kind="warn",
        )
    tile_pick = mo.ui.dropdown(
        options=_opts,
        value=_opts[0] if _opts else None,
        label="Tile",
        full_width=True,
    )
    rect_text = mo.ui.text_area(
        value="",
        label="Manual rectangles (one per line: row_start,row_end,col_start,col_end)",
        full_width=True,
        rows=6,
    )
    err_threshold = mo.ui.number(
        start=0.0,
        stop=50.0,
        step=0.5,
        value=0.0,
        label="Optional abs(error) seed threshold (0 = disabled)",
        full_width=True,
    )
    save_btn = mo.ui.run_button(label="Save mask for selected tile", full_width=True)

    _rows = [
        manual_tile_key,
        mo.hstack([top_n, tile_pick], gap=1.0),
        err_threshold,
        rect_text,
        save_btn,
    ]
    if _warn is not None:
        _rows.insert(0, _warn)
    _ui = mo.vstack(_rows, gap=0.55)
    _ui
    return err_threshold, rect_text, save_btn, tile_pick


@app.cell
def _(
    Transformer,
    err_threshold,
    folium,
    mo,
    np,
    pixel_tables,
    plt,
    rect_text,
    tile_pick,
    tile_stats_df,
):
    mo.stop(tile_pick.value is None, mo.md("No tile selected."))
    tile_key = str(tile_pick.value)
    mo.stop(tile_key not in pixel_tables, mo.md(f"Tile key not loaded: `{tile_key}`"))

    parts = tile_key.split("|")
    block_id = parts[0]
    tile_row_abs = int(parts[1])
    tile_col_abs = int(parts[2])
    block_n, block_e = [int(x) for x in block_id.split("_")]
    local_row = tile_row_abs - block_n * 10
    local_col = tile_col_abs - block_e * 10

    pix = pixel_tables[tile_key].copy()
    h = int(pix["row_index"].max()) + 1
    w = int(pix["col_index"].max()) + 1

    gt_arr = np.full((h, w), np.nan, dtype="float32")
    pr_arr = np.full((h, w), np.nan, dtype="float32")
    er_arr = np.full((h, w), np.nan, dtype="float32")
    bd_arr = np.zeros((h, w), dtype=bool)
    rr = pix["row_index"].to_numpy(np.int32)
    cc = pix["col_index"].to_numpy(np.int32)
    gt_arr[rr, cc] = pix["gt_m"].to_numpy(np.float32)
    pr_arr[rr, cc] = pix["pred_m"].to_numpy(np.float32)
    er_arr[rr, cc] = pix["residual_m"].to_numpy(np.float32)
    if "is_building" in pix.columns:
        bd_arr[rr, cc] = pix["is_building"].to_numpy(bool)

    mask_manual = np.zeros((h, w), dtype=bool)
    rect_parse_errors = []
    raw_lines = [ln.strip() for ln in str(rect_text.value).splitlines() if ln.strip()]
    for line in raw_lines:
        try:
            vals = [int(v.strip()) for v in line.split(",")]
            if len(vals) != 4:
                raise ValueError("Need 4 integers")
            r0, r1, c0, c1 = vals
            r0 = max(0, min(h, r0))
            r1 = max(0, min(h, r1))
            c0 = max(0, min(w, c0))
            c1 = max(0, min(w, c1))
            if r1 > r0 and c1 > c0:
                mask_manual[r0:r1, c0:c1] = True
        except Exception:
            rect_parse_errors.append(line)

    seed_thr = float(err_threshold.value)
    mask_seed = np.isfinite(er_arr) & (np.abs(er_arr) >= seed_thr) if seed_thr > 0 else np.zeros_like(mask_manual)
    mask_combined = mask_manual | mask_seed

    _gt_common_vmax = float(np.nanmax(gt_arr)) if np.isfinite(gt_arr).any() else 1.0
    _gt_common_vmax = max(_gt_common_vmax, 1.0)

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.8))
    im0 = axes[0].imshow(gt_arr, cmap="viridis", vmin=0.0, vmax=_gt_common_vmax)
    axes[0].set_title("GT (m)")
    axes[0].axis("off")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(pr_arr, cmap="viridis", vmin=0.0, vmax=_gt_common_vmax)
    axes[1].set_title("Prediction (m)")
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    vmax = float(np.nanpercentile(np.abs(er_arr), 98)) if np.isfinite(er_arr).any() else 1.0
    im2 = axes[2].imshow(er_arr, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[2].set_title("Residual (pred - gt)")
    axes[2].axis("off")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    axes[3].imshow(bd_arr.astype(float), cmap="Oranges", vmin=0, vmax=1)
    axes[3].set_title("Building mask pixels")
    axes[3].axis("off")

    axes[4].imshow(er_arr, cmap="gray", alpha=0.35)
    axes[4].imshow(mask_combined.astype(float), cmap="Reds", alpha=0.60, vmin=0, vmax=1)
    axes[4].set_title("Custom mask preview")
    axes[4].axis("off")
    fig.tight_layout()

    # Tile extent in EPSG:25832 and WGS84 for Esri context
    block_left = block_e * 10_000
    block_bottom = block_n * 10_000
    tile_left = block_left + local_col * 1_000
    tile_right = tile_left + 1_000
    # `tile_row` is absolute northing index (e.g. 6360..6369), where
    # local_row=0 is the southern-most 1 km tile and local_row=9 is northern-most.
    tile_bottom = block_bottom + local_row * 1_000
    tile_top = tile_bottom + 1_000
    tf = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    ll_lon, ll_lat = tf.transform(tile_left, tile_bottom)
    ur_lon, ur_lat = tf.transform(tile_right, tile_top)
    c_lon, c_lat = tf.transform((tile_left + tile_right) / 2.0, (tile_bottom + tile_top) / 2.0)

    def _rgba_from_array(
        arr: np.ndarray,
        *,
        cmap_name: str,
        vmin: float,
        vmax: float,
        alpha: int = 190,
    ) -> np.ndarray:
        arrf = arr.astype("float64", copy=True)
        finite = np.isfinite(arrf)
        out = np.zeros((arrf.shape[0], arrf.shape[1], 4), dtype=np.uint8)
        if not finite.any():
            return out
        vv = np.clip((arrf - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
        rgba = plt.get_cmap(cmap_name)(vv)  # float RGBA in [0,1]
        out[..., :3] = (rgba[..., :3] * 255).astype(np.uint8)
        out[..., 3] = np.where(finite, alpha, 0).astype(np.uint8)
        return out

    _er_abs = float(np.nanpercentile(np.abs(er_arr), 98)) if np.isfinite(er_arr).any() else 1.0
    gt_rgba = _rgba_from_array(gt_arr, cmap_name="viridis", vmin=0.0, vmax=_gt_common_vmax, alpha=180)
    pr_rgba = _rgba_from_array(pr_arr, cmap_name="viridis", vmin=0.0, vmax=_gt_common_vmax, alpha=180)
    er_rgba = _rgba_from_array(er_arr, cmap_name="RdBu_r", vmin=-_er_abs, vmax=_er_abs, alpha=200)
    bd_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    bd_rgba[..., 0] = 255
    bd_rgba[..., 1] = 165
    bd_rgba[..., 3] = np.where(bd_arr, 170, 0).astype(np.uint8)
    ms_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    ms_rgba[..., 0] = 255
    ms_rgba[..., 3] = np.where(mask_combined, 180, 0).astype(np.uint8)

    fmap = folium.Map(location=[c_lat, c_lon], zoom_start=15, max_zoom=22, tiles=None, control_scale=True)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles © Esri",
        name="Esri satellite",
    ).add_to(fmap)
    folium.Rectangle(
        bounds=[[ll_lat, ll_lon], [ur_lat, ur_lon]],
        color="#00bcd4",
        weight=2,
        fill=False,
        tooltip=f"{block_id} tile ({tile_row_abs},{tile_col_abs})",
    ).add_to(fmap)

    _bounds = [[ll_lat, ll_lon], [ur_lat, ur_lon]]
    folium.raster_layers.ImageOverlay(
        image=gt_rgba,
        bounds=_bounds,
        name="GT layer (pixel overlay)",
        opacity=0.95,
        interactive=False,
        cross_origin=False,
        zindex=4,
    ).add_to(fmap)
    folium.raster_layers.ImageOverlay(
        image=pr_rgba,
        bounds=_bounds,
        name="Prediction layer (pixel overlay)",
        opacity=0.95,
        interactive=False,
        cross_origin=False,
        zindex=5,
    ).add_to(fmap)
    folium.raster_layers.ImageOverlay(
        image=er_rgba,
        bounds=_bounds,
        name="Residual layer (pixel overlay)",
        opacity=0.95,
        interactive=False,
        cross_origin=False,
        zindex=6,
    ).add_to(fmap)
    folium.raster_layers.ImageOverlay(
        image=bd_rgba,
        bounds=_bounds,
        name="Building-mask pixels",
        opacity=0.9,
        interactive=False,
        cross_origin=False,
        zindex=7,
    ).add_to(fmap)
    folium.raster_layers.ImageOverlay(
        image=ms_rgba,
        bounds=_bounds,
        name="Custom mask overlay",
        opacity=0.9,
        interactive=False,
        cross_origin=False,
        zindex=8,
    ).add_to(fmap)

    # Optional rectangle overlays (manual only)
    for line in raw_lines:
        try:
            r0, r1, c0, c1 = [int(v.strip()) for v in line.split(",")]
            r0 = max(0, min(h, r0))
            r1 = max(0, min(h, r1))
            c0 = max(0, min(w, c0))
            c1 = max(0, min(w, c1))
            if not (r1 > r0 and c1 > c0):
                continue
            x0 = tile_left + (c0 / w) * 1_000.0
            x1 = tile_left + (c1 / w) * 1_000.0
            y1 = tile_top - (r0 / h) * 1_000.0
            y0 = tile_top - (r1 / h) * 1_000.0
            _llon, _llat = tf.transform(x0, y0)
            _ulon, _ulat = tf.transform(x1, y1)
            folium.Rectangle(
                bounds=[[_llat, _llon], [_ulat, _ulon]],
                color="#ff1744",
                weight=2,
                fill=True,
                fill_opacity=0.18,
            ).add_to(fmap)
        except Exception:
            pass

    folium.LayerControl(collapsed=False).add_to(fmap)
    map_html = fmap._repr_html_()

    tile_stats_row = tile_stats_df[tile_stats_df["tile_key"] == tile_key].head(1)
    note_lines = [
        f"Tile: `{tile_key}`",
        f"Mask pixels selected: **{int(mask_combined.sum()):,}** / {mask_combined.size:,}",
    ]
    if len(tile_stats_row) == 1:
        _r = tile_stats_row.iloc[0]
        note_lines.append(
            f"MAE={float(_r['mae_m']):.2f} m · RMSE={float(_r['rmse_m']):.2f} m · ME={float(_r['me_m']):+.2f} m"
        )
        if "mae_non_building_m" in tile_stats_row.columns:
            _nb = float(_r["mae_non_building_m"]) if np.isfinite(_r["mae_non_building_m"]) else float("nan")
            _nnb = int(_r["n_non_building"]) if "n_non_building" in tile_stats_row.columns else -1
            _nbu = int(_r["n_building"]) if "n_building" in tile_stats_row.columns else -1
            note_lines.append(
                f"Non-building MAE={_nb:.2f} m · n_non_building={_nnb:,} · n_building={_nbu:,}"
            )
    if rect_parse_errors:
        note_lines.append("Ignored rectangle lines: " + ", ".join(f"`{x}`" for x in rect_parse_errors[:8]))
    _ui = mo.vstack(
        [
            mo.callout(mo.md("\n\n".join(note_lines)), kind="info"),
            fig,
            mo.md(
                "### Esri comparison map with pixel overlays\n\n"
                "Use the top-right layer control to toggle **GT / Prediction / Residual / Building-mask / Custom mask** "
                "directly on the satellite tile footprint."
            ),
            mo.Html(f'<div style="min-height:520px;width:100%">{map_html}</div>'),
        ],
        gap=0.55,
    )
    _ui
    return block_id, local_col, local_row, mask_combined, tile_key


@app.cell
def _(
    Path,
    block_id,
    load_form,
    local_col,
    local_row,
    mask_combined,
    mo,
    np,
    save_btn,
    tile_key,
):
    mo.stop(not save_btn.value, mo.md("Adjust rectangles and click **Save mask for selected tile**."))
    out_npz = Path(str(load_form.value["mask_out_npz"]).strip()).expanduser()
    if not out_npz.is_absolute():
        out_npz = (Path.cwd() / out_npz).resolve()
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    key = f"{block_id}_{local_row}_{local_col}"
    payload = {}
    if out_npz.is_file():
        try:
            old = np.load(str(out_npz), allow_pickle=False)
            payload = {k: old[k] for k in old.files}
        except Exception:
            payload = {}
    payload[key] = mask_combined.astype(bool)
    np.savez_compressed(str(out_npz), **payload)

    summary = mo.callout(
        mo.md(
            f"Saved tile mask for `{tile_key}` as key `{key}` into:\n\n`{out_npz}`\n\n"
            f"Current keys in file: **{len(payload)}**"
        ),
        kind="success",
    )
    summary
    return


if __name__ == "__main__":
    app.run()
