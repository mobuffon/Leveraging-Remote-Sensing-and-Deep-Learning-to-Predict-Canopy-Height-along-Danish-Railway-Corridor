"""GT vs prediction — error map explorer (VegRisk v1–style Folium + Plotly).

Inspired by ``app/archive/version1/risk_app_v1.py`` (Folium + colormap + tooltips) but for
exported ``GT_1km_*.parquet`` pairs: mean **|error|** per **10 km block**, then **1 km tiles**, then
**pixel** raster (GT / prediction / signed error via radio).

::

    conda run -n canopy-height marimo edit notebooks/marimo/gt_pred_error_map_explorer.py

"""

import marimo

__generated_with = "0.22.0"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _mo_cell():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    ## Prediction error map (v1‑style layering)

    1. **Map · Blocks** — each **10 km × 10 km** block is coloured by **mean |pred − GT|**
       pooled over every parquet in that block.
    2. **Map · Tiles** — choose **Block**, then colour **1 km** tile footprints by **mean |error|**
       inside each tile.
    3. **Raster (Plotly)** — pick **1 km parquet** · **Ground truth / Prediction / Signed error**.
       (**Scroll‑zoom.**)

    Basemap defaults to **CartoDB dark** (like ``risk_app_v1``); Esri/OSM optional.
    """)
    return


@app.cell
def _repo_path_cell():
    import os
    from pathlib import Path

    def repo_root_fn() -> Path:
        env = os.environ.get("CANOPY_HEIGHT_REPO", "").strip()
        if env:
            p = Path(env).expanduser().resolve()
            if (p / "environment.yml").is_file():
                return p
        cwd = Path.cwd().resolve()
        here = Path(__file__).resolve()
        for base in [cwd, *cwd.parents, *here.parents]:
            if (base / "environment.yml").is_file():
                return base
        return cwd

    REPO_ROOT = repo_root_fn()
    return Path, REPO_ROOT


@app.cell
def _(REPO_ROOT, mo):
    _pred_default = str(
        REPO_ROOT / "predictions" / "gt_predicted" / "v2_light_ae_s1_2_5m"
    )
    _gt_default = str(REPO_ROOT / "predictions" / "data" / "gt_1km")
    paths_form = mo.md(
        """
    | Ground truth parquet dir (`GT_1km_*`) | {gt_dir} |
    | Prediction export dir (same filenames) | {pred_run_dir} |
    """
    ).batch(
        pred_run_dir=mo.ui.text(value=_pred_default, full_width=True),
        gt_dir=mo.ui.text(value=_gt_default, full_width=True),
    )
    paths_form
    return (paths_form,)


@app.cell
def _(Path, mo, paths_form):
    import re
    from typing import Optional, Tuple

    import numpy as np
    import pandas as pd

    PRED_RUN_DIR = Path(paths_form.value["pred_run_dir"]).expanduser().resolve()
    GT_DIR = Path(paths_form.value["gt_dir"]).expanduser().resolve()

    RX_FILE = re.compile(r"^GT_1km_(\d+_\d+)_(10m|5m|2_5m)\.parquet$")

    def parse_pred_fname(fname: str) -> Optional[Tuple[str, str]]:
        m = RX_FILE.match(fname)
        if not m:
            return None
        return m.group(1), m.group(2)

    def merge_pairs(gt_path: Path, pred_path: Path):
        gt_df = pd.read_parquet(gt_path)
        pr_df = pd.read_parquet(pred_path)
        keys = ["source_file", "row_index", "col_index"]
        gm = gt_df.rename(columns={"canopy_height_m": "gt_m"})
        pm = pr_df.rename(columns={"canopy_height_m": "pred_m"})
        merged = gm.merge(pm[keys + ["pred_m"]], on=keys, how="inner")
        merged["err_m"] = merged["pred_m"].astype("float64") - merged["gt_m"].astype("float64")
        bid_local = str(merged["block_id"].iloc[0])
        return merged, bid_local

    _cache: dict = {}

    def merge_cached(gt_dir: Path, pred_path_s: Path):
        gt_side = gt_dir / pred_path_s.name
        if not gt_side.is_file():
            raise FileNotFoundError(str(gt_side))
        k_c = str(pred_path_s)
        if k_c not in _cache:
            _cache[k_c] = merge_pairs(gt_side, pred_path_s)
        return _cache[k_c]

    def raster_tile(sub: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = int(sub["row_index"].max()) + 1
        w = int(sub["col_index"].max()) + 1
        gt_a = np.full((h, w), np.nan, dtype=np.float64)
        pr_a = np.full((h, w), np.nan, dtype=np.float64)
        er_a = np.full((h, w), np.nan, dtype=np.float64)
        ri = sub["row_index"].to_numpy(np.int32)
        ci = sub["col_index"].to_numpy(np.int32)
        gt_a[ri, ci] = sub["gt_m"].to_numpy(np.float64)
        pr_a[ri, ci] = sub["pred_m"].to_numpy(np.float64)
        er_a[ri, ci] = sub["err_m"].to_numpy(np.float64)
        return gt_a, pr_a, er_a

    file_list_all = sorted(PRED_RUN_DIR.glob("GT_1km_*.parquet"))
    mo.stop(
        not bool(file_list_all),
        mo.callout(mo.md(f"No `GT_1km_*.parquet` under `{PRED_RUN_DIR}`."), kind="danger"),
    )

    by_block: dict[str, list[Path]] = {}
    for fp in file_list_all:
        pr = parse_pred_fname(fp.name)
        if pr is None:
            continue
        by_block.setdefault(pr[0], []).append(fp)
    by_block = {bk: sorted(vv, key=lambda p: p.name) for bk, vv in by_block.items()}
    block_opts = sorted(by_block.keys())
    mo.stop(
        not block_opts,
        mo.callout(
            mo.md("Filenames must match `GT_1km_<block>_<10m|5m|2_5m>.parquet`."),
            kind="danger",
        ),
    )
    mo.stop(
        not bool(paths_form.value["gt_dir"]),
        mo.callout(mo.md("Set paths above."), kind="warn"),
    )
    mo.stop(
        not bool(paths_form.value["pred_run_dir"]),
        mo.callout(mo.md("Set paths above."), kind="warn"),
    )

    block_sum = {b: [0.0, 0] for b in by_block}
    tile_rows: list[dict] = []

    for fp in file_list_all:
        pr = parse_pred_fname(fp.name)
        if pr is None:
            continue
        try:
            merged, bd = merge_cached(GT_DIR, fp)
        except FileNotFoundError:
            continue
        err = merged["err_m"].to_numpy(dtype=np.float64, copy=False)
        fin = np.isfinite(err)
        if not np.any(fin):
            continue
        sa = float(np.nansum(np.abs(err[fin])))
        cnt = int(np.sum(fin))
        if bd in block_sum:
            block_sum[bd][0] += sa
            block_sum[bd][1] += cnt
        mae_tile = float(np.nanmean(np.abs(err[fin])))
        if "tile_row" in merged.columns and "tile_col" in merged.columns:
            tr_rw = int(merged["tile_row"].iloc[0])
            tc_rw = int(merged["tile_col"].iloc[0])
        else:
            df0 = pd.read_parquet(GT_DIR / fp.name, columns=["tile_row", "tile_col"])
            tr_rw = int(df0["tile_row"].iloc[0])
            tc_rw = int(df0["tile_col"].iloc[0])
        tile_rows.append(
            {
                "block": bd,
                "fname": fp.name,
                "mae": mae_tile,
                "tile_row": tr_rw,
                "tile_col": tc_rw,
            }
        )

    block_mae = {b: (block_sum[b][0] / max(block_sum[b][1], 1)) for b in block_sum if block_sum[b][1] > 0}
    mo.stop(
        not block_mae,
        mo.callout(mo.md("No paired GT parquets or no valid errors after merge."), kind="danger"),
    )

    return (
        GT_DIR,
        PRED_RUN_DIR,
        Path,
        block_mae,
        by_block,
        merge_cached,
        np,
        raster_tile,
        tile_rows,
    )


@app.cell
def _(by_block: "dict[str, list[Path]]", mo):
    opts = sorted(by_block.keys())
    block_dropdown = mo.ui.dropdown(
        options={b: b for b in opts},
        value=opts[0],
        label="Block ID",
        full_width=True,
    )
    block_dropdown
    return (block_dropdown,)


@app.cell
def _(block_dropdown, by_block: "dict[str, list[Path]]", mo):
    blk = block_dropdown.value
    plist_paths = by_block[blk]

    tile_dropdown = mo.ui.dropdown(
        options={p.name: p for p in plist_paths},
        value=plist_paths[0].name,
        label="1 km parquet (tile · raster)",
        full_width=True,
    )

    map_zoom = mo.ui.radio(
        options={
            "① 10 km blocks — mean |error|": "blocks",
            "② 1 km tiles in selected block": "tiles",
        },
        value="① 10 km blocks — mean |error|",
        label="Map level",
    )

    basemap_ui = mo.ui.dropdown(
        options={
            "CartoDB dark (v1-style)": "cartodb",
            "Esri satellite": "esri",
            "OpenStreetMap": "osm",
        },
        value="CartoDB dark (v1-style)",
        label="Basemap",
    )

    raster_mode = mo.ui.radio(
        options={
            "Ground truth (m)": "gt",
            "Prediction (m)": "pred",
            "Signed error pred − GT (m)": "err",
            "|pred − GT| (m)": "abs",
        },
        value="Ground truth (m)",
        label="Raster layer",
    )

    mo.vstack(
        [
            mo.hstack([map_zoom, basemap_ui], gap=2.0),
            tile_dropdown,
            raster_mode,
        ],
        gap=0.45,
    )
    return basemap_ui, map_zoom, plist_paths, raster_mode, tile_dropdown


@app.cell
def _(GT_DIR, Path, merge_cached, mo, raster_tile, tile_dropdown):
    pred_tile_path = Path(tile_dropdown.value)
    _merged0, bd0 = merge_cached(GT_DIR, pred_tile_path)
    tiles_shape = raster_tile(_merged0)[0].shape
    mo.md(
        f"**Block** `{bd0}` · **parquet** `{pred_tile_path.name}` · **native raster** ~{tuple(tiles_shape)}"
    )
    return bd0, pred_tile_path, tiles_shape


@app.cell
def _(
    GT_DIR,
    Path,
    basemap_ui,
    block_dropdown,
    block_mae: "dict[str, float]",
    map_zoom,
    mo,
    pred_tile_path,
    tile_rows: "list[dict]",
):
    import branca.colormap as branca_cm
    import folium
    import geopandas as gpd
    from pyproj import Transformer
    from shapely.geometry import box

    def _extent_25832(block_id: str):
        aa, bb = map(int, str(block_id).split("_"))
        left = float(bb * 10_000)
        bottom = float(aa * 10_000)
        return left, bottom, left + 10_000.0, bottom + 10_000.0

    def _tile_box_25832(block_id: str, tr: int, tc: int):
        left, bottom, right, top = _extent_25832(block_id)
        te_left = left + float(tc) * 1000.0
        te_right = te_left + 1000.0
        te_top = top - float(tr) * 1000.0
        te_bottom = te_top - 1000.0
        return box(te_left, te_bottom, te_right, te_top)

    def _add_basemap(fmap: folium.Map, key: str):
        if key == "cartodb":
            folium.TileLayer(
                tiles="CartoDB dark_matter",
                name="CartoDB dark",
                attr="© CartoDB © OpenStreetMap",
            ).add_to(fmap)
        elif key == "esri":
            folium.TileLayer(
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                attr="Tiles © Esri",
                name="Satellite",
            ).add_to(fmap)
        else:
            folium.TileLayer("OpenStreetMap", name="OSM").add_to(fmap)

    to_wgs = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    zv = map_zoom.value
    basemap_key = basemap_ui.value
    blk_sel = block_dropdown.value

    maes = list(block_mae.values())
    vmin = float(min(maes))
    vmax = float(max(maes))
    if vmax <= vmin:
        vmax = vmin + 1e-6
    cmap = branca_cm.LinearColormap(
        colors=["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"],
        vmin=vmin,
        vmax=vmax,
    )
    cmap = cmap.to_step(n=10)
    cmap.caption = "Mean |error| (m)"

    if zv == "blocks":
        rows_b = []
        for bid, mae in block_mae.items():
            l, b, r, t = _extent_25832(bid)
            rows_b.append({"block_id": bid, "mae": float(mae), "geometry": box(l, b, r, t)})
        gdf_b = gpd.GeoDataFrame(rows_b, geometry="geometry", crs="EPSG:25832")
        gdf_b4326 = gdf_b.to_crs(4326)
        try:
            uni_b = gdf_b.union_all()
        except Exception:
            uni_b = gdf_b.unary_union
        cx_b, cy_b = uni_b.centroid.x, uni_b.centroid.y
        clon_b, clat_b = to_wgs.transform(cx_b, cy_b)
        fmap = folium.Map(location=[clat_b, clon_b], zoom_start=6, tiles=None, control_scale=True)
        _add_basemap(fmap, basemap_key)

        def _style_block(feat: dict) -> dict:
            m = float((feat.get("properties") or {}).get("mae", vmin))
            col = cmap(m)
            return {
                "fillColor": col,
                "color": "#ffffff",
                "weight": 1.0,
                "fillOpacity": 0.62,
            }

        gj_b = folium.GeoJson(
            gdf_b4326,
            name="10 km blocks · mean |error|",
            style_function=_style_block,
            tooltip=folium.GeoJsonTooltip(fields=["block_id", "mae"], aliases=["Block", "Mean |err| (m)"]),
        )
        gj_b.add_to(fmap)
        cmap.add_to(fmap)
        tb = gdf_b.total_bounds
        _ll_lon, _ll_lat = to_wgs.transform(tb[0], tb[1])
        _ur_lon, _ur_lat = to_wgs.transform(tb[2], tb[3])
        fmap.fit_bounds([[_ll_lat, _ll_lon], [_ur_lat, _ur_lon]], padding=(12, 12))
        folium.LayerControl(collapsed=False).add_to(fmap)
        title = f"**All blocks** — mean |pred−GT| per 10 km footprint ({len(gdf_b)} blocks) · highlight context: selected block `{blk_sel}`"

        html_map = fmap._repr_html_()
        folium_panel = mo.vstack(
            [
                mo.md(f"## Folium map\n\n{title}"),
                mo.Html(f'<div style="min-height:480px;width:100%">{html_map}</div>'),
            ],
            gap=0.35,
        )
    else:
        sub_tile = [r for r in tile_rows if r["block"] == blk_sel]
        if not sub_tile:
            folium_panel = mo.callout(
                mo.md("No per-tile rows for this block (check GT pairing)."),
                kind="warn",
            )
        else:
            rows_t = []
            for r in sub_tile:
                geom = _tile_box_25832(r["block"], int(r["tile_row"]), int(r["tile_col"]))
                rows_t.append(
                    {
                        "fname": r["fname"],
                        "mae": float(r["mae"]),
                        "selected": r["fname"] == pred_tile_path.name,
                        "geometry": geom,
                    }
                )
            gdf_t = gpd.GeoDataFrame(rows_t, geometry="geometry", crs="EPSG:25832")
            gdf_t4326 = gdf_t.to_crs(4326)
            mt_vals = [float(r["mae"]) for r in sub_tile]
            vt0, vt1 = float(min(mt_vals)), float(max(mt_vals))
            if vt1 <= vt0:
                vt1 = vt0 + 1e-6
            cmap_t = branca_cm.LinearColormap(
                colors=["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"],
                vmin=vt0,
                vmax=vt1,
            ).to_step(n=10)
            cmap_t.caption = "Mean |error| per 1 km tile (m)"
            try:
                uni_t = gdf_t.union_all()
            except Exception:
                uni_t = gdf_t.unary_union
            cx_t, cy_t = uni_t.centroid.x, uni_t.centroid.y
            clon_t, clat_t = to_wgs.transform(cx_t, cy_t)
            fmap = folium.Map(location=[clat_t, clon_t], zoom_start=11, tiles=None, control_scale=True)
            _add_basemap(fmap, basemap_key)

            def _style_tile(feat: dict) -> dict:
                pr = feat.get("properties") or {}
                m = float(pr.get("mae", vt0))
                sel = bool(pr.get("selected", False))
                col = cmap_t(m)
                return {
                    "fillColor": col,
                    "color": "#ff9500" if sel else "#333333",
                    "weight": 3.5 if sel else 1.1,
                    "fillOpacity": 0.55 if sel else 0.42,
                }

            gj_t = folium.GeoJson(
                gdf_t4326,
                name=f"1 km tiles · block {blk_sel}",
                style_function=_style_tile,
                tooltip=folium.GeoJsonTooltip(fields=["fname", "mae"], aliases=["Parquet", "Mean |err| (m)"]),
            )
            gj_t.add_to(fmap)
            cmap_t.add_to(fmap)
            tb = gdf_t.total_bounds
            _ll_lon, _ll_lat = to_wgs.transform(tb[0], tb[1])
            _ur_lon, _ur_lat = to_wgs.transform(tb[2], tb[3])
            fmap.fit_bounds([[_ll_lat, _ll_lon], [_ur_lat, _ur_lon]], padding=(10, 10))
            folium.LayerControl(collapsed=False).add_to(fmap)
            title = (
                f"**Block `{blk_sel}`** — {len(sub_tile)} × 1 km tiles by mean |error| · **outline** "
                f"`{pred_tile_path.name}`"
            )

            html_map = fmap._repr_html_()
            folium_panel = mo.vstack(
                [
                    mo.md(f"## Folium map\n\n{title}"),
                    mo.Html(f'<div style="min-height:480px;width:100%">{html_map}</div>'),
                ],
                gap=0.35,
            )

    folium_panel
    return (folium_panel,)


@app.cell
def _(
    GT_DIR,
    merge_cached,
    mo,
    np,
    pred_tile_path,
    raster_mode,
    raster_tile,
    tiles_shape,
):
    import plotly.graph_objects as go

    merged_full, bd_f = merge_cached(GT_DIR, pred_tile_path)
    gt_1, pr_1, er_1 = raster_tile(merged_full)
    ch = raster_mode.value
    abs_1 = np.abs(er_1)
    if ch == "gt":
        z = np.flipud(gt_1.astype(np.float64))
        cscale = "Greens"
        ttl = "Ground truth canopy (m)"
    elif ch == "pred":
        z = np.flipud(pr_1.astype(np.float64))
        cscale = "Greens"
        ttl = "Prediction (m)"
    elif ch == "abs":
        z = np.flipud(abs_1.astype(np.float64))
        cscale = "YlOrRd"
        ttl = "|pred − GT| (m)"
    else:
        z = np.flipud(er_1.astype(np.float64))
        cscale = "RdBu_r"
        ttl = "Signed error pred − GT (m)"

    def _finite_vals(arr):
        v = np.asarray(arr, dtype=np.float64)
        v = v[np.isfinite(v)]
        return v.ravel()

    if ch == "err":
        vv = _finite_vals(er_1)
        if vv.size == 0:
            zmin, zmax = -1.0, 1.0
        else:
            lim = float(np.nanpercentile(np.abs(vv), 99))
            lim = max(lim, 0.05)
            zmin, zmax = -lim, lim
    elif ch == "abs":
        vv = _finite_vals(abs_1)
        if vv.size == 0:
            zmin, zmax = 0.0, 1.0
        else:
            zmin = 0.0
            zmax = float(np.nanpercentile(vv, 99))
            zmax = max(zmax, 0.05)
    else:
        vv = _finite_vals(np.concatenate([gt_1.ravel(), pr_1.ravel()]))
        if vv.size == 0:
            zmin, zmax = 0.0, 30.0
        else:
            zmin = float(np.percentile(vv, 2))
            zmax = float(np.percentile(vv, 98))
            if zmax <= zmin:
                zmax = zmin + 0.05

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=z,
                colorscale=cscale,
                zmin=zmin,
                zmax=zmax,
                hovertemplate="row %{y:d} · col %{x:d} · %{z:.3f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=520,
        template="plotly_white",
        title=dict(
            text=f"<b>{ttl}</b> · block `{bd_f}` · `{pred_tile_path.name}` · native ~{tuple(tiles_shape)}"
        ),
    )
    fig.update_xaxes(constrain="domain", scaleanchor="y", scaleratio=1)
    fig.update_yaxes(autorange="reversed")
    cfg_plot = dict(scrollZoom=True, displaylogo=False)
    raster_panel = mo.ui.plotly(fig, config=cfg_plot)
    raster_panel
    return (raster_panel,)


@app.cell
def _(folium_panel, mo, raster_panel):
    mo.vstack(
        [
            folium_panel,
            mo.md("## Pixel raster (Plotly)"),
            raster_panel,
        ],
        gap=0.45,
    )
    return


if __name__ == "__main__":
    app.run()
