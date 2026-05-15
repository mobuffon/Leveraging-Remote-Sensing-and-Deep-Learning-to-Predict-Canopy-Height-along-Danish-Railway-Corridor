"""GT · prediction · error — Folium map + block → pooled tile → pixel rasters.

Geography matches ``predictions/test_tiles_map.py`` (1 km tiles in EPSG:25832 on Esri/OSM).
Stats use the same parquet pairing as ``scripts/visualize_gt_pred_errors.py``.

::

    conda run -n canopy-height marimo edit notebooks/marimo/gt_pred_drilldown.py

"""

import marimo

__generated_with = "0.22.0"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    ## GT vs prediction drill‑down

    **Top map (Folium)** — Same 1 km tile footprints as ``test_tiles_map``: **EPSG:25832** boxes projected to
    the map (Esri Satellite + OpenStreetMap). **Outline** highlights the parquet selected below.

    **Plotly heatmaps**

    1. **Block** — mean GT, predicted height, signed error **per 1 km cell** on the 10×10 grid.
    2. **Tile pooled** — k×k mean pooling inside one parquet (**sub‑tile** means).
    3. **Pixel** — native‑resolution GT, prediction, signed error.

    **Scroll‑wheel** zooms Folium and Plotly alike.
    """)
    return


@app.cell
def _():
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

    RX_GT_SRC = re.compile(r"^GT_1km_(?:10m|5m|2_5m)_(\d+)_(\d+)_(\d+)_(\d+)")
    RX_FILE = re.compile(r"^GT_1km_(\d+_\d+)_(10m|5m|2_5m)\.parquet$")

    def parse_pred_fname(fname: str) -> Optional[Tuple[str, str]]:
        m = RX_FILE.match(fname)
        if not m:
            return None
        return m.group(1), m.group(2)

    def src_to_offsets(src: str, block_id: str) -> Tuple[int, int]:
        n_b, e_b = (int(x) for x in block_id.split("_"))
        s = str(src)
        mt = RX_GT_SRC.match(s)
        if mt:
            n, e, nt, et = (int(x) for x in mt.groups())
            if (n, e) != (n_b, e_b):
                raise ValueError(f"Block mismatch: {src} vs block {block_id}")
        else:
            parts = s.split("_")
            if len(parts) != 4:
                raise ValueError(f"Unexpected source_file: {src}")
            nt, et = int(parts[2]), int(parts[3])
        bi = int((n_b * 10 + 9) - nt)
        bj = int(et - e_b * 10)
        return bi, bj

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

    def mean_pool_np(z_arr: np.ndarray, kk: int) -> np.ndarray:
        z_arr = np.asarray(z_arr, dtype=np.float64)
        if kk <= 1:
            return z_arr.astype(np.float32)
        kh = (z_arr.shape[0] // kk) * kk
        kw = (z_arr.shape[1] // kk) * kk
        z_arr = z_arr[:kh, :kw]
        msk = np.isfinite(z_arr)
        zs = np.where(msk, z_arr, 0.0)
        zn = msk.astype(np.float64)
        zs = zs.reshape(kh // kk, kk, kw // kk, kk).transpose(0, 2, 1, 3)
        zs = zs.reshape(kh // kk, kw // kk, kk * kk)
        zn = zn.reshape(kh // kk, kk, kw // kk, kk).transpose(0, 2, 1, 3)
        zn = zn.reshape(kh // kk, kw // kk, kk * kk)
        summed = zs.sum(axis=2)
        count = zn.sum(axis=2)
        out = summed / np.maximum(count, 1e-12)
        out[count <= 1e-12] = np.nan
        return out.astype(np.float32)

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

    def fill_block_grids(gt_dir: Path, paths: list[Path], bid: str):
        gt_g = np.full((10, 10), np.nan, dtype=np.float64)
        pr_g = np.full((10, 10), np.nan, dtype=np.float64)
        er_g = np.full((10, 10), np.nan, dtype=np.float64)
        for pb in paths:
            merged, bd = merge_cached(gt_dir, pb)
            if bd != bid:
                continue
            for _sf, sub in merged.groupby("source_file", sort=True):
                bi, bj = src_to_offsets(str(_sf), bid)
                if not (0 <= bi < 10 and 0 <= bj < 10):
                    continue
                gt_g[bi, bj] = float(np.nanmean(sub["gt_m"].to_numpy(dtype=np.float64)))
                pr_g[bi, bj] = float(np.nanmean(sub["pred_m"].to_numpy(dtype=np.float64)))
                er_g[bi, bj] = float(np.nanmean(sub["err_m"].to_numpy(dtype=np.float64)))
        return gt_g, pr_g, er_g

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
    return (
        GT_DIR,
        by_block,
        fill_block_grids,
        mean_pool_np,
        merge_cached,
        np,
        raster_tile,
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
    bd_one_str = blk
    plist_paths = by_block[blk]

    tile_dropdown = mo.ui.dropdown(
        options={p.name: p for p in plist_paths},
        value=plist_paths[0].name,
        label="1 km parquet (tile)",
        full_width=True,
    )

    view_mode = mo.ui.radio(
        options={
            "① Block tile means (10 × 10 grid)": "block",
            "② Pooled raster (sub‑tile k×k means)": "tile",
            "③ Pixel raster (native resolution)": "pix",
        },
        value="① Block tile means (10 × 10 grid)",
        label="Visualization level",
    )

    intra_pool = mo.ui.dropdown(
        options={f"k×k = {kx}×{kx}": kx for kx in [2, 4, 6, 8, 16, 32]},
        value="k×k = 8×8",
        label="In‑tile pool k (mode ② only)",
        full_width=False,
    )

    mo.vstack([tile_dropdown, mo.hstack([view_mode, intra_pool], gap=2.0)])
    return bd_one_str, intra_pool, plist_paths, tile_dropdown, view_mode


@app.cell
def _(GT_DIR, Path, merge_cached, mo, raster_tile, tile_dropdown, view_mode):
    pred_tile_path = Path(tile_dropdown.value)
    _merged0, bd0 = merge_cached(GT_DIR, pred_tile_path)
    tiles_shape = raster_tile(_merged0)[0].shape
    meta_md = mo.md(
        f"**Resolved block id** `{bd0}` · **parquet** `{pred_tile_path.name}` · "
        f"**native raster** ~{tuple(tiles_shape)}"
    )
    meta_md
    view_sel = view_mode.value
    return pred_tile_path, tiles_shape, view_sel


@app.cell
def _(GT_DIR, bd_one_str, mo, plist_paths, pred_tile_path):
    import folium
    import geopandas as gpd
    import pandas as _pd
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

    rows = []
    for pb in plist_paths:
        gt_side = GT_DIR / pb.name
        if not gt_side.is_file():
            continue
        try:
            df0 = _pd.read_parquet(gt_side, columns=["block_id", "tile_row", "tile_col"])
        except Exception:
            df0 = _pd.read_parquet(gt_side)[["block_id", "tile_row", "tile_col"]]
        bid_r = str(df0["block_id"].iloc[0])
        tr_rw = int(df0["tile_row"].iloc[0])
        tc_rw = int(df0["tile_col"].iloc[0])
        geom = _tile_box_25832(bid_r, tr_rw, tc_rw)
        sel_same = pb.name == pred_tile_path.name
        rows.append(
            {
                "block": bid_r,
                "tile_row": tr_rw,
                "tile_col": tc_rw,
                "fname": pb.name,
                "selected": bool(sel_same),
                "geometry": geom,
            }
        )

    if not rows:
        folium_panel = mo.callout(
            mo.md(
                "No 1 km tile footprints for this block (missing GT parquets or "
                "`block_id` / `tile_row` / `tile_col` columns)."
            ),
            kind="warn",
        )
    else:
        gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:25832")
        gdf4326 = gdf.to_crs(4326)
        to_wgs = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
        try:
            uni = gdf.union_all()
        except Exception:
            uni = gdf.unary_union
        cx, cy = uni.centroid.x, uni.centroid.y
        clon, clat = to_wgs.transform(cx, cy)

        fmap = folium.Map(location=[clat, clon], zoom_start=11, tiles=None, control_scale=True)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles © Esri",
            name="Satellite",
        ).add_to(fmap)
        folium.TileLayer("OpenStreetMap", name="OSM").add_to(fmap)

        def _style_fn(feature: dict) -> dict:
            pr = feature.get("properties") or {}
            sel = bool(pr.get("selected", False))
            return {
                "fillColor": "#ff9500" if sel else "#34c759",
                "color": "#c93400" if sel else "#1d8348",
                "weight": 3.0 if sel else 1.2,
                "fillOpacity": 0.28 if sel else 0.20,
            }

        gj = folium.GeoJson(
            gdf4326,
            name=f"1 km tiles · block {bd_one_str} ({len(gdf)})",
            style_function=_style_fn,
            tooltip=folium.GeoJsonTooltip(fields=["fname", "block", "tile_row", "tile_col"]),
        )
        gj.add_to(fmap)

        tb = gdf.total_bounds
        _ll_lon, _ll_lat = to_wgs.transform(tb[0], tb[1])
        _ur_lon, _ur_lat = to_wgs.transform(tb[2], tb[3])
        fmap.fit_bounds([[_ll_lat, _ll_lon], [_ur_lat, _ur_lon]])
        folium.LayerControl(collapsed=False).add_to(fmap)

        html_map = fmap._repr_html_()
        folium_panel = mo.vstack(
            [
                mo.md(
                    f"## Geographic context (`test_tiles_map`-style footprints)\n\n"
                    f"**Block** `{bd_one_str}` · **tiles** {len(rows)} · **highlighted** "
                    f"`{pred_tile_path.name}` · Satellite / OSM layer control."
                ),
                mo.Html(f'<div style="min-height:460px;width:100%">{html_map}</div>'),
            ],
            gap=0.35,
        )

    folium_panel
    return (folium_panel,)


@app.cell
def _(
    GT_DIR,
    bd_one_str,
    fill_block_grids,
    intra_pool,
    mean_pool_np,
    merge_cached,
    mo,
    np,
    plist_paths,
    pred_tile_path,
    raster_tile,
    tiles_shape,
    view_sel,
):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    def _finite_vals(*arrays):
        out = []
        for a in arrays:
            vv = np.asarray(a, dtype=np.float64)[np.isfinite(a)]
            if vv.size:
                out.append(vv.ravel())
        return np.concatenate(out) if out else np.array([], dtype=np.float64)

    def _lims_height(z_gt, z_pr):
        v = _finite_vals(z_gt, z_pr)
        if v.size == 0:
            return 0.0, 30.0
        lo = float(np.percentile(v, 2))
        hi = float(np.percentile(v, 98))
        if hi <= lo:
            hi = lo + 0.05
        return lo, hi

    def _lim_err_signed(z_e):
        v = _finite_vals(z_e)
        if v.size == 0:
            return (-1.0, 1.0)
        lim = float(np.nanpercentile(np.abs(v), 99))
        lim = max(lim, 0.05)
        return (-lim, lim)

    mode = view_sel if view_sel in ("block", "tile", "pix") else "block"
    intra_k = int(intra_pool.value)

    cfg_plot = dict(scrollZoom=True, displaylogo=False)

    if mode == "block":
        gt_b, pr_b, er_b = fill_block_grids(GT_DIR, plist_paths, bd_one_str)
        zgt = np.flipud(gt_b)
        zpr = np.flipud(pr_b)
        zer = np.flipud(er_b)
        el0, eh0 = _lims_height(gt_b, pr_b)
        eli, ehi = _lim_err_signed(er_b)
        fig = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=("GT mean · m (per 1 km tile)", "Prediction mean · m", "Signed error mean · m"),
            horizontal_spacing=0.06,
        )
        fig.add_trace(
            go.Heatmap(
                z=zgt,
                colorscale="Greens",
                zmin=el0,
                zmax=eh0,
                hovertemplate="row %{y:d} · col %{x:d} · %{z:.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Heatmap(
                z=zpr,
                colorscale="Greens",
                zmin=el0,
                zmax=eh0,
                hovertemplate="row %{y:d} · col %{x:d} · %{z:.2f}<extra></extra>",
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Heatmap(
                z=zer,
                colorscale="RdBu_r",
                zmin=eli,
                zmax=ehi,
                hovertemplate="row %{y:d} · col %{x:d} · %{z:.3f}<extra></extra>",
            ),
            row=1,
            col=3,
        )
        fig.update_layout(
            height=480,
            template="plotly_white",
            title=dict(text=f"<b>Block `{bd_one_str}`</b> — one value per 1 km cell"),
        )
        for k in (1, 2, 3):
            fig.update_xaxes(matches=None, constrain="domain", scaleanchor=f"y{k}", scaleratio=1, row=1, col=k)
            fig.update_yaxes(autorange="reversed", row=1, col=k)
        raster_panel = mo.ui.plotly(fig, config=cfg_plot)
    else:
        merged_full, bd_f = merge_cached(GT_DIR, pred_tile_path)
        gt1, pr1, er1 = raster_tile(merged_full)
        if mode == "tile":
            kk = intra_k if intra_k >= 2 else 2
            gt_z = np.flipud(mean_pool_np(gt1, kk))
            pr_z = np.flipud(mean_pool_np(pr1, kk))
            er_z = np.flipud(mean_pool_np(er1, kk))
            tnote = f"k×k pooled · native ~{tuple(tiles_shape)} → {tuple(gt_z.shape)}"
        else:
            gt_z = np.flipud(gt1.astype(np.float64))
            pr_z = np.flipud(pr1.astype(np.float64))
            er_z = np.flipud(er1.astype(np.float64))
            tnote = f"native px · tile ~{tuple(gt_z.shape)}"

        el0, eh0 = _lims_height(gt1, pr1)
        eli, ehi = _lim_err_signed(er1)

        fig2 = make_subplots(
            rows=3,
            cols=1,
            row_heights=[0.34, 0.34, 0.32],
            vertical_spacing=0.06,
            subplot_titles=("Ground truth canopy (m)", "Prediction (m)", "Signed error pred − GT (m)"),
        )
        fig2.add_trace(
            go.Heatmap(z=gt_z, colorscale="Greens", zmin=el0, zmax=eh0),
            row=1,
            col=1,
        )
        fig2.add_trace(
            go.Heatmap(z=pr_z, colorscale="Greens", zmin=el0, zmax=eh0),
            row=2,
            col=1,
        )
        fig2.add_trace(
            go.Heatmap(z=er_z, colorscale="RdBu_r", zmin=eli, zmax=ehi),
            row=3,
            col=1,
        )
        ttl = f"<b>Raster view</b> · block `{bd_f}` · `{pred_tile_path.name}` · {tnote}"
        fig2.update_layout(height=880, template="plotly_white", title=dict(text=ttl))
        for r in (1, 2, 3):
            fig2.update_xaxes(
                matches="x",
                constrain="domain",
                scaleanchor=f"y{r}",
                scaleratio=1,
                row=r,
                col=1,
            )
            fig2.update_yaxes(autorange="reversed", row=r, col=1)
        raster_panel = mo.ui.plotly(fig2, config=cfg_plot)
    return (raster_panel,)


@app.cell
def _(folium_panel, mo, raster_panel):
    mo.vstack(
        [
            folium_panel,
            mo.md("## Raster views (Plotly)"),
            raster_panel,
        ],
        gap=0.45,
    )
    return


if __name__ == "__main__":
    app.run()
