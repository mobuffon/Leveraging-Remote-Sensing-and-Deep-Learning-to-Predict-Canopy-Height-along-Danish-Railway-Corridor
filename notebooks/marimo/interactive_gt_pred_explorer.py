"""Interactive GT vs prediction vs error (same logic as ``notebooks/interactive_gt_pred_explorer.ipynb``).

From repo root, prefer **edit** mode (fewer quirks than bare ``run``)::

    conda run -n canopy-height marimo edit notebooks/marimo/interactive_gt_pred_explorer.py

Optional headless/read-only::

    conda run -n canopy-height marimo run notebooks/marimo/interactive_gt_pred_explorer.py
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
    # Interactive GT · prediction · error

    Loads matching prediction `GT_1km_*` parquets next to ground truth, pastes 1 km tiles into one block raster.
    **Pool k×k** averages cells (coarse / “zoom-out” view). Plotly **scroll = zoom** on the displayed raster.

    Set **GT** and **prediction run** directories in the table below, then use the controls in the next cells.
    """)
    return


@app.cell
def _():
    import os
    from pathlib import Path

    def _repo() -> Path:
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

    REPO_ROOT = _repo()
    return Path, REPO_ROOT


@app.cell
def _(REPO_ROOT, mo):
    _pred_default = str(REPO_ROOT / "predictions/gt_predicted/swin_multimodal_ae_s1_10m_20260416_212959")
    _gt_default = str(REPO_ROOT / "predictions/data/gt_1km")
    paths_form = mo.md(
        """
    | GT parquet dir (`GT_1km_*`) | {gt_dir} |
    | Prediction export dir (`GT_1km_*` from model) | {pred_run_dir} |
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

    PRED_RUN_DIR = Path(paths_form.value["pred_run_dir"]).expanduser().resolve()
    GT_DIR = Path(paths_form.value["gt_dir"]).expanduser().resolve()

    rx_gt_src = re.compile(r"^GT_1km_(?:10m|5m|2_5m)_(\d+)_(\d+)_(\d+)_(\d+)")

    def fn_src_to_offsets(src: str, bid: str) -> tuple[int, int]:
        n_b, e_b = (int(x) for x in bid.split("_"))
        s = str(src)
        mt = rx_gt_src.match(s)
        if mt:
            _nn, _ee, nt, et = (int(x) for x in mt.groups())
        else:
            parts = s.split("_")
            if len(parts) != 4:
                raise ValueError(f"Unexpected source_file: {src}")
            _nn, _ee, nt, et = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
        return int((n_b * 10 + 9) - nt), int(et - e_b * 10)

    def fn_merge(gt_path: Path, pred_path: Path):
        import numpy as np
        import pandas as pd

        gt_df = pd.read_parquet(gt_path)
        pr_df = pd.read_parquet(pred_path)
        keys = ["source_file", "row_index", "col_index"]
        gm = gt_df.rename(columns={"canopy_height_m": "gt_m"})
        pm = pr_df.rename(columns={"canopy_height_m": "pred_m"})
        merged = gm.merge(pm[keys + ["pred_m"]], on=keys, how="inner")
        merged["err_m"] = merged["pred_m"].astype("float64") - merged["gt_m"].astype("float64")
        bid_local = str(merged["block_id"].iloc[0])
        gflat = merged["gt_m"].to_numpy(dtype=np.float32)
        pflat = merged["pred_m"].to_numpy(dtype=np.float32)
        eflat = merged["err_m"].to_numpy(dtype=np.float32)
        return merged, gflat, pflat, eflat, bid_local

    def fn_stack_canvas(df, flat_vals, bid: str):
        import numpy as np

        th_loc = int(df.groupby("source_file")["row_index"].transform("max").iloc[0]) + 1
        tw_loc = int(df.groupby("source_file")["col_index"].transform("max").iloc[0]) + 1
        canvas_np = np.full((10 * th_loc, 10 * tw_loc), np.nan, dtype=np.float64)
        cursor_np = 0
        for _, sub in df.groupby("source_file", sort=False):
            bi_np, bj_np = fn_src_to_offsets(str(sub["source_file"].iloc[0]), bid)
            fi_np = cursor_np + np.arange(len(sub), dtype=np.int64)
            cursor_np += len(sub)
            ri_np = sub["row_index"].to_numpy(np.int64)
            ci_np = sub["col_index"].to_numpy(np.int64)
            tile_np = np.full((th_loc, tw_loc), np.nan, dtype=np.float64)
            tile_np[ri_np, ci_np] = flat_vals[fi_np]
            canvas_np[
                bi_np * th_loc : (bi_np + 1) * th_loc,
                bj_np * tw_loc : (bj_np + 1) * tw_loc,
            ] = tile_np
        return canvas_np.astype(np.float32)

    def fn_mean_pool(z_arr, kk: int):
        import numpy as np

        z_arr = np.asarray(z_arr, dtype=np.float64)
        if kk <= 1:
            return z_arr.astype(np.float32)
        kh = (z_arr.shape[0] // kk) * kk
        kw = (z_arr.shape[1] // kk) * kk
        z_arr = z_arr[:kh, :kw]
        zs = np.zeros_like(z_arr)
        zn = np.zeros_like(z_arr)
        msk = np.isfinite(z_arr)
        zs[msk] = z_arr[msk]
        zn[msk] = 1.0
        zs = zs.reshape(kh // kk, kk, kw // kk, kk).transpose(0, 2, 1, 3)
        zs = zs.reshape(kh // kk, kw // kk, kk * kk)
        zn = zn.reshape(kh // kk, kk, kw // kk, kk).transpose(0, 2, 1, 3)
        zn = zn.reshape(kh // kk, kw // kk, kk * kk)
        summed = zs.sum(axis=2)
        count = zn.sum(axis=2)
        out_arr = summed / np.maximum(count, 1e-12)
        out_arr[count <= 1e-12] = np.nan
        return out_arr.astype(np.float32)

    def fn_stats_flat(z_arr):
        import numpy as np

        vv_np = np.asarray(z_arr, dtype=np.float64)[np.isfinite(z_arr)]
        if vv_np.size == 0:
            return {}
        return {
            "n": int(vv_np.size),
            "mean": float(np.mean(vv_np)),
            "std": float(np.std(vv_np)),
            "range": float(np.nanmax(vv_np) - np.nanmin(vv_np)),
            "rmse_about_zero": float(np.sqrt(np.mean(vv_np**2))),
        }

    file_list = sorted(PRED_RUN_DIR.glob("GT_1km_*.parquet"))
    if not file_list:
        mo.stop(mo.callout(mo.md(f"No GT_1km parquet in {PRED_RUN_DIR}."), kind="danger"))

    fname_dropdown = mo.ui.dropdown(
        options=[f_loc.name for f_loc in file_list],
        value=file_list[0].name,
        label="Parquet file:",
        full_width=True,
    )
    layer_toggle = mo.ui.dropdown(
        options={"Actual (GT)": "gt", "Prediction": "pred", "Error (pred−GT)": "err"},
        value="Actual (GT)",
        label="Layer:",
    )
    pool_dropdown = mo.ui.dropdown(
        options={f"k={kx}": kx for kx in [1, 2, 4, 8, 16, 24, 32, 48, 64]},
        value="k=8",
        label="Pool k×k:",
    )

    parquet_cache: dict = {}

    def fn_reload_canvas(pred_path_s: Path):
        gt_side = GT_DIR / pred_path_s.name
        if not gt_side.is_file():
            raise FileNotFoundError(gt_side)
        ckey = (str(gt_side), str(pred_path_s))
        if ckey in parquet_cache:
            return parquet_cache[ckey]
        mg, gf, pf, ef, bk = fn_merge(gt_side, pred_path_s)
        g_canvas = fn_stack_canvas(mg, gf, bk)
        p_canvas = fn_stack_canvas(mg, pf, bk)
        e_canvas = fn_stack_canvas(mg, ef, bk)
        tup = (mg, g_canvas, p_canvas, e_canvas, bk)
        parquet_cache[ckey] = tup
        return tup

    controls_row = mo.hstack([fname_dropdown, layer_toggle, pool_dropdown], gap=1.5)
    controls_row
    return (
        GT_DIR,
        PRED_RUN_DIR,
        fn_mean_pool,
        fn_reload_canvas,
        fn_stats_flat,
        fname_dropdown,
        layer_toggle,
        pool_dropdown,
    )


@app.cell
def _(
    GT_DIR,
    PRED_RUN_DIR,
    fn_mean_pool,
    fn_reload_canvas,
    fn_stats_flat,
    fname_dropdown,
    layer_toggle,
    mo,
    pool_dropdown,
):
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    pred_file = PRED_RUN_DIR / fname_dropdown.value
    _m2, gtr, prr, err, bid2 = fn_reload_canvas(pred_file)
    pool_k = max(int(pool_dropdown.value), 1)

    if layer_toggle.value == "gt":
        base_arr, div_err, title_str = gtr.copy(), False, "GT canopy height"
    elif layer_toggle.value == "pred":
        base_arr, div_err, title_str = prr.copy(), False, "Predicted canopy height"
    else:
        base_arr, div_err, title_str = err.copy(), True, "Prediction − GT (error)"

    pooled_arr = fn_mean_pool(base_arr, pool_k)
    stat_d = fn_stats_flat(pooled_arr)

    zzz = np.where(np.isfinite(pooled_arr), pooled_arr, np.nan).astype(np.float64)
    mask_b = np.isfinite(zzz)
    if div_err:
        lim_v = float(np.nanpercentile(np.abs(zzz[mask_b]), 99)) if mask_b.any() else 1.0
        lim_v = max(lim_v, 1e-3)
        zlo, zhi = -lim_v, lim_v
        cmap_s = "RdBu_r"
        cbar_t = "m err"
    else:
        vv_h = zzz[mask_b].ravel() if mask_b.any() else np.array([])
        if vv_h.size:
            zlo = float(np.percentile(vv_h, 2))
            zhi = float(np.percentile(vv_h, 98))
        else:
            zlo, zhi = 0.0, 1.0
        if zhi <= zlo:
            zhi = zlo + 1e-3
        cmap_s = "Greens"
        cbar_t = "m canopy"

    vv_plot = zzz[mask_b].ravel() if mask_b.any() else np.array([])
    if vv_plot.size:
        samp = (
            vv_plot
            if vv_plot.size <= 48_000
            else vv_plot[np.linspace(0, vv_plot.size - 1, num=48_000).astype(np.int64)]
        )
        hist_tr = go.Histogram(x=samp, nbinsx=40, marker_color="#3a5898", showlegend=False, name="h")
    else:
        hist_tr = go.Histogram(x=[], nbinsx=10)

    heat_tr = go.Heatmap(
        z=np.flipud(zzz),
        colorscale=cmap_s,
        hovertemplate="row %{y} · col %{x} · value %{z:.3f}<extra></extra>",
        colorbar=dict(title=cbar_t),
        zmin=zlo,
        zmax=zhi,
    )

    fig_out = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.08,
        subplot_titles=["north-up raster (scroll to zoom)", "histogram of pooled display"],
    )
    fig_out.add_trace(heat_tr, row=1, col=1)
    fig_out.add_trace(hist_tr, row=2, col=1)
    ttl_html = (
        f"<b>{title_str}</b><br><span style='font-size:13px'>{pred_file.name} · block {bid2} · "
        f"pool {pool_k}×{pool_k} → {pooled_arr.shape[0]}×{pooled_arr.shape[1]}</span>"
    )
    fig_out.update_layout(height=760, template="plotly_white", title=dict(text=ttl_html))
    fig_out.update_yaxes(autorange="reversed", scaleanchor=None, row=1, col=1)

    plot_ui = mo.ui.plotly(
        fig_out,
        config={"scrollZoom": True, "displaylogo": False},
    )

    md_lines = [
        "| | |",
        f"| **GT dir** | `{GT_DIR}` |",
        f"| **Predictions** | `{PRED_RUN_DIR}` |",
        f"| **file** | `{fname_dropdown.value}` |",
        f"| **n (display)** | {stat_d.get('n', 0):,} |",
        f"| **mean** | {stat_d.get('mean', float('nan')):.4f} m |",
        f"| **std** | {stat_d.get('std', float('nan')):.4f} m |",
        f"| **range** | {stat_d.get('range', float('nan')):.4f} m |",
        f"| **√ mean(v²)** | {stat_d.get('rmse_about_zero', float('nan')):.4f} m |",
    ]
    stats_table = mo.md("\n".join(md_lines))

    mo.vstack([stats_table, plot_ui], gap=0.8)
    return


if __name__ == "__main__":
    app.run()
