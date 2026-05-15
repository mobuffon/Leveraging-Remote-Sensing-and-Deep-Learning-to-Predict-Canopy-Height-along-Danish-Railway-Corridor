# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "pandas",
#     "geopandas",
#     "folium",
#     "shapely",
#     "pyproj",
# ]
# ///

"""10 km **blocks** on a basemap: training data ``gt_1km`` vs ``predictions`` tree.

Discovers block ids from:

- ``data/gt_1km/GT_1km_<N>_<E>_<gt_suffix>.parquet`` (via ``_discover_gt_block_ids``)
- Any ``GT_1km_*.parquet`` filename under ``predictions/gt_predicted`` (recursive)

From repo root::

    conda run -n canopy-height marimo edit notebooks/marimo/blocks_catalog_map.py
"""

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
    import re
    import sys
    from pathlib import Path

    import folium
    import geopandas as gpd
    from pyproj import Transformer
    from shapely.geometry import box

    return Path, Transformer, box, folium, gpd, os, re, sys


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
        raise RuntimeError(
            "Cannot find repo root. Run marimo from the project directory or set CANOPY_HEIGHT_REPO."
        )

    REPO_ROOT = _resolve_repo_root()
    _models_parent = str(REPO_ROOT / "models")
    if _models_parent not in sys.path:
        sys.path.insert(0, _models_parent)

    from canopy_height_modal_compare.data_pipeline import _discover_gt_block_ids as discover_gt_block_ids

    return REPO_ROOT, discover_gt_block_ids


@app.cell
def _(mo):
    _data_rel = "data/gt_1km"
    _pred_rel = "predictions/gt_predicted"

    intro = mo.md("""
    # Block coverage map

    **Blue**: blocks from **`data/gt_1km`** (chosen GT suffix).
    **Orange**: blocks inferred from parquet names under **`predictions`**.
    **Green**: in **both**.

    Paths are relative to the repo unless absolute. Press **Load blocks & draw map**.
    """)

    blocks_cfg = mo.md(
        """
    | Setting | Value |
    |---|---|
    | Data `gt_1km` directory | {data_gt_dir} |
    | GT suffix | {gt_suffix} |
    | Predictions tree (`GT_1km_*.parquet`) | {pred_root} |
    """
    ).batch(
        data_gt_dir=mo.ui.text(value=_data_rel, full_width=True),
        gt_suffix=mo.ui.dropdown(options=["10m", "5m", "2_5m"], value="10m"),
        pred_root=mo.ui.text(value=_pred_rel, full_width=True),
    )
    run_blocks_map = mo.ui.run_button(label="Load blocks & draw map", full_width=True)
    blocks_controls = mo.vstack([intro, blocks_cfg, run_blocks_map], gap=0.6)
    blocks_controls
    return blocks_cfg, run_blocks_map


@app.cell
def _(
    Path,
    REPO_ROOT,
    Transformer,
    blocks_cfg,
    box,
    discover_gt_block_ids,
    folium,
    gpd,
    mo,
    os,
    re,
    run_blocks_map,
):
    _GT_BLOCK_ID_RX = re.compile(r"^\d+_\d+$")

    def _discover_blocks_from_parquet_tree(root: Path) -> set[str]:
        found: set[str] = set()
        if not root.is_dir():
            return found
        for p in root.rglob("GT_1km_*.parquet"):
            name = p.name
            block: str | None = None
            if name.endswith("_2_5m.parquet"):
                block = name[len("GT_1km_") : -len("_2_5m.parquet")]
            elif name.endswith("_10m.parquet"):
                block = name[len("GT_1km_") : -len("_10m.parquet")]
            elif name.endswith("_5m.parquet"):
                block = name[len("GT_1km_") : -len("_5m.parquet")]
            else:
                continue
            if block is not None and _GT_BLOCK_ID_RX.fullmatch(block):
                found.add(block)
        return found

    def _extent_25832(block_id: str) -> tuple[float, float, float, float]:
        n_row, e_col = map(int, str(block_id).split("_"))
        left = float(e_col * 10_000)
        bottom = float(n_row * 10_000)
        return left, bottom, left + 10_000.0, bottom + 10_000.0

    def _block_polygon(block_id: str):
        left, bottom, right, top = _extent_25832(block_id)
        return box(left, bottom, right, top)

    if not run_blocks_map.value:
        blocks_results = mo.vstack(
            [
                mo.callout(
                    mo.md(
                        "Press **Load blocks & draw map** above. "
                        "Summary, Folium map, and block table will appear here."
                    ),
                    kind="warn",
                ),
            ],
            gap=0.4,
        )
    else:
        _vals = blocks_cfg.value
        _d = str(_vals["data_gt_dir"]).strip()
        data_gt_path = Path(_d) if os.path.isabs(_d) else (REPO_ROOT / _d)
        _p = str(_vals["pred_root"]).strip()
        pred_path = Path(_p) if os.path.isabs(_p) else (REPO_ROOT / _p)
        gt_suffix = str(_vals["gt_suffix"])

        if not data_gt_path.is_dir():
            data_blocks: set[str] = set()
            _data_note = f"`{data_gt_path}` is not a directory (data side empty)."
        else:
            data_blocks = discover_gt_block_ids(str(data_gt_path), gt_suffix)
            _data_note = f"**{len(data_blocks)}** blocks from `{data_gt_path.name}/` (`_{gt_suffix}`)."

        pred_blocks = _discover_blocks_from_parquet_tree(pred_path)
        if not pred_path.is_dir():
            _pred_note = f"`{pred_path}` is not a directory (predictions side empty)."
        else:
            try:
                _pred_disp = pred_path.relative_to(REPO_ROOT)
            except ValueError:
                _pred_disp = pred_path
            _pred_note = f"**{len(pred_blocks)}** blocks from parquet names under `{_pred_disp}`."

        all_blocks = sorted(data_blocks | pred_blocks, key=lambda b: tuple(int(x) for x in b.split("_")))

        rows = []
        for bid in all_blocks:
            in_d = bid in data_blocks
            in_p = bid in pred_blocks
            if in_d and in_p:
                cat = "both"
            elif in_d:
                cat = "data_only"
            else:
                cat = "predictions_only"
            rows.append({"block_id": bid, "category": cat, "geometry": _block_polygon(bid)})

        if not rows:
            _blocks_gdf = gpd.GeoDataFrame(
                {"block_id": [], "category": [], "geometry": []}, geometry="geometry", crs="EPSG:25832"
            )
        else:
            _blocks_gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:25832")

        to_wgs = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
        if len(_blocks_gdf) == 0:
            _center = (56.2, 9.5)
            _zoom = 7
            fmap = folium.Map(location=list(reversed(_center)), zoom_start=_zoom, tiles=None, control_scale=True)
        else:
            union = _blocks_gdf.union_all()
            cx, cy = union.centroid.x, union.centroid.y
            clon, clat = to_wgs.transform(cx, cy)
            fmap = folium.Map(location=[clat, clon], zoom_start=9, tiles=None, control_scale=True)

        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles © Esri",
            name="Satellite",
        ).add_to(fmap)
        folium.TileLayer("OpenStreetMap", name="OSM").add_to(fmap)

        def _style_blocks(feature):
            cat = feature["properties"].get("category", "")
            if cat == "both":
                return {"fillColor": "#2ecc71", "color": "#1e8449", "weight": 1.5, "fillOpacity": 0.35}
            if cat == "data_only":
                return {"fillColor": "#3498db", "color": "#1f618d", "weight": 1.2, "fillOpacity": 0.28}
            return {"fillColor": "#e67e22", "color": "#a04000", "weight": 1.2, "fillOpacity": 0.28}

        folium.GeoJson(
            _blocks_gdf.to_crs(4326),
            name=f"Blocks ({len(_blocks_gdf)})",
            style_function=_style_blocks,
            tooltip=folium.GeoJsonTooltip(fields=["block_id", "category"]),
        ).add_to(fmap)

        if len(_blocks_gdf) > 0:
            bnds = _blocks_gdf.total_bounds
            _ll_lon, _ll_lat = to_wgs.transform(bnds[0], bnds[1])
            _ur_lon, _ur_lat = to_wgs.transform(bnds[2], bnds[3])
            fmap.fit_bounds([[_ll_lat, _ll_lon], [_ur_lat, _ur_lon]])

        folium.LayerControl(collapsed=False).add_to(fmap)
        _blocks_folium_html = fmap._repr_html_()
        _blocks_gdf_json = _blocks_gdf.drop(columns=["geometry"]).assign(
            in_data=lambda d: d["block_id"].map(lambda x: x in data_blocks),
            in_predictions_copy=lambda d: d["block_id"].map(lambda x: x in pred_blocks),
        )

        _counts = _blocks_gdf_json["category"].value_counts().to_dict()
        _summary_md = (
            f"{_data_note}\n\n{_pred_note}\n\n"
            f"**Categories**: both={_counts.get('both', 0)}, "
            f"data_only={_counts.get('data_only', 0)}, "
            f"predictions_only={_counts.get('predictions_only', 0)}."
        )
        _summary_ui = mo.callout(mo.md(_summary_md), kind="info")
        _legend = mo.md(
            "### Block map\n\n"
            "- **Green**: both **data/gt_1km** and **predictions**.\n"
            "- **Blue**: **`data/gt_1km`** only (for chosen suffix).\n"
            "- **Orange**: **predictions** only.\n"
        )
        _map_ui = mo.Html('<div style="min-height:520px;width:100%">' + _blocks_folium_html + "</div>")
        _table_ui = mo.vstack([mo.md("### Block table"), mo.ui.table(_blocks_gdf_json)], gap=0.4)

        blocks_results = mo.vstack([_summary_ui, _legend, _map_ui, _table_ui], gap=0.55)

    blocks_results
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
