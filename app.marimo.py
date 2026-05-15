import marimo

__generated_with = "0.22.4"
app = marimo.App(width="full", app_title="VegRisk Corridor — Stormfald")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import altair as alt
    from pathlib import Path

    TIER_COLORS = {
        "very_high": "#ff4757",
        "high":      "#ff6b35",
        "medium":    "#ffa502",
        "low":       "#2ed573",
    }
    TIER_ORDER = ["very_high", "high", "medium", "low"]

    # Branch 1 (h < 15 m) cells flagged as `potential_risk = True` (h ≥ d).
    # Distinct violet so they cannot be confused with the four Stormfald tiers.
    PROXIMITY_COLOR = "#8e44ad"
    PROXIMITY_LABEL = "potential_risk"

    SOIL_LABELS = {
        1: "Brown earth",
        2: "BE-ironpan intergrade",
        3: "Podzol",
        4: "Ironpan",
        5: "BE/Gley intergrade",
        6: "Peaty gley",
    }
    SOIL_COLORS = {
        "Brown earth":           "#8d6e63",
        "BE-ironpan intergrade": "#a1887f",
        "Podzol":                "#ffd54f",
        "Ironpan":               "#bf360c",
        "BE/Gley intergrade":    "#5d4037",
        "Peaty gley":            "#33691e",
    }
    return (
        Path,
        PROXIMITY_COLOR,
        PROXIMITY_LABEL,
        SOIL_COLORS,
        SOIL_LABELS,
        TIER_COLORS,
        TIER_ORDER,
        alt,
        mo,
        np,
        pd,
    )


@app.cell
def _(mo):
    mo.md("""
    # 🌲 VegRisk Corridor — Stormfald
    """)
    return


@app.cell
def _(mo):
    # Widen the lonboard / deck.gl picking-info panel column so column names
    # like "Dist to track (m)" don't truncate.  Targets every selector we might
    # plausibly hit — lonboard, deck-gl, and the generic marimo anywidget table.
    mo.Html(
        """
        <style>
        .lonboard-picking-info td:first-child,
        .lonboard-popup td:first-child,
        .deck-tooltip td:first-child,
        [data-testid="lonboard-tooltip"] td:first-child,
        [class*="lonboard"] td:first-child,
        [class*="picking"] td:first-child,
        [class*="tooltip"] td:first-child,
        anywidget td:first-child,
        .marimo-anywidget td:first-child {
            min-width: 180px !important;
            max-width: none !important;
            white-space: nowrap !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }
        .deck-tooltip { max-width: 520px !important; }
        </style>
        """
    )
    return


@app.cell
def _(Path, mo, pd):
    def _parse_res(g):
        return float(g.stem.replace("corridor_grid_", "").rstrip("m").replace("_", "."))

    _corridor_root = Path(".") / "app" / "data" / "corridor"
    line_res_map = {}
    if _corridor_root.exists():
        for _d in sorted(_corridor_root.iterdir()):
            # Skip private dirs (e.g. _combined cache) — those get re-built
            # below from the per-line grids.
            if not _d.is_dir() or _d.name.startswith("_"):
                continue
            _grids = sorted(_d.glob("corridor_grid_*m.parquet"), key=_parse_res)
            if not _grids:
                continue
            try:
                _line = pd.read_parquet(_grids[0], columns=["line_name"])["line_name"].iloc[0]
            except Exception:
                _line = _d.name
            line_res_map[_line] = {
                str(_parse_res(_g)).rstrip("0").rstrip(".") + " m": str(_g)
                for _g in _grids
            }

    if not line_res_map:
        mo.stop(True, mo.md("**No corridor grids found.** Run the pipeline first:\n```\npython -m src.corridor.corridor --line-name '...'\npython -m src.corridor.wind_atlas --all-lines --skip-download\npython -m src.corridor.soil_atlas --all-lines\npython -m src.corridor.stormfald --all-lines\npython -m src.corridor.grid --line-name '...'\n```"))

    # 2026-05-09: scope re-extended to the Frederikshavn–Aalborg–Hobro
    # corridor (Vendsysselbanen + Østjyske Længdebane).
    _ALLOWED_LINES = {"Vendsysselbanen", "Østjyske Længdebane"}
    line_res_map = {k: v for k, v in line_res_map.items() if k in _ALLOWED_LINES}
    if not line_res_map:
        mo.stop(True, mo.md("**No grid found for active lines.** Run the pipeline first."))

    # 2026-05-10: synthesise a "Combined" pseudo-line if both Vendsysselbanen
    # and Østjyske are present.  Each combined grid is the row-wise union of
    # both per-line grids (deduped on cell_x/cell_y), cached to
    # `app/data/corridor/_combined/` on first load so the dashboard doesn't
    # re-concat on every cell run.  Caveat: `track_dist_m` is zero-based per
    # line, so the along-track risk profile chart shows two overlapping
    # x-axes when "Combined" is active — accepted trade-off; per-line views
    # remain available for that single chart.
    _COMBINED_LABEL = "Combined: Vendsysselbanen + Østjyske Længdebane"
    if {"Vendsysselbanen", "Østjyske Længdebane"}.issubset(line_res_map):
        _combined_dir = _corridor_root / "_combined"
        _combined_dir.mkdir(parents=True, exist_ok=True)
        _combined_resmap = {}
        for _res_label, _vendsys_path in line_res_map["Vendsysselbanen"].items():
            _oest_path = line_res_map["Østjyske Længdebane"].get(_res_label)
            if _oest_path is None:
                continue
            _combined_path = _combined_dir / Path(_vendsys_path).name
            # Rebuild if cache missing or stale relative to either input.
            _needs_rebuild = (
                not _combined_path.exists()
                or _combined_path.stat().st_mtime
                   < max(Path(_vendsys_path).stat().st_mtime,
                         Path(_oest_path).stat().st_mtime)
            )
            if _needs_rebuild:
                _df_v = pd.read_parquet(_vendsys_path)
                _df_o = pd.read_parquet(_oest_path)
                _df_combined = (pd.concat([_df_v, _df_o], ignore_index=True)
                                  .drop_duplicates(subset=["cell_x", "cell_y"], keep="first")
                                  .reset_index(drop=True))
                _df_combined.to_parquet(_combined_path, index=False)
            _combined_resmap[_res_label] = str(_combined_path)
        if _combined_resmap:
            line_res_map[_COMBINED_LABEL] = _combined_resmap

    # Default to Vendsysselbanen if available (preserves prior dashboard
    # behaviour for users opening the app on the same URL).
    _default_line = "Vendsysselbanen" if "Vendsysselbanen" in line_res_map else next(iter(line_res_map))
    line_selector = mo.ui.dropdown(
        options={k: k for k in line_res_map},
        value=_default_line,
        label="Railway line",
    )
    return line_res_map, line_selector


@app.cell
def _(line_res_map, line_selector, mo):
    mo.stop(line_selector.value is None, mo.md("**Select a railway line above.**"))
    _res_options = line_res_map[line_selector.value]
    _default = list(_res_options.keys())[-1]
    resolution_selector = mo.ui.dropdown(
        options=_res_options,
        value=_default,
        label="Grid resolution",
    )
    return (resolution_selector,)


@app.cell
def _(line_selector, mo):
    mo.md(f"""
    *Mikkelsen-Stormfald wind-risk model — {line_selector.selected_key}*
    """)
    return


@app.cell
def _(mo, resolution_selector):
    _has_predicted = False
    if resolution_selector.value:
        try:
            import pyarrow.parquet as _pq
            _has_predicted = "height_predicted" in _pq.read_schema(resolution_selector.value).names
        except Exception:
            pass

    height_source = mo.ui.radio(
        options=["Ground truth", "Model predicted"],
        value="Ground truth",
        label="Height source",
    ) if _has_predicted else None
    return (height_source,)


@app.cell
def _(Path, height_source, mo, resolution_selector):
    _pred_root = Path(".") / "app" / "predictions"
    _res_slug = Path(resolution_selector.value).stem.replace("corridor_grid_", "") if resolution_selector.value else ""
    _using_predicted = height_source is not None and height_source.value == "Model predicted"
    _variants = {}
    if _using_predicted and _pred_root.exists():
        for _d in sorted(_pred_root.iterdir()):
            if not _d.is_dir():
                continue
            _p = _d / f"corridor_grid_{_res_slug}.parquet"
            if _p.exists():
                _variants[_d.name] = str(_p)

    model_selector = mo.ui.dropdown(
        options=_variants,
        value=list(_variants.keys())[0] if _variants else None,
        label="Model variant",
    ) if len(_variants) > 1 else None
    return (model_selector,)


@app.cell
def _(corridor_width, height_source, model_selector, mo, np, pd, resolution_selector):
    """Load grid; if Model-predicted heights are selected, recompute the full
    Stormfald chain (Phases 1+2+3) on the fly using the same functions the
    pipeline uses, so the dashboard stays consistent with the offline output."""
    mo.stop(resolution_selector.value is None, mo.md("**Select a resolution above.**"))
    _df = pd.read_parquet(resolution_selector.value)
    _df = _df[_df["dist_to_track_m"] <= corridor_width.value / 2].copy()

    if model_selector is not None and model_selector.value:
        _pred = pd.read_parquet(model_selector.value, columns=["cell_x", "cell_y", "height_predicted"])
        _df = _df.drop(columns=["height_predicted"], errors="ignore").merge(_pred, on=["cell_x", "cell_y"], how="left")

    _use_predicted = (
        height_source is not None
        and height_source.value == "Model predicted"
        and "height_predicted" in _df.columns
    )

    if _use_predicted:
        from src.corridor.config import STORMFALD_MIN_HEIGHT_M
        from src.corridor.stormfald import (
            STORMFALD_PARAMS,
            SCORE_MODE_PROXIMITY,
            SCORE_MODE_STORMFALD,
            breakage_score_from_T,
            classify_stormfald_risk,
            compute_potential_risk,
            compute_return_period,
            compute_uh_break,
            compute_uh_over,
            dbh_from_height,
            stormfald_branch_mask,
        )
        from src.corridor.wind_atlas import (
            GWA3_REF_HEIGHT_M,
            ROUGHNESS_GAMMA,
            project_weibull_A_to_height,
        )
        from src.corridor.risk_factors import reach_factor as _reach_factor

        _h    = _df["height_predicted"].fillna(0.0).to_numpy()
        _dist = _df["dist_to_track_m"].to_numpy()
        _b2   = stormfald_branch_mask(_h)
        _n    = len(_df)

        # Branch-agnostic outputs
        _df["potential_risk"] = compute_potential_risk(_h, _dist)
        _df["score_mode"]     = np.where(_b2, SCORE_MODE_STORMFALD, SCORE_MODE_PROXIMITY)

        # Branch 2 — full Stormfald chain on the predicted heights
        def _na(): return np.full(_n, np.nan, dtype=np.float64)
        _A_h_full = _na(); _dbh_full = _na(); _uh_b_full = _na()
        _Tb_full = _na();  _bs_full  = _na()
        _uh_o_full = _na();_Tt_full  = _na();  _os_full = _na()
        _Tc_full = _na();  _risk_full = _na()
        _cls_full = np.array([None] * _n, dtype=object)

        if _b2.any():
            _h_b2   = _h[_b2]
            _dist_b2 = _dist[_b2]
            _A50_b2 = _df.loc[_b2, "weibull_A_50m"].to_numpy()
            _kw_b2  = _df.loc[_b2, "weibull_k"].to_numpy()
            # The wind_atlas + soil_atlas gates were widened (PIPELINE_ISSUES_260504
            # §C5) to cover (GT_h ≥ 15) OR (predicted_h ≥ 15), so cells that flip
            # into Branch 2 only on this toggle now carry real Weibull + soil
            # values from the parquet.  The fillna(1) below is therefore a no-op
            # for cells we care about and only fires as a defensive fallback if a
            # GEUS spatial-join failure ever leaves a Branch 2 point un-coded.
            _soil_b2 = _df.loc[_b2, "mikkelsen_soil"].fillna(1).astype(int).to_numpy()
            _drn_b2  = _df.loc[_b2, "drainage"].fillna(1).astype(int).to_numpy()

            _A_h_b2 = project_weibull_A_to_height(_A50_b2, _h_b2,
                                                  h_ref=GWA3_REF_HEIGHT_M, gamma=ROUGHNESS_GAMMA)
            _dbh_b2 = dbh_from_height(_h_b2)
            _uh_b_b2 = compute_uh_break(_h_b2)
            _Tb_b2 = compute_return_period(_uh_b_b2, _A_h_b2, _kw_b2, _h_b2,
                                           min_h=STORMFALD_MIN_HEIGHT_M)
            _bs_b2 = breakage_score_from_T(_Tb_b2)
            _uh_o_b2, _SW_b2 = compute_uh_over(_h_b2, _dbh_b2, _soil_b2, _drn_b2)
            _Tt_b2 = compute_return_period(_uh_o_b2, _A_h_b2, _kw_b2, _h_b2,
                                           min_h=STORMFALD_MIN_HEIGHT_M)
            _os_b2 = breakage_score_from_T(_Tt_b2)
            _Tc_b2 = np.minimum(_Tb_b2, _Tt_b2)
            _rf_b2 = _reach_factor(_dist_b2, _h_b2).astype(np.float32)
            _risk_b2 = (_rf_b2 * np.maximum(_bs_b2, _os_b2)).clip(0.0, 1.0).astype(np.float32)
            _cls_b2 = classify_stormfald_risk(_risk_b2)

            _A_h_full[_b2] = _A_h_b2
            _dbh_full[_b2] = _dbh_b2
            _uh_b_full[_b2] = _uh_b_b2
            _Tb_full[_b2] = _Tb_b2
            _bs_full[_b2] = _bs_b2
            _uh_o_full[_b2] = _uh_o_b2
            _Tt_full[_b2] = _Tt_b2
            _os_full[_b2] = _os_b2
            _Tc_full[_b2] = _Tc_b2
            _risk_full[_b2] = _risk_b2
            _cls_full[_b2] = np.array(_cls_b2, dtype=object)

        _df["weibull_A_h"]            = np.round(_A_h_full, 3)
        _df["dbh_m"]                  = np.round(_dbh_full, 4)
        _df["uh_break"]               = np.round(_uh_b_full, 2)
        _df["return_period_break_yr"] = np.round(_Tb_full, 1)
        _df["breakage_score"]         = np.round(_bs_full, 4)
        _df["uh_over"]                = np.round(_uh_o_full, 2)
        _df["return_period_turn_yr"]  = np.round(_Tt_full, 1)
        _df["overturn_score"]         = np.round(_os_full, 4)
        _df["return_period_yr"]       = np.round(_Tc_full, 1)
        _df["stormfald_risk"]         = np.round(_risk_full, 4)
        _df["stormfald_class"]        = _cls_full
        _df["height"]                 = _df["height_predicted"].fillna(0.0)

    _df["track_dist_km"] = (_df["track_dist_m"] / 1000).round(3)
    grid = _df
    return (grid,)


@app.cell
def _(grid, mo):
    _counts = grid["stormfald_class"].value_counts(dropna=True)
    _vh = int(_counts.get("very_high", 0))
    _hi = int(_counts.get("high", 0))
    _b2 = int(grid["stormfald_class"].notna().sum())
    _pct_high = (_vh + _hi) / max(_b2, 1) * 100

    _T = grid["return_period_yr"]
    _at_risk = int((_T <= 18).sum())

    if "potential_risk" in grid.columns:
        _proximity = int(grid["potential_risk"].fillna(False).astype(bool).sum())
    else:
        _proximity = 0

    mo.hstack([
        mo.stat(f"{len(grid):,}", label="Grid cells", bordered=True),
        mo.stat(f"{_b2:,}", label="Branch 2 cells (h ≥ 15 m, incl. unreachable)", bordered=True),
        mo.stat(f"{_proximity:,}", label="Proximity-flagged cells (h < 15 m)", bordered=True),
        mo.stat(f"{_vh + _hi:,}", label="High + very_high cells", bordered=True),
        mo.stat(f"{_pct_high:.1f}%", label="% high risk (of Branch 2)", bordered=True),
        mo.stat(f"{_at_risk:,}", label="Cells with T ≤ 18 y", bordered=True),
        mo.stat(
            f"{grid['track_dist_km'].max() - grid['track_dist_km'].min():.1f} km",
            label="Corridor length", bordered=True,
        ),
    ], gap=2)
    return


@app.cell
def _(mo):
    mo.md(
        """
        <div style="font-size:0.85em;color:#666;margin-top:6px;">
        <strong>Note on stats vs. map.</strong> The stats above and the charts below count
        every Stormfald-evaluated cell (h ≥ 15 m), including cells where the tree
        cannot geometrically reach the track (rendered <span style="color:#73b2af;">teal</span>
        on the map). The map separates these visually; the charts do not. A
        <em>"low"</em> in the risk-class distribution therefore includes both
        small-but-real wind-risk cells and unreachable cells whose
        <code>reach_factor = 0</code> zeroed the score.
        </div>
        """
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ---
    ## Map
    """)
    return


@app.cell
def _():
    """Local satellite tile-style server."""
    import os
    import sys
    import json
    import threading
    from http.server import HTTPServer, BaseHTTPRequestHandler

    _KEY = "_vegrisk_sat_style_server"
    if _KEY not in sys.modules:
        _TOKEN = os.environ.get("DATAFORSYNINGEN_TOKEN", "")
        _s2_source = {
            "type": "raster",
            "tiles": ["https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/g/{z}/{y}/{x}.jpg"],
            "tileSize": 256,
            "maxzoom": 14,
            "attribution": "Sentinel-2 cloudless © EOX IT Services GmbH (Copernicus 2023)",
        }
        if _TOKEN:
            _daf_url = (
                f"https://api.dataforsyningen.dk/orto_foraar_DAF"
                f"?token={_TOKEN}"
                f"&SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap"
                f"&LAYERS=geodanmark_2025_12_5cm"
                f"&CRS=EPSG:3857&BBOX={{bbox-epsg-3857}}"
                f"&WIDTH=256&HEIGHT=256&FORMAT=image/jpeg&STYLES="
            )
            _daf_source = {
                "type": "raster",
                "tiles": [_daf_url],
                "tileSize": 256,
            }
            _STYLE = json.dumps({
                "version": 8,
                "sources": {"s2": _s2_source, "daf": _daf_source},
                "layers": [
                    {"id": "s2-base", "type": "raster", "source": "s2", "maxzoom": 15},
                    {"id": "daf-ortho", "type": "raster", "source": "daf",
                     "minzoom": 13,
                     "paint": {"raster-opacity": [
                         "interpolate", ["linear"], ["zoom"], 13, 0.0, 15, 1.0,
                     ]}},
                ],
            }).encode()
        else:
            print(
                "[VegRisk] DATAFORSYNINGEN_TOKEN not set — using EOX S2 Cloudless 2023 "
                "(10 m). Set DATAFORSYNINGEN_TOKEN for 12.5 cm GeoDanmark 2025 ortofoto."
            )
            _STYLE = json.dumps({
                "version": 8,
                "sources": {"s2": _s2_source},
                "layers": [{"id": "s2-base", "type": "raster", "source": "s2"}],
            }).encode()

        sys.modules["_vegrisk_sat_style_bytes"] = _STYLE

        class _StyleHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(sys.modules["_vegrisk_sat_style_bytes"])
            def log_message(self, *a):
                pass

        _srv = HTTPServer(("127.0.0.1", 0), _StyleHandler)
        threading.Thread(target=_srv.serve_forever, daemon=True).start()
        sys.modules[_KEY] = _srv.server_address[1]

    satellite_style_url = f"http://127.0.0.1:{sys.modules[_KEY]}/style.json"
    return (satellite_style_url,)


@app.cell
def _(mo, pd, resolution_selector):
    _max_w = 100
    if resolution_selector.value:
        try:
            _d = pd.read_parquet(resolution_selector.value, columns=["dist_to_track_m"])
            _max_w = max(40, int(round(_d["dist_to_track_m"].max() * 2 / 10) * 10))
        except Exception:
            pass
    corridor_width = mo.ui.slider(
        20, _max_w, value=_max_w, step=10, label="Corridor width (m)"
    )
    satellite_toggle = mo.ui.switch(label="Satellite imagery")
    map_style = mo.ui.radio(
        options=["Grid cells", "Track segments"],
        value="Grid cells",
        label="Map view",
        inline=True,
    )
    dist_band = mo.ui.radio(
        options=["All", "0–20 m", "20–40 m", "40–50 m"],
        value="All",
        label="Distance band",
        inline=True,
    )
    return corridor_width, dist_band, map_style, satellite_toggle


@app.cell
def _(
    corridor_width,
    dist_band,
    height_source,
    line_selector,
    map_style,
    mo,
    model_selector,
    resolution_selector,
    satellite_toggle,
):
    # Row 1 — data-selection controls (what's loaded / what height to use).
    # Row 2 — map view filters (how it's rendered).  Two rows keeps the
    # widget labels readable at typical browser widths instead of crowding
    # six controls onto one line.  As of 2026-05-09 the dashboard supports
    # multiple lines (Vendsysselbanen + Østjyske Længdebane), so the line
    # selector is rendered first.
    _row1 = mo.hstack(
        [line_selector, resolution_selector, corridor_width]
        + ([height_source] if height_source is not None else [])
        + ([model_selector] if model_selector is not None else []),
        gap=3, justify="start", align="center",
    )
    _row2 = mo.hstack(
        [map_style, dist_band, satellite_toggle],
        gap=3, justify="start", align="center",
    )
    mo.vstack([_row1, _row2], gap=2)
    return


@app.cell
def _(line_res_map, line_selector, mo):
    mo.stop(line_selector.value is None)
    try:
        import lonboard as _lonboard
        import geopandas as _gpd
        import pandas as _pd
        import matplotlib as _mpl
        from lonboard.colormap import apply_continuous_cmap as _apply_cmap
        from shapely.geometry import Point as _Point

        _res_options = line_res_map[line_selector.value]
        _default_path = list(_res_options.values())[-1]
        _df = _pd.read_parquet(_default_path)
        _b2 = _df["stormfald_risk"].notna() if "stormfald_risk" in _df.columns else _df.index
        _gdf = _gpd.GeoDataFrame(
            _df.loc[_b2, ["stormfald_risk", "cell_x", "cell_y"]].reset_index(drop=True),
            geometry=[_Point(x, y) for x, y in zip(_df.loc[_b2, "cell_x"], _df.loc[_b2, "cell_y"])],
            crs="EPSG:25832",
        ).to_crs("EPSG:4326")
        _colors = _apply_cmap(_gdf["stormfald_risk"].fillna(0).values,
                              _mpl.colormaps["YlOrRd"], alpha=200)
        # Friendlier tooltip column names — see the main map cell for the full
        # _tooltip_label_map; this initial layer only carries 3 fields.
        _gdf = _gdf.rename(columns={
            "stormfald_risk": "Risk score",
            "cell_x":         "Cell X",
            "cell_y":         "Cell Y",
        })
        # Format floats as fixed-precision strings for tooltip display only
        # (underlying parquet stays float32, full-precision).  See main map
        # cell for why `.round()` alone isn't enough on float32 columns.  NaN
        # renders as "null" to match lonboard's default.
        for _c in _gdf.select_dtypes(include="float").columns:
            _gdf[_c] = _gdf[_c].apply(
                lambda x: f"{float(x):.5f}" if _pd.notna(x) else "null"
            )
        _init_layer = _lonboard.ScatterplotLayer.from_geopandas(
            _gdf, get_fill_color=_colors, get_radius=8, radius_units="pixels", pickable=True,
        )
        lonboard_map = _lonboard.Map(layers=[_init_layer], height=600)
        default_basemap = lonboard_map.basemap
        map_widget = mo.ui.anywidget(lonboard_map)
    except Exception as _e:
        lonboard_map = None
        default_basemap = None
        map_widget = mo.callout(mo.md(f"Map unavailable: `{_e}`"), kind="warn")

    map_widget
    return default_basemap, lonboard_map


@app.cell
def _(mo):
    mo.md(
        """
        <div style="font-size:0.9em;line-height:1.7em;margin-top:6px;">
        <span style="display:inline-block;width:14px;height:14px;background:#b4b4b4;border-radius:50%;vertical-align:middle;margin:0 6px 0 14px;"></span>
        h &lt; 15 m, not at risk &nbsp;
        <span style="display:inline-block;width:14px;height:14px;background:#8e44ad;border-radius:50%;vertical-align:middle;margin:0 6px 0 14px;"></span>
        h &lt; 15 m, proximity-flagged (h ≥ distance to track) &nbsp;
        <span style="display:inline-block;width:14px;height:14px;background:#73b2af;border-radius:50%;vertical-align:middle;margin:0 6px 0 14px;"></span>
        h ≥ 15 m, Stormfald-evaluated, can't reach track &nbsp;
        <span style="display:inline-block;width:90px;height:14px;background:linear-gradient(to right,#ffffcc,#fd8d3c,#800026);border-radius:7px;vertical-align:middle;margin:0 6px 0 14px;"></span>
        h ≥ 15 m, Stormfald continuous risk (low → very high).
        </div>
        """
    )
    return


@app.cell
def _(dist_band, grid, lonboard_map, map_style, np, pd):
    if lonboard_map is None:
        pass
    else:
        try:
            import lonboard as _lonboard
            from lonboard.colormap import apply_continuous_cmap
            import geopandas as gpd
            from shapely.geometry import Point, LineString

            import matplotlib as _mpl
            _cmap = _mpl.colormaps["YlOrRd"]

            _b = dist_band.value
            if _b == "0–20 m":
                _grid_map = grid[grid["dist_to_track_m"] <= 20]
            elif _b == "20–40 m":
                _grid_map = grid[(grid["dist_to_track_m"] > 20) & (grid["dist_to_track_m"] <= 40)]
            elif _b == "40–50 m":
                _grid_map = grid[grid["dist_to_track_m"] > 40]
            else:
                _grid_map = grid

            if _grid_map.empty:
                lonboard_map.layers = []
            elif map_style.value == "Grid cells":
                _tooltip_cols = [
                    "stormfald_risk", "stormfald_class",
                    "return_period_yr", "return_period_break_yr", "return_period_turn_yr",
                    "uh_break", "uh_over",
                    "height", "dist_to_track_m",
                    "mikkelsen_soil",
                    "potential_risk", "score_mode",
                ]
                _tooltip_cols = [c for c in _tooltip_cols if c in _grid_map.columns]

                # Friendlier tooltip labels — lonboard uses GeoDataFrame column
                # names directly in the picking tooltip, and the default cell
                # width truncates anything past ~10–11 (proportional) chars.
                # Combined with the wider-column CSS injection at the top of
                # the notebook, these short labels guarantee no truncation in
                # any lonboard build.  Apply after any colour-mapping that
                # reads the original column names.
                _tooltip_label_map = {
                    "stormfald_risk":         "Risk score",
                    "stormfald_class":        "Risk class",
                    "return_period_yr":       "T total/yr",
                    "return_period_break_yr": "T break/yr",
                    "return_period_turn_yr":  "T turn/yr",
                    "uh_break":               "uh_break",
                    "uh_over":                "uh_over",
                    "height":                 "Height (m)",
                    "dist_to_track_m":        "Dist (m)",
                    "mikkelsen_soil":         "Soil class",
                    "potential_risk":         "Proximity",
                    "score_mode":             "Mode",
                    "cell_x":                 "Cell X",
                    "cell_y":                 "Cell Y",
                }

                # Visual classification mirrors the geometric reality:
                #   h <  15 m AND can't reach track  → grey   (Branch 1 safe)
                #   h <  15 m AND CAN  reach track   → violet (Branch 1 proximity)
                #   h >= 15 m AND can't reach track  → teal   (Branch 2 evaluated, no track threat)
                #   h >= 15 m AND CAN  reach track   → YlOrRd gradient (Branch 2 active risk)
                _b2_mask = _grid_map["stormfald_risk"].notna()           # h >= 15 m
                if "potential_risk" in _grid_map.columns:
                    _reach_mask = _grid_map["potential_risk"].fillna(False).astype(bool)
                else:
                    _reach_mask = _grid_map["stormfald_risk"].fillna(0) > 0

                _b2_df          = _grid_map.loc[ _b2_mask &  _reach_mask]   # YlOrRd gradient
                _b2_unreach_df  = _grid_map.loc[ _b2_mask & ~_reach_mask]   # teal
                _b1_risk_df     = _grid_map.loc[~_b2_mask &  _reach_mask]   # violet
                _b1_safe_df     = _grid_map.loc[~_b2_mask & ~_reach_mask]   # grey

                _layers = []

                # Format float columns as fixed-precision strings for tooltip
                # display only — the underlying _grid_map / grid / parquet stays
                # float32 and full-precision.  Plain `.round(5)` on float32 still
                # serialises as e.g. "28.639999389648438" (closest representable
                # float32), so we convert to strings.  Always show exactly
                # `_precision` decimal places (so 0.44 → "0.44000", 200 →
                # "200.00000") for consistent column alignment.  NaN cells
                # render as "null" to match lonboard's default for object cols.
                def _round_floats_for_display(_gdf, _precision=5):
                    _float_cols = _gdf.select_dtypes(include="float").columns
                    for _c in _float_cols:
                        _gdf[_c] = _gdf[_c].apply(
                            lambda x: f"{float(x):.{_precision}f}" if pd.notna(x) else "null"
                        )
                    return _gdf

                # Branch 1 not-at-risk — grey (rendered first so risk layers paint on top).
                if not _b1_safe_df.empty:
                    _gdf_safe = gpd.GeoDataFrame(
                        _b1_safe_df[_tooltip_cols + ["cell_x", "cell_y"]].reset_index(drop=True),
                        geometry=[Point(x, y) for x, y in zip(_b1_safe_df["cell_x"], _b1_safe_df["cell_y"])],
                        crs="EPSG:25832",
                    ).to_crs("EPSG:4326").rename(columns=_tooltip_label_map)
                    _gdf_safe = _round_floats_for_display(_gdf_safe)
                    _layers.append(_lonboard.ScatterplotLayer.from_geopandas(
                        _gdf_safe, get_fill_color=[180, 180, 180, 160],
                        get_radius=8, radius_units="pixels", pickable=True,
                    ))

                # Branch 2 evaluated but tree cannot reach track — light teal.
                # Drawn after the grey safe layer but BEFORE the active-risk
                # layers so the YlOrRd cells still paint on top.
                if not _b2_unreach_df.empty:
                    _gdf_b2_un = gpd.GeoDataFrame(
                        _b2_unreach_df[_tooltip_cols + ["cell_x", "cell_y"]].reset_index(drop=True),
                        geometry=[Point(x, y) for x, y in zip(_b2_unreach_df["cell_x"], _b2_unreach_df["cell_y"])],
                        crs="EPSG:25832",
                    ).to_crs("EPSG:4326").rename(columns=_tooltip_label_map)
                    _gdf_b2_un = _round_floats_for_display(_gdf_b2_un)
                    _layers.append(_lonboard.ScatterplotLayer.from_geopandas(
                        _gdf_b2_un, get_fill_color=[115, 178, 175, 200],  # light teal
                        get_radius=8, radius_units="pixels", pickable=True,
                    ))

                # Branch 1 proximity-flagged: solid violet.
                if not _b1_risk_df.empty:
                    _gdf1 = gpd.GeoDataFrame(
                        _b1_risk_df[_tooltip_cols + ["cell_x", "cell_y"]].reset_index(drop=True),
                        geometry=[Point(x, y) for x, y in zip(_b1_risk_df["cell_x"], _b1_risk_df["cell_y"])],
                        crs="EPSG:25832",
                    ).to_crs("EPSG:4326").rename(columns=_tooltip_label_map)
                    _gdf1 = _round_floats_for_display(_gdf1)
                    _layers.append(_lonboard.ScatterplotLayer.from_geopandas(
                        _gdf1, get_fill_color=[142, 68, 173, 200],  # PROXIMITY_COLOR rgba
                        get_radius=8, radius_units="pixels", pickable=True,
                    ))

                # Branch 2 — Stormfald continuous risk, painted on top.
                if not _b2_df.empty:
                    _gdf2 = gpd.GeoDataFrame(
                        _b2_df[_tooltip_cols + ["cell_x", "cell_y"]].reset_index(drop=True),
                        geometry=[Point(x, y) for x, y in zip(_b2_df["cell_x"], _b2_df["cell_y"])],
                        crs="EPSG:25832",
                    ).to_crs("EPSG:4326")
                    # Read risk values BEFORE renaming + rounding (colour mapping
                    # uses the original `stormfald_risk` column at full precision).
                    _colors2 = apply_continuous_cmap(_gdf2["stormfald_risk"].values, _cmap, alpha=200)
                    _gdf2 = _round_floats_for_display(_gdf2.rename(columns=_tooltip_label_map))
                    _layers.append(_lonboard.ScatterplotLayer.from_geopandas(
                        _gdf2, get_fill_color=_colors2, get_radius=8,
                        radius_units="pixels", pickable=True,
                    ))

                if _layers:
                    lonboard_map.layers = _layers
                _layer = None  # handled above
            else:
                from pathlib import Path as _Path
                from shapely.ops import unary_union as _unary_union, linemerge as _linemerge
                from shapely.geometry import MultiLineString as _MLS

                _rail_path = (
                    _Path(".")
                    / "app"
                    / "data"
                    / "hotosm_dnk_railways_lines_geojson"
                    / "hotosm_dnk_railways_lines_geojson.geojson"
                )
                import re as _re
                from shapely.geometry import box as _shapely_box
                from src.corridor.config import SUPPLEMENTARY_TRACKS as _SUPP_TRACKS

                # Collect every distinct line_name in the grid (1 for per-line
                # parquets, 2+ for the synthetic Combined view).
                _line_names = [n for n in _grid_map["line_name"].dropna().unique().tolist() if n]
                if not _line_names:
                    _line_names = [_grid_map["line_name"].iloc[0]]
                _full_osm = gpd.read_file(_rail_path)
                _rail_gdf = _full_osm[_full_osm["name"].isin(_line_names)].copy().to_crs("EPSG:25832")

                for _ln in _line_names:
                    for _extra_name, _xmin, _ymin, _xmax, _ymax in _SUPP_TRACKS.get(_ln, []):
                        _extra = _full_osm[_full_osm["name"] == _extra_name].copy()
                        if _extra.crs is None:
                            _extra = _extra.set_crs("EPSG:4326")
                        _extra = _extra.to_crs("EPSG:25832")
                        _bbox = _shapely_box(_xmin, _ymin, _xmax, _ymax)
                        _extra = _extra[_extra.geometry.intersects(_bbox) &
                                        _extra.geometry.is_valid &
                                        ~_extra.geometry.is_empty]
                        _rail_gdf = gpd.GeoDataFrame(
                            pd.concat([_rail_gdf[["geometry"]], _extra[["geometry"]]], ignore_index=True),
                            crs="EPSG:25832",
                        )

                # Per-line gap-fill geojsons (concatenated for Combined view).
                for _ln in _line_names:
                    _slug = _re.sub(r"[^a-z0-9]+", "_",
                        _ln.lower().replace("æ","ae").replace("ø","oe").replace("å","aa")
                    ).strip("_")
                    _supp_path = _Path(".") / "app" / "data" / "track_supplements" / f"{_slug}_gap_fill.geojson"
                    if _supp_path.exists():
                        _supp = gpd.read_file(_supp_path)
                        if _supp.crs is None:
                            _supp = _supp.set_crs("EPSG:4326")
                        _supp = _supp.to_crs("EPSG:25832")
                        _supp = _supp[_supp.geometry.is_valid & ~_supp.geometry.is_empty]
                        _rail_gdf = gpd.GeoDataFrame(
                            pd.concat([_rail_gdf[["geometry"]], _supp[["geometry"]]], ignore_index=True),
                            crs="EPSG:25832",
                        )

                _merged = _linemerge(_unary_union(_rail_gdf.geometry))
                _components = list(_merged.geoms) if isinstance(_merged, _MLS) else [_merged]

                _cx = _grid_map["cell_x"].values
                _cy = _grid_map["cell_y"].values

                _buf = 500
                _extent_box = _shapely_box(
                    float(_cx.min()) - _buf, float(_cy.min()) - _buf,
                    float(_cx.max()) + _buf, float(_cy.max()) + _buf,
                )
                _clipped = []
                for _comp in _components:
                    _c = _comp.intersection(_extent_box)
                    if _c.is_empty:
                        continue
                    if _c.geom_type == "MultiLineString":
                        _clipped.extend(g for g in _c.geoms if not g.is_empty)
                    elif _c.geom_type == "LineString":
                        _clipped.append(_c)
                if _clipped:
                    _components = _clipped

                from scipy.spatial import cKDTree as _cKDTree
                _SAMP = 20
                _samp_xy, _samp_ci, _samp_si = [], [], []
                for _ci, _comp in enumerate(_components):
                    _clen = int(_comp.length)
                    for _d in range(0, _clen + _SAMP, _SAMP):
                        _p = _comp.interpolate(min(_d, _clen))
                        _samp_xy.append((_p.x, _p.y))
                        _samp_ci.append(_ci)
                        _samp_si.append(int(_d // 100))
                _kd = _cKDTree(np.array(_samp_xy))
                _, _nn = _kd.query(np.column_stack([_cx, _cy]))
                _cell_comp = np.array(_samp_ci)[_nn]
                _cell_seg  = np.array(_samp_si)[_nn]

                _risk_lookup = {}
                _risks_arr = _grid_map["stormfald_risk"].values
                for _j in range(len(_cx)):
                    _key = (int(_cell_comp[_j]), int(_cell_seg[_j]))
                    _r = float(_risks_arr[_j])
                    if _risk_lookup.get(_key, 0.0) < _r:
                        _risk_lookup[_key] = _r

                _geoms, _risks = [], []
                _step = 100
                for _ci, _comp in enumerate(_components):
                    _pts = [_comp.interpolate(d)
                            for d in range(0, int(_comp.length) + _step, _step)]
                    for _i in range(len(_pts) - 1):
                        _geoms.append(LineString([
                            (_pts[_i].x,   _pts[_i].y),
                            (_pts[_i+1].x, _pts[_i+1].y),
                        ]))
                        _risks.append(_risk_lookup.get((_ci, _i), 0.0))

                _gdf = gpd.GeoDataFrame(
                    {"stormfald_risk": _risks}, geometry=_geoms, crs="EPSG:25832"
                ).to_crs("EPSG:4326")
                _colors = apply_continuous_cmap(np.array(_risks), _cmap, alpha=230)
                _layer = _lonboard.PathLayer.from_geopandas(
                    _gdf, get_color=_colors, get_width=6, width_units="pixels", pickable=True,
                )

            if not _grid_map.empty and _layer is not None:
                # "Track segments" branch builds a single _layer; assign here.
                # "Grid cells" branch already set lonboard_map.layers above and
                # nulls _layer so this assignment is skipped.
                lonboard_map.layers = [_layer]
        except Exception as _e:
            print(f"Layer update failed: {_e}")
    return


@app.cell
def _(default_basemap, lonboard_map, satellite_style_url, satellite_toggle):
    if lonboard_map is not None:
        from lonboard.basemap import MaplibreBasemap
        lonboard_map.basemap = MaplibreBasemap(style=satellite_style_url) if satellite_toggle.value else default_basemap
    return


@app.cell
def _(mo):
    mo.md("""
    ---
    ## Analytics
    """)
    return


@app.cell
def _(
    block_dist_band,
    block_mode_dom,
    block_return_period,
    block_risk_class,
    block_risk_profile,
    block_soil_class,
    block_wind,
    mo,
):
    # Single-column stack — each panel renders at full corridor width so the
    # axis labels and legends stay legible.  "Canopy height vs Stormfald risk"
    # and "Failure-mode contribution per km" stay below this stack at full
    # width via their own cells.
    mo.vstack([
        block_risk_profile,
        block_return_period,
        block_risk_class,
        block_mode_dom,
        block_soil_class,
        block_dist_band,
        block_wind,
    ], gap=2)
    return


@app.cell
def _(PROXIMITY_COLOR, alt, grid, mo, pd):
    """Stormfald risk profile along the corridor.

    P95 per 500 m bin (smooths over individual very_high cells, but still
    surfaces real hot-spots since P95 of 5,000 cells/bin moves only when
    a non-trivial fraction is at high risk).  A count strip below the line
    shows how many `very_high` Stormfald cells and how many `potential_risk`
    Branch 1 cells fall in each bin — that's where the per-cell hot-spots are.
    """
    _g = grid.assign(bin_km=(grid["track_dist_km"] // 0.5) * 0.5)
    _agg_kwargs = dict(
        stormfald_p95=("stormfald_risk", lambda s: s.dropna().quantile(0.95) if s.notna().any() else 0.0),
        stormfald_max=("stormfald_risk", "max"),
        n_very_high =("stormfald_class", lambda s: int((s == "very_high").sum())),
        return_period_yr=("return_period_yr", "min"),
        height=("height", "max"),
    )
    if "potential_risk" in grid.columns:
        _agg_kwargs["n_proximity"] = (
            "potential_risk",
            lambda s: int(s.fillna(False).astype(bool).sum()),
        )
    _prof = (
        _g.groupby("bin_km")
        .agg(**_agg_kwargs)
        .reset_index()
        .rename(columns={"bin_km": "track_dist_km"})
        .fillna({"stormfald_p95": 0.0, "stormfald_max": 0.0})
    )

    _line = (
        alt.Chart(_prof)
        .mark_line(color="#ff6b35", opacity=0.95, strokeWidth=2.0)
        .encode(
            x=alt.X("track_dist_km:Q", title="Distance along track (km)"),
            y=alt.Y("stormfald_p95:Q",
                    title="Stormfald risk (P95 per 500 m)",
                    scale=alt.Scale(domain=[0, 1])),
            tooltip=[
                alt.Tooltip("track_dist_km:Q", title="km", format=".1f"),
                alt.Tooltip("stormfald_p95:Q", title="P95",   format=".3f"),
                alt.Tooltip("stormfald_max:Q", title="Max",   format=".3f"),
                alt.Tooltip("n_very_high:Q",   title="# very_high cells"),
                alt.Tooltip("return_period_yr:Q", title="Min T (y)", format=".1f"),
                alt.Tooltip("height:Q", title="Max h (m)", format=".1f"),
            ],
        )
    )
    _max_band = (
        alt.Chart(_prof)
        .mark_area(color="#ff6b35", opacity=0.15)
        .encode(
            x="track_dist_km:Q",
            y="stormfald_max:Q",
        )
    )
    _vh_rule = (
        alt.Chart(pd.DataFrame({"y": [0.55]}))
        .mark_rule(color="#c0392b", strokeDash=[6, 4], strokeWidth=1.5)
        .encode(y="y:Q")
    )
    _vh_label = (
        alt.Chart(pd.DataFrame({"y": [0.55], "x": [_prof["track_dist_km"].min()]}))
        .mark_text(align="left", dx=4, dy=-6, color="#c0392b",
                   fontSize=10, fontWeight="bold")
        .encode(x="x:Q", y="y:Q", text=alt.value("very_high (≥ 0.55)"))
    )
    _profile_chart = (
        (_max_band + _line + _vh_rule + _vh_label)
        .properties(title="Stormfald risk profile (P95 per 500 m, shaded = max)",
                    height=240)
    )

    # Companion strip: cell counts per 500 m bin
    _strip_cols = ["track_dist_km", "n_very_high"]
    if "n_proximity" in _prof.columns:
        _strip_cols.append("n_proximity")
    _strip = _prof[_strip_cols].melt(
        "track_dist_km", var_name="kind", value_name="count"
    )
    _strip["label"] = _strip["kind"].map({
        "n_very_high": "very_high (Stormfald)",
        "n_proximity": "potential_risk (Branch 1)",
    })
    _strip_chart = (
        alt.Chart(_strip)
        .mark_bar(opacity=0.85)
        .encode(
            x=alt.X("track_dist_km:Q", title="Distance along track (km)"),
            y=alt.Y("count:Q", title="Cells per 500 m bin"),
            color=alt.Color(
                "label:N",
                scale=alt.Scale(
                    domain=["very_high (Stormfald)", "potential_risk (Branch 1)"],
                    range=["#c0392b", PROXIMITY_COLOR],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=["track_dist_km:Q", "label:N", "count:Q"],
        )
        .properties(height=110)
    )

    block_risk_profile = mo.vstack([
        mo.md("### Stormfald risk profile along track"),
        _profile_chart,
        _strip_chart,
    ])
    return (block_risk_profile,)


@app.cell
def _(alt, grid, mo, np, pd):
    """Return-period histogram (Branch 2 only) with Mikkelsen 18-year threshold.

    Bars span [T_lo, T_hi] (the original chart used T_mid → T_hi, which only
    rendered the right half of each log-bin).  The 200-year Stormfald cap
    creates a terminal spike that would dominate the visual; the cap bucket
    (T ≥ 199.5 y, "stable") is drawn separately to its right with a callout
    so the at-risk distribution stays readable.
    """
    _T_all = grid["return_period_yr"].dropna().to_numpy()
    if _T_all.size == 0:
        block_return_period = mo.md("### Return-period distribution\n_(No Branch 2 cells.)_")
    else:
        # Split: capped (≥ 199.5 y) vs at-risk (< 199.5 y)
        _capped_n = int((_T_all >= 199.5).sum())
        _T = _T_all[(_T_all > 0) & (_T_all < 199.5)]

        _bins = np.logspace(np.log10(0.1), np.log10(200.0), 31)
        _counts, _edges = np.histogram(_T, bins=_bins)
        _df = pd.DataFrame({
            "T_lo":  _edges[:-1],
            "T_hi":  _edges[1:],
            "count": _counts,
        })

        # Y-axis is clamped to the at-risk distribution's own max so the
        # 18-y / cap labels and the (typically much larger) 200-y cap bucket
        # don't visually compress the at-risk bin shape into the baseline.
        _at_risk_max = int(_df["count"].max()) if len(_df) and _df["count"].max() > 0 else 1
        _y_max = max(_at_risk_max, 1) * 1.15

        _hist = (
            alt.Chart(_df[_df["count"] > 0])
            .mark_bar(opacity=0.85, color="#ff6b35", clip=True)
            .encode(
                x=alt.X("T_lo:Q",
                        scale=alt.Scale(type="log", domain=[0.1, 250]),
                        title="Stand return period (years, log scale)"),
                x2="T_hi:Q",
                y=alt.Y("count:Q", title="Cells",
                        scale=alt.Scale(domain=[0, _y_max], clamp=True)),
                tooltip=[
                    alt.Tooltip("T_lo:Q",  title="≥",     format=".2f"),
                    alt.Tooltip("T_hi:Q",  title="<",     format=".2f"),
                    alt.Tooltip("count:Q", title="Cells"),
                ],
            )
        )

        # 200 y cap bucket — clipped to _y_max so a huge cap count renders as
        # a flat-topped stub at the right edge instead of dominating the y range.
        _cap_df = pd.DataFrame({"T_lo": [199.5], "T_hi": [240.0], "count": [_capped_n]})
        _cap = (
            alt.Chart(_cap_df)
            .mark_bar(opacity=0.85, color="#7f8c8d", clip=True)
            .encode(x="T_lo:Q", x2="T_hi:Q", y="count:Q",
                    tooltip=[alt.Tooltip("count:Q", title="Cells with T ≥ 200 y (stable cap)")])
        )
        _cap_label = (
            alt.Chart(pd.DataFrame({"T": [200.0], "y": [_y_max * 0.92]}))
            .mark_text(align="center", color="#7f8c8d", fontSize=10, fontWeight="bold")
            .encode(x="T:Q", y="y:Q",
                    text=alt.value(f"≥ 200 y cap (n={_capped_n:,})"))
        )

        _threshold = (
            alt.Chart(pd.DataFrame({"T": [18.0]}))
            .mark_rule(color="#c0392b", strokeWidth=2, strokeDash=[6, 4])
            .encode(x="T:Q")
        )
        _label = (
            alt.Chart(pd.DataFrame({"T": [18.0], "y": [_y_max * 0.92]}))
            .mark_text(align="left", dx=6, color="#c0392b", fontSize=11, fontWeight="bold")
            .encode(x="T:Q", y="y:Q", text=alt.value("18 y — Mikkelsen at-risk"))
        )

        block_return_period = mo.vstack([
            mo.md("### Return-period distribution (Branch 2 cells, h ≥ 15 m, incl. unreachable)"),
            (_hist + _cap + _cap_label + _threshold + _label)
            .properties(height=240).interactive()
        ])
    return (block_return_period,)


@app.cell
def _(PROXIMITY_COLOR, PROXIMITY_LABEL, TIER_COLORS, TIER_ORDER, alt, grid, mo, pd):
    _counts = grid["stormfald_class"].value_counts(dropna=True).reset_index()
    _counts.columns = ["class", "count"]
    if "potential_risk" in grid.columns:
        _b1_flagged = int(
            (grid["stormfald_class"].isna() &
             grid["potential_risk"].fillna(False).astype(bool)).sum()
        )
        if _b1_flagged > 0:
            _counts = pd.concat([
                _counts,
                pd.DataFrame([{"class": PROXIMITY_LABEL, "count": _b1_flagged}]),
            ], ignore_index=True)
    _counts["pct"] = (_counts["count"] / max(len(grid), 1) * 100).round(1)

    _domain = TIER_ORDER + [PROXIMITY_LABEL]
    _range  = list(TIER_COLORS.values()) + [PROXIMITY_COLOR]

    _chart = (
        alt.Chart(_counts)
        .mark_bar()
        .encode(
            x=alt.X("count:Q", title="Number of cells"),
            y=alt.Y("class:N", sort=_domain, title=None),
            color=alt.Color(
                "class:N",
                scale=alt.Scale(domain=_domain, range=_range),
                legend=None,
            ),
            tooltip=["class:N", "count:Q", "pct:Q"],
        )
        .properties(title="Risk class distribution (Stormfald, incl. unreachable, + proximity)", height=180)
    )
    block_risk_class = mo.vstack([mo.md("### Risk class distribution"), _chart])
    return (block_risk_class,)


@app.cell
def _(alt, grid, mo, pd):
    """Failure-mode dominance — Branch 2 cells only (h ≥ 15 m)."""
    _trees = grid.dropna(subset=["return_period_break_yr", "return_period_turn_yr"]).copy()
    if len(_trees) == 0:
        block_mode_dom = mo.md("### Mode dominance\n_(No Branch 2 cells.)_")
    else:
        _turn = int((_trees["return_period_turn_yr"] < _trees["return_period_break_yr"]).sum())
        _brk  = len(_trees) - _turn
        _df = pd.DataFrame([
            {"mode": "Overturning binds", "count": _turn,
             "pct": round(_turn / len(_trees) * 100, 1)},
            {"mode": "Breakage binds",    "count": _brk,
             "pct": round(_brk  / len(_trees) * 100, 1)},
        ])
        _chart = (
            alt.Chart(_df).mark_bar().encode(
                x=alt.X("count:Q", title=f"Branch 2 cells (h ≥ 15 m, incl. unreachable; n={len(_trees):,})"),
                y=alt.Y("mode:N", title=None, sort=["Overturning binds", "Breakage binds"]),
                color=alt.Color(
                    "mode:N",
                    scale=alt.Scale(
                        domain=["Overturning binds", "Breakage binds"],
                        range=["#33691e", "#ff6b35"],
                    ),
                    legend=None,
                ),
                tooltip=["mode:N", "count:Q", "pct:Q"],
            )
            .properties(title="Which failure mode binds the stand return period?",
                        height=120)
        )
        block_mode_dom = mo.vstack([mo.md("### Mode dominance"), _chart])
    return (block_mode_dom,)


@app.cell
def _(SOIL_COLORS, SOIL_LABELS, TIER_ORDER, alt, grid, mo, pd):
    """Mikkelsen soil composition + class × soil heatmap (Branch 2 only).

    `mikkelsen_soil` is sampled by `soil_atlas.py` for h ≥ 15 m cells only;
    Branch 1 cells have NaN soil and would distort the % bars if included.
    """
    if "mikkelsen_soil" not in grid.columns:
        block_soil_class = mo.md("### Soil × Stormfald class\n_(no `mikkelsen_soil` column.)_")
    else:
        _b2 = grid.dropna(subset=["mikkelsen_soil", "stormfald_class"]).copy()
        if _b2.empty:
            block_soil_class = mo.md("### Soil × Stormfald class\n_(No Branch 2 cells with soil data.)_")
        else:
            _soils = _b2["mikkelsen_soil"].astype(int).map(SOIL_LABELS).fillna("?")
            _df = (
                pd.DataFrame({"stormfald_class": _b2["stormfald_class"], "soil": _soils})
                .groupby(["stormfald_class", "soil"])
                .size().reset_index(name="count")
            )
            _totals = _b2["stormfald_class"].value_counts().to_dict()
            _df["pct_of_class"] = _df.apply(
                lambda r: round(r["count"] / max(_totals.get(r["stormfald_class"], 1), 1) * 100, 1),
                axis=1,
            )
            _heatmap = (
                alt.Chart(_df).mark_rect().encode(
                    x=alt.X("soil:N",
                            sort=[SOIL_LABELS[k] for k in (1, 3, 5, 6, 2, 4)],
                            title="Mikkelsen soil class"),
                    y=alt.Y("stormfald_class:N", sort=TIER_ORDER, title="Stormfald class"),
                    color=alt.Color("count:Q",
                                    scale=alt.Scale(scheme="oranges"),
                                    legend=alt.Legend(title="Cells")),
                    tooltip=["stormfald_class:N", "soil:N", "count:Q", "pct_of_class:Q"],
                )
                .properties(title=f"Stormfald class × soil (Branch 2, n={len(_b2):,})",
                            height=220, width=220)
            )
            _soil_dist = _soils.value_counts().reset_index()
            _soil_dist.columns = ["soil", "count"]
            _soil_dist["pct"] = (_soil_dist["count"] / len(_b2) * 100).round(1)
            _bars = (
                alt.Chart(_soil_dist).mark_bar().encode(
                    x=alt.X("count:Q", title="Cells"),
                    y=alt.Y("soil:N",
                            sort=[SOIL_LABELS[k] for k in (1, 3, 5, 6, 2, 4)],
                            title=None),
                    color=alt.Color(
                        "soil:N",
                        scale=alt.Scale(
                            domain=list(SOIL_COLORS.keys()),
                            range=list(SOIL_COLORS.values()),
                        ),
                        legend=None,
                    ),
                    tooltip=["soil:N", "count:Q", "pct:Q"],
                )
                .properties(title="Soil composition of Branch 2 cells", height=180)
            )
            block_soil_class = mo.vstack([mo.md("### Soil × Stormfald class"), _bars, _heatmap])
    return (block_soil_class,)


@app.cell
def _(PROXIMITY_COLOR, PROXIMITY_LABEL, TIER_COLORS, TIER_ORDER, alt, grid, mo, pd):
    """Risk class breakdown by distance band — equal-area bins.

    Corridor goes to ±50 m, so the previous 0–20 / 20–40 / 40–50 split made
    the third band half the area of the others (visually misleading).  Equal
    bands of ~17 m make the % comparison fair.  Branch 1 cells with
    `potential_risk = True` are shown as a separate "potential_risk" stack
    above the four Stormfald tiers.
    """
    _max_d = float(grid["dist_to_track_m"].max())
    _edges = [0.0, _max_d / 3, 2 * _max_d / 3, _max_d + 1e-6]
    _bands = [
        (f"0–{_edges[1]:.0f} m",  _edges[0], _edges[1]),
        (f"{_edges[1]:.0f}–{_edges[2]:.0f} m", _edges[1], _edges[2]),
        (f"{_edges[2]:.0f}–{_edges[3]:.0f} m", _edges[2], _edges[3]),
    ]
    _has_proximity = "potential_risk" in grid.columns

    _rows = []
    for _label, _lo, _hi in _bands:
        if _lo == 0:
            _sub = grid[grid["dist_to_track_m"] <= _hi]
        else:
            _sub = grid[(grid["dist_to_track_m"] > _lo) & (grid["dist_to_track_m"] <= _hi)]
        if len(_sub) == 0:
            continue
        for _cls in TIER_ORDER:
            _n = int((_sub["stormfald_class"] == _cls).sum())
            _rows.append({
                "band":  _label,
                "class": _cls,
                "pct":   round(_n / len(_sub) * 100, 2),
                "count": _n,
                "total": len(_sub),
            })
        if _has_proximity:
            _n_prox = int(
                (_sub["stormfald_class"].isna() &
                 _sub["potential_risk"].fillna(False).astype(bool)).sum()
            )
            _rows.append({
                "band":  _label,
                "class": PROXIMITY_LABEL,
                "pct":   round(_n_prox / len(_sub) * 100, 2),
                "count": _n_prox,
                "total": len(_sub),
            })
    _bdf = pd.DataFrame(_rows)

    _domain = TIER_ORDER + ([PROXIMITY_LABEL] if _has_proximity else [])
    _range  = list(TIER_COLORS.values()) + ([PROXIMITY_COLOR] if _has_proximity else [])
    _band_sort = [b[0] for b in _bands]

    _chart = (
        alt.Chart(_bdf)
        .mark_bar()
        .encode(
            x=alt.X("band:N", title="Distance from track centreline (equal-area bands)",
                    sort=_band_sort, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("pct:Q", title="% of cells in band", stack="zero"),
            color=alt.Color(
                "class:N",
                scale=alt.Scale(domain=_domain, range=_range),
                legend=alt.Legend(title="Risk class"),
                sort=_domain,
            ),
            order=alt.Order("class:N", sort="descending"),
            tooltip=["band:N", "class:N", "pct:Q", "count:Q", "total:Q"],
        )
        .properties(title="Risk class by distance band (% per band)", height=240, width=720)
    )
    block_dist_band = mo.vstack([mo.md("### Risk class by distance band"), _chart])
    return (block_dist_band,)


@app.cell
def _(TIER_COLORS, TIER_ORDER, alt, grid, mo, pd):
    """Canopy height vs Stormfald risk scatter (Branch 2 only — h ≥ 15 m).

    Stratified sample: take all `very_high` and `high` cells (capped per
    class), and a random sample of `medium` / `low`.  Without stratification
    the four-class colour scheme is dominated by `low` cells and the
    interesting tail vanishes.
    """
    _b2 = grid[grid["stormfald_class"].notna()].copy()
    if len(_b2) == 0:
        mo.stop(True, mo.md("### Canopy height vs Stormfald risk\n_(No Branch 2 cells in this view.)_"))

    _caps = {"very_high": 1500, "high": 1500, "medium": 1000, "low": 1000}
    _parts = []
    for _cls in TIER_ORDER:
        _sub = _b2[_b2["stormfald_class"] == _cls]
        if _sub.empty:
            continue
        _take = min(len(_sub), _caps.get(_cls, 1000))
        _parts.append(_sub.sample(_take, random_state=42))
    _sample = pd.concat(_parts, ignore_index=True) if _parts else _b2.iloc[0:0]
    _stats = _sample["stormfald_class"].value_counts().to_dict()
    _stats_label = ", ".join(f"{c}: {_stats.get(c, 0):,}" for c in TIER_ORDER)

    _chart = (
        alt.Chart(_sample)
        .mark_circle(opacity=0.55, size=22)
        .encode(
            x=alt.X("height:Q", title="Max canopy height (m)",
                    scale=alt.Scale(domainMin=15)),
            y=alt.Y("stormfald_risk:Q", title="Stormfald risk",
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "stormfald_class:N",
                scale=alt.Scale(
                    domain=list(TIER_COLORS.keys()),
                    range=list(TIER_COLORS.values()),
                ),
                legend=alt.Legend(title="Stormfald class"),
                sort=TIER_ORDER,
            ),
            tooltip=["height:Q", "stormfald_risk:Q",
                     "return_period_yr:Q", "dist_to_track_m:Q",
                     "stormfald_class:N"],
        )
        .properties(
            title=f"Canopy height vs Stormfald risk — stratified sample (Branch 2, n={len(_sample):,} of {len(_b2):,}; {_stats_label})",
            height=270,
        )
        .interactive()
    )
    mo.vstack([mo.md("### Canopy height vs Stormfald risk"), _chart])
    return


@app.cell
def _(alt, grid, mo):
    """Per-km failure-mode contribution: mean breakage_score vs overturn_score
    over Branch 2 cells only (h ≥ 15 m).  Branch 1 cells have NaN scores and
    are excluded by the .dropna() — so a km bin with only Branch 1 cells
    simply doesn't appear in the chart.
    """
    _b2 = grid.dropna(subset=["breakage_score", "overturn_score"]).copy()
    if _b2.empty:
        mo.stop(True, mo.md("### Failure-mode contribution per km\n_(No Branch 2 cells.)_"))
    _b2["km_bin"] = (_b2["track_dist_km"] // 1).astype(int)
    _agg = (
        _b2.groupby("km_bin")
        .agg(
            breakage=("breakage_score", "mean"),
            overturn=("overturn_score", "mean"),
            n_cells=("breakage_score", "size"),
        )
        .reset_index()
    )
    _agg["km_bin"] = _agg["km_bin"].astype(str)
    _melt = _agg.melt(
        ["km_bin", "n_cells"], value_vars=["breakage", "overturn"],
        var_name="mode", value_name="score",
    )
    _chart = (
        alt.Chart(_melt).mark_bar().encode(
            x=alt.X("km_bin:O", title="Track km", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("score:Q", title="Mean failure score (0–1)"),
            color=alt.Color(
                "mode:N",
                scale=alt.Scale(
                    domain=["breakage", "overturn"],
                    range=["#ff6b35", "#33691e"],
                ),
                legend=alt.Legend(title="Failure mode"),
            ),
            tooltip=[
                alt.Tooltip("km_bin:O", title="km"),
                alt.Tooltip("mode:N",   title="Mode"),
                alt.Tooltip("score:Q",  title="Mean", format=".3f"),
                alt.Tooltip("n_cells:Q", title="Branch 2 cells"),
            ],
        )
        .properties(
            title=f"Mean breakage vs overturning score per km (Branch 2, n={len(_b2):,})",
            height=240,
        )
    )
    mo.vstack([mo.md("### Failure-mode contribution per km"), _chart])
    return


@app.cell
def _(alt, grid, mo):
    """Wind climate along corridor — GWA3 Weibull A scale at 50 m reference
    height, the canonical wind input that feeds the Stormfald return-period
    calculation (after projection to canopy height via wind_atlas.py).  Only
    Branch-2 gated cells carry a Weibull sample; non-gated cells are dropped.
    """
    if "weibull_A_50m" not in grid.columns:
        block_wind = mo.md(
            "### Wind climate along corridor\n_(no `weibull_A_50m` column — "
            "run `python -m src.corridor.wind_atlas` to populate.)_"
        )
    else:
        _wg = grid.dropna(subset=["weibull_A_50m"])
        if _wg.empty:
            block_wind = mo.md("### Wind climate along corridor\n_(no Branch 2 cells with Weibull data.)_")
        else:
            _wind = (
                _wg.assign(bin_km=(_wg["track_dist_km"] // 0.5) * 0.5)
                .groupby("bin_km")
                .agg(weibull_A_50m=("weibull_A_50m", "mean"),
                     weibull_k=("weibull_k", "mean"))
                .reset_index()
                .rename(columns={"bin_km": "track_dist_km"})
            )
            _chart = (
                alt.Chart(_wind).mark_line(opacity=0.85, color="#70a1ff")
                .encode(
                    x=alt.X("track_dist_km:Q", title="Distance along track (km)"),
                    y=alt.Y("weibull_A_50m:Q",
                            title="Weibull A @ 50 m (m/s)",
                            scale=alt.Scale(zero=False)),
                    tooltip=[
                        alt.Tooltip("track_dist_km:Q", title="Track dist (km)", format=".2f"),
                        alt.Tooltip("weibull_A_50m:Q", title="Weibull A (m/s)", format=".2f"),
                        alt.Tooltip("weibull_k:Q",     title="Weibull k",       format=".2f"),
                    ],
                )
                .properties(title="GWA3 Weibull A @ 50 m along corridor (500 m bins)", height=200)
                .interactive()
            )
            block_wind = mo.vstack([mo.md("### Wind climate along corridor"), _chart])
    return (block_wind,)


if __name__ == "__main__":
    app.run()
