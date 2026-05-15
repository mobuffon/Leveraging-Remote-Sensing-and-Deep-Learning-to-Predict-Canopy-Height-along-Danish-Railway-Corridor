# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "pandas",
#     "matplotlib",
# ]
# ///

"""Build corridor-building-based canopy mask on the temporal test split.

Duplicate of the NDVI mask notebook, but stage 2 uses building footprints inside
the selected railway corridor instead of NDVI thresholds.
"""

import marimo

__generated_with = "0.22.0"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from pyproj import Transformer
    from shapely import contains_xy
    from shapely.geometry import Polygon, shape
    from shapely.ops import transform, unary_union

    return (
        Polygon,
        Transformer,
        contains_xy,
        json,
        mo,
        np,
        pd,
        shape,
        transform,
        unary_union,
    )


@app.cell
def _():
    import os
    import re
    import sys
    from pathlib import Path

    def _resolve_repo_root() -> Path:
        marker = Path("models") / "canopy_height_modal_compare" / "data_pipeline.py"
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
            "Cannot locate repo root (need models/canopy_height_modal_compare/data_pipeline.py)."
        )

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

    def line_to_slug(line_name: str) -> str:
        s = line_name.lower()
        for dk, en in [("ae", "ae"), ("ø", "oe"), ("å", "aa"), ("æ", "ae")]:
            s = s.replace(dk, en)
        s = re.sub(r"[^a-z0-9]+", "_", s)
        return s.strip("_")

    repo_root = _resolve_repo_root()
    setup_repo_models_imports(repo_root)

    from canopy_height_modal_compare.data_pipeline import build_all_tiles

    return build_all_tiles, line_to_slug, repo_root


@app.cell
def _(mo):
    mo.md("""
    # Test-set canopy mask builder (GT + building corridor)

    This notebook duplicates the NDVI mask workflow but uses **building footprints**
    inside a selected **rail corridor** for stage 2 exclusion.

    - Stage 1: keep pixels where **GT >= threshold**
    - Stage 2: exclude pixels (or optionally whole tiles) that overlap buildings
      within the corridor geometry
    """)
    return


@app.cell
def _(mo):
    controls = mo.md(
        """
    | | |
    |-|-|
    | Embed/test year | {embed_year} |
    | GT resolution suffix | {gt_suffix} |
    | Variants for block discovery | {variants} |
    | Max tiles per block | {max_tiles_per_block} |
    | Seed | {seed} |
    | GT minimum height (m) | {gt_min_m} |
    | Railway line name | {line_name} |
    | Corridor buffer (m) | {corridor_buffer_m} |
    | Exclude whole tile if building overlap ratio >= this (% of stage-1 pixels; 0 = pixel-only) | {tile_exclusion_pct} |
    | Use cached building footprints if present | {use_cached_buildings} |
    | Fetch OSM buildings if cache missing (Overpass) | {fetch_if_missing} |
    | Save per-tile masks to NPZ | {save_npz} |
    """
    ).batch(
        embed_year=mo.ui.number(2018, 2030, value=2024, step=1, label="", full_width=True),
        gt_suffix=mo.ui.dropdown(options=["10m", "5m", "2_5m"], value="10m", label="", full_width=True),
        variants=mo.ui.text(value="ae_s1", label="", full_width=True),
        max_tiles_per_block=mo.ui.number(1, 500, value=100, step=1, label="", full_width=True),
        seed=mo.ui.number(0, 99999, value=0, step=1, label="", full_width=True),
        gt_min_m=mo.ui.number(0.0, 10.0, value=1.5, step=0.1, label="", full_width=True),
        line_name=mo.ui.text(value="Den Jyske Midtbane", label="", full_width=True),
        corridor_buffer_m=mo.ui.number(20, 300, value=100, step=5, label="", full_width=True),
        tile_exclusion_pct=mo.ui.number(0.0, 100.0, value=0.0, step=0.5, label="", full_width=True),
        use_cached_buildings=mo.ui.checkbox(value=True, label=""),
        fetch_if_missing=mo.ui.checkbox(value=False, label=""),
        save_npz=mo.ui.checkbox(value=False, label=""),
    )
    run_btn = mo.ui.run_button(label="Build mask", full_width=True)
    mo.vstack([controls, run_btn], gap=0.7, align="stretch")
    return controls, run_btn


@app.cell
def _(
    Polygon,
    Transformer,
    build_all_tiles,
    contains_xy,
    controls,
    json,
    line_to_slug,
    mo,
    np,
    pd,
    repo_root,
    run_btn,
    shape,
    transform,
    unary_union,
):
    mo.stop(not run_btn.value, mo.md("Press **Build mask**."))

    import requests

    embed_year = int(controls.value["embed_year"])
    gt_suffix = str(controls.value["gt_suffix"])
    variants = [v.strip() for v in str(controls.value["variants"]).split(",") if v.strip()]
    if not variants:
        variants = ["ae_s1"]
    max_tiles_per_block = int(controls.value["max_tiles_per_block"])
    seed = int(controls.value["seed"])
    gt_min_m = float(controls.value["gt_min_m"])
    line_name = str(controls.value["line_name"]).strip()
    corridor_buffer_m = float(controls.value["corridor_buffer_m"])
    tile_exclusion_pct = float(controls.value["tile_exclusion_pct"])
    use_cached_buildings = bool(controls.value["use_cached_buildings"])
    fetch_if_missing = bool(controls.value["fetch_if_missing"])
    save_npz = bool(controls.value["save_npz"])

    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)
    to_wgs84 = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)

    rail_geojson = repo_root / "app" / "hotosm_dnk_railways_lines_geojson" / "hotosm_dnk_railways_lines_geojson.geojson"
    mo.stop(not rail_geojson.is_file(), mo.md(f"Railway GeoJSON not found: `{rail_geojson}`"))
    rail_obj = json.loads(rail_geojson.read_text(encoding="utf-8"))
    rail_geoms_utm = []
    for feat in rail_obj.get("features", []):
        props = feat.get("properties", {}) or {}
        if line_name and props.get("name") != line_name:
            continue
        geom = feat.get("geometry")
        if not geom:
            continue
        g = shape(geom)
        if g.is_empty:
            continue
        rail_geoms_utm.append(transform(lambda x, y, z=None: to_utm.transform(x, y), g))
    mo.stop(len(rail_geoms_utm) == 0, mo.md(f"No rail geometries found for line `{line_name}`."))

    track_union = unary_union(rail_geoms_utm)
    corridor_polygon = track_union.buffer(corridor_buffer_m)

    slug = line_to_slug(line_name)
    cached_buildings = repo_root / "data" / "corridor" / slug / "building_footprints.geojson"
    building_polys_utm = []
    building_source = "none"

    if use_cached_buildings and cached_buildings.is_file():
        b_obj = json.loads(cached_buildings.read_text(encoding="utf-8"))
        for feat in b_obj.get("features", []):
            geom = feat.get("geometry")
            if not geom:
                continue
            g = shape(geom)
            if g.is_empty:
                continue
            if "4326" in str(b_obj.get("crs", {})):
                g = transform(lambda x, y, z=None: to_utm.transform(x, y), g)
            building_polys_utm.append(g)
        building_source = f"cached ({cached_buildings})"

    if len(building_polys_utm) == 0 and fetch_if_missing:
        minx, miny, maxx, maxy = corridor_polygon.bounds
        west, south = to_wgs84.transform(minx, miny)
        east, north = to_wgs84.transform(maxx, maxy)
        overpass_query = (
            "[out:json][timeout:120];"
            f"(way[\"building\"]({south},{west},{north},{east}););"
            "out geom;"
        )
        resp = requests.get(
            "https://overpass-api.de/api/interpreter",
            params={"data": overpass_query},
            timeout=180,
        )
        resp.raise_for_status()
        data = resp.json()
        for el in data.get("elements", []):
            coords = el.get("geometry", [])
            if len(coords) < 3:
                continue
            ring = [(float(p["lon"]), float(p["lat"])) for p in coords]
            if ring[0] != ring[-1]:
                ring.append(ring[0])
            poly_ll = Polygon(ring)
            if poly_ll.is_empty or (not poly_ll.is_valid):
                continue
            poly_utm = transform(lambda x, y, z=None: to_utm.transform(x, y), poly_ll)
            building_polys_utm.append(poly_utm)
        building_source = "overpass"

    mo.stop(len(building_polys_utm) == 0, mo.md(
        "No building footprints available. Enable fetch or provide cached `building_footprints.geojson`."
    ))

    building_union = unary_union(building_polys_utm)

    tiles, _ = build_all_tiles(
        s2_dir=str(repo_root / "data" / "s2_1km"),
        s1_dir=str(repo_root / "data" / "s1_1km"),
        gt_dir=str(repo_root / "data" / "gt_1km"),
        ae_dir=str(repo_root / "data" / "ae_embeddings_10px"),
        gt_suffix=gt_suffix,
        ae_bands=["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"],
        embed_year=embed_year,
        variants=variants,
        max_tiles_per_block=max_tiles_per_block,
        seed=seed,
        ae_unit_range=True,
        only_ae_year=embed_year,
    )
    tiles = sorted(tiles, key=lambda t: (str(t["block"]), int(t["tile_row"]), int(t["tile_col"])))
    mo.stop(len(tiles) == 0, mo.md("No test tiles found for this configuration."))

    def tile_center_utm32n(block_id: str, tile_row: int, tile_col: int) -> tuple[float, float]:
        n_block, e_block = map(int, block_id.split("_"))
        left = float(e_block * 10_000)
        top = float((n_block + 1) * 10_000)
        easting = left + float(tile_col) * 1000.0 + 500.0
        northing = top - float(tile_row) * 1000.0 - 500.0
        return easting, northing

    rows = []
    mask_dict = {}
    all_total = 0
    gt_total = 0
    keep_total = 0
    excluded_stage2_total = 0
    excluded_stage2_heights = []

    for tile in tiles:
        block = str(tile["block"])
        tr = int(tile["tile_row"])
        tc = int(tile["tile_col"])
        tile_id = f"{block}_{tr}_{tc}"

        gt = np.asarray(tile["gt"], dtype=np.float32)
        g = int(gt.shape[0])
        res = 1000.0 / float(g)
        e_center, n_center = tile_center_utm32n(block, tr, tc)
        lon_center, lat_center = to_wgs84.transform(e_center, n_center)

        n_block, e_block = map(int, block.split("_"))
        left = float(e_block * 10_000 + tc * 1000)
        top = float((n_block + 1) * 10_000 - tr * 1000)
        xs = left + (np.arange(g, dtype=np.float64) + 0.5) * res
        ys = top - (np.arange(g, dtype=np.float64) + 0.5) * res
        xx, yy = np.meshgrid(xs, ys)

        m_all = np.isfinite(gt) & (gt >= 0.0)
        m_height = m_all & (gt >= gt_min_m)
        m_corr = contains_xy(corridor_polygon, xx, yy)
        m_bld = contains_xy(building_union, xx, yy)
        m_excl_px = m_height & m_corr & m_bld
        excl_ratio = (100.0 * float(m_excl_px.sum()) / float(m_height.sum())) if m_height.any() else 0.0

        tile_excluded = bool(tile_exclusion_pct > 0.0 and excl_ratio >= tile_exclusion_pct)
        if tile_excluded:
            m_keep = np.zeros_like(m_height, dtype=bool)
            m_excl_final = m_height.copy()
        else:
            m_keep = m_height & (~m_excl_px)
            m_excl_final = m_excl_px

        n_all = int(m_all.sum())
        n_h = int(m_height.sum())
        n_keep = int(m_keep.sum())
        n_excl2 = int(m_excl_final.sum())

        all_total += n_all
        gt_total += n_h
        keep_total += n_keep
        excluded_stage2_total += n_excl2
        if n_excl2:
            excluded_stage2_heights.append(gt[m_excl_final])

        rows.append(
            {
                "tile_id": tile_id,
                "block": block,
                "tile_row": tr,
                "tile_col": tc,
                "tile_center_easting_m": float(e_center),
                "tile_center_northing_m": float(n_center),
                "tile_center_lat": float(lat_center),
                "tile_center_lon": float(lon_center),
                "n_valid_all": n_all,
                "n_after_gt_min": n_h,
                "n_after_gt_and_building_mask": n_keep,
                "n_excluded_stage2": n_excl2,
                "pct_after_gt_min": (100.0 * n_h / n_all) if n_all else 0.0,
                "pct_after_gt_and_building_mask": (100.0 * n_keep / n_all) if n_all else 0.0,
                "pct_excluded_stage2_within_gt_min": (100.0 * n_excl2 / n_h) if n_h else 0.0,
                "tile_excluded_by_rule": tile_excluded,
                "avg_gt_height_excluded_stage2_m": float(np.mean(gt[m_excl_final])) if n_excl2 else np.nan,
            }
        )
        mask_dict[tile_id] = m_keep.astype(np.uint8)

    stats_df = pd.DataFrame(rows).sort_values(["block", "tile_row", "tile_col"], ignore_index=True)
    stage1_excl = all_total - gt_total
    total_excl = all_total - keep_total
    avg_excl2_height_all = (
        float(np.mean(np.concatenate(excluded_stage2_heights))) if excluded_stage2_heights else np.nan
    )
    summary = {
        "line_name": line_name,
        "corridor_buffer_m": corridor_buffer_m,
        "building_source": building_source,
        "n_tiles": len(tiles),
        "n_pixels_valid_all": int(all_total),
        "n_pixels_after_gt_min": int(gt_total),
        "n_pixels_after_stage2": int(keep_total),
        "excluded_stage1_abs": int(stage1_excl),
        "excluded_stage2_abs": int(excluded_stage2_total),
        "excluded_total_abs": int(total_excl),
        "excluded_stage1_pct_of_all": (100.0 * stage1_excl / all_total) if all_total else 0.0,
        "excluded_stage2_pct_of_gtmin": (100.0 * excluded_stage2_total / gt_total) if gt_total else 0.0,
        "retained_pct_of_gtmin": (100.0 * keep_total / gt_total) if gt_total else 0.0,
        "avg_gt_height_excluded_stage2_m": avg_excl2_height_all,
    }

    export_path = None
    if save_npz:
        out_dir = repo_root / "models" / "analysis" / "artifacts"
        out_dir.mkdir(parents=True, exist_ok=True)
        export_path = out_dir / (
            f"testset_building_corridor_mask_{gt_suffix}_y{embed_year}_{line_to_slug(line_name)}_"
            f"gt{gt_min_m:.1f}_buf{int(corridor_buffer_m)}m.npz"
        )
        np.savez_compressed(export_path, **mask_dict)
        stats_df.to_csv(export_path.with_suffix(".csv"), index=False)
    return export_path, gt_min_m, stats_df, summary


@app.cell
def _(export_path, gt_min_m, mo, summary):
    srows = [
        "| Metric | Value |",
        "|---|---:|",
        f"| Line | {summary['line_name']} |",
        f"| Corridor buffer (m) | {summary['corridor_buffer_m']:.1f} |",
        f"| Building source | {summary['building_source']} |",
        f"| Tiles | {summary['n_tiles']:,} |",
        f"| Valid pixels (all) | {summary['n_pixels_valid_all']:,} |",
        f"| Pixels after GT >= {gt_min_m:.1f} m | {summary['n_pixels_after_gt_min']:,} |",
        f"| Pixels after stage 2 (building corridor) | {summary['n_pixels_after_stage2']:,} |",
        f"| Excluded stage 1 | {summary['excluded_stage1_abs']:,} ({summary['excluded_stage1_pct_of_all']:.2f}%) |",
        f"| Excluded stage 2 | {summary['excluded_stage2_abs']:,} ({summary['excluded_stage2_pct_of_gtmin']:.2f}% of stage-1 output) |",
        f"| Retained after stage 2 | {summary['retained_pct_of_gtmin']:.2f}% of stage-1 output |",
        f"| Mean GT height of all stage-2 excluded pixels (m) | {summary['avg_gt_height_excluded_stage2_m']:.3f} |",
    ]
    export_note = (
        f"\n\nSaved mask NPZ + CSV at `{export_path}`."
        if export_path is not None
        else "\n\nNPZ export disabled."
    )
    mo.md("## Mask build summary\n\n" + "\n".join(srows) + export_note)
    return


@app.cell
def _(mo, stats_df):
    worst = stats_df.sort_values("pct_excluded_stage2_within_gt_min", ascending=False).head(20)
    mo.vstack(
        [
            mo.md(
                "## Tile audit table\n\n"
                "Includes location (`tile_center_lat/lon`) and "
                "`avg_gt_height_excluded_stage2_m` per tile."
            ),
            mo.ui.table(worst),
        ],
        gap=0.35,
    )
    return


if __name__ == "__main__":
    app.run()
