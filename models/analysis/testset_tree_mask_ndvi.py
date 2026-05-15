# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "pandas",
#     "matplotlib",
# ]
# ///

"""Build NDVI-based tree mask on the temporal test split.

This notebook creates a two-stage evaluation mask:
1) keep pixels with GT >= 1.5 m
2) among those, keep pixels with NDVI >= threshold (tree-likely vegetation)

Goal: remove tall non-vegetation (e.g. roofs/infrastructure) before residual
analysis so metrics focus on canopy pixels.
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

    return mo, np, pd, plt


@app.cell
def _():
    import os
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

    repo_root = _resolve_repo_root()
    setup_repo_models_imports(repo_root)

    from canopy_height_modal_compare.data_pipeline import S2_KEEP_BANDS, build_all_tiles

    return S2_KEEP_BANDS, build_all_tiles, repo_root


@app.cell
def _(mo):
    mo.md("""
    # Test-set canopy mask builder (GT + NDVI)

    This notebook builds and audits a **tree-only test mask** in two stages:

    1. **Height filter**: keep pixels where **GT >= 1.5 m**
    2. **NDVI filter**: among those pixels, keep **NDVI >= threshold**

    Use this before residual diagnostics to reduce infrastructure contamination
    (e.g. houses above 1.5 m that are not canopy).
    """)
    return


@app.cell
def _(mo, pd):
    lit_df = pd.DataFrame(
        [
            {"Class": "Water", "NDVI_Min": -0.21, "NDVI_Max": 0.22},
            {"Class": "Settlement", "NDVI_Min": 0.02, "NDVI_Max": 0.18},
            {"Class": "Forest", "NDVI_Min": 0.33, "NDVI_Max": 0.55},
            {"Class": "Barren Land", "NDVI_Min": 0.07, "NDVI_Max": 0.36},
            {"Class": "Shrubs", "NDVI_Min": 0.14, "NDVI_Max": 0.31},
            {"Class": "Crop", "NDVI_Min": 0.36, "NDVI_Max": 0.65},
            # Kept as provided in your literature table image.
            {"Class": "Fallow Land", "NDVI_Min": 0.43, "NDVI_Max": 0.36},
        ]
    )

    lit_md_rows = [
        "| Class | NDVI min | NDVI max |",
        "|---|---:|---:|",
    ]
    for _, row in lit_df.iterrows():
        lit_md_rows.append(
            f"| {row['Class']} | {row['NDVI_Min']:.2f} | {row['NDVI_Max']:.2f} |"
        )

    lit_ui = mo.vstack(
        [
            mo.md(
                "## NDVI reference ranges (literature)\n\n"
                "Used to choose a first canopy threshold. A conservative tree-focused "
                "starting point is **NDVI >= 0.33** (forest lower bound)."
            ),
            mo.md("\n".join(lit_md_rows)),
            mo.md(
                "_Note:_ the provided `Fallow Land` row has min > max in the source table. "
                "It is shown unchanged for traceability."
            ),
        ],
        gap=0.35,
    )
    lit_ui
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
    | NDVI threshold (keep NDVI >= threshold) | {ndvi_threshold} |
    | Save per-tile masks to NPZ | {save_npz} |
    """
    ).batch(
        embed_year=mo.ui.number(
            start=2018,
            stop=2030,
            value=2024,
            step=1,
            label="",
            full_width=True,
        ),
        gt_suffix=mo.ui.dropdown(
            options=["10m", "5m", "2_5m"],
            value="10m",
            label="",
            full_width=True,
        ),
        variants=mo.ui.text(
            value="ae_s1",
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
        gt_min_m=mo.ui.number(
            start=0.0,
            stop=10.0,
            value=1.5,
            step=0.1,
            label="",
            full_width=True,
        ),
        ndvi_threshold=mo.ui.number(
            start=-0.2,
            stop=1.0,
            value=0.33,
            step=0.01,
            label="",
            full_width=True,
        ),
        save_npz=mo.ui.checkbox(value=False, label=""),
    )
    run_btn = mo.ui.run_button(label="Build mask", full_width=True)
    ui = mo.vstack([controls, run_btn], gap=0.7, align="stretch")
    ui
    return controls, run_btn


@app.cell
def _(
    S2_KEEP_BANDS,
    build_all_tiles,
    controls,
    mo,
    np,
    pd,
    repo_root,
    run_btn,
):
    mo.stop(not run_btn.value, mo.md("Press **Build mask**."))

    data_root = repo_root / "data"
    embed_year = int(controls.value["embed_year"])
    gt_suffix = str(controls.value["gt_suffix"])
    variants_raw = str(controls.value["variants"]).strip()
    variants = [v.strip() for v in variants_raw.split(",") if v.strip()]
    if not variants:
        variants = ["ae_s1"]
    max_tiles_per_block = int(controls.value["max_tiles_per_block"])
    seed = int(controls.value["seed"])
    gt_min_m = float(controls.value["gt_min_m"])
    ndvi_threshold = float(controls.value["ndvi_threshold"])
    save_npz = bool(controls.value["save_npz"])

    def tile_center_utm32n(block_id: str, tile_row: int, tile_col: int) -> tuple[float, float]:
        n_block, e_block = map(int, block_id.split("_"))
        left = float(e_block * 10_000)
        top = float((n_block + 1) * 10_000)
        easting = left + float(tile_col) * 1000.0 + 500.0
        northing = top - float(tile_row) * 1000.0 - 500.0
        return easting, northing

    latlon_available = False
    _to_wgs84 = None
    try:
        from pyproj import Transformer

        _to_wgs84 = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
        latlon_available = True
    except ImportError:
        _to_wgs84 = None

    tiles, _ = build_all_tiles(
        s2_dir=str(data_root / "s2_1km"),
        s1_dir=str(data_root / "s1_1km"),
        gt_dir=str(data_root / "gt_1km"),
        ae_dir=str(data_root / "ae_embeddings_10px"),
        gt_suffix=gt_suffix,
        ae_bands=["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"],
        embed_year=embed_year,
        variants=variants,
        max_tiles_per_block=max_tiles_per_block,
        seed=seed,
        ae_unit_range=True,
        only_ae_year=embed_year,
    )

    tiles = sorted(
        tiles,
        key=lambda t: (str(t["block"]), int(t["tile_row"]), int(t["tile_col"])),
    )
    mo.stop(len(tiles) == 0, mo.md("No test tiles found for this configuration."))

    red_idx_mask = S2_KEEP_BANDS.index("red")
    nir_idx_mask = S2_KEEP_BANDS.index("nir")
    eps_mask = np.float32(1e-6)

    tile_rows = []
    mask_dict = {}
    ndvi_all = []
    ndvi_hgt = []
    keep_total = 0
    gt_total = 0
    all_total = 0

    for tile in tiles:
        block = str(tile["block"])
        tile_row = int(tile["tile_row"])
        tile_col = int(tile["tile_col"])
        tile_id = f"{block}_{tile_row}_{tile_col}"
        tile_easting_m, tile_northing_m = tile_center_utm32n(block, tile_row, tile_col)
        tile_lon = np.nan
        tile_lat = np.nan
        if _to_wgs84 is not None:
            tile_lon_val, tile_lat_val = _to_wgs84.transform(tile_easting_m, tile_northing_m)
            tile_lon = float(tile_lon_val)
            tile_lat = float(tile_lat_val)

        s2_tile = np.asarray(tile["s2"], dtype=np.float32)
        gt_tile = np.asarray(tile["gt"], dtype=np.float32)

        red_tile = s2_tile[red_idx_mask]
        nir_tile = s2_tile[nir_idx_mask]
        ndvi_tile = (nir_tile - red_tile) / np.maximum(nir_tile + red_tile, eps_mask)

        m_all_tile = np.isfinite(gt_tile) & np.isfinite(ndvi_tile) & (gt_tile >= 0.0)
        m_height_tile = m_all_tile & (gt_tile >= gt_min_m)
        m_ndvi_tile = m_all_tile & (ndvi_tile >= ndvi_threshold)
        m_keep_tile = m_height_tile & m_ndvi_tile
        m_excluded_stage2_tile = m_height_tile & (~m_ndvi_tile)

        n_all = int(m_all_tile.sum())
        n_height = int(m_height_tile.sum())
        n_keep = int(m_keep_tile.sum())
        n_excluded_stage2 = int(m_excluded_stage2_tile.sum())

        all_total += n_all
        gt_total += n_height
        keep_total += n_keep

        if np.any(m_all_tile):
            ndvi_all.append(ndvi_tile[m_all_tile])
        if np.any(m_height_tile):
            ndvi_hgt.append(ndvi_tile[m_height_tile])

        tile_rows.append(
            {
                "tile_id": tile_id,
                "block": block,
                "tile_row": tile_row,
                "tile_col": tile_col,
                "tile_center_easting_m": tile_easting_m,
                "tile_center_northing_m": tile_northing_m,
                "tile_center_lon": tile_lon,
                "tile_center_lat": tile_lat,
                "n_valid_all": n_all,
                "n_after_gt_min": n_height,
                "n_after_gt_and_ndvi": n_keep,
                "n_excluded_stage2": n_excluded_stage2,
                "pct_after_gt_min": (100.0 * n_height / n_all) if n_all else 0.0,
                "pct_after_gt_and_ndvi": (100.0 * n_keep / n_all) if n_all else 0.0,
                "pct_ndvi_within_gt_min": (100.0 * n_keep / n_height) if n_height else 0.0,
                "pct_excluded_stage2_within_gt_min": (
                    100.0 * n_excluded_stage2 / n_height
                ) if n_height else 0.0,
                "ndvi_mean_all": float(np.mean(ndvi_tile[m_all_tile])) if n_all else np.nan,
                "ndvi_mean_gt_min": float(np.mean(ndvi_tile[m_height_tile])) if n_height else np.nan,
                "avg_gt_height_excluded_stage2_m": (
                    float(np.mean(gt_tile[m_excluded_stage2_tile]))
                    if n_excluded_stage2
                    else np.nan
                ),
            }
        )
        mask_dict[tile_id] = m_keep_tile.astype(np.uint8)

    stats_df = pd.DataFrame(tile_rows).sort_values(
        ["block", "tile_row", "tile_col"], ignore_index=True
    )

    excluded_stage1 = all_total - gt_total
    excluded_stage2 = gt_total - keep_total
    excluded_total = all_total - keep_total

    summary = {
        "n_tiles": len(tiles),
        "n_pixels_valid_all": int(all_total),
        "n_pixels_after_gt_min": int(gt_total),
        "n_pixels_after_gt_and_ndvi": int(keep_total),
        "excluded_stage1_abs": int(excluded_stage1),
        "excluded_stage2_abs": int(excluded_stage2),
        "excluded_total_abs": int(excluded_total),
        "excluded_stage1_pct_of_all": (100.0 * excluded_stage1 / all_total) if all_total else 0.0,
        "excluded_stage2_pct_of_gtmin": (100.0 * excluded_stage2 / gt_total) if gt_total else 0.0,
        "excluded_total_pct_of_all": (100.0 * excluded_total / all_total) if all_total else 0.0,
        "retained_pct_of_all": (100.0 * keep_total / all_total) if all_total else 0.0,
        "retained_pct_of_gtmin": (100.0 * keep_total / gt_total) if gt_total else 0.0,
        "latlon_available": latlon_available,
    }

    export_path = None
    if save_npz:
        out_dir = repo_root / "models" / "analysis" / "artifacts"
        out_dir.mkdir(parents=True, exist_ok=True)
        export_path = out_dir / (
            f"testset_tree_mask_{gt_suffix}_y{embed_year}_"
            f"gt{gt_min_m:.1f}_ndvi{ndvi_threshold:.2f}.npz"
        )
        np.savez_compressed(export_path, **mask_dict)
        stats_csv = export_path.with_suffix(".csv")
        stats_df.to_csv(stats_csv, index=False)

    ndvi_all_concat = np.concatenate(ndvi_all) if ndvi_all else np.array([], dtype=np.float32)
    ndvi_hgt_concat = np.concatenate(ndvi_hgt) if ndvi_hgt else np.array([], dtype=np.float32)
    return (
        export_path,
        gt_min_m,
        ndvi_all_concat,
        ndvi_hgt_concat,
        ndvi_threshold,
        stats_df,
        summary,
        tiles,
    )


@app.cell
def _(export_path, gt_min_m, mo, ndvi_threshold, summary):
    summary_rows = [
        "| Metric | Value |",
        "|---|---:|",
        f"| Tiles | {summary['n_tiles']:,} |",
        f"| Valid pixels (all) | {summary['n_pixels_valid_all']:,} |",
        f"| Pixels after GT >= {gt_min_m:.1f} m | {summary['n_pixels_after_gt_min']:,} |",
        f"| Pixels after GT + NDVI | {summary['n_pixels_after_gt_and_ndvi']:,} |",
        f"| Excluded by stage 1 (height) | {summary['excluded_stage1_abs']:,} ({summary['excluded_stage1_pct_of_all']:.2f}%) |",
        f"| Excluded by stage 2 (NDVI within height subset) | {summary['excluded_stage2_abs']:,} ({summary['excluded_stage2_pct_of_gtmin']:.2f}% of stage-1 output) |",
        f"| Total excluded (both stages) | {summary['excluded_total_abs']:,} ({summary['excluded_total_pct_of_all']:.2f}%) |",
        f"| Retained canopy pixels | {summary['n_pixels_after_gt_and_ndvi']:,} ({summary['retained_pct_of_all']:.2f}% of all; {summary['retained_pct_of_gtmin']:.2f}% of stage-1 output) |",
    ]

    extra = (
        f"\n\nSaved mask NPZ to `{export_path}` and tile stats CSV next to it."
        if export_path is not None
        else "\n\nNPZ export disabled (toggle **Save per-tile masks to NPZ** to enable)."
    )
    latlon_note = (
        "\n\nLat/lon tile centers computed in EPSG:25832 -> WGS84."
        if bool(summary.get("latlon_available"))
        else "\n\n`pyproj` not installed: tile center lat/lon columns are NaN (UTM centers are still provided)."
    )

    mo.md(
        "## Mask build summary\n\n"
        f"Thresholds: **GT >= {gt_min_m:.1f} m**, **NDVI >= {ndvi_threshold:.2f}**."
        + extra
        + latlon_note
        + "\n\n"
        + "\n".join(summary_rows)
    )
    return


@app.cell
def _(mo, ndvi_all_concat, ndvi_hgt_concat, ndvi_threshold, plt):
    fig_ndvi, ax_ndvi = plt.subplots(1, 1, figsize=(10, 4.5))
    if ndvi_all_concat.size > 0:
        ax_ndvi.hist(
            ndvi_all_concat,
            bins=120,
            alpha=0.35,
            density=True,
            label="NDVI (all valid pixels)",
        )
    if ndvi_hgt_concat.size > 0:
        ax_ndvi.hist(
            ndvi_hgt_concat,
            bins=120,
            alpha=0.45,
            density=True,
            label="NDVI (GT >= threshold subset)",
        )
    ax_ndvi.axvline(ndvi_threshold, color="crimson", linestyle="--", linewidth=1.8, label="NDVI threshold")
    ax_ndvi.set_xlabel("NDVI")
    ax_ndvi.set_ylabel("Density")
    ax_ndvi.set_title("NDVI distribution before and after GT-height pre-filter")
    ax_ndvi.grid(True, alpha=0.25)
    ax_ndvi.legend(loc="upper left")
    fig_ndvi.tight_layout()
    mo.vstack(
        [
            mo.md("## NDVI distribution check"),
            fig_ndvi,
        ],
        gap=0.35,
    )
    return


@app.cell
def _(gt_min_m, mo, ndvi_threshold, stats_df):
    top_excl = stats_df.sort_values(
        "pct_ndvi_within_gt_min", ascending=True
    ).head(15)
    mo.vstack(
        [
            mo.md(
                "## Tile-level audit table\n\n"
                f"Shows first 15 tiles with the **lowest** NDVI retention inside "
                f"the GT >= {gt_min_m:.1f} m subset (potential infrastructure-heavy tiles). "
                f"Current NDVI cutoff: **{ndvi_threshold:.2f}**.\n\n"
                "Includes tile-center coordinates (`tile_center_lat`, `tile_center_lon`) and "
                "`avg_gt_height_excluded_stage2_m` = mean GT of pixels removed by stage 2 "
                "(GT pass + NDVI fail)."
            ),
            mo.ui.table(top_excl),
        ],
        gap=0.35,
    )
    return


@app.cell
def _(gt_min_m, mo, ndvi_threshold, np, plt, tiles):
    red_idx_vis = 2
    nir_idx_vis = 6
    eps_vis = np.float32(1e-6)

    sample_tile = tiles[0]
    s2_vis = np.asarray(sample_tile["s2"], dtype=np.float32)
    gt_vis = np.asarray(sample_tile["gt"], dtype=np.float32)
    ndvi_vis = (s2_vis[nir_idx_vis] - s2_vis[red_idx_vis]) / np.maximum(
        s2_vis[nir_idx_vis] + s2_vis[red_idx_vis], eps_vis
    )
    m_height_vis = gt_vis >= gt_min_m
    m_keep_vis = m_height_vis & (ndvi_vis >= ndvi_threshold)

    fig_tile, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    axes[0].imshow(m_height_vis, cmap="gray")
    axes[0].set_title(f"Stage 1: GT >= {gt_min_m:.1f} m")
    axes[1].imshow(ndvi_vis, cmap="viridis", vmin=-0.2, vmax=0.9)
    axes[1].set_title("NDVI")
    axes[2].imshow(m_keep_vis, cmap="gray")
    axes[2].set_title(f"Stage 2 keep: NDVI >= {ndvi_threshold:.2f}")
    for ax_tile in axes:
        ax_tile.set_xticks([])
        ax_tile.set_yticks([])
    fig_tile.tight_layout()

    tile_name = f"{sample_tile['block']}_{sample_tile['tile_row']}_{sample_tile['tile_col']}"
    mo.vstack(
        [
            mo.md(f"## Single-tile visual sanity check (`{tile_name}`)"),
            fig_tile,
        ],
        gap=0.35,
    )
    return


if __name__ == "__main__":
    app.run()
