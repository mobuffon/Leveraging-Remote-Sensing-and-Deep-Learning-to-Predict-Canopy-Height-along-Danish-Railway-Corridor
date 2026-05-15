# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "pandas",
#     "matplotlib",
#     "requests",
# ]
# ///

"""QA notebook: manually validate excluded pixels on orthophoto tiles."""

import marimo

__generated_with = "0.22.0"
app = marimo.App(width="full")


@app.cell
def _():
    import io
    import os
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import requests
    from pyproj import Transformer

    return Path, Transformer, mo, np, os, pd, plt, sys


@app.cell
def _(Path, os, sys):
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

    from canopy_height_modal_compare.data_pipeline import S2_KEEP_BANDS, build_all_tiles

    return S2_KEEP_BANDS, build_all_tiles, repo_root


@app.cell
def _(mo):
    mo.md("""
    # Exclusion QA on Orthophoto

    Manual QA notebook for building/infrastructure exclusion masks.

    - Loads precomputed per-resolution masks from `models/analysis/artifacts/`
    - Samples tiles (`top excluded` or `random`)
    - Renders orthophoto background (Dataforsyningen token) or S2 RGB fallback
    - Overlays excluded/kept masks for quick manual review
    """)
    return


@app.cell
def _(mo):
    controls = mo.md(
        """
    | | |
    |-|-|
    | GT resolution | {gt_suffix} |
    | Sampling mode | {sample_mode} |
    | Number of tiles to review | {n_tiles} |
    | Random seed | {seed} |
    | Orthophoto tile size (px) | {img_px} |
    | Show only tiles with excluded pixels | {only_excluded} |
    """
    ).batch(
        gt_suffix=mo.ui.dropdown(options=["10m", "5m", "2_5m"], value="10m", label="", full_width=True),
        sample_mode=mo.ui.dropdown(
            options=["top_excluded", "random"],
            value="top_excluded",
            label="",
            full_width=True,
        ),
        n_tiles=mo.ui.number(start=1, stop=50, value=12, step=1, label="", full_width=True),
        seed=mo.ui.number(start=0, stop=99999, value=42, step=1, label="", full_width=True),
        img_px=mo.ui.number(start=256, stop=2048, value=640, step=64, label="", full_width=True),
        only_excluded=mo.ui.checkbox(value=True, label=""),
    )
    run_btn = mo.ui.run_button(label="Build QA sample", full_width=True)
    mo.vstack([controls, run_btn], gap=0.7, align="stretch")
    return controls, run_btn


@app.cell
def _(
    S2_KEEP_BANDS,
    Transformer,
    build_all_tiles,
    controls,
    mo,
    np,
    pd,
    plt,
    repo_root,
    run_btn,
):
    mo.stop(not run_btn.value, mo.md("Press **Build QA sample**."))

    gt_suffix = str(controls.value["gt_suffix"])
    sample_mode = str(controls.value["sample_mode"])
    n_tiles = int(controls.value["n_tiles"])
    seed = int(controls.value["seed"])
    img_px = int(controls.value["img_px"])
    only_excluded = bool(controls.value["only_excluded"])

    artifacts_dir = repo_root / "models" / "analysis" / "artifacts"
    csv_path = artifacts_dir / f"testset_building_mask_{gt_suffix}_y2024_gt1.5.csv"
    npz_path = artifacts_dir / f"testset_building_mask_{gt_suffix}_y2024_gt1.5.npz"
    mo.stop(not csv_path.is_file(), mo.md(f"Missing CSV: `{csv_path}`"))
    mo.stop(not npz_path.is_file(), mo.md(f"Missing NPZ: `{npz_path}`"))

    stats_df = pd.read_csv(csv_path)
    z = np.load(npz_path)
    mask_keep_map = {k: np.asarray(z[k], dtype=bool) for k in z.files}

    if only_excluded:
        stats_df = stats_df[stats_df["n_excluded_stage2"] > 0].copy()
    mo.stop(stats_df.empty, mo.md("No candidate tiles after filtering."))

    if sample_mode == "top_excluded":
        sample_df = stats_df.sort_values(
            ["n_excluded_stage2", "pct_excluded_stage2_within_gt_min"],
            ascending=[False, False],
        ).head(n_tiles)
    else:
        sample_df = stats_df.sample(n=min(n_tiles, len(stats_df)), random_state=seed)
    sample_df = sample_df.reset_index(drop=True)

    # Build tile lookup for the selected resolution.
    all_tiles, _ = build_all_tiles(
        s2_dir=str(repo_root / "data" / "s2_1km"),
        s1_dir=str(repo_root / "data" / "s1_1km"),
        gt_dir=str(repo_root / "data" / "gt_1km"),
        ae_dir=str(repo_root / "data" / "ae_embeddings_10px"),
        gt_suffix=gt_suffix,
        ae_bands=["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"],
        embed_year=2024,
        variants=["ae_s1"],
        max_tiles_per_block=100,
        seed=0,
        ae_unit_range=True,
        only_ae_year=2024,
    )
    tile_lookup = {
        f"{str(t['block'])}_{int(t['tile_row'])}_{int(t['tile_col'])}": t for t in all_tiles
    }

    to_wgs84 = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)

    def _tile_bbox_utm(tile_id: str) -> tuple[float, float, float, float]:
        block, r_s, c_s = tile_id.rsplit("_", 2)
        tr = int(r_s)
        tc = int(c_s)
        n_block, e_block = map(int, block.split("_"))
        left = float(e_block * 10_000 + tc * 1000)
        top = float((n_block + 1) * 10_000 - tr * 1000)
        right = left + 1000.0
        bottom = top - 1000.0
        return left, bottom, right, top

    red_idx = S2_KEEP_BANDS.index("red")
    green_idx = S2_KEEP_BANDS.index("green")
    blue_idx = S2_KEEP_BANDS.index("blue")

    figs = []
    qa_rows = []
    for _, row in sample_df.iterrows():
        tile_id = str(row["tile_id"])
        tile = tile_lookup.get(tile_id)
        if tile is None:
            continue

        gt = np.asarray(tile["gt"], dtype=np.float32)
        keep = mask_keep_map.get(tile_id)
        if keep is None or keep.shape != gt.shape:
            keep = np.zeros_like(gt, dtype=bool)
        stage1 = np.isfinite(gt) & (gt >= 1.5)
        excluded = stage1 & (~keep)
        stage1_only = stage1 & (~excluded)

        bg_source = "s2_rgb_enhanced"
        s2 = np.asarray(tile["s2"], dtype=np.float32)
        rgb = np.stack([s2[red_idx], s2[green_idx], s2[blue_idx]], axis=-1)
        # Aggressive stretch for QA readability:
        # 1-99 percentile clipping, channel-wise normalize, then strong gamma lift.
        for ch in range(3):
            band = rgb[..., ch]
            lo = float(np.percentile(band, 1.0))
            hi = float(np.percentile(band, 99.0))
            if hi > lo:
                band = (band - lo) / (hi - lo)
            rgb[..., ch] = np.clip(band, 0.0, 1.0)
        rgb = np.clip(rgb, 0.0, 1.0) ** 0.55
        bg = rgb

        fig, ax = plt.subplots(1, 3, figsize=(14, 4.6))
        ax[0].imshow(bg)
        ax[0].set_title(f"{tile_id}\nbackground: {bg_source}")
        ax[1].imshow(bg)
        ax[1].imshow(stage1_only, cmap="Blues", alpha=0.55, interpolation="nearest")
        ax[1].imshow(excluded, cmap="Reds", alpha=0.65, interpolation="nearest")
        ax[1].set_title("Stage1-only (blue) + Excluded (red)")
        ax[2].imshow(bg)
        ax[2].imshow(keep, cmap="Greens", alpha=0.50, interpolation="nearest")
        ax[2].set_title("Final keep mask (green)")
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
        fig.tight_layout()
        figs.append((tile_id, fig))

        minx, miny, maxx, maxy = _tile_bbox_utm(tile_id)
        cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
        lon, lat = to_wgs84.transform(cx, cy)
        qa_rows.append(
            {
                "tile_id": tile_id,
                "gt_suffix": gt_suffix,
                "background_source": bg_source,
                "n_stage1": int(stage1.sum()),
                "n_excluded": int(excluded.sum()),
                "excluded_pct_stage1": (100.0 * excluded.sum() / max(1, stage1.sum())),
                "center_lat": float(lat),
                "center_lon": float(lon),
                "qa_label": "",
                "qa_notes": "",
            }
        )

    qa_df = pd.DataFrame(qa_rows)
    summary = {
        "gt_suffix": gt_suffix,
        "sample_mode": sample_mode,
        "requested_n_tiles": n_tiles,
        "selected_n_tiles": int(len(qa_df)),
        "imagery_mode": "s2_only_enhanced",
        "csv_path": str(csv_path),
        "npz_path": str(npz_path),
    }
    return figs, qa_df, summary


@app.cell
def _(mo, summary):
    summary_ui = mo.md(
        "## QA sample summary\n\n"
        f"- Resolution: **{summary['gt_suffix']}**\n"
        f"- Mode: **{summary['sample_mode']}**\n"
        f"- Selected tiles: **{summary['selected_n_tiles']}** / requested {summary['requested_n_tiles']}\n"
        f"- Imagery mode: **{summary['imagery_mode']}**\n"
        f"- CSV source: `{summary['csv_path']}`\n"
        f"- NPZ source: `{summary['npz_path']}`"
    )
    summary_ui
    return


@app.cell
def _(mo, qa_df):
    qa_table_ui = mo.vstack(
        [
            mo.md("## QA table (editable after export)"),
            mo.ui.table(qa_df),
            mo.download(
                qa_df.to_csv(index=False).encode("utf-8"),
                filename="qa_excluded_tiles_sample.csv",
                label="Download QA sample CSV",
            ),
        ],
        gap=0.35,
    )
    qa_table_ui
    return


@app.cell
def _(figs, mo):
    if not figs:
        figs_ui = mo.md("## Tile visual QA\n\n_No figures generated for this selection._")
    else:
        fig_sections = [mo.md("## Tile visual QA")]
        for qa_tile_id, qa_fig in figs:
            fig_sections.append(mo.vstack([mo.md(f"### `{qa_tile_id}`"), qa_fig], gap=0.25))
        figs_ui = mo.vstack(fig_sections, gap=0.6)
    figs_ui
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
