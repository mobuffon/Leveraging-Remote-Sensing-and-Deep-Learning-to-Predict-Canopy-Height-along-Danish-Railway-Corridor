#!/usr/bin/env python3
"""GT vs exported prediction: per-tile panels, canopy-height bins × error stats, block heatmaps.

Pairs each ``GT_1km_<block>_<suffix>.parquet`` in ``--pred-dir`` with the same-named file under
``--gt-dir``. Writes one output folder per prediction file plus a run-level summary CSV.

Examples::

    conda run -n canopy-height python scripts/visualize_gt_pred_errors.py \\
        --pred-dir "predictions/gt_predicted/swin_multimodal_ae_s1_10m_20260416_212959" \\
        --gt-dir "predictions/data/gt_1km"

    conda run -n canopy-height python scripts/visualize_gt_pred_errors.py \\
        --pred-dir "predictions/gt_predicted/v2_light_ae_s1_2_5m" \\
        --gt-dir "predictions/data/gt_1km" --no-triple-panels --worst-tiles-top 80

    Vegetation + no-building evaluation (writes under ``_viz_gt_pred_errors_gt_ge_*__exclude_buildings/`` when unset ``--out-dir``)::

    conda run -n canopy-height python scripts/visualize_gt_pred_errors.py \\
        --pred-dir "predictions/gt_predicted/swin_multimodal_ae_s1_10m_20260416_212959" \\
        --gt-dir "predictions/data/gt_1km" --gt-min-m 1.5 --exclude-buildings --worst-tiles-top 40
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
_RX_GT_SRC = re.compile(r"^GT_1km_(?:10m|5m|2_5m)_(\d+)_(\d+)_(\d+)_(\d+)")
_RX_FILE = re.compile(r"^GT_1km_(\d+_\d+)_(10m|5m|2_5m)\.parquet$")


def src_to_offsets(source_file: str, block_id: str) -> tuple[int, int]:
    """Same 10×10 tile indices as ``run_swin_mm_predictions_export._src_to_offsets``."""
    n_b, e_b = (int(x) for x in block_id.split("_"))
    s = str(source_file)
    m = _RX_GT_SRC.match(s)
    if m:
        n, e, nt, et = (int(x) for x in m.groups())
    else:
        parts = s.split("_")
        if len(parts) != 4:
            raise ValueError(f"Unexpected GT source_file: {source_file}")
        n, e, nt, et = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    if (n, e) != (n_b, e_b):
        raise ValueError(f"Block mismatch in source_file {source_file} vs block {block_id}")
    return int((n_b * 10 + 9) - nt), int(et - e_b * 10)


def parse_pred_filename(fname: str) -> tuple[str, str] | None:
    m = _RX_FILE.match(fname)
    if not m:
        return None
    return m.group(1), m.group(2)


def tile_center_easting_northing(block_id: str, ti: int, tj: int) -> tuple[float, float]:
    """Tile center (easting E, northing N) in EPSG:25832 — DHM 1 km tiling."""
    n_block, e_block = (int(x) for x in block_id.split("_"))
    left = float(e_block * 10_000 + tj * 1000)
    top = float((n_block + 1) * 10_000 - ti * 1000)
    east_c = left + 500.0
    north_c = top - 500.0
    return east_c, north_c


_TR25832_TO_4326 = None


def tile_lon_lat_from_en(east_c: float, north_c: float) -> tuple[float, float]:
    global _TR25832_TO_4326
    from pyproj import Transformer

    if _TR25832_TO_4326 is None:
        _TR25832_TO_4326 = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    lon, lat = _TR25832_TO_4326.transform(east_c, north_c)
    return float(lon), float(lat)


def tile_center_lon_lat(block_id: str, ti: int, tj: int) -> tuple[float, float]:
    """WGS84 lon/lat at the center of tile ``(ti, tj)`` within ``block_id``."""
    east_c, north_c = tile_center_easting_northing(block_id, ti, tj)
    return tile_lon_lat_from_en(east_c, north_c)


def append_tile_rank_rows(
    rows_out: list[dict],
    heat: np.ndarray,
    block_id: str,
    parquet_name: str,
    value_key: str,
) -> None:
    """Flatten one heatmap into rows with lon/lat for CSV ranking."""
    for ti in range(10):
        for tj in range(10):
            v = heat[ti, tj]
            if not np.isfinite(v):
                continue
            east_c, north_c = tile_center_easting_northing(block_id, ti, tj)
            lon, lat = tile_lon_lat_from_en(east_c, north_c)
            rows_out.append(
                {
                    "block_id": block_id,
                    "tile_row": ti,
                    "tile_col": tj,
                    "tile_source_file": f"{block_id}_{ti}_{tj}",
                    "parquet_file": parquet_name,
                    value_key: float(v),
                    "easting_epsg25832_m": east_c,
                    "northing_epsg25832_m": north_c,
                    "longitude_wgs84_deg": lon,
                    "latitude_wgs84_deg": lat,
                    "osm_zoom14_url": f"https://www.openstreetmap.org/#map=14/{lat:.6f}/{lon:.6f}",
                }
            )


def edges_to_labels(edges: list[float]) -> list[str]:
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if np.isinf(b):
            out.append(f"≥{a:g}")
        else:
            out.append(f"{a:g}-{b:g}")
    return out


def gt_height_bins(gt_m: np.ndarray, edges: list[float]) -> np.ndarray:
    x = np.asarray(gt_m, dtype=np.float64)
    return pd.cut(x, bins=edges, labels=False, right=False, include_lowest=True)


def compute_bin_stats(
    gt_m: np.ndarray,
    err_m: np.ndarray,
    edges: list[float],
) -> pd.DataFrame:
    """Per-bin canopy (GT) height stats."""
    gid = gt_height_bins(gt_m, edges)
    labels = edges_to_labels(edges)
    rows = []
    for i in range(len(edges) - 1):
        mask = gid == i
        n = int(np.sum(mask))
        if n == 0:
            rows.append(
                {
                    "bin_index": i,
                    "bin_label_gt_m": labels[i],
                    "n_pixels": 0,
                    "mae_m": np.nan,
                    "mean_error_m": np.nan,
                    "rmse_m": np.nan,
                }
            )
            continue
        e = err_m.astype(np.float64)[mask]
        rows.append(
            {
                "bin_index": i,
                "bin_label_gt_m": labels[i],
                "n_pixels": n,
                "mae_m": float(np.mean(np.abs(e))),
                "mean_error_m": float(np.mean(e)),
                "rmse_m": float(np.sqrt(np.mean(e**2))),
            }
        )
    return pd.DataFrame(rows)


def load_building_mask_npz(npz_path: Path) -> dict[str, np.ndarray]:
    """Keys are tile ids ``block_tr_tc``; values uint8 arrays (nonzero = building)."""
    z = np.load(npz_path)
    return {str(k): np.asarray(z[k], dtype=np.uint8) for k in z.files}


def attach_eval_mask_columns(
    merged: pd.DataFrame,
    block_id: str,
    *,
    mask_dict: dict[str, np.ndarray] | None,
    gt_min_m: float | None,
    exclude_buildings: bool,
) -> pd.DataFrame:
    """Sets ``eval_mask`` and plot columns ``gt_plot``, ``pred_plot``, ``abs_err_plot`` (NaN outside mask)."""
    gt = merged["gt_m"].to_numpy(dtype=np.float64)
    pr = merged["pred_m"].to_numpy(dtype=np.float64)
    ae = merged["abs_err_m"].to_numpy(dtype=np.float64)
    n = len(merged)
    keys_arr = np.array(
        [src_to_offsets(sf, block_id) for sf in merged["source_file"].astype(str)],
        dtype=np.int32,
    )
    ri = merged["row_index"].to_numpy(dtype=np.int32)
    ci = merged["col_index"].to_numpy(dtype=np.int32)

    veg = np.isfinite(gt) & np.isfinite(pr)
    if gt_min_m is not None:
        veg &= gt >= float(gt_min_m)

    if exclude_buildings:
        if mask_dict is None:
            raise ValueError("exclude_buildings=True requires mask_dict")
        is_bld = np.zeros(n, dtype=bool)
        for i in range(n):
            tr, tc = int(keys_arr[i, 0]), int(keys_arr[i, 1])
            tid = f"{block_id}_{tr}_{tc}"
            bm = mask_dict.get(tid)
            if bm is None:
                continue
            if ri[i] >= bm.shape[0] or ci[i] >= bm.shape[1]:
                continue
            if bm[ri[i], ci[i]] != 0:
                is_bld[i] = True
        veg &= ~is_bld

    out = merged.copy()
    ev = veg
    out["eval_mask"] = ev
    out["gt_plot"] = np.where(ev, gt, np.nan).astype(np.float64)
    out["pred_plot"] = np.where(ev, pr, np.nan).astype(np.float64)
    out["abs_err_plot"] = np.where(ev, ae, np.nan).astype(np.float64)
    return out


def fill_heatmaps(
    merged: pd.DataFrame,
    block_id: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean |err|, max |err|, count per tile in local 10×10 grid."""
    heat_mae = np.full((10, 10), np.nan, dtype=np.float64)
    heat_max = np.full((10, 10), np.nan, dtype=np.float64)
    heat_cnt = np.zeros((10, 10), dtype=np.int32)
    for sf, sub in merged.groupby("source_file", sort=True):
        bi, bj = src_to_offsets(str(sf), block_id)
        if not (0 <= bi < 10 and 0 <= bj < 10):
            continue
        ae = sub["abs_err_m"].to_numpy(dtype=np.float64)
        if ae.size == 0:
            heat_mae[bi, bj] = np.nan
            heat_max[bi, bj] = np.nan
            heat_cnt[bi, bj] = 0
            continue
        heat_mae[bi, bj] = float(np.nanmean(ae))
        heat_max[bi, bj] = float(np.nanmax(ae))
        heat_cnt[bi, bj] = int(len(sub))
    return heat_mae, heat_max, heat_cnt


def plot_heatmap(
    arr: np.ndarray,
    title: str,
    cbar_label: str,
    out_path: Path,
    *,
    cmap: str = "magma",
) -> None:
    masked = np.ma.masked_where(~np.isfinite(arr), arr)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    cmap_ob = matplotlib.colormaps[cmap].copy()
    cmap_ob.set_bad(color=(0.75, 0.75, 0.82, 1.0))
    im = ax.imshow(masked, origin="upper", cmap=cmap_ob, interpolation="nearest")
    ax.set_xticks(np.arange(10))
    ax.set_yticks(np.arange(10))
    ax.set_xlabel("east tile index (0–9)")
    ax.set_ylabel("north tile index (0–9)")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label=cbar_label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)



def raster_triple(
    sub: pd.DataFrame,
    value_gt: str,
    value_pred: str,
    value_ae: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = int(sub["row_index"].max()) + 1
    w = int(sub["col_index"].max()) + 1
    gt_a = np.full((h, w), np.nan, dtype=np.float32)
    pr_a = np.full((h, w), np.nan, dtype=np.float32)
    ae_a = np.full((h, w), np.nan, dtype=np.float32)
    ri = sub["row_index"].to_numpy(dtype=np.int32)
    ci = sub["col_index"].to_numpy(dtype=np.int32)
    gt_a[ri, ci] = sub[value_gt].to_numpy(dtype=np.float32)
    pr_a[ri, ci] = sub[value_pred].to_numpy(dtype=np.float32)
    ae_a[ri, ci] = sub[value_ae].to_numpy(dtype=np.float32)
    return gt_a, pr_a, ae_a


def save_tile_triple_figure(
    sub: pd.DataFrame,
    out_png: Path,
    *,
    vmin_max_height: tuple[float, float] | None,
    extra_title: str | None = None,
    triple_cols: tuple[str, str, str] = ("gt_m", "pred_m", "abs_err_m"),
) -> None:
    gt_a, pr_a, ae_a = raster_triple(sub, triple_cols[0], triple_cols[1], triple_cols[2])
    smax = vmin_max_height
    if smax is None:
        pair = np.asarray([gt_a, pr_a], dtype=np.float64)
        vmax = float(np.nanmax(pair))
        vmin = float(np.nanmin(pair))
        if not np.isfinite(vmax) or not np.isfinite(vmin):
            vmin, vmax = 0.0, 1.0
        else:
            vmin = min(0.0, vmin)
    else:
        vmin, vmax = smax
    ae_mx = float(np.nanmax(ae_a))
    ae_vmax = max(ae_mx, 0.05) if np.isfinite(ae_mx) else 0.05

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, data, ttl, cmap, norm in zip(
        axes,
        [gt_a, pr_a, ae_a],
        ["GT (m)", "Prediction (m)", "|error| (m)"],
        ["Greens", "Greens", "inferno"],
        [
            matplotlib.colors.Normalize(vmin=vmin, vmax=max(vmax, 1e-6)),
            matplotlib.colors.Normalize(vmin=vmin, vmax=max(vmax, 1e-6)),
            matplotlib.colors.Normalize(vmin=0.0, vmax=ae_vmax),
        ],
    ):
        im = ax.imshow(data, origin="upper", cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_title(ttl)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046)

    base = f"tile {sub['source_file'].iloc[0]}"
    fig.suptitle(f"{base}\n{extra_title}" if extra_title else base)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def process_pair(
    *,
    gt_path: Path,
    pred_path: Path,
    out_dir: Path,
    bin_edges: list[float],
    triple_panels: bool,
    triple_max_height: tuple[float, float] | None,
    tile_rank_mean_rows: list[dict] | None,
    tile_rank_max_rows: list[dict] | None,
    mask_dict: dict[str, np.ndarray] | None,
    gt_min_m: float | None,
    exclude_buildings: bool,
) -> dict:
    gt = pd.read_parquet(gt_path)
    pr = pd.read_parquet(pred_path)
    cols = ["source_file", "row_index", "col_index"]
    for c in cols + ["canopy_height_m"]:
        if c not in gt.columns or c not in pr.columns:
            raise ValueError(f"Missing column {c} in GT or prediction")
    gt_m = gt.rename(columns={"canopy_height_m": "gt_m"})
    pr_m = pr.rename(columns={"canopy_height_m": "pred_m"})
    merged = gt_m.merge(pr_m[["source_file", "row_index", "col_index", "pred_m"]], on=cols, how="inner")
    if len(merged) == 0:
        raise ValueError(f"{pred_path.name}: no overlapping rows between GT and prediction on keys {cols}")
    if len(merged) < len(gt) or len(merged) < len(pr):
        print(
            f"⚠️  {pred_path.name}: merged {len(merged)} rows vs GT {len(gt)} pred {len(pr)} "
            "(using intersection only)."
        )
    merged["err_m"] = merged["pred_m"].astype(np.float64) - merged["gt_m"].astype(np.float64)
    merged["abs_err_m"] = merged["err_m"].abs()

    parsed = parse_pred_filename(pred_path.name)
    if not parsed:
        raise ValueError(f"Bad filename: {pred_path.name}")
    block_id, _suf = parsed

    masked_eval = gt_min_m is not None or exclude_buildings
    if masked_eval:
        merged = attach_eval_mask_columns(
            merged,
            block_id,
            mask_dict=mask_dict if exclude_buildings else None,
            gt_min_m=gt_min_m,
            exclude_buildings=exclude_buildings,
        )
        merged_metrics = merged.loc[merged["eval_mask"]].copy()
        triple_cols: tuple[str, str, str] = ("gt_plot", "pred_plot", "abs_err_plot")
    else:
        merged_metrics = merged
        triple_cols = ("gt_m", "pred_m", "abs_err_m")

    if len(merged_metrics) == 0:
        raise ValueError(f"{pred_path.name}: zero pixels pass eval mask (gt-min / exclude-buildings)")

    stem = pred_path.stem
    stem_dir = out_dir / stem
    stem_dir.mkdir(parents=True, exist_ok=True)

    bm = merged_metrics["gt_m"].to_numpy(dtype=np.float64)
    em = merged_metrics["err_m"].to_numpy(dtype=np.float64)
    bin_df = compute_bin_stats(bm, em, bin_edges)
    bin_df.insert(0, "parquet_file", pred_path.name)
    bin_csv = stem_dir / "bin_stats_per_gt_height.csv"
    bin_df.to_csv(bin_csv, index=False)

    heat_mae, heat_max, heat_cnt = fill_heatmaps(merged_metrics, block_id)
    np.savez_compressed(
        stem_dir / "heatmap_arrays.npz",
        mae_tile_mean_abs_err_m=heat_mae,
        max_abs_err_m=heat_max,
        pixel_count_tile=heat_cnt,
    )

    hm_suffix = ""
    if masked_eval:
        hm_suffix = " (eval pixels only"
        if gt_min_m is not None:
            hm_suffix += f"; GT≥{gt_min_m:g} m"
        if exclude_buildings:
            hm_suffix += "; excluding buildings"
        hm_suffix += ")"

    plot_heatmap(
        heat_mae,
        f"Mean |error| per 1 km tile — {stem}{hm_suffix}",
        "|error| (m)",
        stem_dir / "heatmap_mean_abs_error_per_1km_tile.png",
        cmap="magma",
    )
    plot_heatmap(
        heat_max,
        f"Max |error| per 1 km tile — {stem}{hm_suffix}",
        "|error| (m)",
        stem_dir / "heatmap_max_abs_error_per_1km_tile.png",
        cmap="inferno",
    )

    grids = {
        "block_id": block_id,
        "mean_abs_err_m_per_tile_10x10": heat_mae.tolist(),
        "max_abs_err_m_per_tile_10x10": heat_max.tolist(),
        "pixel_count_per_tile_10x10": heat_cnt.tolist(),
        "heatmap_note": (
            "Rows = north tile index i (0=south?), cols = east j; aligns with "
            "_src_to_offsets() / 10×10 DHM tiling within the 10 km block."
        ),
        "tile_center_lon_lat_wgs84_10x10": [
            [list(tile_center_lon_lat(block_id, ti, tj)) for tj in range(10)] for ti in range(10)
        ],
        "tile_geo_note": (
            "Each entry [lon, lat] is WGS84 at tile center (EPSG:25832 easting/northing → EPSG:4326)."
        ),
    }
    if masked_eval:
        grids["eval_filter"] = {
            "gt_min_m": gt_min_m,
            "exclude_buildings": exclude_buildings,
            "heatmap_pixels": (
                "finite GT & pred; optional GT≥gt_min_m; optional exclude OSM building pixels "
                "(same semantics as scripts/analyze_building_pixel_error_tail.py veg pool minus buildings)."
            ),
        }
    (stem_dir / "tile_grids.json").write_text(json.dumps(grids, indent=2), encoding="utf-8")

    if tile_rank_mean_rows is not None:
        append_tile_rank_rows(tile_rank_mean_rows, heat_mae, block_id, pred_path.name, "mean_abs_err_m")
    if tile_rank_max_rows is not None:
        append_tile_rank_rows(tile_rank_max_rows, heat_max, block_id, pred_path.name, "max_abs_err_m")

    triple_extra = None
    if masked_eval:
        bits = []
        if gt_min_m is not None:
            bits.append(f"GT≥{gt_min_m:g} m")
        if exclude_buildings:
            bits.append("exclude OSM buildings")
        triple_extra = "eval mask: " + "; ".join(bits)

    if triple_panels:
        tpl = stem_dir / "tile_triplets"
        for sf, sub in merged.groupby("source_file", sort=True):
            safe = re.sub(r"[^\w\-.]+", "_", str(sf))[:180]
            save_tile_triple_figure(
                sub,
                tpl / f"{safe}.png",
                vmin_max_height=triple_max_height,
                extra_title=triple_extra,
                triple_cols=triple_cols,
            )

    mae_global = float(merged_metrics["abs_err_m"].mean())
    rmse_global = float(np.sqrt((merged_metrics["err_m"].astype(np.float64) ** 2).mean()))
    return {
        "parquet_file": pred_path.name,
        "n_pixels_total": int(len(merged)),
        "n_pixels_eval": int(len(merged_metrics)),
        "eval_masked": masked_eval,
        "block_id": block_id,
        "mae_m": mae_global,
        "rmse_m": rmse_global,
        "out_subdir": str(stem_dir.relative_to(out_dir)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Visualize GT vs prediction parquet exports.")
    p.add_argument(
        "--pred-dir",
        type=Path,
        required=True,
        help="Folder containing exported GT-format prediction parquets (*.parquet).",
    )
    p.add_argument(
        "--gt-dir",
        type=Path,
        required=True,
        help='Folder containing ground-truth parquets matching filenames (e.g. "data/gt_1km").',
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Defaults to --pred-dir / _viz_gt_pred_errors.",
    )
    p.add_argument(
        "--bin-edges",
        type=str,
        default="0,2,5,10,15,20,inf",
        help="Comma-separated GT height bin edges (m). Last bin extends to infinity when inf.",
    )
    p.add_argument(
        "--no-triple-panels",
        action="store_true",
        help="Skip per–1 km tile GT | Pred | |err| PNGs (faster).",
    )
    p.add_argument(
        "--worst-tiles-top",
        type=int,
        default=0,
        help=(
            "If > 0, write CSV ranking worst 1×1 km tiles (mean |err| and max |err|) across all blocks "
            "with longitude/latitude at tile center and OSM links. Default 0 = skip."
        ),
    )
    p.add_argument(
        "--gt-min-m",
        type=float,
        default=None,
        help="Restrict evaluation to pixels with GT >= this height (m). Typical 1.5 for vegetation.",
    )
    p.add_argument(
        "--exclude-buildings",
        action="store_true",
        help="Exclude pixels marked as buildings in v2_building_mask_<suffix>.npz (see --building-mask-dir).",
    )
    p.add_argument(
        "--building-mask-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing v2_building_mask_<suffix>.npz tile rasters. "
            "Default when --exclude-buildings: predictions/masks under repo root."
        ),
    )
    args = p.parse_args()

    pred_dir = (REPO_ROOT / args.pred_dir).resolve() if not args.pred_dir.is_absolute() else args.pred_dir
    gt_dir = (REPO_ROOT / args.gt_dir).resolve() if not args.gt_dir.is_absolute() else args.gt_dir

    gt_min_m = args.gt_min_m
    exclude_buildings = args.exclude_buildings
    building_mask_dir: Path | None = None
    if exclude_buildings:
        building_mask_dir = args.building_mask_dir
        if building_mask_dir is None:
            building_mask_dir = REPO_ROOT / "predictions/masks"
        elif not building_mask_dir.is_absolute():
            building_mask_dir = (REPO_ROOT / building_mask_dir).resolve()
        else:
            building_mask_dir = building_mask_dir.resolve()

    out_dir = args.out_dir
    if out_dir is None:
        parts_tag = []
        if gt_min_m is not None:
            parts_tag.append(f"gt_ge_{gt_min_m}m".replace(".", "p"))
        if exclude_buildings:
            parts_tag.append("exclude_buildings")
        if parts_tag:
            out_dir = pred_dir / ("_viz_gt_pred_errors_" + "__".join(parts_tag))
        else:
            out_dir = pred_dir / "_viz_gt_pred_errors"
    else:
        out_dir = (REPO_ROOT / out_dir).resolve() if not out_dir.is_absolute() else out_dir

    out_dir.mkdir(parents=True, exist_ok=True)

    if gt_min_m is not None or exclude_buildings:
        mf = {
            "gt_min_m": gt_min_m,
            "exclude_buildings": exclude_buildings,
            "building_mask_dir": str(building_mask_dir) if building_mask_dir else None,
        }
        (out_dir / "eval_filter_run.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")

    mask_cache: dict[str, dict[str, np.ndarray]] = {}

    def mask_dict_for_suffix(suffix: str) -> dict[str, np.ndarray] | None:
        if not exclude_buildings:
            return None
        assert building_mask_dir is not None
        if suffix not in mask_cache:
            mp = building_mask_dir / f"v2_building_mask_{suffix}.npz"
            if not mp.is_file():
                sys.exit(f"--exclude-buildings requires {mp}")
            mask_cache[suffix] = load_building_mask_npz(mp)
        return mask_cache[suffix]

    parts = []
    for s in args.bin_edges.split(","):
        s = s.strip().lower()
        if s in ("inf", "none"):
            parts.append(np.inf)
        else:
            parts.append(float(s))
    bin_edges = sorted(parts)
    if len(bin_edges) < 2:
        sys.exit("--bin-edges requires at least two values")

    parquets = sorted(pred_dir.glob("GT_1km_*.parquet"))
    if not parquets:
        sys.exit(f"No GT_1km_*.parquet under {pred_dir}")

    worst_top = max(0, int(args.worst_tiles_top))
    tile_mean_rows: list[dict] | None = [] if worst_top > 0 else None
    tile_max_rows: list[dict] | None = [] if worst_top > 0 else None

    summaries = []
    for pq in parquets:
        gt_path = gt_dir / pq.name
        if not gt_path.is_file():
            print(f"⚠️  Skip (missing GT): {pq.name}")
            continue
        try:
            parsed_nm = parse_pred_filename(pq.name)
            if not parsed_nm:
                raise ValueError("filename parse failed")
            _, suf = parsed_nm
            summaries.append(process_pair(
                gt_path=gt_path,
                pred_path=pq,
                out_dir=out_dir,
                bin_edges=bin_edges,
                triple_panels=not args.no_triple_panels,
                triple_max_height=None,
                tile_rank_mean_rows=tile_mean_rows,
                tile_rank_max_rows=tile_max_rows,
                mask_dict=mask_dict_for_suffix(suf),
                gt_min_m=gt_min_m,
                exclude_buildings=exclude_buildings,
            ))
            print(f"✓ {pq.name}")
        except Exception as e:
            print(f"✗ {pq.name}: {e}")

    if worst_top > 0 and tile_mean_rows and tile_max_rows:
        df_m = pd.DataFrame(tile_mean_rows).sort_values("mean_abs_err_m", ascending=False).head(worst_top)
        df_m.insert(0, "rank_mean_ae", np.arange(1, len(df_m) + 1))
        outp_m = out_dir / f"worst_1km_tiles_by_mean_abs_err_top{worst_top}.csv"
        df_m.to_csv(outp_m, index=False)
        print(f"Wrote ranked tiles (mean |err|): {outp_m}")

        df_x = pd.DataFrame(tile_max_rows).sort_values("max_abs_err_m", ascending=False).head(worst_top)
        df_x.insert(0, "rank_max_ae", np.arange(1, len(df_x) + 1))
        outp_x = out_dir / f"worst_1km_tiles_by_max_abs_err_top{worst_top}.csv"
        df_x.to_csv(outp_x, index=False)
        print(f"Wrote ranked tiles (max |err|): {outp_x}")

    if summaries:
        pd.DataFrame(summaries).to_csv(out_dir / "summary_per_file.csv", index=False)
        print(f"Wrote summary: {out_dir / 'summary_per_file.csv'}")
        df_bins_all = []
        for bf in sorted(out_dir.glob("GT_1km_*/bin_stats_per_gt_height.csv")):
            df_bins_all.append(pd.read_csv(bf))
        if df_bins_all:
            pd.concat(df_bins_all, ignore_index=True).to_csv(out_dir / "bin_stats_all_files.csv", index=False)
            print(f"Wrote combined bins: {out_dir / 'bin_stats_all_files.csv'}")


if __name__ == "__main__":
    main()
