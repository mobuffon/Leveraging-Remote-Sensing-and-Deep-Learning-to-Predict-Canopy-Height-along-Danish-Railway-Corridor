#!/usr/bin/env python3
"""Exploratory analysis for 1 km parquet ML inputs (GT, S2, S1 multiday, AlphaEarth).

Runs block-by-block to limit peak RAM on laptops (e.g. M3 Pro). Writes figures under
``figures/``, tabular aggregates under ``exports/`` (CSV/JSON counterparts to plots),
and ``REPORT.md`` under ``--output-dir``. Heavy steps use caps; skips are noted in the report.

Example::

    conda run -n canopy-height python data_loading/canopy_ml_data_eda.py \\
        --output-dir data_loading/eda_output_run1
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from canopy_height_modal_compare.data_pipeline import (  # noqa: E402
    S2_KEEP_BANDS,
    S1_MULTIDAY_N_DAYS,
    ae_tile_from_patches,
    discover_available_blocks,
)
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


RAIL_GEOJSON = (
    REPO_ROOT
    / "app"
    / "hotosm_dnk_railways_lines_geojson"
    / "hotosm_dnk_railways_lines_geojson.geojson"
)
DEFAULT_MASK_NPZ = REPO_ROOT / "models" / "v2_clean_retrain" / "masks" / "v2_building_mask_10m.npz"

HEIGHT_CAP_M = 55.0
VEG_HEIGHT_MIN_M = 1.5
HEIGHT_BINS_Q = np.array([0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 1e9])
HEIGHT_BIN_LABELS = [
    "[0,2)",
    "[2,5)",
    "[5,10)",
    "[10,15)",
    "[15,20)",
    "[20,25)",
    "[25,30)",
    "[30,40)",
    "≥40",
]


def _parse_block_ne(block_id: str) -> tuple[int, int]:
    n, e = block_id.split("_")
    return int(n), int(e)


def _add_s2_join_keys(gt_df: pd.DataFrame, block_id: str) -> pd.DataFrame:
    n, e = _parse_block_ne(block_id)
    out = gt_df.copy()
    tr = (out["tile_row"].to_numpy() - n * 10).astype(np.int32)
    tc = (out["tile_col"].to_numpy() - e * 10).astype(np.int32)
    out["tr"] = tr
    out["tc"] = tc
    out["s2_key"] = block_id + "_" + out["tr"].astype(str) + "_" + out["tc"].astype(str)
    return out


def _merge_modalities(
    block_id: str,
    gt_path: Path,
    s2_path: Path,
    s1_path: Path,
    s2_cols: list[str],
    s1_cols: list[str],
) -> pd.DataFrame:
    gt_df = pd.read_parquet(
        gt_path,
        columns=[
            "source_file",
            "row_index",
            "col_index",
            "canopy_height_m",
            "tile_row",
            "tile_col",
            "x_utm",
            "y_utm",
        ],
    )
    gt_df = _add_s2_join_keys(gt_df, block_id)
    s2_df = pd.read_parquet(s2_path, columns=["source_file", "row_index", "col_index"] + s2_cols)
    s1_df = pd.read_parquet(s1_path, columns=["source_file", "row_index", "col_index"] + s1_cols)
    m = gt_df.merge(
        s2_df,
        left_on=["s2_key", "row_index", "col_index"],
        right_on=["source_file", "row_index", "col_index"],
        how="inner",
        suffixes=("", "_s2"),
    )
    m = m.merge(
        s1_df,
        left_on=["s2_key", "row_index", "col_index"],
        right_on=["source_file", "row_index", "col_index"],
        how="inner",
        suffixes=("", "_s1"),
    )
    if len(m) != len(gt_df):
        raise RuntimeError(f"{block_id}: merge row count {len(m)} vs gt {len(gt_df)}")
    return m


def _height_bin_indices(h: np.ndarray) -> np.ndarray:
    return np.digitize(h, HEIGHT_BINS_Q, right=False) - 1


def _plot_hist_pair(
    train_h: np.ndarray,
    test_h: np.ndarray,
    out_path: Path,
    title: str,
    logy: bool = False,
    annotate_lt5: bool = True,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(0, min(60, float(np.nanpercentile(np.hstack([train_h, test_h]), 99.9) + 2)), 120)
    ax.hist(train_h, bins=bins, density=True, alpha=0.55, label="train (non-y2024 blocks)", color="C0")
    ax.hist(test_h, bins=bins, density=True, alpha=0.55, label="test (AE embed y2024 blocks)", color="C1")
    ax.set_xlabel("Canopy height (m)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    if logy:
        ax.set_yscale("log")
    if annotate_lt5 and len(train_h):
        p_tr = 100.0 * np.mean(train_h < 5.0)
        p_te = 100.0 * np.mean(test_h < 5.0)
        ax.text(
            0.98,
            0.95,
            f"share < 5 m  train {p_tr:.1f}%\nshare < 5 m  test  {p_te:.1f}%",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
        )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@dataclass
class BlockStat:
    block_id: str
    split: str
    n_pix: int  # open land: finite GT & not building footprint
    mean_h: float  # mean CHM (m) incl. h < 1.5 m on open land
    n_pix_ge_1_5_m: int  # open land with h >= 1.5 m
    mean_h_ge_1_5_m: float  # mean CHM on that subset
    pct_gt15: float
    pct_gt20: float


@dataclass
class RunState:
    rng: np.random.Generator
    embed_year: int
    hist_edges: np.ndarray
    log_hist_edges: np.ndarray
    train_h_res: np.ndarray
    test_h_res: np.ndarray
    temp_std_buf: np.ndarray
    ae_sample_buf: np.ndarray
    s2_ae_buf: np.ndarray
    train_counts: np.ndarray = field(init=False)
    test_counts: np.ndarray = field(init=False)
    train_log_counts: np.ndarray = field(init=False)
    test_log_counts: np.ndarray = field(init=False)
    train_h_fill: int = 0
    test_h_fill: int = 0
    max_h_res: int = 500_000
    temp_std_fill: int = 0
    temp_std_cap: int = 400_000
    ae_sample_fill: int = 0
    ae_sample_cap: int = 350_000
    n_ae: int = 10
    s2_ae_fill: int = 0
    s2_ae_cap: int = 250_000
    s1_bin_vv: list[list[float]] = field(default_factory=lambda: [[] for _ in HEIGHT_BIN_LABELS])
    s1_bin_vh: list[list[float]] = field(default_factory=lambda: [[] for _ in HEIGHT_BIN_LABELS])
    s1_bin_ratio: list[list[float]] = field(default_factory=lambda: [[] for _ in HEIGHT_BIN_LABELS])
    s1_cap_per_bin: int = 12_000
    s2_bin_store: dict[str, list[list[float]]] = field(default_factory=dict)
    s2_cap_per_bin: int = 10_000
    index_bin_store: dict[str, list[list[float]]] = field(
        default_factory=lambda: {
            "ndvi": [[] for _ in HEIGHT_BIN_LABELS],
            "ndre": [[] for _ in HEIGHT_BIN_LABELS],
            "evi": [[] for _ in HEIGHT_BIN_LABELS],
        }
    )
    n_valid: int = 0
    n_building: int = 0
    n_pixels_total: int = 0
    qa_nf: int = 0
    qa_building_fin: int = 0
    qa_open_lt15: int = 0
    qa_open_mid: int = 0
    qa_open_gt55: int = 0
    block_stats: list[BlockStat] = field(default_factory=list)
    block_mean_h: dict[str, float] = field(default_factory=dict)
    h_corridor: list[float] = field(default_factory=list)
    h_landscape: list[float] = field(default_factory=list)
    corridor_cap: int = 80_000
    notes: list[str] = field(default_factory=list)
    s1_date_na_by_col: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def __post_init__(self) -> None:
        nbin = len(self.hist_edges) - 1
        self.train_counts = np.zeros(nbin, dtype=np.int64)
        self.test_counts = np.zeros(nbin, dtype=np.int64)
        nlog = len(self.log_hist_edges) - 1
        self.train_log_counts = np.zeros(nlog, dtype=np.int64)
        self.test_log_counts = np.zeros(nlog, dtype=np.int64)

    def split_label(self, ae_y: int) -> str:
        return "test" if ae_y == self.embed_year else "train"


def _accumulate_height_hists(st: RunState, heights: np.ndarray, mask: np.ndarray, split: str) -> None:
    h = heights[mask]
    if h.size == 0:
        return
    if split == "train":
        c, _ = np.histogram(h, bins=st.hist_edges)
        st.train_counts += c.astype(np.int64)
        lc, _ = np.histogram(np.log10(h + 0.25), bins=st.log_hist_edges)
        st.train_log_counts += lc.astype(np.int64)
    else:
        c, _ = np.histogram(h, bins=st.hist_edges)
        st.test_counts += c.astype(np.int64)
        lc, _ = np.histogram(np.log10(h + 0.25), bins=st.log_hist_edges)
        st.test_log_counts += lc.astype(np.int64)


def _reservoir_height(st: RunState, heights: np.ndarray, mask: np.ndarray, split: str) -> None:
    h = heights[mask]
    if split == "train":
        buf, cap = st.train_h_res, st.max_h_res
        fill = st.train_h_fill
        for val in h:
            if not math.isfinite(val):
                continue
            if fill < cap:
                buf[fill] = val
                fill += 1
            else:
                j = st.rng.integers(0, fill + 1)
                if j < cap:
                    buf[j] = val
                fill += 1
        st.train_h_fill = fill
    else:
        buf, cap = st.test_h_res, st.max_h_res
        fill = st.test_h_fill
        for val in h:
            if not math.isfinite(val):
                continue
            if fill < cap:
                buf[fill] = val
                fill += 1
            else:
                j = st.rng.integers(0, fill + 1)
                if j < cap:
                    buf[j] = val
                fill += 1
        st.test_h_fill = fill


def _load_rail_buffer_geom(buffer_m: float):
    try:
        import geopandas as gpd
        from shapely.ops import unary_union
    except ImportError:
        return None, "geopandas/shapely not available"
    if not RAIL_GEOJSON.is_file():
        return None, f"missing {RAIL_GEOJSON}"
    gdf = gpd.read_file(RAIL_GEOJSON).to_crs("EPSG:25832")
    geom = unary_union(gdf.geometry)
    return geom.buffer(float(buffer_m)), None


def _attach_building_mask(
    merged: pd.DataFrame,
    block_id: str,
    mask_npz: np.lib.npyio.NpzFile,
) -> np.ndarray:
    """Return bool array length len(merged): True = building pixel."""
    out = np.zeros(len(merged), dtype=bool)
    sk = merged["s2_key"].to_numpy()
    ri_all = merged["row_index"].to_numpy().astype(np.int64)
    ci_all = merged["col_index"].to_numpy().astype(np.int64)
    # One npz tile per s2_key (≤100 per block)
    for key in pd.unique(sk):
        if key not in mask_npz.files:
            continue
        m = mask_npz[key]
        sel = sk == key
        pos = np.flatnonzero(sel)
        if pos.size == 0:
            continue
        ri = ri_all[pos]
        ci = ci_all[pos]
        out[pos] = m[ri, ci].astype(bool)
    return out


def process_block(
    block_id: str,
    ae_year: int,
    st: RunState,
    merged: pd.DataFrame,
    mask_npz: np.lib.npyio.NpzFile | None,
    rail_geom,
    vv_cols: list[str],
    ae_npz_path: Path | None,
    ae_bands: list[str],
) -> None:
    split = st.split_label(ae_year)
    h_raw = merged["canopy_height_m"].to_numpy(dtype=np.float64)
    valid = np.isfinite(h_raw)

    if mask_npz is not None:
        bmask = _attach_building_mask(merged, block_id, mask_npz)
        st.n_building += int(np.sum(bmask & valid))
        veg_mask = valid & ~bmask
    else:
        bmask = np.zeros(len(merged), dtype=bool)
        veg_mask = valid

    h_clipped = np.clip(h_raw, 0.0, None)

    st.n_pixels_total += len(merged)
    st.qa_nf += int(np.sum(~valid))
    fin_bld = valid & bmask
    open_px = valid & ~bmask
    st.qa_building_fin += int(np.sum(fin_bld))
    st.qa_open_lt15 += int(np.sum(open_px & (h_raw < VEG_HEIGHT_MIN_M)))
    st.qa_open_mid += int(
        np.sum(open_px & (h_raw >= VEG_HEIGHT_MIN_M) & (h_raw <= HEIGHT_CAP_M))
    )
    st.qa_open_gt55 += int(np.sum(open_px & (h_raw > HEIGHT_CAP_M)))

    st.n_valid += int(np.sum(valid))
    # Study-area map: mean height on open land only (excl. buildings), incl. &lt; 1.5 m
    st.block_mean_h[block_id] = (
        float(np.nanmean(h_clipped[veg_mask])) if veg_mask.any() else float("nan")
    )

    for d in range(1, S1_MULTIDAY_N_DAYS + 1):
        c = f"date_d{d}"
        if c in merged.columns:
            st.s1_date_na_by_col[c] += int(merged[c].isna().sum())

    _accumulate_height_hists(st, h_clipped, veg_mask, split)
    _reservoir_height(st, h_clipped, veg_mask, split)

    pct15 = 100.0 * np.mean((h_clipped > 15.0) & veg_mask) if veg_mask.any() else 0.0
    pct20 = 100.0 * np.mean((h_clipped > 20.0) & veg_mask) if veg_mask.any() else 0.0
    ge15_mask = veg_mask & (h_clipped >= VEG_HEIGHT_MIN_M)
    n_pix_ge15 = int(np.sum(ge15_mask))
    mean_ge15 = (
        float(np.nanmean(h_clipped[ge15_mask])) if n_pix_ge15 else float("nan")
    )
    st.block_stats.append(
        BlockStat(
            block_id=block_id,
            split=split,
            n_pix=int(np.sum(veg_mask)),
            mean_h=float(np.nanmean(h_clipped[veg_mask])) if veg_mask.any() else float("nan"),
            n_pix_ge_1_5_m=n_pix_ge15,
            mean_h_ge_1_5_m=mean_ge15,
            pct_gt15=pct15,
            pct_gt20=pct20,
        )
    )

    # S1 dB columns
    vv = np.column_stack([merged[c].to_numpy(dtype=np.float64) for c in vv_cols])
    vh = np.column_stack([merged[c.replace("vv", "vh")].to_numpy(dtype=np.float64) for c in vv_cols])
    vv_mean = np.nanmean(vv, axis=1)
    vh_mean = np.nanmean(vh, axis=1)
    ratio = vv_mean - vh_mean
    bin_idx = _height_bin_indices(h_clipped)
    veg_pos = np.flatnonzero(veg_mask)
    if veg_pos.size:
        bi_all_vp = bin_idx[veg_pos]
        ok_vp = (bi_all_vp >= 0) & (bi_all_vp < len(HEIGHT_BIN_LABELS))
        veg_nb = veg_pos[ok_vp]
        bi_nb = bi_all_vp[ok_vp].astype(np.int64)
        for b in range(len(HEIGHT_BIN_LABELS)):
            idx = veg_nb[bi_nb == b]
            if idx.size == 0:
                continue
            cap = st.s1_cap_per_bin
            if idx.size > cap:
                idx = st.rng.choice(idx, size=cap, replace=False)
            st.s1_bin_vv[b].extend(vv_mean[idx].astype(float).tolist())
            st.s1_bin_vh[b].extend(vh_mean[idx].astype(float).tolist())
            st.s1_bin_ratio[b].extend(ratio[idx].astype(float).tolist())
    else:
        veg_nb = np.zeros(0, dtype=np.int64)
        bi_nb = np.zeros(0, dtype=np.int64)

    std_vv = np.nanstd(vv, axis=1)
    tp = veg_pos
    if tp.size > 50_000:
        tp = st.rng.choice(tp, size=50_000, replace=False)
    for k in tp:
        if st.temp_std_fill < st.temp_std_cap:
            st.temp_std_buf[st.temp_std_fill] = (float(std_vv[k]), float(h_clipped[k]))
            st.temp_std_fill += 1
        else:
            jj = st.rng.integers(0, st.temp_std_fill + 1)
            if jj < st.temp_std_cap:
                st.temp_std_buf[jj] = (float(std_vv[k]), float(h_clipped[k]))
            st.temp_std_fill += 1

    # S2 — raw reflectance scale
    blue = merged["blue"].to_numpy(dtype=np.float64)
    green = merged["green"].to_numpy(dtype=np.float64)
    red = merged["red"].to_numpy(dtype=np.float64)
    nir = merged["nir"].to_numpy(dtype=np.float64)
    swir1 = merged["swir16"].to_numpy(dtype=np.float64)
    swir2 = merged["swir22"].to_numpy(dtype=np.float64)
    rededge1 = merged["rededge1"].to_numpy(dtype=np.float64)

    def _to_refl(x: np.ndarray) -> np.ndarray:
        m = x > 1.5
        return np.where(m, x / 10000.0, x)

    b2, b3, b4, b8, b11, b12 = map(_to_refl, (blue, green, red, nir, swir1, swir2))
    ndvi = (b8 - b4) / (b8 + b4 + 1e-8)
    ndre = (b8 - rededge1) / (b8 + rededge1 + 1e-8)
    evi = 2.5 * (b8 - b4) / (b8 + 6.0 * b4 - 7.5 * b2 + 1.0 + 1e-8)

    veg_pos_nb = veg_nb
    bi_s2 = bi_nb

    band_map = {
        "B2_blue": b2,
        "B3_green": b3,
        "B4_red": b4,
        "B8_nir": b8,
        "B11_swir1": b11,
        "B12_swir2": b12,
    }
    for name, arr in band_map.items():
        if name not in st.s2_bin_store:
            st.s2_bin_store[name] = [[] for _ in HEIGHT_BIN_LABELS]
        for b in range(len(HEIGHT_BIN_LABELS)):
            idx = veg_pos_nb[bi_s2 == b]
            if idx.size == 0:
                continue
            cap = st.s2_cap_per_bin
            if idx.size > cap:
                idx = st.rng.choice(idx, size=cap, replace=False)
            st.s2_bin_store[name][b].extend(arr[idx].astype(float).tolist())

    for key, arr_spec in zip(
        ("ndvi", "ndre", "evi"),
        (ndvi, ndre, evi),
        strict=True,
    ):
        for b in range(len(HEIGHT_BIN_LABELS)):
            idx = veg_pos_nb[bi_s2 == b]
            if idx.size == 0:
                continue
            cap = st.s2_cap_per_bin
            if idx.size > cap:
                idx = st.rng.choice(idx, size=cap, replace=False)
            st.index_bin_store[key][b].extend(arr_spec[idx].astype(float).tolist())

    # Corridor vs landscape (subsample rows for speed)
    if rail_geom is not None:
        try:
            from shapely import contains_xy

            xs = merged["x_utm"].to_numpy(dtype=np.float64)
            ys = merged["y_utm"].to_numpy(dtype=np.float64)
            sel = veg_mask & np.isfinite(xs) & np.isfinite(ys)
            idx = np.flatnonzero(sel)
            idx = st.rng.choice(idx, size=min(8000, idx.size), replace=False)
            inside = contains_xy(rail_geom, xs[idx], ys[idx])
            for j, inn in zip(idx, inside):
                if inn and len(st.h_corridor) < st.corridor_cap:
                    st.h_corridor.append(float(h_clipped[j]))
                elif not inn and len(st.h_landscape) < st.corridor_cap:
                    st.h_landscape.append(float(h_clipped[j]))
        except Exception as exc:
            st.notes.append(f"rail sample {block_id}: {exc}")

    # AlphaEarth aligned to pixels (`veg_mask` is positional with `merged.iloc`)
    if ae_npz_path is not None and ae_npz_path.is_file():
        z = np.load(ae_npz_path)
        patches = z["patches"]
        n_ae = len(ae_bands)
        for tr_i in range(10):
            for tc_i in range(10):
                sel = (merged["tr"].to_numpy() == tr_i) & (merged["tc"].to_numpy() == tc_i)
                pos = np.flatnonzero(sel)
                if pos.size == 0:
                    continue
                ae_tile = ae_tile_from_patches(patches, tr_i, tc_i, n_ae, unit_range=True)
                ri = merged["row_index"].to_numpy(dtype=np.int64)[pos]
                ci = merged["col_index"].to_numpy(dtype=np.int64)[pos]
                vm_loc = veg_mask[pos]
                if not np.any(vm_loc):
                    continue
                pv = pos[vm_loc]
                ri_v = ri[vm_loc]
                ci_v = ci[vm_loc]
                hh_all = h_clipped[pv]
                nd_all = ndvi[pv]
                vecs = ae_tile[:, ri_v, ci_v].T.astype(np.float64)
                n_loc = vecs.shape[0]
                if n_loc > 300:
                    pick = st.rng.choice(n_loc, size=300, replace=False)
                    vecs = vecs[pick]
                    hh_all = hh_all[pick]
                    nd_all = nd_all[pick]
                for jj in range(vecs.shape[0]):
                    vec = vecs[jj]
                    hh = float(hh_all[jj])
                    if st.ae_sample_fill < st.ae_sample_cap:
                        st.ae_sample_buf[st.ae_sample_fill, :n_ae] = vec
                        st.ae_sample_buf[st.ae_sample_fill, n_ae] = hh
                        st.ae_sample_fill += 1
                    else:
                        rj = st.rng.integers(0, st.ae_sample_fill + 1)
                        if rj < st.ae_sample_cap:
                            st.ae_sample_buf[rj, :n_ae] = vec
                            st.ae_sample_buf[rj, n_ae] = hh
                        st.ae_sample_fill += 1
                    if st.s2_ae_fill < st.s2_ae_cap:
                        st.s2_ae_buf[st.s2_ae_fill] = (float(nd_all[jj]), float(vec[0]), hh)
                        st.s2_ae_fill += 1
                    else:
                        rj = st.rng.integers(0, st.s2_ae_fill + 1)
                        if rj < st.s2_ae_cap:
                            st.s2_ae_buf[rj] = (float(nd_all[jj]), float(vec[0]), hh)
                        st.s2_ae_fill += 1


def _render_figures(st: RunState, fig_dir: Path, ae_bands: list[str], rail_buffer_m: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 01 study area-like map
    fig, ax = plt.subplots(figsize=(8, 7))
    rows = []
    for bid, mh in sorted(st.block_mean_h.items(), key=lambda x: x[0]):
        n, e = _parse_block_ne(bid)
        rows.append({"e": e, "n": n, "mean_h": mh, "split": next((s.split for s in st.block_stats if s.block_id == bid), "?")})
    if rows:
        es = np.array([r["e"] for r in rows])
        ns = np.array([r["n"] for r in rows])
        colors = ["C1" if r["split"] == "test" else "C0" for r in rows]
        sc = ax.scatter(es, ns, c=[r["mean_h"] for r in rows], s=220, cmap="YlGn", edgecolors="k", linewidths=0.5)
        for r, c in zip(rows, colors):
            ax.scatter(r["e"], r["n"], s=260, facecolors="none", edgecolors=c, linewidths=2.0)
        plt.colorbar(sc, ax=ax, label="Mean GT height (m)")
    ax.set_xlabel("Block east index")
    ax.set_ylabel("Block north index")
    ax.set_title("1 km blocks — fill = mean canopy height; ring = train (blue) vs test (orange)")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(fig_dir / "01_study_area_block_mean_height.png", dpi=150)
    plt.close(fig)

    # 02 GT hist (from accumulated bins)
    fig, ax = plt.subplots(figsize=(9, 5))
    c0 = st.train_counts.astype(float)
    c1 = st.test_counts.astype(float)
    w = np.diff(st.hist_edges)
    s0 = c0.sum()
    s1c = c1.sum()
    if s0 > 0:
        c0 /= s0 * w
    if s1c > 0:
        c1 /= s1c * w
    ctr = (st.hist_edges[:-1] + st.hist_edges[1:]) / 2
    ax.plot(ctr, c0, label="train blocks", lw=2)
    ax.plot(ctr, c1, label="test blocks (AE y2024)", lw=2)
    ax.axvline(5.0, color="k", ls=":", lw=1)
    trs = st.train_h_res[: min(st.train_h_fill, st.max_h_res)]
    tes = st.test_h_res[: min(st.test_h_fill, st.max_h_res)]
    lt5_tr = 100.0 * np.mean(trs < 5.0) if len(trs) else float("nan")
    lt5_te = 100.0 * np.mean(tes < 5.0) if len(tes) else float("nan")
    ax.text(
        0.98,
        0.95,
        f"share < 5 m (reservoir): train {lt5_tr:.1f}% · test {lt5_te:.1f}%",
        ha="right",
        va="top",
        transform=ax.transAxes,
        fontsize=9,
    )
    ax.set_xlabel("Canopy height (m)")
    ax.set_ylabel("Density (per m)")
    ax.set_title("GT height — train vs test blocks")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "02_gt_height_histogram_train_vs_test.png", dpi=150)
    plt.close(fig)

    # 03 log hist
    fig, ax = plt.subplots(figsize=(9, 5))
    lc0 = st.train_log_counts.astype(float)
    lc1 = st.test_log_counts.astype(float)
    w = np.diff(st.log_hist_edges)
    if lc0.sum():
        lc0 /= lc0.sum() * w
    if lc1.sum():
        lc1 /= lc1.sum() * w
    ctr = (st.log_hist_edges[:-1] + st.log_hist_edges[1:]) / 2
    ax.plot(ctr, lc0 + 1e-12, label="train")
    ax.plot(ctr, lc1 + 1e-12, label="test")
    ax.set_yscale("log")
    ax.set_xlabel("log10(height + 0.25 m)")
    ax.set_ylabel("Density (log scale)")
    ax.set_title("GT height — log scale (tail visibility)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "03_gt_height_log_histogram.png", dpi=150)
    plt.close(fig)

    # 04 KS overlaid sample hists
    tr = st.train_h_res[: min(st.train_h_fill, st.max_h_res)]
    te = st.test_h_res[: min(st.test_h_fill, st.max_h_res)]
    if len(tr) > 10 and len(te) > 10:
        trp = 100.0 * np.mean(tr < 5.0)
        tep = 100.0 * np.mean(te < 5.0)
        _plot_hist_pair(
            tr,
            te,
            fig_dir / "04_gt_height_overlaid_reservoir.png",
            f"GT reservoir sample — share<5m train {trp:.1f}% test {tep:.1f}%",
            annotate_lt5=False,
        )
        try:
            from scipy.stats import ks_2samp

            ks = ks_2samp(tr, te)
            with open(fig_dir / "04_ks_test.json", "w") as f:
                json.dump({"statistic": float(ks.statistic), "pvalue": float(ks.pvalue), "n_train": len(tr), "n_test": len(te)}, f, indent=2)
        except Exception:
            st.notes.append("scipy KS test failed or missing")

    # 05 corridor boxplot
    if st.h_corridor or st.h_landscape:
        fig, ax = plt.subplots(figsize=(6, 5))
        data = [st.h_landscape, st.h_corridor]
        ax.boxplot(
            data,
            tick_labels=["general landscape (sample)", f"≤{rail_buffer_m:.0f} m of OSM rail (sample)"],
        )
        ax.set_ylabel("Canopy height (m)")
        ax.set_title("GT height: railway buffer vs landscape (subsampled pixels)")
        fig.tight_layout()
        fig.savefig(fig_dir / "05_gt_height_corridor_vs_landscape.png", dpi=150)
        plt.close(fig)

    # S2 bands by height bin (small multiples for B8)
    if "B8_nir" in st.s2_bin_store:
        fig, axes = plt.subplots(3, 3, figsize=(12, 10))
        axes = axes.ravel()
        for i, lab in enumerate(HEIGHT_BIN_LABELS):
            ax = axes[i]
            vals = st.s2_bin_store["B8_nir"][i]
            ax.hist(vals, bins=40, color="C2", alpha=0.85)
            ax.set_title(f"NIR  {lab}")
            ax.set_xlim(0, 0.55)
        fig.suptitle("Sentinel-2 NIR (~B8) by canopy-height bin")
        fig.tight_layout()
        fig.savefig(fig_dir / "06_s2_nir_by_height_bin.png", dpi=150)
        plt.close(fig)

    # 07 NDVI by bin — boxplot
    fig, ax = plt.subplots(figsize=(10, 5))
    bp = ax.boxplot(
        [st.index_bin_store["ndvi"][i] for i in range(len(HEIGHT_BIN_LABELS))],
        tick_labels=HEIGHT_BIN_LABELS,
        showfliers=False,
    )
    ax.set_ylabel("NDVI")
    ax.set_title("NDVI vs canopy-height bin (vegetation-masked pixels, capped per bin)")
    fig.tight_layout()
    fig.savefig(fig_dir / "07_ndvi_by_height_bin.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, ylab in zip(
        axes.ravel(),
        ("ndre", "evi"),
        ("NDRE (NIR−RE)/(NIR+RE)", "EVI"),
        strict=True,
    ):
        ax.boxplot(
            [st.index_bin_store[key][i] for i in range(len(HEIGHT_BIN_LABELS))],
            tick_labels=HEIGHT_BIN_LABELS,
            showfliers=False,
        )
        ax.set_ylabel(ylab)
        ax.set_title(f"{ylab.upper()} by height bin")
    fig.suptitle("Derived indices vs canopy-height bin")
    fig.tight_layout()
    fig.savefig(fig_dir / "07b_ndre_evi_by_height_bin.png", dpi=150)
    plt.close(fig)

    # 08 AE dim histograms (first 8 dims max)
    n_show = min(8, len(ae_bands), st.ae_sample_buf.shape[1] - 1)
    samp = st.ae_sample_buf[: min(st.ae_sample_fill, st.ae_sample_cap)]
    if samp.shape[0] > 5000 and n_show > 0:
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.ravel()
        for i in range(n_show):
            axes[i].hist(samp[:, i], bins=50, color="C3", alpha=0.85)
            axes[i].set_title(ae_bands[i])
        fig.suptitle("AlphaEarth dims (normalized [0,1] tile)")
        fig.tight_layout()
        fig.savefig(fig_dir / "08_ae_dim_histograms.png", dpi=150)
        plt.close(fig)

    # 09 PCA cumulative variance + scatter top dims vs height
    samp_ae = st.ae_sample_buf[: min(st.ae_sample_fill, st.ae_sample_cap)]
    if samp_ae.shape[0] > 8000:
        X = samp_ae[:, : len(ae_bands)]
        y = samp_ae[:, len(ae_bands)]
        try:
            sc = StandardScaler()
            Z = sc.fit_transform(X)
            n_comp = min(10, Z.shape[1])
            pca = PCA(n_components=n_comp)
            pca.fit(Z)
            fig, ax = plt.subplots(figsize=(7, 4))
            cvar = np.cumsum(pca.explained_variance_ratio_)
            ax.bar(range(1, len(cvar) + 1), cvar)
            ax.set_xlabel("PCA component rank")
            ax.set_ylabel("Cumulative variance explained")
            ax.set_title("PCA on stacked AE dims (vegetation-masked reservoir sample)")
            fig.tight_layout()
            fig.savefig(fig_dir / "09_ae_pca_cumulative_variance.png", dpi=150)
            plt.close(fig)
            with open(fig_dir / "09_ae_pca_explained.json", "w") as f:
                json.dump(
                    {"explained_variance_ratio": pca.explained_variance_ratio_.tolist(), "cumulative": cvar.tolist()},
                    f,
                    indent=2,
                )
        except MemoryError:
            st.notes.append("PCA OOM skipped — reduce --ae-sample-cap or blocks")

        for di in range(min(4, X.shape[1])):
            fig, ax = plt.subplots(figsize=(5, 4))
            kk = min(25_000, X.shape[0])
            ix = st.rng.choice(X.shape[0], size=kk, replace=False)
            ax.scatter(y[ix], X[ix, di], s=4, alpha=0.18, linewidths=0)
            ax.set_xlabel("Canopy height (m)")
            ax.set_ylabel(f"{ae_bands[di]} (norm)")
            ax.set_title(f"AE dim vs height — {ae_bands[di]}")
            fig.tight_layout()
            fig.savefig(fig_dir / f"09b_ae_vs_height_{ae_bands[di]}.png", dpi=140)
            plt.close(fig)

    # 10 S2 NDVI vs AE dim0 overlaid reasoning
    buf = st.s2_ae_buf[: min(st.s2_ae_fill, st.s2_ae_cap)]
    if buf.shape[0] > 5000:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        kk = min(35_000, buf.shape[0])
        ix = st.rng.choice(buf.shape[0], kk, replace=False)
        hh = buf[ix, 2]
        axes[0].scatter(hh, buf[ix, 0], s=6, alpha=0.15, label="NDVI")
        axes[0].set_xlabel("Height (m)")
        axes[0].set_ylabel("NDVI")
        axes[1].scatter(hh, buf[ix, 1], s=6, alpha=0.15, label=ae_bands[0])
        axes[1].set_xlabel("Height (m)")
        axes[1].set_ylabel(ae_bands[0])
        axes[0].set_title("NDVI vs canopy height")
        axes[1].set_title(f"{ae_bands[0]} vs canopy height")
        fig.suptitle("S2 (NDVI) vs AlphaEarth primary dim — saturation contrast")
        fig.tight_layout()
        fig.savefig(fig_dir / "10_s2_ndvi_vs_ae_dim0_vs_height.png", dpi=150)
        plt.close(fig)

    # 11 S1 VV VH by bin
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    axes = axes.ravel()
    for i, lab in enumerate(HEIGHT_BIN_LABELS):
        ax = axes[i]
        ax.hist(st.s1_bin_vv[i], bins=40, alpha=0.6, density=True, label="VV mean dB")
        ax.hist(st.s1_bin_vh[i], bins=40, alpha=0.6, density=True, label="VH mean dB")
        ax.legend(fontsize=7)
        ax.set_title(lab)
    fig.suptitle("S1 VV/VH (mean across multiday composites) by height bin")
    fig.tight_layout()
    fig.savefig(fig_dir / "11_s1_vv_vh_hist_by_height_bin.png", dpi=150)
    plt.close(fig)

    # 12 VV-VH ratio boxplot by bin
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(
        [st.s1_bin_ratio[i] for i in range(len(HEIGHT_BIN_LABELS))],
        tick_labels=HEIGHT_BIN_LABELS,
        showfliers=False,
    )
    ax.set_ylabel("VV − VH (dB)")
    ax.set_title("Cross-pol ratio proxy by canopy-height bin")
    fig.tight_layout()
    fig.savefig(fig_dir / "12_s1_vv_minus_vh_by_height_bin.png", dpi=150)
    plt.close(fig)

    # 13 Temporal std vv vs height
    ts = st.temp_std_buf[: min(st.temp_std_fill, st.temp_std_cap)]
    if ts.shape[0] > 2000:
        fig, ax = plt.subplots(figsize=(6.5, 5))
        kk = min(80_000, ts.shape[0])
        ix = st.rng.choice(ts.shape[0], kk, replace=False)
        ax.scatter(ts[ix, 1], ts[ix, 0], s=5, alpha=0.15, lw=0)
        ax.set_xlabel("GT height (m)")
        ax.set_ylabel("Std(VV) across acquisition dates (dB)")
        ax.set_title("Multiday Sentinel-1 VV temporal dispersion vs canopy height")
        fig.tight_layout()
        fig.savefig(fig_dir / "13_s1_temporal_stdvv_vs_height.png", dpi=150)
        plt.close(fig)

    # 14 Data quality — disjoint pixel buckets
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    sizes = [
        st.qa_nf,
        st.qa_building_fin,
        st.qa_open_lt15,
        st.qa_open_mid,
        st.qa_open_gt55,
    ]
    lbls = [
        "non-finite GT",
        "building footprint (finite height)",
        f"open: height < {VEG_HEIGHT_MIN_M} m",
        f"open: {VEG_HEIGHT_MIN_M}–{HEIGHT_CAP_M} m (training band)",
        f"open: height > {HEIGHT_CAP_M} m (above cap)",
    ]
    s2 = [(s, lb) for s, lb in zip(sizes, lbls) if s > 0]
    if s2:
        siz, lbs = zip(*s2)
        ax.pie(siz, labels=lbs, autopct="%1.1f%%")
    ax.set_title("All pixels — mutually exclusive QA categories")
    fig.tight_layout()
    fig.savefig(fig_dir / "14_data_quality_masks.png", dpi=150)
    plt.close(fig)


def _summarize_finite(vals: list[float]) -> dict:
    """Scalar summaries for histogram/boxplot payloads (empty list → n=0)."""
    if not vals:
        return {"n": 0}
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "std": float(np.std(a, ddof=0)),
        "p05": float(np.percentile(a, 5)),
        "p25": float(np.percentile(a, 25)),
        "p75": float(np.percentile(a, 75)),
        "p95": float(np.percentile(a, 95)),
    }


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 50:
        return None
    try:
        c = np.corrcoef(x[m], y[m])[0, 1]
        return float(c) if math.isfinite(c) else None
    except FloatingPointError:
        return None


def _write_text_exports(
    st: RunState,
    out_dir: Path,
    ae_bands: list[str],
    blocks: list[str],
    *,
    rail_buffer_m: float,
    figures_dir: Path | None = None,
) -> None:
    """Write CSV/JSON tables mirroring figure aggregates (no plots required)."""
    exp = out_dir / "exports"
    exp.mkdir(parents=True, exist_ok=True)
    tot = max(st.n_pixels_total, 1)

    qa_rows = [
        ("non_finite_gt", st.qa_nf),
        ("building_fin", st.qa_building_fin),
        ("open_height_lt_1_5_m", st.qa_open_lt15),
        ("open_height_1_5_to_55_m", st.qa_open_mid),
        ("open_height_gt_55_m", st.qa_open_gt55),
    ]
    qa_df = pd.DataFrame(qa_rows, columns=["category", "count"])
    qa_df["frac_of_all_pixels"] = qa_df["count"] / tot
    qa_df["pct_of_all_pixels"] = 100.0 * qa_df["frac_of_all_pixels"]
    qa_df.to_csv(exp / "pixel_qa_breakdown.csv", index=False)
    (exp / "pixel_qa_breakdown.json").write_text(
        json.dumps(
            {
                "description": "Disjoint QA buckets summing to n_pixels_total (same semantics as figures/14 pie).",
                "n_pixels_total": st.n_pixels_total,
                "rows": qa_df.to_dict(orient="records"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    w = np.diff(st.hist_edges)
    centers = (st.hist_edges[:-1] + st.hist_edges[1:]) / 2.0
    s_tr = max(int(np.sum(st.train_counts)), 0)
    s_te = max(int(np.sum(st.test_counts)), 0)
    dens_tr = (st.train_counts.astype(np.float64) / max(s_tr, 1) / w).tolist()
    dens_te = (st.test_counts.astype(np.float64) / max(s_te, 1) / w).tolist()
    gh = pd.DataFrame(
        {
            "bin_left_m": st.hist_edges[:-1],
            "bin_right_m": st.hist_edges[1:],
            "bin_center_m": centers,
            "train_pixel_count_in_bin": st.train_counts.astype(np.int64),
            "test_pixel_count_in_bin": st.test_counts.astype(np.int64),
            "train_density_per_m_est": dens_tr,
            "test_density_per_m_est": dens_te,
        }
    )
    gh.to_csv(exp / "gt_height_histogram_train_test_bins.csv", index=False)

    log_centers = (st.log_hist_edges[:-1] + st.log_hist_edges[1:]) / 2.0
    gl = pd.DataFrame(
        {
            "log10_bin_left": st.log_hist_edges[:-1],
            "log10_bin_right": st.log_hist_edges[1:],
            "log10_bin_center": log_centers,
            "train_count": st.train_log_counts.astype(np.int64),
            "test_count": st.test_log_counts.astype(np.int64),
        }
    )
    gl.to_csv(exp / "gt_height_log_histogram_train_test_bins.csv", index=False)

    tr = st.train_h_res[: min(st.train_h_fill, st.max_h_res)].astype(np.float64)
    te = st.test_h_res[: min(st.test_h_fill, st.max_h_res)].astype(np.float64)
    res_summary = {
        "train": {
            "n_in_reservoir": int(tr.size),
            "mean": float(np.mean(tr)) if tr.size else None,
            "std": float(np.std(tr)) if tr.size else None,
            "median": float(np.median(tr)) if tr.size else None,
            "pct_lt_5_m": float(100.0 * np.mean(tr < 5.0)) if tr.size else None,
            "pct_lt_15_m": float(100.0 * np.mean(tr < 15.0)) if tr.size else None,
        },
        "test": {
            "n_in_reservoir": int(te.size),
            "mean": float(np.mean(te)) if te.size else None,
            "std": float(np.std(te)) if te.size else None,
            "median": float(np.median(te)) if te.size else None,
            "pct_lt_5_m": float(100.0 * np.mean(te < 5.0)) if te.size else None,
            "pct_lt_15_m": float(100.0 * np.mean(te < 15.0)) if te.size else None,
        },
    }
    if tr.size and te.size:
        try:
            from scipy.stats import ks_2samp

            ks = ks_2samp(tr, te)
            res_summary["ks_2samp_train_vs_test"] = {
                "statistic": float(ks.statistic),
                "pvalue": float(ks.pvalue),
            }
        except Exception as exc:
            res_summary["ks_2samp_train_vs_test"] = {"error": str(exc)}
    (exp / "height_reservoir_train_test_summary.json").write_text(
        json.dumps(res_summary, indent=2),
        encoding="utf-8",
    )

    lc = _summarize_finite(st.h_landscape)
    cc = _summarize_finite(st.h_corridor)
    rail_df = pd.DataFrame(
        [
            {"group": "landscape_sample", **lc},
            {"group": f"within_{rail_buffer_m:g}_m_osm_rail_sample", **cc},
        ]
    )
    rail_df.to_csv(exp / "rail_corridor_vs_landscape_height_summary.csv", index=False)

    s1_rows = []
    for i, lab in enumerate(HEIGHT_BIN_LABELS):
        vv = st.s1_bin_vv[i]
        vh = st.s1_bin_vh[i]
        rr = st.s1_bin_ratio[i]
        s1_rows.append(
            {
                "gt_height_bin": lab,
                "n_vv_samples": len(vv),
                "mean_vv_db": _summarize_finite(vv).get("mean"),
                "mean_vh_db": _summarize_finite(vh).get("mean"),
                "mean_vv_minus_vh_db": _summarize_finite(rr).get("mean"),
                "median_vv_db": _summarize_finite(vv).get("median"),
                "median_vh_db": _summarize_finite(vh).get("median"),
            }
        )
    pd.DataFrame(s1_rows).to_csv(exp / "s1_backscatter_by_gt_height_bin.csv", index=False)

    idx_rows = []
    for i, lab in enumerate(HEIGHT_BIN_LABELS):
        row = {"gt_height_bin": lab}
        for key in ("ndvi", "ndre", "evi"):
            s = _summarize_finite(st.index_bin_store[key][i])
            row[f"n_{key}"] = s["n"]
            row[f"mean_{key}"] = s.get("mean")
            row[f"median_{key}"] = s.get("median")
        idx_rows.append(row)
    pd.DataFrame(idx_rows).to_csv(exp / "s2_indices_by_gt_height_bin.csv", index=False)

    band_long = []
    for band_name, bin_lists in sorted(st.s2_bin_store.items()):
        for i, lab in enumerate(HEIGHT_BIN_LABELS):
            vals = bin_lists[i]
            sm = _summarize_finite(vals)
            band_long.append(
                {
                    "reflectance_band": band_name,
                    "gt_height_bin": lab,
                    "n": sm["n"],
                    "mean": sm.get("mean"),
                    "median": sm.get("median"),
                }
            )
    if band_long:
        pd.DataFrame(band_long).to_csv(
            exp / "s2_reflectance_band_summary_by_gt_height_bin.csv", index=False
        )

    ts = st.temp_std_buf[: min(st.temp_std_fill, st.temp_std_cap)]
    if ts.shape[0] > 20:
        std_vv = ts[:, 0].astype(np.float64)
        hh = ts[:, 1].astype(np.float64)
        hb = np.linspace(0.0, HEIGHT_CAP_M, num=29)
        bid = np.digitize(hh, hb, right=False) - 1
        rows_tv = []
        for b in range(len(hb) - 1):
            sel = bid == b
            if not np.any(sel):
                continue
            rows_tv.append(
                {
                    "height_bin_left_m": float(hb[b]),
                    "height_bin_right_m": float(hb[b + 1]),
                    "n_samples": int(np.sum(sel)),
                    "mean_gt_height_m": float(np.mean(hh[sel])),
                    "mean_std_vv_db": float(np.mean(std_vv[sel])),
                    "median_std_vv_db": float(np.median(std_vv[sel])),
                }
            )
        pd.DataFrame(rows_tv).to_csv(
            exp / "s1_temporal_std_vv_binned_by_gt_height.csv", index=False
        )

    n_s = min(st.ae_sample_fill, st.ae_sample_cap)
    if n_s > 100:
        X = st.ae_sample_buf[:n_s, : st.n_ae].astype(np.float64)
        yh = st.ae_sample_buf[:n_s, st.n_ae].astype(np.float64)
        ae_rows = []
        for j, name in enumerate(ae_bands[: st.n_ae]):
            col = X[:, j]
            ae_rows.append(
                {
                    "ae_dim": name,
                    "n": int(n_s),
                    "mean": float(np.mean(col)),
                    "std": float(np.std(col)),
                    "pearson_r_vs_canopy_height_m": _safe_pearson(col, yh),
                }
            )
        pd.DataFrame(ae_rows).to_csv(exp / "ae_embedding_dim_vs_height_corr.csv", index=False)

    na = min(st.s2_ae_fill, st.s2_ae_cap)
    if na > 50:
        buf = st.s2_ae_buf[:na]
        cols = {"canopy_height_m": buf[:, 2], "ndvi": buf[:, 0], ae_bands[0]: buf[:, 1]}
        pd.DataFrame(cols).to_csv(exp / "s2_ndvi_ae_dim_vs_height_samples.csv", index=False)

    # Per-block CHM means: open land (no buildings); with vs without h < 1.5 m exclusion
    if st.block_stats:
        pd.DataFrame(
            [
                {
                    "block_id": s.block_id,
                    "split_ae_year": s.split,
                    "n_open_land_excl_buildings": s.n_pix,
                    "mean_chm_m_open_incl_under_1p5": s.mean_h,
                    "n_open_land_chm_ge_1p5_m": s.n_pix_ge_1_5_m,
                    "mean_chm_m_open_ge_1p5_only": s.mean_h_ge_1_5_m,
                    "pct_open_pixels_gt_15m": s.pct_gt15,
                    "pct_open_pixels_gt_20m": s.pct_gt20,
                }
                for s in st.block_stats
            ]
        ).to_csv(exp / "block_mean_height_open_land.csv", index=False)

    if figures_dir is not None:
        for name in ("04_ks_test.json", "09_ae_pca_explained.json"):
            src = figures_dir / name
            if src.is_file():
                shutil.copy2(src, exp / name)

    manifest = {
        "description": "Tabular counterparts to EDA figures; cite without opening PNGs.",
        "generated_for_blocks": blocks,
        "train_test_ae_year_rule_embed_year": st.embed_year,
        "files": sorted(p.name for p in exp.glob("*") if p.is_file()),
    }
    (exp / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_report(
    st: RunState,
    out_dir: Path,
    ae_bands: list[str],
    blocks: list[str],
    rail_note: str,
) -> None:
    tr_b = sorted({x.block_id for x in st.block_stats if x.split == "train"})
    te_b = sorted({x.block_id for x in st.block_stats if x.split == "test"})
    lines = [
        "# Canopy ML data EDA — summary\n",
        f"- Blocks analysed: **{len(blocks)}**\n",
        f"- Blocks — train: **{len(tr_b)}** · test (AE `{st.embed_year}`): **{len(te_b)}**\n",
        f"- Train block IDs sample: `{', '.join(tr_b[:12])}`{'…' if len(tr_b) > 12 else ''}\n",
        f"- Test block IDs sample: `{', '.join(te_b[:12])}`{'…' if len(te_b) > 12 else ''}\n",
        f"- Total pixels scanned: **{st.n_pixels_total:,}**\n",
        f"- Embedding year (held-out temporal test): **{st.embed_year}**\n",
        f"- Reservoir caps: heights {st.max_h_res:,}, AE {st.ae_sample_cap:,}, corridor list caps {st.corridor_cap:,}\n",
        "- Histograms labeled “train/test” (**02–04**, reservoir **04**) use **vegetation/analysis pixels**: finite GT **excluding OSM-derived building footprints** (`v2_building_mask_10m.npz` when present), matching typical model masking.\n",
        "\n",
        "## Pixel QA (disjoint buckets)\n",
        f"| category | count |\n| --- | ---: |\n",
        f"| non-finite GT | {st.qa_nf:,} |\n",
        f"| building (finite) | {st.qa_building_fin:,} |\n",
        f"| open, h < 1.5 m | {st.qa_open_lt15:,} |\n",
        f"| open, 1.5–55 m | {st.qa_open_mid:,} |\n",
        f"| open, h > 55 m | {st.qa_open_gt55:,} |\n",
        "\n",
        "## Sentinel-1 acquisition date gaps (missing values in parquet)\n",
    ]
    if st.s1_date_na_by_col:
        total_px = max(st.n_pixels_total, 1)
        for col, nv in sorted(st.s1_date_na_by_col.items()):
            lines.append(f"- `{col}`: **{nv:,}** NA rows (**{100.0 * nv / total_px:.4f}%** of pixels)\n")
    else:
        lines.append("- (no date columns accumulated)\n")
    lines.extend(
        [
            "\n## Figures & tables\n",
            "Numbered `01–14` PNGs (+ `07b`) under `figures/`. KS test: `figures/04_ks_test.json`.\n",
            "Tabular / machine-readable aggregates (pie data, binned hists, S1/S2/AE summaries): **`exports/`** — see `exports/manifest.json`.\n",
            "Per-block open-land CHM means (**without** vs **with** the **≥ 1.5 m** cutoff): **`block_level_stats.csv`** (`mean_h` + `mean_h_ge_1_5_m`) and **`exports/block_mean_height_open_land.csv`** (explicit column names).\n",
            "## Notes / skips\n",
        ]
    )
    for n in st.notes:
        lines.append(f"- {n}\n")
    if rail_note:
        lines.append(f"- Railway geometry: {rail_note}\n")
    lines.append("\n## AlphaEarth bands used\n")
    lines.append(", ".join(f"`{b}`" for b in ae_bands) + "\n")
    (out_dir / "REPORT.md").write_text("".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data_loading" / "eda_output")
    p.add_argument("--gt-suffix", default="10m")
    p.add_argument("--embed-year", type=int, default=2024)
    p.add_argument("--ae-dir-name", default="ae_embeddings_10px", help="subfolder under data-root")
    p.add_argument("--s1-multiday-subdir", default="s1_multiday_1km")
    p.add_argument("--ae-bands", nargs="*", default=None)
    p.add_argument("--rail-buffer-m", type=float, default=250.0)
    p.add_argument("--building-mask-npz", type=Path, default=DEFAULT_MASK_NPZ)
    p.add_argument("--max-blocks", type=int, default=0, help="0 = all matched blocks")
    p.add_argument("--skip-building-mask", action="store_true")
    args = p.parse_args()

    if args.ae_bands:
        ae_bands = list(args.ae_bands)
    else:
        ae_bands = [
            "A58", "A57", "A35", "A55", "A15",
            "A07", "A45", "A42", "A49", "A20",
        ]

    ae_dir = args.data_root / args.ae_dir_name
    variants = ["ae_s1_s2"]
    blocks, ae_map = discover_available_blocks(
        str(args.data_root / "s2_1km"),
        str(args.data_root / args.s1_multiday_subdir),
        str(args.data_root / "gt_1km"),
        str(ae_dir),
        args.gt_suffix,
        args.embed_year,
        variants,
        s1_use_multiday=True,
    )
    blocks = sorted(blocks, key=lambda b: tuple(int(x) for x in b.split("_")))
    if args.max_blocks and args.max_blocks > 0:
        blocks = blocks[: args.max_blocks]

    out_dir = args.output_dir
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    vv_cols = [f"vv_d{d}" for d in range(1, S1_MULTIDAY_N_DAYS + 1)]
    s1_cols = vv_cols + [f"vh_d{d}" for d in range(1, S1_MULTIDAY_N_DAYS + 1)]
    s1_cols = s1_cols + [f"date_d{d}" for d in range(1, S1_MULTIDAY_N_DAYS + 1)]

    rail_geom = None
    rail_note = ""
    rg, rn = _load_rail_buffer_geom(args.rail_buffer_m)
    if rg is not None:
        rail_geom = rg
        rail_note = f"HOT OSM railways buffered by {args.rail_buffer_m} m (EPSG:25832)"
    else:
        rail_note = rn or "rail buffer skipped"

    mask_npz_obj = None
    if not args.skip_building_mask and args.building_mask_npz.is_file():
        mask_npz_obj = np.load(args.building_mask_npz, allow_pickle=False)
    elif not args.skip_building_mask:
        rail_note += f"; building mask NPZ missing at {args.building_mask_npz}"

    rng = np.random.default_rng(0)
    hist_edges = np.linspace(0, HEIGHT_CAP_M, 111)
    log_edges = np.linspace(-0.2, np.log10(HEIGHT_CAP_M + 0.25), 80)
    n_ae = len(ae_bands)
    st = RunState(
        rng=rng,
        embed_year=args.embed_year,
        hist_edges=hist_edges,
        log_hist_edges=log_edges,
        train_h_res=np.zeros(500_000, dtype=np.float32),
        test_h_res=np.zeros(500_000, dtype=np.float32),
        temp_std_buf=np.zeros((400_000, 2), dtype=np.float32),
        ae_sample_buf=np.zeros((350_000, n_ae + 1), dtype=np.float32),
        n_ae=n_ae,
        s2_ae_buf=np.zeros((250_000, 3), dtype=np.float32),
    )

    try:
        for bid in blocks:
            meta = ae_map.get(bid)
            if meta is None:
                st.notes.append(f"missing AE map for {bid}, skip")
                continue
            ae_year = int(meta["year"])
            ae_path = Path(meta["path"])
            gt_path = args.data_root / "gt_1km" / f"GT_1km_{bid}_{args.gt_suffix}.parquet"
            s2_path = args.data_root / "s2_1km" / f"S2_1km_{bid}.parquet"
            s1_path = args.data_root / args.s1_multiday_subdir / f"S1_multiday_1km_{bid}.parquet"
            merged = _merge_modalities(bid, gt_path, s2_path, s1_path, list(S2_KEEP_BANDS), s1_cols)
            process_block(
                bid,
                ae_year,
                st,
                merged,
                mask_npz_obj,
                rail_geom,
                vv_cols,
                ae_path,
                ae_bands,
            )
            del merged
            gc.collect()
    except MemoryError:
        st.notes.append("**MemoryError** — stopped early; reduce blocks or use --max-blocks for a subset.")
        print("OOM / MemoryError — partial results written.", file=sys.stderr)

    # Block table
    pd.DataFrame([s.__dict__ for s in st.block_stats]).to_csv(out_dir / "block_level_stats.csv", index=False)

    # Fix corridor plot label (store buffer in st would be cleaner; use fig title)
    _render_figures(st, fig_dir, ae_bands, args.rail_buffer_m)
    _write_report(st, out_dir, ae_bands, blocks, rail_note)
    _write_text_exports(
        st,
        out_dir,
        ae_bands,
        blocks,
        rail_buffer_m=args.rail_buffer_m,
        figures_dir=fig_dir,
    )
    tot_dq = max(st.n_pixels_total, 1)
    dq = {
        "n_pixels_total": st.n_pixels_total,
        "tabular_exports_manifest": "exports/manifest.json",
        "qa": {
            "non_finite_gt": st.qa_nf,
            "building_fin": st.qa_building_fin,
            "open_lt_1_5_m": st.qa_open_lt15,
            "open_mid_band_m": st.qa_open_mid,
            "open_gt_55_m": st.qa_open_gt55,
            "fractions_vs_all_pixels": {
                "non_finite_gt": st.qa_nf / tot_dq,
                "building_fin": st.qa_building_fin / tot_dq,
                "open_lt_1_5_m": st.qa_open_lt15 / tot_dq,
                "open_mid_band_m": st.qa_open_mid / tot_dq,
                "open_gt_55_m": st.qa_open_gt55 / tot_dq,
            },
        },
        "s1_date_na_by_col": dict(st.s1_date_na_by_col),
        "blocks": blocks,
        "embed_year": args.embed_year,
        "notes": st.notes,
    }
    (out_dir / "data_quality_summary.json").write_text(
        json.dumps(dq, indent=2),
        encoding="utf-8",
    )

    # refresh fig 05 title with buffer in report only
    print(f"Wrote figures, REPORT.md, exports/, and data_quality_summary.json under {out_dir.resolve()}")


if __name__ == "__main__":
    main()
