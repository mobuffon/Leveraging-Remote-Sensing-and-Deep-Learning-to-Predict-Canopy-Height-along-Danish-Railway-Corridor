"""Data loading, normalisation, dataset wrappers, bin-weighting and training
primitives for the canopy-height modal-comparison experiment.

All public functions accept *plain* arguments (dicts, strings, paths) so there
is no coupling to any particular Config dataclass.
"""

from __future__ import annotations

import copy
import re
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

S2_KEEP_BANDS = [
    "blue", "green", "red",
    "rededge1", "rededge2", "rededge3",
    "nir", "nir08", "swir16", "swir22",
]
S1_BANDS = ["vv", "vh"]
S1_SINGLE_PREFIX = "S1_1km_"
S1_MULTIDAY_PREFIX = "S1_multiday_1km_"
# Multi-day parquets hold N chronologically ordered acquisitions (``vv_dk`` / ``vh_dk``).
S1_MULTIDAY_N_DAYS = 4
S1_MULTIDAY_STACK_CHANNELS = 2 * S1_MULTIDAY_N_DAYS  # vv+vh per day → stereo / temporal depth

S2_COLUMNS = ["source_file", "row_index", "col_index"] + S2_KEEP_BANDS
S1_COLUMNS = ["source_file", "row_index", "col_index"] + S1_BANDS
GT_COLUMNS = ["source_file", "row_index", "col_index", "canopy_height_m"]

AE_FILE_RX = re.compile(r"^AEEmb_(\d+_\d+)_y(\d+)_patch10\.npz$")

# Long GT names: GT_1km_<res>_N_E_<north>_<east>_createdAt_...  (res is 10m, 5m, or 2_5m — do not split 2_5m on "_")
_GT_LONG_SOURCE_RX = re.compile(
    r"^GT_1km_(?:10m|5m|2_5m)_(\d+)_(\d+)_(\d+)_(\d+)"
)

ALL_VARIANTS = (
    "s2_only", "s1_only", "s1_s2",
    "ae_only", "ae_s1", "ae_s2", "ae_s1_s2",
)

# Parquet filename suffix → pixel size of each 1 km ground-truth patch (S2/S1/AE stay 100² at 10 m)
GT_GRID_BY_SUFFIX: dict[str, int] = {
    "10m": 100,
    "5m": 200,
    "2_5m": 400,
}


def gt_grid_size(gt_suffix: str) -> int:
    if gt_suffix not in GT_GRID_BY_SUFFIX:
        raise ValueError(f"Unknown gt_suffix {gt_suffix!r}; expected one of {sorted(GT_GRID_BY_SUFFIX)}")
    return GT_GRID_BY_SUFFIX[gt_suffix]


def _read_parquet_columns(path: Path | str, columns: list[str]) -> pd.DataFrame:
    """Read selected columns from parquet.

    Some files trigger PyArrow errors on *projected* reads (e.g. ``Malformed levels``
    with mismatched repetition metadata). Prefer ``columns=`` for speed; fall back to
    a full read + subset, then DuckDB if neither works.
    """
    path = Path(path)
    try:
        return pd.read_parquet(path, columns=columns)
    except OSError:
        pass
    try:
        full = pd.read_parquet(path)
    except OSError:
        full = None
    if full is not None:
        missing = [c for c in columns if c not in full.columns]
        if missing:
            raise KeyError(f"{path.name}: parquet missing columns {missing}")
        return full[columns]
    try:
        import duckdb
    except ImportError as _err:
        raise OSError(
            f"Cannot read {path} with pandas/pyarrow. Install duckdb (pip install duckdb) "
            "or fix/regenerate the parquet file."
        ) from _err
    cols_sql = ", ".join(f'"{c}"' for c in columns)
    esc = str(path.resolve()).replace("'", "''")
    return duckdb.sql(f"SELECT {cols_sql} FROM read_parquet('{esc}')").df()


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _assert_file(p: Path) -> None:
    assert p.exists(), f"Missing required file: {p}"


def _block_row(block_id: str) -> int:
    return int(block_id.split("_")[0])


def _variants_need_ae(variants: list[str] | tuple[str, ...]) -> bool:
    return any("ae" in v for v in variants)


def _parse_tile_row_col_from_s2_source(source_file: str) -> tuple[int, int]:
    parts = source_file.split("_")
    return int(parts[-2]), int(parts[-1])


def _build_gt_tile_map(gt_df: pd.DataFrame, block_id: str) -> dict[tuple[int, int], str]:
    N, E = map(int, block_id.split("_"))
    tile_map: dict[tuple[int, int], str] = {}
    for sf in gt_df["source_file"].unique():
        s = str(sf)
        m = _GT_LONG_SOURCE_RX.match(s)
        if m:
            n, e, north_tile, east_tile = map(int, m.groups())
        else:
            t = s.split("_")
            if len(t) == 4:
                n, e = int(t[0]), int(t[1])
                north_tile, east_tile = int(t[2]), int(t[3])
            else:
                raise AssertionError(f"Unexpected GT source_file format: {sf}")
        assert (n, e) == (N, E), f"GT block mismatch in {sf}: expected {block_id}"
        row_off = (N * 10 + 9) - north_tile
        col_off = east_tile - E * 10
        assert 0 <= row_off <= 9 and 0 <= col_off <= 9
        tile_map[(row_off, col_off)] = sf
    assert len(tile_map) > 0, f"No GT tiles mapped for block {block_id}"
    return tile_map


def reconstruct_2d_from_df(
    df: pd.DataFrame, value_col: str, *, grid_size: int | None = None,
) -> np.ndarray:
    df = df.sort_values(["row_index", "col_index"])
    h = int(df["row_index"].max()) + 1
    w = int(df["col_index"].max()) + 1
    if grid_size is not None and (h != grid_size or w != grid_size):
        raise ValueError(f"GT grid ({h},{w}) != expected {grid_size}×{grid_size}")
    return df[value_col].values.reshape(h, w).astype(np.float32)


def reconstruct_bands_from_df(
    df: pd.DataFrame, band_cols: list[str], *, grid_size: int | None = None,
) -> np.ndarray:
    df = df.sort_values(["row_index", "col_index"])
    h = int(df["row_index"].max()) + 1
    w = int(df["col_index"].max()) + 1
    if grid_size is not None and (h != grid_size or w != grid_size):
        raise ValueError(f"Raster grid ({h},{w}) != expected {grid_size}×{grid_size}")
    bands = []
    for col in band_cols:
        assert col in df.columns, f"Missing column {col}"
        bands.append(df[col].values.reshape(h, w).astype(np.float32))
    return np.stack(bands, axis=0)


def upsample_bilinear_hw(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """``arr`` shape ``(C, H, W)`` → bilinear resize to ``(C, out_h, out_w)``."""
    if arr.shape[-2] == out_h and arr.shape[-1] == out_w:
        return arr.astype(np.float32)
    t = torch.from_numpy(arr.astype(np.float32)[None, ...])
    u = F.interpolate(t, size=(out_h, out_w), mode="bilinear", align_corners=False)
    return u[0].numpy()


def normalize_s2(arr: np.ndarray) -> np.ndarray:
    mask = arr > 0
    if mask.any():
        p99 = float(np.percentile(arr[mask], 99))
        if p99 > 2.0:
            arr = arr / 10000.0
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def normalize_s1_db(arr: np.ndarray) -> np.ndarray:
    return np.clip((arr + 50.0) / 55.0, 0.0, 1.0).astype(np.float32)


def ae_tile_from_patches(
    patches: np.ndarray,
    tile_row: int,
    tile_col: int,
    n_ae: int,
    *,
    unit_range: bool = True,
) -> np.ndarray:
    """AlphaEarth patches → (n_ae, 100, 100).

    Always clip to ``[-2, 2]`` first (embedding convention).
    By default (``unit_range=True``), map that range affinely to ``[0, 1]`` so AE
    channels match S2/S1. Pass ``unit_range=False`` for legacy ``[-2, 2]`` tiles
    only (``build_all_tiles(..., ae_unit_range=False)``).
    """
    r0, c0 = tile_row * 10, tile_col * 10
    sel = patches[r0 : r0 + 10, c0 : c0 + 10]
    emb = sel.transpose(2, 0, 3, 1, 4).reshape(n_ae, 100, 100).astype(np.float32)
    emb = np.clip(emb, -2.0, 2.0)
    if unit_range:
        emb = (emb + 2.0) / 4.0
    return emb.astype(np.float32)


# ---------------------------------------------------------------------------
# Block / tile discovery
# ---------------------------------------------------------------------------

def _discover_block_ids_from_dir(dir_path: str, prefix: str, suffix: str) -> set[str]:
    blocks: set[str] = set()
    for p in Path(dir_path).glob(f"{prefix}*{suffix}"):
        block = p.name[len(prefix) : -len(suffix)]
        blocks.add(block)
    return blocks


_GT_BLOCK_ID_RX = re.compile(r"^\d+_\d+$")


def _discover_gt_block_ids(gt_dir: str, gt_suffix: str) -> set[str]:
    """Block ids that have ``GT_1km_<block>_<gt_suffix>.parquet``.

    When ``gt_suffix == "5m"``, files ending in ``_2_5m.parquet`` are excluded:
    those names also match a naive ``*_5m.parquet`` glob and would yield invalid
    block ids like ``612_68_2``.
    """
    prefix = "GT_1km_"
    ext = ".parquet"
    tail = f"_{gt_suffix}{ext}"
    blocks: set[str] = set()
    for p in Path(gt_dir).glob(f"{prefix}*{ext}"):
        name = p.name
        if gt_suffix == "5m" and name.endswith("_2_5m.parquet"):
            continue
        if not name.endswith(tail):
            continue
        block = name[len(prefix) : -len(tail)]
        if _GT_BLOCK_ID_RX.fullmatch(block):
            blocks.add(block)
    return blocks


def _discover_s1_block_ids(s1_dir: str, *, s1_use_multiday: bool) -> set[str]:
    prefix = S1_MULTIDAY_PREFIX if s1_use_multiday else S1_SINGLE_PREFIX
    return _discover_block_ids_from_dir(s1_dir, prefix, ".parquet")


def _discover_ae_file_map(ae_dir: str, embed_year: int) -> dict[str, dict]:
    by_block: dict[str, list[tuple[int, Path]]] = {}
    for p in Path(ae_dir).glob("AEEmb_*_patch10.npz"):
        m = AE_FILE_RX.match(p.name)
        if not m:
            continue
        block_id = m.group(1)
        year = int(m.group(2))
        by_block.setdefault(block_id, []).append((year, p))

    chosen: dict[str, dict] = {}
    for block_id, items in by_block.items():
        items = sorted(items)
        preferred = [it for it in items if it[0] == embed_year]
        year, path = preferred[-1] if preferred else items[-1]
        chosen[block_id] = {"year": year, "path": path}
    return chosen


def discover_available_blocks(
    s2_dir: str, s1_dir: str, gt_dir: str, ae_dir: str,
    gt_suffix: str, embed_year: int, variants: list[str],
    block_ids: list[str] | None = None,
    *,
    s1_use_multiday: bool = False,
) -> tuple[list[str], dict[str, dict]]:
    s2_blocks = _discover_block_ids_from_dir(s2_dir, "S2_1km_", ".parquet")
    s1_blocks = _discover_s1_block_ids(s1_dir, s1_use_multiday=s1_use_multiday)
    gt_blocks = _discover_gt_block_ids(gt_dir, gt_suffix)
    ae_map = _discover_ae_file_map(ae_dir, embed_year)

    blocks = s2_blocks & s1_blocks & gt_blocks
    if _variants_need_ae(variants):
        blocks &= set(ae_map.keys())
    if block_ids:
        blocks &= set(block_ids)

    blocks_sorted = sorted(blocks, key=lambda b: tuple(int(x) for x in b.split("_")))
    return blocks_sorted, ae_map


def _discover_s2_tile_positions(s2_df: pd.DataFrame) -> list[tuple[int, int]]:
    positions: list[tuple[int, int]] = []
    for sf in s2_df["source_file"].unique():
        tr, tc = _parse_tile_row_col_from_s2_source(sf)
        if 0 <= tr <= 9 and 0 <= tc <= 9:
            positions.append((tr, tc))
    return sorted(set(positions))


def build_tiles_for_block(
    block_id: str,
    s2_dir: str, s1_dir: str, gt_dir: str,
    gt_suffix: str,
    ae_bands: list[str], n_ae: int,
    max_tiles: int, seed: int,
    ae_info: dict | None = None,
    *,
    ae_year_from_map: int | None = None,
    ae_unit_range: bool = True,
    s1_use_multiday: bool = False,
    s1_multiday_day: int | None = None,
) -> list[dict]:
    s2_path = Path(s2_dir) / f"S2_1km_{block_id}.parquet"
    if s1_use_multiday:
        s1_path = Path(s1_dir) / f"{S1_MULTIDAY_PREFIX}{block_id}.parquet"
        if s1_multiday_day is None:
            s1_value_cols = [
                c
                for d in range(1, S1_MULTIDAY_N_DAYS + 1)
                for c in (f"vv_d{d}", f"vh_d{d}")
            ]
        else:
            if not (1 <= int(s1_multiday_day) <= S1_MULTIDAY_N_DAYS):
                raise ValueError(
                    f"s1_multiday_day must be 1..{S1_MULTIDAY_N_DAYS} or None (stack all), "
                    f"got {s1_multiday_day!r}"
                )
            d = int(s1_multiday_day)
            s1_value_cols = [f"vv_d{d}", f"vh_d{d}"]
        s1_read_columns = ["source_file", "row_index", "col_index"] + s1_value_cols
    else:
        s1_path = Path(s1_dir) / f"{S1_SINGLE_PREFIX}{block_id}.parquet"
        s1_read_columns = S1_COLUMNS
        s1_value_cols = list(S1_BANDS)
    gt_path = Path(gt_dir) / f"GT_1km_{block_id}_{gt_suffix}.parquet"
    _assert_file(s2_path); _assert_file(s1_path); _assert_file(gt_path)

    s2_df = _read_parquet_columns(s2_path, S2_COLUMNS)
    s1_df = _read_parquet_columns(s1_path, s1_read_columns)
    gt_df = _read_parquet_columns(gt_path, GT_COLUMNS)

    gt_tile_map = _build_gt_tile_map(gt_df, block_id)
    tile_positions = _discover_s2_tile_positions(s2_df)

    s1_sources = set(s1_df["source_file"].unique())
    s1_groups = {sf: g for sf, g in s1_df.groupby("source_file")}

    def _s1_day_finite(tr: int, tc: int) -> bool:
        if not s1_use_multiday:
            return True
        key = f"{block_id}_{tr}_{tc}"
        g = s1_groups[key]
        for col in s1_value_cols:
            if not np.isfinite(g[col].to_numpy(dtype=np.float64)).all():
                return False
        return True

    tile_ok = [
        (tr, tc) for tr, tc in tile_positions
        if f"{block_id}_{tr}_{tc}" in s1_sources and (tr, tc) in gt_tile_map and _s1_day_finite(tr, tc)
    ]
    tile_ok = sorted(tile_ok)
    if max_tiles and len(tile_ok) > max_tiles:
        rng = np.random.default_rng(seed + _block_row(block_id))
        idx = rng.choice(len(tile_ok), size=max_tiles, replace=False)
        tile_ok = sorted(tile_ok[i] for i in idx)

    s2_groups = {sf: g for sf, g in s2_df.groupby("source_file")}
    gt_groups = {sf: g for sf, g in gt_df.groupby("source_file")}

    g = gt_grid_size(gt_suffix)
    native = 100  # S2 / S1 / AE native 10 m grid per 1 km tile

    patches, ae_year = None, None
    if ae_info is not None:
        _assert_file(ae_info["path"])
        z = np.load(ae_info["path"])
        patches = z["patches"]
        ae_year = int(ae_info["year"])
        assert patches.shape[:2] == (100, 100)
        assert patches.shape[2] == n_ae, f"AE dim {patches.shape[2]} vs {n_ae}"
        if "embed_bands" in z:
            eb = [str(x) for x in z["embed_bands"]]
            assert eb == ae_bands, f"AE band order mismatch: {eb} vs {ae_bands}"
    elif ae_year_from_map is not None:
        # S1/S2-only variants: no AE tensors, but keep embedding-file year for temporal split.
        ae_year = int(ae_year_from_map)

    tiles: list[dict] = []
    for tr, tc in tile_ok:
        sf_key = f"{block_id}_{tr}_{tc}"
        gt_sf = gt_tile_map[(tr, tc)]
        s2_arr = normalize_s2(
            reconstruct_bands_from_df(s2_groups[sf_key], S2_KEEP_BANDS, grid_size=native)
        )
        s1_arr = normalize_s1_db(
            reconstruct_bands_from_df(s1_groups[sf_key], s1_value_cols, grid_size=native)
        )
        gt_arr = np.clip(
            reconstruct_2d_from_df(gt_groups[gt_sf], "canopy_height_m", grid_size=g),
            0.0,
            None,
        )
        ae_arr = (
            ae_tile_from_patches(patches, tr, tc, n_ae, unit_range=ae_unit_range)
            if patches is not None
            else None
        )

        if g != native:
            s2_arr = upsample_bilinear_hw(s2_arr, g, g)
            s1_arr = upsample_bilinear_hw(s1_arr, g, g)
            if ae_arr is not None:
                ae_arr = upsample_bilinear_hw(ae_arr, g, g)

        tiles.append({
            "block": block_id,
            "tile_row": tr, "tile_col": tc,
            "ae_year": ae_year,
            "gt_grid": g,
            "gt_suffix": gt_suffix,
            "s2": s2_arr.astype(np.float16),
            "s1": s1_arr.astype(np.float16),
            "ae": ae_arr.astype(np.float16) if ae_arr is not None else None,
            "gt": gt_arr.astype(np.float32),
        })
    return tiles


def build_all_tiles(
    *,
    s2_dir: str, s1_dir: str, gt_dir: str, ae_dir: str,
    gt_suffix: str, ae_bands: list[str],
    embed_year: int, variants: list[str],
    block_ids: list[str] | None = None,
    max_tiles_per_block: int = 100, seed: int = 0,
    ae_unit_range: bool = True,
    only_ae_year: int | None = None,
    max_blocks: int | None = None,
    s1_use_multiday: bool = False,
    s1_multiday_day: int | None = None,
    verbose: bool = True,
) -> tuple[list[dict], dict[str, dict]]:
    """Discover blocks and build all tiles.

    Returns ``(all_tiles, ae_file_map)``.

    ``ae_unit_range`` (default ``True``) maps AE to ``[0, 1]`` like S2/S1; set
    ``False`` for legacy ``[-2, 2]`` only.

    If ``only_ae_year`` is set, only blocks whose *chosen* AlphaEarth inventory
    year (see :func:`_discover_ae_file_map`) equals that value are loaded.
    Use this for **temporal test-only** evaluation so train/val blocks (other
    AE years) never touch disk. Training / val diagnostics should omit this.

    If ``max_blocks`` is set (after ``only_ae_year`` filtering), only the first
    ``max_blocks`` blocks in sorted order are built — for fast inference on a
    subset of the test split.

    ``verbose=False`` suppresses per-block and summary ``print`` output (e.g.
    batched evaluation scripts).

    ``s1_use_multiday`` (default ``False``) reads ``S1_multiday_1km_{block}.parquet``
    from ``s1_dir``. With ``s1_multiday_day=None`` (default), stacks **all** days as
    ``vv_d1, vh_d1, …, vv_d4/vh_d4`` → **8** SAR channels (temporal / stereo depth).
    With ``s1_multiday_day=k`` (1–4), uses only that day as **2** channels (same order
    as single-day ``vv`` / ``vh``). Tiles with non-finite values in any *used* SAR
    column are skipped.
    """
    n_ae = len(ae_bands)
    blocks, ae_map = discover_available_blocks(
        s2_dir, s1_dir, gt_dir, ae_dir, gt_suffix, embed_year, variants, block_ids,
        s1_use_multiday=s1_use_multiday,
    )
    if only_ae_year is not None:
        blocks = [
            bid
            for bid in blocks
            if (meta := ae_map.get(bid)) is not None
            and int(meta["year"]) == int(only_ae_year)
        ]
    if max_blocks is not None and max_blocks > 0:
        blocks = blocks[: int(max_blocks)]
    need_ae = _variants_need_ae(variants)
    all_tiles: list[dict] = []
    for bid in blocks:
        ae_info = ae_map.get(bid) if need_ae else None
        meta = ae_map.get(bid)
        yr_meta = int(meta["year"]) if meta else None
        bt = build_tiles_for_block(
            bid, s2_dir, s1_dir, gt_dir, gt_suffix,
            ae_bands, n_ae, max_tiles_per_block, seed, ae_info,
            ae_year_from_map=None if ae_info is not None else yr_meta,
            ae_unit_range=ae_unit_range,
            s1_use_multiday=s1_use_multiday,
            s1_multiday_day=s1_multiday_day,
        )
        if verbose:
            print(f"  block {bid}: {len(bt)} tiles" + (f"  (AE y{ae_info['year']})" if ae_info else ""))
        all_tiles.extend(bt)
    _g = gt_grid_size(gt_suffix)
    if verbose:
        print(
            f"Total tiles: {len(all_tiles)}  (GT grid {_g}×{_g}, suffix `_{gt_suffix}`"
            + ("" if ae_unit_range else ", AE legacy [-2,2] only")
            + (
                ", S1 multiday stack (8 ch)"
                if s1_use_multiday and s1_multiday_day is None
                else f", S1 multiday d{s1_multiday_day} (2 ch)"
                if s1_use_multiday
                else ""
            )
            + ")"
        )
    return all_tiles, ae_map


def assign_train_val_split(
    trainval_tiles: list[dict],
    *,
    seed: int,
    n_folds: int,
    fold_index: int,
    val_frac: float = 15 / 85,
) -> tuple[list[dict], list[dict], str]:
    """Split *trainval* tiles into train and validation.

    - ``n_folds <= 1``: shuffle tiles and hold out ``val_frac`` for validation
      (approximately 70/15 of *all* tiles when test is 15%).
    - ``n_folds > 1``: **block-stratified K-fold** — shuffle blocks, split into
      ``n_folds`` groups; validation = tiles whose block is in fold
      ``fold_index % n_folds``. Requires at least ``n_folds`` distinct blocks.

    Returns ``(train_tiles, val_tiles, description)``.
    """
    if n_folds <= 1:
        rng = np.random.default_rng(seed)
        tv = list(trainval_tiles)
        rng.shuffle(tv)
        n_val = max(1, int(len(tv) * val_frac))
        val_tiles = tv[:n_val]
        train_tiles = tv[n_val:]
        desc = (
            f"Random tile split: {len(train_tiles):,} train / {len(val_tiles):,} val "
            f"(~{(1 - val_frac) * 100:.0f}% / ~{val_frac * 100:.0f}% of train+val pool)"
        )
        return train_tiles, val_tiles, desc

    blocks = list({t["block"] for t in trainval_tiles})
    rng = np.random.default_rng(seed)
    rng.shuffle(blocks)
    if len(blocks) < n_folds:
        raise ValueError(
            f"K-fold requires at least {n_folds} distinct blocks in train+val, got {len(blocks)}"
        )
    folds = np.array_split(np.array(blocks, dtype=object), n_folds)
    fi = fold_index % n_folds
    val_blocks = set(folds[fi].tolist())
    train_tiles = [t for t in trainval_tiles if t["block"] not in val_blocks]
    val_tiles = [t for t in trainval_tiles if t["block"] in val_blocks]
    desc = (
        f"K-fold (block-stratified): fold **{fi + 1}/{n_folds}**, "
        f"{len(val_blocks)} val blocks, {len(train_tiles):,} train tiles, {len(val_tiles):,} val tiles"
    )
    return train_tiles, val_tiles, desc


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PatchAugmentation:
    """Random spatial + radiometric augmentation for (x, gt) tensor pairs."""

    def __init__(
        self, *,
        hflip: bool = True, vflip: bool = True, rot90: bool = True,
        brightness: float = 0.1, noise_std: float = 0.01,
        channel_drop_prob: float = 0.0,
    ):
        self.hflip = hflip
        self.vflip = vflip
        self.rot90 = rot90
        self.brightness = brightness
        self.noise_std = noise_std
        self.channel_drop_prob = channel_drop_prob

    def __call__(
        self, x: torch.Tensor, gt: torch.Tensor, s2_slice: slice | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.hflip and torch.rand(1) > 0.5:
            x, gt = torch.flip(x, [-1]), torch.flip(gt, [-1])
        if self.vflip and torch.rand(1) > 0.5:
            x, gt = torch.flip(x, [-2]), torch.flip(gt, [-2])
        if self.rot90:
            k = torch.randint(0, 4, (1,)).item()
            if k:
                x, gt = torch.rot90(x, k, [-2, -1]), torch.rot90(gt, k, [-2, -1])
        if s2_slice is not None and s2_slice.stop > s2_slice.start:
            s2 = x[s2_slice]
            if self.brightness > 0:
                s2 = (s2 * (1 + (torch.rand(1) * 2 - 1) * self.brightness)).clamp(0, 1)
            if self.noise_std > 0:
                s2 = (s2 + torch.randn_like(s2) * self.noise_std).clamp(0, 1)
            if self.channel_drop_prob > 0 and torch.rand(1) < self.channel_drop_prob:
                s2[torch.randint(0, s2.shape[0], (1,)).item()] = 0.0
            x = x.clone()
            x[s2_slice] = s2
        return x, gt


class ModalDataset(Dataset):
    """Wraps a list of tile dicts for a specific modality *variant*."""

    def __init__(
        self,
        tiles: list[dict],
        variant: str,
        n_ae: int = 10,
        augment: bool = False,
        aug_kwargs: dict | None = None,
    ):
        assert variant in ALL_VARIANTS, f"Unknown variant {variant!r}"
        self.tiles = tiles
        self.variant = variant
        self.n_s2 = len(S2_KEEP_BANDS)
        self.n_ae = n_ae
        if "s1" in variant:
            if tiles:
                s1 = tiles[0].get("s1")
                self.n_s1 = int(s1.shape[0]) if s1 is not None else len(S1_BANDS)
            else:
                self.n_s1 = len(S1_BANDS)
        else:
            self.n_s1 = len(S1_BANDS)
        self.aug = PatchAugmentation(**(aug_kwargs or {})) if augment else None

        ch_map = {
            "s2_only":  (self.n_s2, slice(0, self.n_s2)),
            "s1_only":  (self.n_s1, None),
            "s1_s2":    (self.n_s1 + self.n_s2, slice(self.n_s1, self.n_s1 + self.n_s2)),
            "ae_only":  (self.n_ae, None),
            "ae_s1":    (self.n_ae + self.n_s1, None),
            "ae_s2":    (self.n_ae + self.n_s2, slice(self.n_ae, self.n_ae + self.n_s2)),
            "ae_s1_s2": (self.n_ae + self.n_s1 + self.n_s2,
                         slice(self.n_ae + self.n_s1, self.n_ae + self.n_s1 + self.n_s2)),
        }
        self.in_channels, self.s2_slice = ch_map[variant]

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.tiles[idx]
        parts: list[np.ndarray] = []
        if "ae" in self.variant:
            parts.append(t["ae"].astype(np.float32))
        if "s1" in self.variant:
            parts.append(t["s1"].astype(np.float32))
        if "s2" in self.variant:
            parts.append(t["s2"].astype(np.float32))

        # Special cases for single-modality
        if self.variant == "s2_only":
            parts = [t["s2"].astype(np.float32)]
        elif self.variant == "s1_only":
            parts = [t["s1"].astype(np.float32)]
        elif self.variant == "ae_only":
            parts = [t["ae"].astype(np.float32)]

        x = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        x_t = torch.from_numpy(x)
        gt_t = torch.from_numpy(t["gt"].astype(np.float32)[None, :, :])
        if self.aug:
            x_t, gt_t = self.aug(x_t, gt_t, self.s2_slice)
        return x_t, gt_t


# ---------------------------------------------------------------------------
# Height-bin weighter
# ---------------------------------------------------------------------------

class HeightBinWeighter:
    """Inverse-sqrt-frequency loss weighting across canopy-height bins.

    Bins are chosen so every bin has enough samples to matter:
      0–2 m   bare / low ground
      2–5 m   shrubs / young trees
      5–10 m  medium canopy
      10–20 m tall canopy
      20+ m   very tall canopy (merged — too few samples to split further)

    Weighting uses ``1 / sqrt(freq)`` instead of raw ``1 / freq`` so rare bins
    are upweighted without zeroing out common bins.  A finite ``max_ratio``
    cap prevents any single bin from dominating the loss; pass ``inf`` or a
    non-positive value to disable the upper cap (weights still ≥ 1 after
    normalisation to min).
    """

    EDGES = np.array([0, 2, 5, 10, 20, 100], dtype=np.float32)

    def __init__(self, max_ratio: float = 10.0) -> None:
        self.w: torch.Tensor | None = None
        self.et = torch.tensor(self.EDGES[1:])
        self.max_ratio = max_ratio

    def fit_tiles(self, tiles: list[dict], max_n: int | None = None) -> str:
        """Compute sqrt-inverse-frequency weights.  Returns a summary string."""
        import math

        h: list[np.ndarray] = []
        n = min(max_n or len(tiles), len(tiles))
        for i in tqdm(range(n), desc="Bin stats"):
            h.append(np.asarray(tiles[i]["gt"], dtype=np.float32).ravel())
        h_all = np.concatenate(h)
        h_all = h_all[h_all >= 0]
        c, _ = np.histogram(h_all, self.EDGES)
        f = np.clip(c / c.sum(), 1e-6, None)

        iw = 1.0 / np.sqrt(f)
        iw /= iw.min()                              # min weight = 1
        if math.isfinite(self.max_ratio) and self.max_ratio > 0:
            iw = np.clip(iw, 1.0, self.max_ratio)   # cap outlier bins
        else:
            iw = np.maximum(iw, 1.0)
        iw /= iw.mean()                             # normalise so mean ≈ 1

        self.w = torch.tensor(iw, dtype=torch.float32)
        lines: list[str] = []
        for lo, hi, ct, wt in zip(self.EDGES, self.EDGES[1:], c, iw):
            label = f"{lo:>4.0f}–{hi:<4.0f}" if hi < 100 else f"{lo:>4.0f}+   "
            lines.append(f"  {label} m  n={ct:>10,}  w={wt:.2f}")
        return "\n".join(lines)

    def __call__(self, gt: torch.Tensor) -> torch.Tensor:
        idx = torch.bucketize(gt, self.et.to(gt.device)).clamp(0, len(self.w) - 1)
        return self.w.to(gt.device)[idx]


# ---------------------------------------------------------------------------
# Loss + training primitives
# ---------------------------------------------------------------------------

def make_loss(loss_fn: str = "mse") -> nn.Module:
    return {
        "mse": nn.MSELoss,
        "huber": lambda **k: nn.HuberLoss(delta=2.0, **k),
        "mae": nn.L1Loss,
    }[loss_fn](reduction="none")


def make_lr_scheduler(
    opt: torch.optim.Optimizer,
    cfg: dict[str, Any],
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Build an epoch-level LR scheduler from notebook-style ``cfg`` keys.

    Supported ``cfg['scheduler']``: ``none``, ``cosine``, ``cosine_warmup``,
    ``step``, ``exponential``, ``plateau`` (validation MAE; call
    :func:`lr_scheduler_step` with ``val_mae=`` each epoch).
    """
    from torch.optim.lr_scheduler import (
        CosineAnnealingLR,
        ExponentialLR,
        LinearLR,
        ReduceLROnPlateau,
        SequentialLR,
        StepLR,
    )

    kind = cfg["scheduler"]
    if kind == "none":
        return None

    epochs = int(cfg["epochs"])
    lr = float(cfg["lr"])
    min_lr = lr * float(cfg.get("scheduler_min_lr_frac", 0.01))

    if kind == "cosine":
        return CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=min_lr)

    if kind == "cosine_warmup":
        wf = float(cfg.get("lr_warmup_frac", 0.1))
        wu = max(0, min(epochs - 1, int(round(epochs * wf))))
        if wu <= 0 or epochs <= 1:
            return CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=min_lr)
        warm = LinearLR(opt, start_factor=0.01, end_factor=1.0, total_iters=wu)
        cos_t = max(1, epochs - wu)
        cos = CosineAnnealingLR(opt, T_max=cos_t, eta_min=min_lr)
        return SequentialLR(opt, schedulers=[warm, cos], milestones=[wu])

    if kind == "step":
        step = int(cfg.get("scheduler_step_size", 15))
        gamma = float(cfg.get("scheduler_step_gamma", 0.5))
        return StepLR(opt, step_size=max(1, step), gamma=gamma)

    if kind == "exponential":
        gamma = float(cfg.get("scheduler_exp_gamma", 0.95))
        return ExponentialLR(opt, gamma=min(0.9999, max(0.5, gamma)))

    if kind == "plateau":
        patience = int(cfg.get("scheduler_plateau_patience", 3))
        factor = float(cfg.get("scheduler_plateau_factor", 0.5))
        return ReduceLROnPlateau(
            opt, mode="min", factor=factor, patience=max(0, patience), min_lr=min_lr
        )

    raise ValueError(f"Unknown scheduler {kind!r}")


def lr_scheduler_step(
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    *,
    val_mae: float | None = None,
) -> None:
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        if val_mae is not None:
            scheduler.step(val_mae)
    else:
        scheduler.step()


def _edge_weighted_gradient_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Match finite-difference gradients, emphasising canopy edges.

    The weight map is derived from the GT gradient magnitude so flatter areas
    still contribute, while sharp transitions receive stronger supervision.
    """
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    gt_dx = gt[..., :, 1:] - gt[..., :, :-1]
    gt_dy = gt[..., 1:, :] - gt[..., :-1, :]

    gt_dx_mag = gt_dx.abs()
    gt_dy_mag = gt_dy.abs()
    w_dx = 1.0 + gt_dx_mag / gt_dx_mag.mean().clamp_min(1e-6)
    w_dy = 1.0 + gt_dy_mag / gt_dy_mag.mean().clamp_min(1e-6)

    loss_dx = (pred_dx - gt_dx).abs() * w_dx
    loss_dy = (pred_dy - gt_dy).abs() * w_dy
    return 0.5 * (loss_dx.mean() + loss_dy.mean())


def train_epoch(
    model: nn.Module,
    dl: DataLoader,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    lfn: nn.Module,
    device: torch.device,
    bw: HeightBinWeighter | None = None,
    mixed_precision: bool = False,
    gradient_clip: float = 1.0,
    grad_lambda: float = 0.0,
    bias_lambda: float = 0.0,
) -> float:
    model.train()
    amp = mixed_precision and device.type == "cuda"
    losses: list[float] = []
    for x, gt in dl:
        x, gt = x.to(device), gt.to(device)
        with torch.amp.autocast(device.type, enabled=amp):
            p = model(x)
            if p.shape != gt.shape:
                p = F.interpolate(p, gt.shape[-2:], mode="bilinear", align_corners=False)
            px = lfn(p, gt)
            if bw is not None and bw.w is not None:
                px = px * bw(gt)
            loss = px.mean()
            if grad_lambda > 0:
                loss = loss + grad_lambda * _edge_weighted_gradient_loss(p, gt)
            if bias_lambda > 0:
                loss = loss + bias_lambda * (p.mean() - gt.mean()).square()
        opt.zero_grad()
        if amp:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            opt.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dl: DataLoader,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    preds, gts = [], []
    for bi, (x, gt) in enumerate(dl):
        if max_batches is not None and bi >= max_batches:
            break
        p = model(x.to(device))
        if p.shape != gt.shape:
            p = F.interpolate(p, gt.shape[-2:], mode="bilinear", align_corners=False)
        preds.append(p.cpu().numpy())
        gts.append(gt.numpy())

    if not preds:
        warnings.warn(
            "evaluate: no batches (empty val/test split or dataset length 0). "
            "Returning NaN metrics.",
            stacklevel=2,
        )
        return dict(
            MAE=float("nan"),
            RMSE=float("nan"),
            ME=float("nan"),
            R2=float("nan"),
            MAE_veg=float("nan"),
        )

    pf = np.concatenate([a.ravel() for a in preds])
    gf = np.concatenate([a.ravel() for a in gts])
    m = gf >= 0
    p, g = pf[m], gf[m]
    vm = g >= 2
    return dict(
        MAE=float(mean_absolute_error(g, p)),
        RMSE=float(np.sqrt(mean_squared_error(g, p))),
        ME=float(np.mean(p - g)),
        R2=float(r2_score(g, p)) if len(g) > 1 else float("nan"),
        MAE_veg=float(mean_absolute_error(g[vm], p[vm])) if vm.sum() > 0 else float("nan"),
    )


# Headline metrics in ``models/analysis/testset_residuals_by_resolution.py`` (vegetation mask).
RESIDUALS_VEG_HEIGHT_MIN_M = 1.5
RESIDUALS_HIGH_GT_THRESHOLDS = (5, 10, 15, 20, 25, 30)


@torch.no_grad()
def evaluate_residuals_style(
    model: nn.Module,
    dl: DataLoader,
    device: torch.device,
    *,
    max_batches: int | None = None,
    veg_height_min_m: float = RESIDUALS_VEG_HEIGHT_MIN_M,
    high_gt_thresholds: tuple[int, ...] = RESIDUALS_HIGH_GT_THRESHOLDS,
) -> dict[str, Any]:
    """Same aggregation as the **testset residual diagnostics** marimo app.

    - **MAE / RMSE / ME / R²:** pixels with finite pred & GT, ``GT >= 0``, and **GT ≥ veg_height_min_m**
      (default **1.5 m**, literature-style exclusion of very low vegetation).
    - **MAE_veg:** same pool, subset **GT ≥ 2 m** (``MAE_veg`` in ``CONFIG.md``).
    - **mae_by_gt_floor:** MAE on pixels with **GT strictly above** each threshold in
      ``high_gt_thresholds`` (same pool as above).
    """
    preds: list[np.ndarray] = []
    gts: list[np.ndarray] = []
    for bi, (x, gt) in enumerate(dl):
        if max_batches is not None and bi >= max_batches:
            break
        p = model(x.to(device))
        if p.shape != gt.shape:
            p = F.interpolate(p, gt.shape[-2:], mode="bilinear", align_corners=False)
        preds.append(p.cpu().numpy().ravel())
        gts.append(gt.numpy().ravel())

    if not preds:
        nanf = float("nan")
        out_nan: dict[str, Any] = {
            "MAE": nanf,
            "RMSE": nanf,
            "ME": nanf,
            "R2": nanf,
            "MAE_veg": nanf,
            "n_pixels_ge_veg_min": 0,
            "mae_by_gt_floor": {t: nanf for t in high_gt_thresholds},
        }
        warnings.warn(
            "evaluate_residuals_style: no batches; returning NaN metrics.",
            stacklevel=2,
        )
        return out_nan

    p = np.concatenate(preds)
    g = np.concatenate(gts)
    m_all = np.isfinite(g) & np.isfinite(p) & (g >= 0.0)
    m = m_all & (g >= veg_height_min_m)
    p_f = p[m]
    g_f = g[m]
    residual = p_f - g_f
    if residual.size == 0:
        nanf = float("nan")
        return {
            "MAE": nanf,
            "RMSE": nanf,
            "ME": nanf,
            "R2": nanf,
            "MAE_veg": nanf,
            "n_pixels_ge_veg_min": 0,
            "mae_by_gt_floor": {t: nanf for t in high_gt_thresholds},
        }

    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    me = float(np.mean(residual))
    r2 = float(r2_score(g_f, p_f)) if g_f.size > 1 else float("nan")
    veg2 = g_f >= 2.0
    mae_veg = (
        float(np.mean(np.abs(residual[veg2])))
        if np.any(veg2)
        else float("nan")
    )
    mae_by_gt_floor: dict[int, float] = {}
    for t in high_gt_thresholds:
        floor_m = g_f > float(t)
        mae_by_gt_floor[t] = (
            float(np.mean(np.abs(residual[floor_m])))
            if np.any(floor_m)
            else float("nan")
        )

    return dict(
        MAE=mae,
        RMSE=rmse,
        ME=me,
        R2=r2,
        MAE_veg=mae_veg,
        n_pixels_ge_veg_min=int(residual.size),
        mae_by_gt_floor=mae_by_gt_floor,
    )


def _tile_id_v2(t: dict) -> str:
    return f"{t['block']}_{int(t['tile_row'])}_{int(t['tile_col'])}"


@torch.no_grad()
def evaluate_residuals_style_and_building_excluded(
    model: nn.Module,
    dl: DataLoader,
    device: torch.device,
    test_tiles: list[dict],
    building_mask_by_tile: dict[str, np.ndarray] | None,
    *,
    veg_height_min_m: float = RESIDUALS_VEG_HEIGHT_MIN_M,
    high_gt_thresholds: tuple[int, ...] = RESIDUALS_HIGH_GT_THRESHOLDS,
    max_batches: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Single ``DataLoader`` pass combining :func:`evaluate_residuals_style` + building-mask subset metrics.

    Training scripts historically called both helpers sequentially (two full forward passes).
    This merges them into one pass over matching batches/tiles.
    """
    preds: list[np.ndarray] = []
    gts: list[np.ndarray] = []
    bdict = building_mask_by_tile or {}
    tile_i = 0
    a0p: list[np.ndarray] = []
    a0g: list[np.ndarray] = []
    a15p: list[np.ndarray] = []
    a15g: list[np.ndarray] = []

    for bi, (x, gt) in enumerate(dl):
        if max_batches is not None and bi >= max_batches:
            break
        p = model(x.to(device))
        if p.shape != gt.shape:
            p = F.interpolate(p, gt.shape[-2:], mode="bilinear", align_corners=False)
        p_np = p.detach().cpu().numpy()
        g_np = gt.detach().cpu().numpy()
        preds.append(p_np.ravel())
        gts.append(g_np.ravel())

        if bdict:
            B = int(x.shape[0])
            for j in range(B):
                if tile_i >= len(test_tiles):
                    break
                t = test_tiles[tile_i]
                tile_i += 1
                tid = _tile_id_v2(t)
                g2 = np.asarray(g_np[j, 0], dtype=np.float32)
                p2 = np.asarray(p_np[j, 0], dtype=np.float32)
                b2 = bdict.get(tid)
                if b2 is None or tuple(b2.shape) != tuple(g2.shape):
                    b2 = np.zeros_like(g2, dtype=bool)
                b2 = np.asarray(b2, dtype=bool)
                p_r = p2.ravel()
                g_r = g2.ravel()
                b_r = b2.ravel()
                m0 = (
                    np.isfinite(g_r)
                    & np.isfinite(p_r)
                    & (g_r >= 0.0)
                    & (~b_r)
                )
                m15 = m0 & (g_r >= float(veg_height_min_m))
                if m0.any():
                    a0p.append(p_r[m0].astype(np.float64))
                    a0g.append(g_r[m0].astype(np.float64))
                if m15.any():
                    a15p.append(p_r[m15].astype(np.float64))
                    a15g.append(g_r[m15].astype(np.float64))

    nanf = float("nan")
    out_nan_rs: dict[str, Any] = {
        "MAE": nanf,
        "RMSE": nanf,
        "ME": nanf,
        "R2": nanf,
        "MAE_veg": nanf,
        "n_pixels_ge_veg_min": 0,
        "mae_by_gt_floor": {t: nanf for t in high_gt_thresholds},
    }

    if not preds:
        warnings.warn(
            "evaluate_residuals_style_and_building_excluded: no batches; returning NaN residuals_style.",
            stacklevel=2,
        )
        ex_nan = (
            {
                "all_gt_ge_0": {
                    "MAE": nanf,
                    "RMSE": nanf,
                    "R2": nanf,
                    "MAE_veg": nanf,
                    "n_pixels": 0,
                },
                "gt_ge1_5m": {
                    "MAE": nanf,
                    "RMSE": nanf,
                    "ME": nanf,
                    "R2": nanf,
                    "MAE_veg": nanf,
                    "n_pixels": 0,
                    "mae_by_gt_floor": {k: nanf for k in high_gt_thresholds},
                },
            }
            if bdict
            else None
        )
        return out_nan_rs, ex_nan

    p_cat = np.concatenate(preds)
    g_cat = np.concatenate(gts)
    m_all = np.isfinite(g_cat) & np.isfinite(p_cat) & (g_cat >= 0.0)
    m = m_all & (g_cat >= veg_height_min_m)
    p_f = p_cat[m]
    g_f = g_cat[m]
    residual = p_f - g_f
    if residual.size == 0:
        rs = dict(out_nan_rs)
        rs_ex = None
        if bdict:
            rs_ex = {
                "all_gt_ge_0": {
                    "MAE": nanf,
                    "RMSE": nanf,
                    "R2": nanf,
                    "MAE_veg": nanf,
                    "n_pixels": 0,
                },
                "gt_ge1_5m": {
                    "MAE": nanf,
                    "RMSE": nanf,
                    "ME": nanf,
                    "R2": nanf,
                    "MAE_veg": nanf,
                    "n_pixels": 0,
                    "mae_by_gt_floor": {k: nanf for k in high_gt_thresholds},
                },
            }
        return rs, rs_ex

    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    me = float(np.mean(residual))
    r2 = float(r2_score(g_f, p_f)) if g_f.size > 1 else float("nan")
    veg2 = g_f >= 2.0
    mae_veg = (
        float(np.mean(np.abs(residual[veg2])))
        if np.any(veg2)
        else float("nan")
    )
    mae_by_gt_floor_rs: dict[int, float] = {}
    for t in high_gt_thresholds:
        floor_m = g_f > float(t)
        mae_by_gt_floor_rs[int(t)] = (
            float(np.mean(np.abs(residual[floor_m])))
            if np.any(floor_m)
            else float("nan")
        )

    residuals_style = dict(
        MAE=mae,
        RMSE=rmse,
        ME=me,
        R2=r2,
        MAE_veg=mae_veg,
        n_pixels_ge_veg_min=int(residual.size),
        mae_by_gt_floor=mae_by_gt_floor_rs,
    )

    if not bdict:
        return residuals_style, None

    if not a0p:
        return residuals_style, {
            "all_gt_ge_0": {
                "MAE": nanf,
                "RMSE": nanf,
                "R2": nanf,
                "MAE_veg": nanf,
                "n_pixels": 0,
            },
            "gt_ge1_5m": {
                "MAE": nanf,
                "RMSE": nanf,
                "ME": nanf,
                "R2": nanf,
                "MAE_veg": nanf,
                "n_pixels": 0,
                "mae_by_gt_floor": {k: nanf for k in high_gt_thresholds},
            },
        }

    p0 = np.concatenate(a0p)
    g0 = np.concatenate(a0g)
    r0 = p0 - g0
    mae0 = float(mean_absolute_error(g0, p0))
    rmse0 = float(np.sqrt(mean_squared_error(g0, p0)))
    r2_0 = float(r2_score(g0, p0)) if p0.size > 1 else float("nan")
    veg2b = g0 >= 2.0
    mae_veg_0 = (
        float(np.mean(np.abs(r0[veg2b]))) if np.any(veg2b) else float("nan")
    )
    all_ge0 = {
        "MAE": mae0,
        "RMSE": rmse0,
        "R2": r2_0,
        "MAE_veg": mae_veg_0,
        "n_pixels": int(p0.size),
    }

    if not a15p:
        return residuals_style, {
            "all_gt_ge_0": all_ge0,
            "gt_ge1_5m": {
                "MAE": nanf,
                "RMSE": nanf,
                "ME": nanf,
                "R2": nanf,
                "MAE_veg": nanf,
                "n_pixels": 0,
                "mae_by_gt_floor": {k: nanf for k in high_gt_thresholds},
            },
        }

    p1 = np.concatenate(a15p)
    g1 = np.concatenate(a15g)
    r1 = p1 - g1
    mae1 = float(np.mean(np.abs(r1)))
    rmse1 = float(np.sqrt(np.mean(r1**2)))
    me1 = float(np.mean(r1))
    r2_1 = float(r2_score(g1, p1)) if p1.size > 1 else float("nan")
    veg2c = g1 >= 2.0
    mae_veg_1 = (
        float(np.mean(np.abs(r1[veg2c]))) if np.any(veg2c) else float("nan")
    )
    mae_by_gt_floor_ex: dict[int, float] = {}
    for t in high_gt_thresholds:
        fl = g1 > float(t)
        mae_by_gt_floor_ex[int(t)] = (
            float(np.mean(np.abs(r1[fl]))) if np.any(fl) else float("nan")
        )

    test_excl = {
        "all_gt_ge_0": all_ge0,
        "gt_ge1_5m": {
            "MAE": mae1,
            "RMSE": rmse1,
            "ME": me1,
            "R2": r2_1,
            "MAE_veg": mae_veg_1,
            "n_pixels": int(p1.size),
            "mae_by_gt_floor": mae_by_gt_floor_ex,
        },
    }
    return residuals_style, test_excl


@torch.no_grad()
def test_metrics_excluding_building_pixels(
    model: nn.Module,
    dl: DataLoader,
    device: torch.device,
    test_tiles: list[dict],
    building_mask_by_tile: dict[str, np.ndarray] | None,
    *,
    veg_height_min_m: float = RESIDUALS_VEG_HEIGHT_MIN_M,
    high_gt_thresholds: tuple[int, ...] = RESIDUALS_HIGH_GT_THRESHOLDS,
) -> dict[str, Any] | None:
    """Test metrics on pixels **not** on building footprints (mask True = building, excluded).

    Mirrors :func:`evaluate` (all finite GT >= 0) and :func:`evaluate_residuals_style`
    (GT >= ``veg_height_min_m``) but drops building pixels. Returns ``None`` if
    ``building_mask_by_tile`` is empty (caller should treat excl. metrics as N/A).
    """
    bdict = building_mask_by_tile or {}
    if not bdict:
        return None

    tile_i = 0
    a0p: list[np.ndarray] = []
    a0g: list[np.ndarray] = []
    a15p: list[np.ndarray] = []
    a15g: list[np.ndarray] = []
    for _bi, (x, gt) in enumerate(dl):
        p = model(x.to(device))
        if p.shape != gt.shape:
            p = F.interpolate(p, gt.shape[-2:], mode="bilinear", align_corners=False)
        p_np = p.cpu().numpy()
        g_np = gt.numpy()
        B = int(x.shape[0])
        for j in range(B):
            if tile_i >= len(test_tiles):
                break
            t = test_tiles[tile_i]
            tile_i += 1
            tid = _tile_id_v2(t)
            g2 = np.asarray(g_np[j, 0], dtype=np.float32)
            p2 = np.asarray(p_np[j, 0], dtype=np.float32)
            b2 = bdict.get(tid)
            if b2 is None or tuple(b2.shape) != tuple(g2.shape):
                b2 = np.zeros_like(g2, dtype=bool)
            b2 = np.asarray(b2, dtype=bool)
            p_r = p2.ravel()
            g_r = g2.ravel()
            b_r = b2.ravel()
            m0 = (
                np.isfinite(g_r)
                & np.isfinite(p_r)
                & (g_r >= 0.0)
                & (~b_r)
            )
            m15 = m0 & (g_r >= float(veg_height_min_m))
            if m0.any():
                a0p.append(p_r[m0].astype(np.float64))
                a0g.append(g_r[m0].astype(np.float64))
            if m15.any():
                a15p.append(p_r[m15].astype(np.float64))
                a15g.append(g_r[m15].astype(np.float64))

    if not a0p:
        return {
            "all_gt_ge_0": {
                "MAE": float("nan"),
                "RMSE": float("nan"),
                "R2": float("nan"),
                "MAE_veg": float("nan"),
                "n_pixels": 0,
            },
            "gt_ge1_5m": {
                "MAE": float("nan"),
                "RMSE": float("nan"),
                "ME": float("nan"),
                "R2": float("nan"),
                "MAE_veg": float("nan"),
                "n_pixels": 0,
                "mae_by_gt_floor": {k: float("nan") for k in high_gt_thresholds},
            },
        }

    p0 = np.concatenate(a0p)
    g0 = np.concatenate(a0g)
    r0 = p0 - g0
    mae0 = float(mean_absolute_error(g0, p0))
    rmse0 = float(np.sqrt(mean_squared_error(g0, p0)))
    r2_0 = float(r2_score(g0, p0)) if p0.size > 1 else float("nan")
    veg2 = g0 >= 2.0
    mae_veg_0 = (
        float(np.mean(np.abs(r0[veg2]))) if np.any(veg2) else float("nan")
    )
    all_ge0 = {
        "MAE": mae0,
        "RMSE": rmse0,
        "R2": r2_0,
        "MAE_veg": mae_veg_0,
        "n_pixels": int(p0.size),
    }

    if not a15p:
        return {
            "all_gt_ge_0": all_ge0,
            "gt_ge1_5m": {
                "MAE": float("nan"),
                "RMSE": float("nan"),
                "ME": float("nan"),
                "R2": float("nan"),
                "MAE_veg": float("nan"),
                "n_pixels": 0,
                "mae_by_gt_floor": {k: float("nan") for k in high_gt_thresholds},
            },
        }

    p1 = np.concatenate(a15p)
    g1 = np.concatenate(a15g)
    r1 = p1 - g1
    mae1 = float(np.mean(np.abs(r1)))
    rmse1 = float(np.sqrt(np.mean(r1**2)))
    me1 = float(np.mean(r1))
    r2_1 = float(r2_score(g1, p1)) if p1.size > 1 else float("nan")
    veg2b = g1 >= 2.0
    mae_veg_1 = (
        float(np.mean(np.abs(r1[veg2b]))) if np.any(veg2b) else float("nan")
    )
    mae_by_gt_floor: dict[int, float] = {}
    for t in high_gt_thresholds:
        fl = g1 > float(t)
        mae_by_gt_floor[int(t)] = (
            float(np.mean(np.abs(r1[fl]))) if np.any(fl) else float("nan")
        )

    return {
        "all_gt_ge_0": all_ge0,
        "gt_ge1_5m": {
            "MAE": mae1,
            "RMSE": rmse1,
            "ME": me1,
            "R2": r2_1,
            "MAE_veg": mae_veg_1,
            "n_pixels": int(p1.size),
            "mae_by_gt_floor": mae_by_gt_floor,
        },
    }
