#!/usr/bin/env python3
"""Fetch OSM buildings for ALL tile blocks and write **canonical** v2 NPZ masks.

Output (default ``models/v2_clean_retrain/masks/``)::

    v2_building_mask_10m.npz
    v2_building_mask_5m.npz
    v2_building_mask_2_5m.npz

Use ``--data-root`` / ``--mask-output-dir`` to build masks for another AOI (e.g.
``predictions/data`` → ``predictions/masks``).

Semantics: ``uint8`` per ``tile_id``, **1 = building**. There is no GeoJSON / WKB pipeline;
these NPZ files are the only artifacts.

Usage::

    conda run -n canopy-height python models/v2_clean_retrain/fetch_and_rebuild_building_masks.py

    # Predictions-copy AOI — writes NPZs under predictions/masks/
    conda run -n canopy-height python models/v2_clean_retrain/fetch_and_rebuild_building_masks.py \\
        --data-root \"predictions/data\" \\
        --mask-output-dir \"predictions/masks\"

    # After a crash/OOM: Overpass already cached — only rasterize from JSON on disk:
    conda run -n canopy-height python models/v2_clean_retrain/fetch_and_rebuild_building_masks.py --skip-fetch

    # Only rebuild e.g. 2.5 m (smaller peak RAM for the final NPZ write):
    conda run -n canopy-height python models/v2_clean_retrain/fetch_and_rebuild_building_masks.py --skip-fetch --suffixes 2_5m

Memory: building footprints are **one block at a time** (never all blocks in RAM). The
largest use is the output ``m_bld`` dict per resolution; use ``--suffixes`` to build one
NPZ at a time if needed.

After completion:
  1. Run ``python models/v2_clean_retrain/verify_v2_building_masks.py`` to validate NPZ files.
  2. (Optional) Upload artifacts to S3 for cloud training — not required for local training.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests
from pyproj import Transformer
from shapely import STRtree, contains_xy
from shapely.geometry import Polygon
from shapely.ops import unary_union

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "models"))

from canopy_height_modal_compare.data_pipeline import build_all_tiles, gt_grid_size
from v2_clean_retrain import v2_config

MASK_DIR = v2_config.MASK_DIR
GT_MIN_M = 1.5
EMBED_YEAR = 2024
SUFFIXES = ("10m", "5m", "2_5m")
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OVERPASS_TIMEOUT = 180
# Overpass rejects long GET URLs (406); POST with form body is required.
_OVERPASS_HEADERS = {"User-Agent": "canopy-heightv2-mask-build/1.0 (research)"}

to_wgs84 = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
to_utm = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)

LOG = logging.getLogger("v2_building_masks")


def _setup_logging() -> None:
    if LOG.handlers:
        return
    LOG.setLevel(logging.INFO)
    h = logging.StreamHandler(sys.stdout)
    h.setLevel(logging.INFO)
    h.setFormatter(
        logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    )
    LOG.addHandler(h)
    LOG.propagate = False
    # Line-buffered so remote/tmux logs show each block as it runs.
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except (OSError, ValueError, AttributeError):
            pass


def block_bbox_wgs84(block_id: str) -> tuple[float, float, float, float]:
    """Return (south, west, north, east) in WGS84 for a 10 km block."""
    n_i, e_i = map(int, block_id.split("_"))
    left = float(e_i * 10_000)
    bottom = float(n_i * 10_000)
    right = left + 10_000.0
    top = bottom + 10_000.0
    w, s = to_wgs84.transform(left, bottom)
    e, n = to_wgs84.transform(right, top)
    return s, w, n, e


def fetch_buildings_for_block(block_id: str) -> list:
    """Fetch building/tower/chimney polygons from Overpass for one 10 km block."""
    s, w, n, e = block_bbox_wgs84(block_id)
    query = (
        "[out:json][timeout:120];"
        f'(way["building"]({s},{w},{n},{e});'
        f'way["man_made"~"tower|chimney"]({s},{w},{n},{e});'
        f'relation["building"]({s},{w},{n},{e}););'
        "out geom;"
    )
    resp = requests.post(
        OVERPASS_URL,
        data={"data": query},
        headers=_OVERPASS_HEADERS,
        timeout=OVERPASS_TIMEOUT,
    )
    if resp.status_code == 429:
        # Overpass rate limit — wait and retry once (blocks automated bursts).
        time.sleep(65)
        resp = requests.post(
            OVERPASS_URL,
            data={"data": query},
            headers=_OVERPASS_HEADERS,
            timeout=OVERPASS_TIMEOUT,
        )
    resp.raise_for_status()
    data = resp.json()

    polys = []
    for el in data.get("elements", []):
        coords = el.get("geometry", [])
        if len(coords) < 3:
            continue
        ring = [(float(p["lon"]), float(p["lat"])) for p in coords]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        try:
            poly_ll = Polygon(ring)
            if poly_ll.is_empty or not poly_ll.is_valid:
                poly_ll = poly_ll.buffer(0)
            if poly_ll.is_empty:
                continue
            poly_utm = Polygon(
                [to_utm.transform(x, y) for x, y in poly_ll.exterior.coords]
            )
            if poly_utm.is_valid and not poly_utm.is_empty:
                polys.append(poly_utm)
        except Exception:
            continue

    return polys


def building_mask_for_tile(
    tree: STRtree | None,
    geoms: list,
    block: str,
    tile_row: int,
    tile_col: int,
    grid_size: int,
) -> np.ndarray:
    n_block, e_block = map(int, block.split("_"))
    left = float(e_block * 10_000 + tile_col * 1000)
    top = float((n_block + 1) * 10_000 - tile_row * 1000)
    res = 1000.0 / float(grid_size)
    xs = left + (np.arange(grid_size, dtype=np.float64) + 0.5) * res
    ys = top - (np.arange(grid_size, dtype=np.float64) + 0.5) * res
    xx, yy = np.meshgrid(xs, ys)

    if not geoms or tree is None:
        return np.zeros((grid_size, grid_size), dtype=bool)

    tile_poly = Polygon([
        (left, top - 1000.0), (left + 1000.0, top - 1000.0),
        (left + 1000.0, top), (left, top),
    ])
    idxs = np.asarray(tree.query(tile_poly, predicate="intersects"), dtype=np.intp)
    if idxs.size == 0:
        return np.zeros((grid_size, grid_size), dtype=bool)
    cands = [geoms[i] for i in idxs.ravel()]
    u = unary_union(cands)
    return contains_xy(u, xx, yy)


def _parse_suffix_list(arg: str) -> tuple[str, ...]:
    parts = [x.strip() for x in arg.split(",") if x.strip()]
    bad = [x for x in parts if x not in SUFFIXES]
    if bad:
        raise SystemExit(f"Invalid --suffixes {bad!r}; use one or more of {SUFFIXES}")
    return tuple(parts) if parts else SUFFIXES


def _load_block_geoms(cache_file: Path) -> list:
    """Load UTM building polygons for a single block from JSON cache only."""
    if not cache_file.is_file():
        return []
    with open(cache_file) as f:
        raw = json.load(f)
    polys = []
    for coords in raw:
        try:
            p = Polygon(coords)
            if p.is_valid and not p.is_empty:
                polys.append(p)
        except Exception:
            continue
    return polys


def _count_rings_in_caches(cache_dir: Path, all_blocks: list[str]) -> tuple[int, int]:
    """Total JSON rings and how many cache files are non-empty (no Shapely)."""
    tot = 0
    n_nonzero = 0
    for bid in all_blocks:
        p = cache_dir / f"{bid}.json"
        if not p.is_file():
            continue
        with open(p) as f:
            n = len(json.load(f))
        if n:
            n_nonzero += 1
        tot += n
    return tot, n_nonzero


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build v2 building masks from Overpass or local JSON cache"
    )
    p.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Do not call Overpass; use masks/osm_block_cache/*.json only (resume after OOM).",
    )
    p.add_argument(
        "--suffixes",
        type=str,
        default=",".join(SUFFIXES),
        help="Comma list of GT grid suffixes to rasterize (default all three).",
    )
    p.add_argument(
        "--data-root",
        type=str,
        default=str(REPO_ROOT / "data"),
        help="Dataset root with s2_1km, s1_1km, gt_1km, ae_embeddings_10px "
        "(default: repo data/). Use e.g. 'predictions/data' for a subset AOI.",
    )
    p.add_argument(
        "--mask-output-dir",
        type=str,
        default=str(MASK_DIR),
        help="Directory for v2_building_mask_*.npz outputs (default: v2_clean_retrain/masks).",
    )
    p.add_argument(
        "--cache-dir",
        type=str,
        default=str(MASK_DIR / "osm_block_cache"),
        help="Per-block OSM ring JSON cache (default: shared v2 cache under masks/).",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    suffixes = _parse_suffix_list(args.suffixes)
    data_root = Path(args.data_root).expanduser().resolve()
    mask_output_dir = Path(args.mask_output_dir).expanduser().resolve()
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    mask_output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging()
    LOG.info("=" * 64)
    LOG.info("Fetch OSM buildings for ALL blocks + rebuild v2 masks")
    LOG.info("  data_root=%s", data_root)
    LOG.info("  mask_output_dir=%s", mask_output_dir)
    LOG.info("  cache_dir=%s", cache_dir)
    if args.skip_fetch:
        LOG.info("  (--skip-fetch: Overpass step skipped, using osm_block_cache only)")
    LOG.info("=" * 64)

    # Discover all blocks
    LOG.info("[1/5] Loading tile inventory ...")
    tiles_10m, _ = build_all_tiles(
        s2_dir=str(data_root / "s2_1km"),
        s1_dir=str(data_root / "s1_1km"),
        gt_dir=str(data_root / "gt_1km"),
        ae_dir=str(data_root / "ae_embeddings_10px"),
        gt_suffix="10m",
        ae_bands=list(v2_config.AE_BANDS),
        embed_year=EMBED_YEAR,
        variants=["ae_s1"],
        max_tiles_per_block=0,
        seed=0,
        ae_unit_range=True,
        only_ae_year=None,
        verbose=False,
    )
    all_blocks: list[str] = sorted({str(t["block"]) for t in tiles_10m})
    n_all = len(all_blocks)
    LOG.info("  %d tiles across %d blocks; raster suffixes: %s", len(tiles_10m), n_all, suffixes)

    # Fetch buildings: write JSON per block, **do not** keep all polys in RAM
    if not args.skip_fetch:
        LOG.info(
            "[2/5] Fetching buildings (one block at a time) → %s",
            cache_dir,
        )
        for i, bid in enumerate(all_blocks):
            cache_file = cache_dir / f"{bid}.json"
            idx = i + 1
            if cache_file.is_file():
                t0 = time.time()
                with open(cache_file) as f:
                    n_cached = len(json.load(f))
                LOG.info(
                    "  overpass %3d/%d  %-9s  rings=%5d  source=cached  %.2fs",
                    idx,
                    n_all,
                    bid,
                    n_cached,
                    time.time() - t0,
                )
                continue

            t0 = time.time()
            try:
                polys = fetch_buildings_for_block(bid)
            except Exception:
                LOG.exception(
                    "  overpass %3d/%d  %-9s  FAILED (empty cache for this block)",
                    idx,
                    n_all,
                    bid,
                )
                time.sleep(2.0)
                continue

            serializable = [list(p.exterior.coords) for p in polys]
            n_poly = len(serializable)
            del polys
            cache_file.write_text(json.dumps(serializable), encoding="utf-8")
            del serializable
            elapsed = time.time() - t0
            LOG.info(
                "  overpass %3d/%d  %-9s  rings=%5d  source=overpass  %.1fs",
                idx,
                n_all,
                bid,
                n_poly,
                elapsed,
            )
            if elapsed < 2.0:
                time.sleep(2.0 - elapsed)
            sys.stdout.flush()
            gc.collect()
    else:
        LOG.info("[2/5] Skipped Overpass (--skip-fetch)")

    total_rings, blocks_with = _count_rings_in_caches(cache_dir, all_blocks)
    missing = [b for b in all_blocks if not (cache_dir / f"{b}.json").is_file()]
    if missing and not args.skip_fetch:
        LOG.warning(
            "  %d blocks have no cache file after fetch: first few %s",
            len(missing),
            missing[:5],
        )
    elif missing and args.skip_fetch:
        raise SystemExit(
            f"Missing {len(missing)} cache files under {cache_dir} "
            f"(e.g. {missing[:3]}). Run without --skip-fetch to fetch, or copy caches."
        )
    LOG.info(
        "  overpass cache summary: %s rings in %d/%d blocks  (path=%s)",
        f"{total_rings:,}",
        blocks_with,
        n_all,
        cache_dir,
    )

    # Build masks: load **one block's** geometries from disk, rasterize, release
    for gt_suffix in suffixes:
        LOG.info(
            "\n[3/5] Rasterizing v2_building_mask_%s.npz (one OSM block at a time) ...",
            gt_suffix,
        )
        tiles, _ = build_all_tiles(
            s2_dir=str(data_root / "s2_1km"),
            s1_dir=str(data_root / "s1_1km"),
            gt_dir=str(data_root / "gt_1km"),
            ae_dir=str(data_root / "ae_embeddings_10px"),
            gt_suffix=gt_suffix,
            ae_bands=list(v2_config.AE_BANDS),
            embed_year=EMBED_YEAR,
            variants=["ae_s1"],
            max_tiles_per_block=0,
            seed=0,
            ae_unit_range=True,
            only_ae_year=None,
            verbose=False,
        )
        gsz = int(gt_grid_size(gt_suffix))

        by_block: dict[str, list] = defaultdict(list)
        for t in tiles:
            by_block[str(t["block"])].append(t)

        m_bld: dict[str, np.ndarray] = {}
        stats: dict = {
            "n_tiles": 0,
            "n_bld_pixels": 0,
            "n_gtmin_pixels": 0,
            "n_test_tiles": 0,
            "n_test_bld_pixels": 0,
        }

        block_list = sorted(by_block.keys())
        n_blk = len(block_list)
        for j, bid in enumerate(block_list):
            cache_file = cache_dir / f"{bid}.json"
            t_block = time.time()
            geoms = _load_block_geoms(cache_file)
            tree = STRtree(geoms) if geoms else None
            n_g = len(geoms)

            n_tile_b = 0
            bld_b = 0
            gtmin_b = 0
            n_test_b = 0
            test_bld_b = 0

            for tile in by_block[bid]:
                tr = int(tile["tile_row"])
                tc = int(tile["tile_col"])
                tile_id = f"{bid}_{tr}_{tc}"
                gt = np.asarray(tile["gt"], dtype=np.float32)
                g = int(gt.shape[0])
                if g != gsz:
                    LOG.warning(
                        "  tile %s: gt grid %d != expected %d for _%s",
                        tile_id,
                        g,
                        gsz,
                        gt_suffix,
                    )

                bmask = building_mask_for_tile(tree, geoms, bid, tr, tc, g)
                m_bld[tile_id] = bmask.astype(np.uint8)

                m_h = np.isfinite(gt) & (gt >= GT_MIN_M)
                n_bld = int((m_h & bmask).sum())
                is_test = tile.get("ae_year") == EMBED_YEAR
                n_tile_b += 1
                bld_b += n_bld
                gtmin_b += int(m_h.sum())
                if is_test:
                    n_test_b += 1
                    test_bld_b += n_bld

            stats["n_tiles"] += n_tile_b
            stats["n_bld_pixels"] += bld_b
            stats["n_gtmin_pixels"] += gtmin_b
            stats["n_test_tiles"] += n_test_b
            stats["n_test_bld_pixels"] += test_bld_b

            del geoms, tree
            gc.collect()

            LOG.info(
                "  mask _%-5s  %3d/%d  %-9s  polys_in_block=%5d  tiles=%2d  "
                "bld@gt>=%.1f=%5d  %.2fs",
                gt_suffix,
                j + 1,
                n_blk,
                bid,
                n_g,
                n_tile_b,
                GT_MIN_M,
                bld_b,
                time.time() - t_block,
            )
            sys.stdout.flush()

        if stats["n_bld_pixels"] == 0:
            raise RuntimeError(
                f"Refusing to write {gt_suffix}: zero building pixels — fix Overpass/network, then retry."
            )

        out_path = mask_output_dir / f"v2_building_mask_{gt_suffix}.npz"
        LOG.info("  writing %s (compressing) ...", out_path.name)
        np.savez_compressed(out_path, **m_bld)
        pct = 100.0 * stats["n_bld_pixels"] / max(1, stats["n_gtmin_pixels"])
        LOG.info(
            "  saved %s: %d tiles, %s bld @ GT>=%.1fm (%.2f%% of GT>=%.1fm), test %d tiles / %s bld pixels",
            out_path.name,
            stats["n_tiles"],
            f"{stats['n_bld_pixels']:,}",
            GT_MIN_M,
            pct,
            GT_MIN_M,
            stats["n_test_tiles"],
            f"{stats['n_test_bld_pixels']:,}",
        )

        summary = {**stats, "gt_suffix": gt_suffix, "file": str(out_path)}
        (mask_output_dir / f"rebuild_summary_{gt_suffix}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        del m_bld
        gc.collect()

    # Sanity check (only for suffixes that were just built)
    LOG.info("\n[4/5] Sanity check against analysis masks (test tiles) ...")
    for gt_suffix in suffixes:
        analysis_path = (
            REPO_ROOT / "models" / "analysis" / "artifacts"
            / f"testset_building_mask_{gt_suffix}_y2024_gt1.5.npz"
        )
        new_path = mask_output_dir / f"v2_building_mask_{gt_suffix}.npz"
        if not analysis_path.is_file():
            LOG.info("  _%s: analysis mask not found — skip", gt_suffix)
            continue

        old = np.load(analysis_path)
        new = np.load(new_path)
        match = 0
        mismatch = 0
        for k in old.files:
            if k not in new.files:
                mismatch += 1
                continue
            old_keep = np.asarray(old[k], dtype=bool)
            new_bld = np.asarray(new[k], dtype=bool)
            both = (old_keep & new_bld).sum()
            if both == 0:
                match += 1
            else:
                mismatch += 1
                if mismatch <= 3:
                    LOG.info(
                        "    MISMATCH %s: overlap=%d (old_keep=%d, new_bld=%d)",
                        k,
                        int(both),
                        int(old_keep.sum()),
                        int(new_bld.sum()),
                    )
        LOG.info(
            "  _%s: %d/%d test tiles pass complement (zero keep∩building)",
            gt_suffix,
            match,
            match + mismatch,
        )
        if mismatch > 0:
            LOG.warning("  _%s: %d tiles with overlapping keep+building", gt_suffix, mismatch)

    # Summary
    LOG.info("\n[5/5] Done!  Masks: %s", mask_output_dir)
    LOG.info(
        "  Next:  conda run -n canopy-height python models/v2_clean_retrain/verify_v2_building_masks.py "
        "(pass --masks-root if needed)"
    )


if __name__ == "__main__":
    main()
