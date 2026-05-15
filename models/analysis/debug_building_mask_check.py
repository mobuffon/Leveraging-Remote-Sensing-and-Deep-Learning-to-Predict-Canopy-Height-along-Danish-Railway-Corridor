#!/usr/bin/env python3
"""Quick debug script for corridor building-mask overlap."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import requests
from pyproj import Transformer
from shapely.geometry import Polygon, box, shape
from shapely.ops import transform, unary_union

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "models"))

from canopy_height_modal_compare.data_pipeline import build_all_tiles  # noqa: E402


def line_to_slug(name: str) -> str:
    s = name.lower()
    for dk, en in [("æ", "ae"), ("ø", "oe"), ("å", "aa")]:
        s = s.replace(dk, en)
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def main() -> None:
    line_name = "Den Jyske Midtbane"
    print("line:", line_name, "slug:", line_to_slug(line_name))

    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)
    to_wgs84 = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)

    rail_path = REPO / "app" / "hotosm_dnk_railways_lines_geojson" / "hotosm_dnk_railways_lines_geojson.geojson"
    rail_obj = json.loads(rail_path.read_text(encoding="utf-8"))
    rail_geoms = []
    for feat in rail_obj.get("features", []):
        props = feat.get("properties", {}) or {}
        if props.get("name") != line_name:
            continue
        g = shape(feat["geometry"])
        rail_geoms.append(transform(lambda x, y, z=None: to_utm.transform(x, y), g))
    print("rail features:", len(rail_geoms))
    track_union = unary_union(rail_geoms)
    corridor = track_union.buffer(100.0)

    minx, miny, maxx, maxy = corridor.bounds
    west, south = to_wgs84.transform(minx, miny)
    east, north = to_wgs84.transform(maxx, maxy)
    query = (
        "[out:json][timeout:120];"
        f"(way[\"building\"]({south},{west},{north},{east});relation[\"building\"]({south},{west},{north},{east}););"
        "out geom;"
    )
    response = requests.post(
        "https://overpass.kumi.systems/api/interpreter",
        data={"data": query},
        timeout=180,
    )
    print("overpass status:", response.status_code)
    response.raise_for_status()
    data = response.json()
    polys = []
    for element in data.get("elements", []):
        coords = element.get("geometry", [])
        if len(coords) < 3:
            continue
        ring = [(float(p["lon"]), float(p["lat"])) for p in coords]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        poly_ll = Polygon(ring)
        if poly_ll.is_empty or (not poly_ll.is_valid):
            continue
        polys.append(transform(lambda x, y, z=None: to_utm.transform(x, y), poly_ll))
    print("building polygons:", len(polys))
    bu = unary_union(polys)
    print("corridor intersects buildings:", corridor.intersects(bu))

    tiles, _ = build_all_tiles(
        s2_dir=str(REPO / "data" / "s2_1km"),
        s1_dir=str(REPO / "data" / "s1_1km"),
        gt_dir=str(REPO / "data" / "gt_1km"),
        ae_dir=str(REPO / "data" / "ae_embeddings_10px"),
        gt_suffix="10m",
        ae_bands=["A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20"],
        embed_year=2024,
        variants=["ae_s1"],
        max_tiles_per_block=100,
        seed=0,
        ae_unit_range=True,
        only_ae_year=2024,
    )
    print("tiles loaded:", len(tiles))

    tiles_corr = 0
    tiles_bld = 0
    for tile in tiles:
        block = str(tile["block"])
        tr = int(tile["tile_row"])
        tc = int(tile["tile_col"])
        n_block, e_block = map(int, block.split("_"))
        left = float(e_block * 10_000 + tc * 1000)
        top = float((n_block + 1) * 10_000 - tr * 1000)
        tile_poly = box(left, top - 1000, left + 1000, top)
        if tile_poly.intersects(corridor):
            tiles_corr += 1
            if tile_poly.intersects(bu):
                tiles_bld += 1
    print("tiles intersect corridor:", tiles_corr)
    print("tiles intersect buildings:", tiles_bld)


if __name__ == "__main__":
    main()
