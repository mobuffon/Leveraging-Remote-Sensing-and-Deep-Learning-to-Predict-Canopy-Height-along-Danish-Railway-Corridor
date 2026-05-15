"""
Building footprint fetcher — OSM Overpass API.

Fetches all building polygons from OpenStreetMap within the corridor bounding
box, reprojects to EPSG:25832, caches locally, and returns a GeoDataFrame.

No authentication required.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import requests
from pyproj import Transformer
from shapely.geometry import Polygon


_OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.openstreetmap.fr/api/interpreter",
]


def _bbox_to_wgs84(minx: float, miny: float, maxx: float, maxy: float):
    """Convert EPSG:25832 bbox to WGS84 (lat_min, lon_min, lat_max, lon_max)."""
    transformer = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    lon_min, lat_min = transformer.transform(minx, miny)
    lon_max, lat_max = transformer.transform(maxx, maxy)
    return lat_min, lon_min, lat_max, lon_max


def _query_overpass(lat_min, lon_min, lat_max, lon_max) -> list[Polygon]:
    """
    Download building way polygons from OSM Overpass.
    Uses `out geom` so node coordinates are inlined — no separate node lookup.
    """
    query = (
        f"[out:json][timeout:90]"
        f"[bbox:{lat_min:.6f},{lon_min:.6f},{lat_max:.6f},{lon_max:.6f}];"
        f'way["building"];out geom;'
    )
    resp = None
    last_error = None
    for mirror in _OVERPASS_MIRRORS:
        try:
            print(f"    trying {mirror} …")
            resp = requests.post(mirror, data={"data": query}, timeout=(10, 180))
            if resp.status_code == 200:
                break
            last_error = f"HTTP {resp.status_code}"
        except requests.RequestException as e:
            last_error = type(e).__name__
            continue
    if resp is None or resp.status_code != 200:
        raise RuntimeError(f"All Overpass mirrors failed (last error: {last_error or 'no response'})")
    elements = resp.json().get("elements", [])

    polygons = []
    for el in elements:
        if el.get("type") != "way":
            continue
        geom = el.get("geometry", [])
        if len(geom) < 4:
            continue
        coords = [(pt["lon"], pt["lat"]) for pt in geom]
        try:
            poly = Polygon(coords)
            if poly.is_valid and not poly.is_empty:
                polygons.append(poly)
        except Exception:
            continue

    return polygons


def fetch_building_footprints(
    corridor_polygon,
    cache_path: Path,
    force_refresh: bool = False,
) -> gpd.GeoDataFrame:
    """
    Return building footprint polygons (EPSG:25832) within corridor_polygon.

    Results are cached to cache_path and reused on subsequent calls unless
    force_refresh=True.
    """
    cache_path = Path(cache_path)

    if cache_path.exists() and not force_refresh:
        gdf = gpd.read_file(cache_path)
        print(f"  Buildings: loaded {len(gdf):,} footprints from cache ({cache_path.name})")
        return gdf

    minx, miny, maxx, maxy = corridor_polygon.bounds
    lat_min, lon_min, lat_max, lon_max = _bbox_to_wgs84(minx, miny, maxx, maxy)

    print(f"  Buildings: querying OSM Overpass "
          f"(lat {lat_min:.3f}–{lat_max:.3f}, lon {lon_min:.3f}–{lon_max:.3f}) …")

    polygons = _query_overpass(lat_min, lon_min, lat_max, lon_max)

    if not polygons:
        print("  Buildings: none found in corridor bbox — skipping mask")
        return gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs="EPSG:4326")).to_crs("EPSG:25832")

    gdf = gpd.GeoDataFrame(geometry=polygons, crs="EPSG:4326").to_crs("EPSG:25832")
    gdf = gdf[gdf.geometry.is_valid & ~gdf.geometry.is_empty].reset_index(drop=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(cache_path, driver="GeoJSON")
    print(f"  Buildings: {len(gdf):,} footprints fetched and cached → {cache_path.name}")

    return gdf
