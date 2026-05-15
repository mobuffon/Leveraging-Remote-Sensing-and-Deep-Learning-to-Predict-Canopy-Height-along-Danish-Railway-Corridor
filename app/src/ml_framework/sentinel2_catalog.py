from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import ee
import numpy as np
from pyproj import CRS, Transformer

# Mission-specific GEE config (collection, bands, cloud property, projection band)
@dataclass(frozen=True)
class MissionConfig:
    """Configuration for a satellite mission in GEE."""
    collection_id: str
    default_bands: tuple[str, ...]
    cloud_property: str | None  # GEE property name for cloud %, or None (e.g. SAR)
    projection_bands: tuple[str, ...]  # Preferred band(s) for reprojection; first available used

SENTINEL2_CONFIG = MissionConfig(
    collection_id="COPERNICUS/S2_SR_HARMONIZED",
    default_bands=("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"),
    cloud_property="CLOUDY_PIXEL_PERCENTAGE",
    projection_bands=("B2", "B3", "B4", "B8"),
)
SENTINEL1_CONFIG = MissionConfig(
    collection_id="COPERNICUS/S1_GRD",
    default_bands=("VV", "VH"),
    cloud_property=None,  # SAR has no optical cloud cover
    projection_bands=("VV", "VH"),
)
MISSION_CONFIGS: dict[str, MissionConfig] = {
    "sentinel2": SENTINEL2_CONFIG,
    "s2": SENTINEL2_CONFIG,
    "sentinel1": SENTINEL1_CONFIG,
    "s1": SENTINEL1_CONFIG,
}

# #region agent log
_DEBUG_LOG_PATH = Path(__file__).resolve().parent.parent.parent / ".cursor" / "debug-1ad46a.log"
_DEBUG_BOUNDS_LOG_COUNT = [0]
def _dbg(hid, msg, data):
    def _json_default(o):
        if hasattr(o, "item"):  # numpy scalar
            return o.item()
        raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")
    try:
        with open(_DEBUG_LOG_PATH, "a") as f:
            f.write(json.dumps({"hypothesisId": hid, "message": msg, "data": data, "timestamp": datetime.now().isoformat()}, default=_json_default) + "\n")
    except Exception:
        pass
# #endregion


@dataclass(frozen=True)
class Sentinel2Patch:
    """Container for a Sentinel-2 patch with metadata."""

    data: np.ndarray
    bands: list[str]
    timestamp: datetime
    cloud_cover: float
    source: Literal["earth_engine"]
    centroid_lat: float
    centroid_lon: float
    size_m: float

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def save(self, path: Path) -> None:
        """Save patch to disk as NPZ."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            data=self.data,
            bands=self.bands,
            timestamp=self.timestamp.isoformat(),
            cloud_cover=self.cloud_cover,
            source=self.source,
            centroid_lat=self.centroid_lat,
            centroid_lon=self.centroid_lon,
            size_m=self.size_m,
        )

    @classmethod
    def load(cls, path: Path) -> Sentinel2Patch:
        """Load patch from NPZ file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Patch file not found: {path}")

        archive = np.load(path, allow_pickle=True)
        return cls(
            data=archive["data"],
            bands=archive["bands"].tolist(),
            timestamp=datetime.fromisoformat(str(archive["timestamp"])),
            cloud_cover=float(archive["cloud_cover"]),
            source=str(archive["source"]),
            centroid_lat=float(archive["centroid_lat"]),
            centroid_lon=float(archive["centroid_lon"]),
            size_m=float(archive["size_m"]),
        )


@dataclass
class ImageCandidate:
    """Candidate Sentinel-2 image with metadata for selection."""

    image_id: str
    timestamp: datetime
    cloud_cover: float
    cloudy_pixel_percentage: float
    mosaic: bool  # True if this is a composite of multiple images

    def __repr__(self) -> str:
        return (
            f"ImageCandidate({self.image_id}, "
            f"{self.timestamp.strftime('%Y-%m-%d')}, "
            f"cloud={self.cloudy_pixel_percentage:.1f}%)"
        )


class Sentinel2Catalog:
    """
    Google Earth Engine-based satellite image catalog with local caching.

    Supports Sentinel-2 (optical) and Sentinel-1 (SAR). Uses GEE for data
    access but caches patches locally. Supports explicit date selection or
    user-provided dates; for S2, cloud cover filtering is applied.
    """

    def __init__(
        self,
        cache_dir: Path,
        bands: list[str] | None = None,
        cloud_threshold: float = 20.0,
        source: Literal["sentinel2", "s2", "sentinel1", "s1"] = "sentinel2",
    ):
        """
        Initialize the catalog.

        Args:
            cache_dir: Directory to store downloaded patches
            bands: List of band names to fetch. If None, uses default bands for the source.
            cloud_threshold: Maximum cloud cover percentage (S2 only; ignored for S1)
            source: Mission to use: "sentinel2" / "s2" (optical) or "sentinel1" / "s1" (SAR)

        Raises:
            ValueError: If source unknown or bands invalid for the chosen source
        """
        source_key = source.lower()
        if source_key not in MISSION_CONFIGS:
            raise ValueError(
                f"source must be one of {list(MISSION_CONFIGS.keys())}, got {source!r}"
            )
        self._mission = source_key
        config = MISSION_CONFIGS[source_key]
        if bands is None or len(bands) == 0:
            bands = list(config.default_bands)
        else:
            allowed = set(config.default_bands)
            missing = set(bands) - allowed
            if missing:
                raise ValueError(
                    f"bands {sorted(missing)} not in {allowed} for source={source}"
                )

        self.cache_dir = Path(cache_dir)
        self.bands = bands
        self.cloud_threshold = cloud_threshold
        self._config = config

        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._initialize_ee()
        self._collection = ee.ImageCollection(config.collection_id)

    def _initialize_ee(self) -> None:
        """Initialize Earth Engine connection."""
        try:
            ee.Initialize()
        except Exception as e:
            raise RuntimeError(
                "Failed to initialize Google Earth Engine. "
                "Ensure you have authenticated with ee.Authenticate()"
            ) from e

    def _build_cache_key(
        self,
        lat: float,
        lon: float,
        date: datetime,
        size_m: float,
    ) -> str:
        """Build cache key for patch location, date, and mission (S1/S2)."""
        date_str = date.strftime("%Y%m%d")
        bands_hash = "_".join(sorted(self.bands))
        return f"{lat:.6f}_{lon:.6f}_{date_str}_{size_m}m_{self._mission}_{bands_hash}"

    def _get_cache_path(
        self,
        lat: float,
        lon: float,
        date: datetime,
        size_m: float,
    ) -> Path:
        """Get cache file path for patch."""
        cache_key = self._build_cache_key(lat, lon, date, size_m)
        return self.cache_dir / f"{cache_key}.npz"

    def find_images(
        self,
        lat: float,
        lon: float,
        date: datetime,
        tolerance_days: int,
    ) -> list[ImageCandidate]:
        """
        Find available Sentinel-2 images near location and date.

        Args:
            lat: Latitude (required)
            lon: Longitude (required)
            date: Target date (required)
            tolerance_days: Search window before/after target date (required)

        Returns:
            List of ImageCandidate sorted by timestamp (newest first)

        Raises:
            ValueError: If any parameter is invalid
        """
        if not isinstance(lat, (int, float)):
            raise ValueError(f"lat must be a number, got {type(lat)}")
        if not isinstance(lon, (int, float)):
            raise ValueError(f"lon must be a number, got {type(lon)}")
        if not isinstance(date, datetime):
            raise ValueError(f"date must be datetime, got {type(date)}")
        if not isinstance(tolerance_days, int) or tolerance_days < 0:
            raise ValueError(f"tolerance_days must be non-negative int, got {tolerance_days}")

        point = ee.Geometry.Point([float(lon), float(lat)])

        start_date = (date - timedelta(days=tolerance_days)).isoformat()
        end_date = (date + timedelta(days=tolerance_days)).isoformat()

        filtered = (
            self._collection
            .filterBounds(point)
            .filterDate(start_date, end_date)
            .select(self.bands)
            .sort("system:time_start", False)
        )

        info = filtered.limit(50).getInfo()
        features = info.get("features", [])

        if not features:
            return []

        candidates = []
        cloud_prop = self._config.cloud_property
        for feature in features:
            props = feature["properties"]
            timestamp_ms = props.get("system:time_start")

            if timestamp_ms is None:
                continue

            timestamp = datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
            if cloud_prop and cloud_prop in props:
                pct = float(props[cloud_prop])
            else:
                pct = 0.0  # e.g. Sentinel-1 has no optical cloud

            candidates.append(
                ImageCandidate(
                    image_id=feature["id"],
                    timestamp=timestamp,
                    cloud_cover=pct / 100.0,
                    cloudy_pixel_percentage=pct,
                    mosaic=False,
                )
            )

        return candidates

    def get_patch(
        self,
        lat: float,
        lon: float,
        date: datetime,
        size_m: float,
        tolerance_days: int | None = None,
        force_download: bool = False,
    ) -> Sentinel2Patch | None:
        """
        Get Sentinel-2 patch for location and date.

        Checks cache first, downloads from GEE if not cached or if
        force_download is True.

        Args:
            lat: Latitude (required)
            lon: Longitude (required)
            date: Target date (required)
            size_m: Patch size in meters (required)
            tolerance_days: Search window for image if exact date not available.
                           Required if no exact match exists.
            force_download: Skip cache and re-download from GEE

        Returns:
            Sentinel2Patch or None if no suitable image found

        Raises:
            ValueError: If required parameters are missing or invalid
            FileNotFoundError: If cache file expected but missing
        """
        if not isinstance(lat, (int, float)):
            raise ValueError(f"lat must be a number, got {type(lat)}")
        if not isinstance(lon, (int, float)):
            raise ValueError(f"lon must be a number, got {type(lon)}")
        if not isinstance(date, datetime):
            raise ValueError(f"date must be datetime, got {type(date)}")
        if not isinstance(size_m, (int, float)) or size_m <= 0:
            raise ValueError(f"size_m must be positive number, got {size_m}")

        cache_path = self._get_cache_path(lat, lon, date, size_m)

        if not force_download and cache_path.exists():
            return Sentinel2Patch.load(cache_path)

        candidates = self.find_images(lat, lon, date, tolerance_days or 0)

        if not candidates:
            return None

        if tolerance_days is None:
            exact_matches = [c for c in candidates if c.timestamp.date() == date.date()]
            if not exact_matches:
                raise ValueError(
                    f"No exact date match for {date.date()}. "
                    f"Provide tolerance_days to enable date window search."
                )
            selected = exact_matches[0]
        else:
            valid = [c for c in candidates if c.cloudy_pixel_percentage <= self.cloud_threshold]
            if not valid:
                return None
            selected = valid[0]

        patch = self._download_patch(selected, lat, lon, size_m)

        patch.save(cache_path)

        return patch

    def get_patch_explicit_date(
        self,
        lat: float,
        lon: float,
        image_id: str,
        size_m: float,
        force_download: bool = False,
    ) -> Sentinel2Patch:
        """
        Get patch for specific image ID (user-selected date).

        Use this when you've inspected candidates via find_images() and
        selected a specific image based on cloud cover or other criteria.

        Args:
            lat: Latitude (required)
            lon: Longitude (required)
            image_id: GEE image ID from find_images() (required)
            size_m: Patch size in meters (required)
            force_download: Skip cache and re-download

        Returns:
            Sentinel2Patch

        Raises:
            ValueError: If parameters invalid
            FileNotFoundError: If image_id not found in GEE
        """
        if not isinstance(lat, (int, float)):
            raise ValueError(f"lat must be a number, got {type(lat)}")
        if not isinstance(lon, (int, float)):
            raise ValueError(f"lon must be a number, got {type(lon)}")
        if not image_id or not isinstance(image_id, str):
            raise ValueError(f"image_id must be non-empty string, got {image_id}")
        if not isinstance(size_m, (int, float)) or size_m <= 0:
            raise ValueError(f"size_m must be positive number, got {size_m}")

        date_str = image_id.split("_")[-1] if "_" in image_id else "unknown"
        try:
            date = datetime.strptime(date_str, "%Y%m%d")
        except ValueError:
            date = datetime.now()

        cache_path = self._get_cache_path(lat, lon, date, size_m)

        if not force_download and cache_path.exists():
            return Sentinel2Patch.load(cache_path)

        try:
            image = ee.Image(image_id)
            info = image.getInfo()
            if info is None:
                raise ValueError(f"Image not found in GEE: {image_id}")
        except Exception as e:
            raise ValueError(f"Failed to access image {image_id}: {e}")

        timestamp_ms = info["properties"].get("system:time_start")
        timestamp = (
            datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
            if timestamp_ms
            else date
        )
        cloud_prop = self._config.cloud_property
        pct = (
            float(info["properties"].get(cloud_prop, 100.0))
            if cloud_prop
            else 0.0
        )
        candidate = ImageCandidate(
            image_id=image_id,
            timestamp=timestamp,
            cloud_cover=pct / 100.0,
            cloudy_pixel_percentage=pct,
            mosaic=False,
        )

        patch = self._download_patch(candidate, lat, lon, size_m)
        patch.save(cache_path)

        return patch

    def _download_patch(
        self,
        candidate: ImageCandidate,
        lat: float,
        lon: float,
        size_m: float,
    ) -> Sentinel2Patch:
        """
        Download patch from GEE for given candidate.

        Internal method - use get_patch() or get_patch_explicit_date() instead.
        Uses single getInfo() for all bands (faster than per-band calls).
        """
        image = ee.Image(candidate.image_id).select(self.bands)
        base_band = next(
            (b for b in self._config.projection_bands if b in self.bands),
            self.bands[0],
        )
        base_projection = image.select(base_band).projection()
        image_reproj = image.reproject(base_projection)

        buffer_m = size_m / 2.0
        region = (
            ee.Geometry.Point([float(lon), float(lat)])
            .buffer(buffer_m)
            .bounds()
        )

        sample = image_reproj.sampleRectangle(region=region, defaultValue=0)
        result = sample.getInfo()  # Single API call for all bands
        props = result.get("properties", result)

        band_data = []
        for band in self.bands:
            band_arr = props.get(band)
            if band_arr is None:
                raise ValueError(f"Band {band} not found in image")
            band_data.append(np.array(band_arr, dtype=np.float32))

        if not band_data:
            raise RuntimeError("No band data extracted")

        shapes = [arr.shape for arr in band_data]
        if len(set(shapes)) > 1:
            raise RuntimeError(f"Band arrays have different shapes: {shapes}")

        stacked = np.stack(band_data, axis=0).astype(np.float32)

        return Sentinel2Patch(
            data=stacked,
            bands=self.bands,
            timestamp=candidate.timestamp,
            cloud_cover=candidate.cloud_cover,
            source="earth_engine",
            centroid_lat=float(lat),
            centroid_lon=float(lon),
            size_m=float(size_m),
        )

    def _get_utm_transformer(self, lat: float, lon: float) -> Transformer:
        """Get transformer from WGS84 to UTM for the given location."""
        # UTM zone from longitude; latitude band from lat
        zone = int((lon + 180) / 6) + 1
        north = lat >= 0
        utm_crs = CRS.from_dict({"proj": "utm", "zone": zone, "south": not north})
        return Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)

    def _download_tile(
        self,
        candidate: ImageCandidate,
        center_lat: float,
        center_lon: float,
        tile_size_m: float,
        scale_m: float = 10.0,
        utm_zone: int | None = None,
    ) -> tuple[np.ndarray, float, float, float]:
        """
        Download a large tile from GEE in one request.

        Returns:
            Tuple of (data array C,H,W, center_x_utm, center_y_utm, half_size_m)
        """
        image = ee.Image(candidate.image_id).select(self.bands)
        base_band = next(
            (b for b in self._config.projection_bands if b in self.bands),
            self.bands[0],
        )
        base_projection = image.select(base_band).projection()
        image_reproj = image.reproject(base_projection)

        half_m = tile_size_m / 2.0
        region = (
            ee.Geometry.Point([float(center_lon), float(center_lat)])
            .buffer(half_m)
            .bounds()
        )

        sample = image_reproj.sampleRectangle(region=region, defaultValue=0)
        result = sample.getInfo()
        # GEE sampleRectangle returns a Feature; band arrays are in properties
        props = result.get("properties", result)

        band_data = []
        for band in self.bands:
            band_arr = props.get(band)
            if band_arr is None:
                # #region agent log
                _dbg("D", "band_not_found", {"band": band, "top_keys": list(result.keys())[:20], "prop_keys": list(props.keys())[:20] if isinstance(props, dict) else "n/a"})
                # #endregion
                raise ValueError(f"Band {band} not found in image")
            band_data.append(np.array(band_arr, dtype=np.float32))

        stacked = np.stack(band_data, axis=0).astype(np.float32)
        transform = (
            Transformer.from_crs(
                "EPSG:4326",
                CRS.from_dict({"proj": "utm", "zone": utm_zone, "north": True}),
                always_xy=True,
            )
            if utm_zone is not None
            else self._get_utm_transformer(center_lat, center_lon)
        )
        cx, cy = transform.transform(center_lon, center_lat)
        return stacked, cx, cy, half_m

    def _extract_patch_from_tile(
        self,
        tile: np.ndarray,
        center_x: float,
        center_y: float,
        half_m: float,
        patch_lat: float,
        patch_lon: float,
        patch_size_m: float,
        scale_m: float = 10.0,
        utm_zone: int | None = None,
    ) -> np.ndarray | None:
        """Extract a patch centered on (patch_lat, patch_lon) from the tile."""
        if tile.ndim == 3:
            C, H, W = tile.shape
        else:
            raise ValueError(f"Expected 3D tile (C,H,W), got ndim={tile.ndim}")

        half_patch_px = int(patch_size_m / scale_m / 2)
        patch_px = half_patch_px * 2

        transform = (
            Transformer.from_crs(
                "EPSG:4326",
                CRS.from_dict({"proj": "utm", "zone": utm_zone, "north": True}),
                always_xy=True,
            )
            if utm_zone is not None
            else self._get_utm_transformer(patch_lat, patch_lon)
        )
        px, py = transform.transform(patch_lon, patch_lat)
        dx = px - center_x
        dy = py - center_y

        col_center = (half_m + dx) / scale_m
        row_center = (half_m - dy) / scale_m

        c0 = int(col_center - half_patch_px)
        r0 = int(row_center - half_patch_px)
        c1 = c0 + patch_px
        r1 = r0 + patch_px

        if r0 < 0 or c0 < 0 or r1 > H or c1 > W:
            # #region agent log
            if _DEBUG_BOUNDS_LOG_COUNT[0] < 3:
                _DEBUG_BOUNDS_LOG_COUNT[0] += 1
                _dbg("A", "bounds_check_fail", {"r0": r0, "c0": c0, "r1": r1, "c1": c1, "H": H, "W": W, "px": px, "py": py, "center_x": center_x, "center_y": center_y, "dx": dx, "dy": dy, "col_center": col_center, "row_center": row_center, "lat": patch_lat, "lon": patch_lon})
            # #endregion
            return None

        if tile.ndim == 3:
            return tile[:, r0:r1, c0:c1].copy()
        return tile[:, r0:r1, c0:c1].copy()

    def get_patches_batched(
        self,
        locations: list[tuple[float, float, datetime]],
        patch_size_m: float,
        tile_size_m: float = 2000.0,
        tolerance_days: int = 30,
        force_download: bool = False,
        utm_zone: int = 32,
    ) -> list[tuple[tuple[float, float], Sentinel2Patch | None, str | None]]:
        """
        Fetch patches for many locations using tile-based batching.

        Groups locations into tiles, downloads each tile once, then extracts
        individual patches. Much faster than get_patch() per location.

        Args:
            locations: List of (lat, lon, date) tuples
            patch_size_m: Size of each patch in meters (e.g. 320)
            tile_size_m: Size of download tiles in meters (e.g. 2000)
            tolerance_days: Search window for Sentinel image date
            force_download: Skip cache and re-download
            utm_zone: UTM zone for tiling (default 32 for Denmark)

        Returns:
            List of ((lat, lon), patch or None, error_msg or None)
        """
        half_m = tile_size_m / 2.0
        scale_m = 10.0

        utm_crs = CRS.from_dict({"proj": "utm", "zone": utm_zone, "north": True})
        to_utm = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
        to_wgs84 = Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True)

        def tile_key(lat: float, lon: float) -> tuple[int, int]:
            x, y = to_utm.transform(lon, lat)
            return (int(x // tile_size_m) * int(tile_size_m), int(y // tile_size_m) * int(tile_size_m))

        def tile_center(tx: int, ty: int) -> tuple[float, float]:
            cx = tx + half_m
            cy = ty + half_m
            lon, lat = to_wgs84.transform(cx, cy)
            return lat, lon

        tiles: dict[tuple[int, int], list[tuple[float, float, datetime, int]]] = {}
        for idx, (lat, lon, date) in enumerate(locations):
            tk = tile_key(lat, lon)
            if tk not in tiles:
                tiles[tk] = []
            tiles[tk].append((lat, lon, date, idx))

        results: list[tuple[tuple[float, float], Sentinel2Patch | None, str | None]] = [
            ((0.0, 0.0), None, None) for _ in locations
        ]

        # #region agent log
        _tile_idx, _extract_fail_count = 0, 0
        _n_no_cand, _n_no_cloud, _n_dl_err, _n_bounds = 0, 0, 0, 0
        _DEBUG_BOUNDS_LOG_COUNT[0] = 0
        # #endregion
        for (tx, ty), points_in_tile in tiles.items():
            lat_c, lon_c = tile_center(tx, ty)
            date_ref = points_in_tile[0][2]

            candidates = self.find_images(lat_c, lon_c, date_ref, tolerance_days)
            if not candidates:
                # #region agent log
                _n_no_cand += 1
                if _tile_idx == 0:
                    _dbg("C", "first_tile_no_candidates", {"tx": tx, "ty": ty, "lat_c": lat_c, "lon_c": lon_c, "date": str(date_ref)})
                # #endregion
                for (lat, lon, _, idx) in points_in_tile:
                    results[idx] = ((lat, lon), None, "No image data")
                _tile_idx += 1
                continue

            valid = [c for c in candidates if c.cloudy_pixel_percentage <= self.cloud_threshold]
            if not valid:
                # #region agent log
                _n_no_cloud += 1
                if _tile_idx == 0:
                    _dbg("C", "first_tile_no_cloud_free", {"tx": tx, "ty": ty, "n_candidates": len(candidates), "min_cloud": min(c.cloudy_pixel_percentage for c in candidates)})
                # #endregion
                for (lat, lon, _, idx) in points_in_tile:
                    results[idx] = ((lat, lon), None, "No cloud-free image")
                _tile_idx += 1
                continue

            selected = valid[0]
            try:
                tile_data, cx, cy, half = self._download_tile(
                    selected, lat_c, lon_c, tile_size_m, scale_m, utm_zone
                )
                # #region agent log
                if _tile_idx == 0:
                    _dbg("B", "first_tile_downloaded", {"shape": list(tile_data.shape), "cx": cx, "cy": cy, "half_m": half})
                # #endregion
            except Exception as e:
                # #region agent log
                _n_dl_err += 1
                _dbg("D", "tile_download_error", {"tile_idx": _tile_idx, "err": str(e)})
                # #endregion
                for (lat, lon, _, idx) in points_in_tile:
                    results[idx] = ((lat, lon), None, str(e))
                _tile_idx += 1
                continue

            for lat, lon, date, idx in points_in_tile:
                cache_path = self._get_cache_path(lat, lon, date, patch_size_m)
                if not force_download and cache_path.exists():
                    try:
                        patch = Sentinel2Patch.load(cache_path)
                        results[idx] = ((lat, lon), patch, None)
                        continue
                    except Exception:
                        pass

                patch_arr = self._extract_patch_from_tile(
                    tile_data, cx, cy, half, lat, lon, patch_size_m, scale_m, utm_zone
                )
                if patch_arr is None:
                    # #region agent log
                    _n_bounds += 1
                    if _extract_fail_count < 3:
                        _extract_fail_count += 1
                        _dbg("B", "extract_bounds_fail", {"lat": lat, "lon": lon, "tile_idx": _tile_idx, "shape": list(tile_data.shape)})
                    # #endregion
                    results[idx] = ((lat, lon), None, "Patch outside tile bounds")
                    continue

                patch = Sentinel2Patch(
                    data=patch_arr,
                    bands=self.bands,
                    timestamp=selected.timestamp,
                    cloud_cover=selected.cloud_cover,
                    source="earth_engine",
                    centroid_lat=lat,
                    centroid_lon=lon,
                    size_m=patch_size_m,
                )
                patch.save(cache_path)
                results[idx] = ((lat, lon), patch, None)

        # #region agent log
        _dbg("E", "batch_summary", {"n_tiles": len(tiles), "n_no_candidates": _n_no_cand, "n_no_cloud": _n_no_cloud, "n_download_err": _n_dl_err, "n_bounds_fail": _n_bounds})
        # #endregion
        return results

    def list_cached_patches(self) -> list[Path]:
        """List all cached patch files."""
        return sorted(self.cache_dir.glob("*.npz"))

    def clear_cache(self) -> int:
        """Clear all cached patches. Returns number of files removed."""
        count = 0
        for f in self.cache_dir.glob("*.npz"):
            f.unlink()
            count += 1
        return count
