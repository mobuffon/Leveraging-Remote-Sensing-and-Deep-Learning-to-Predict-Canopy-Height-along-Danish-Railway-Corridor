from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .sentinel2_catalog import Sentinel2Catalog, Sentinel2Patch


@dataclass
class TrainingSample:
    """A single training sample combining Sentinel-2 and ground truth."""

    sentinel_patch: Sentinel2Patch
    canopy_height: float
    latitude: float
    longitude: float
    lidar_source_file: str


class GroundTruthConnector:
    """
    Connects LiDAR ground truth with Sentinel-2 catalog.

    Reads ground truth data and provides lookups for canopy height
    at specific locations. Integrates with Sentinel2Catalog to
    create training samples.
    """

    def __init__(self, ground_truth_path: Path):
        """
        Initialize with ground truth file.

        Args:
            ground_truth_path: Path to ground truth Parquet or CSV file

        Raises:
            FileNotFoundError: If ground truth file does not exist
            ValueError: If file format not supported
        """
        path = Path(ground_truth_path)
        if not path.exists():
            raise FileNotFoundError(f"Ground truth file not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".csv":
            self.df = pd.read_csv(path)
        elif suffix in (".parquet", ".pq"):
            self.df = pd.read_parquet(path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Use .csv or .parquet")

        required_cols = {"latitude", "longitude", "canopy_height"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"Ground truth missing required columns: {missing}")

    def get_unique_locations(
        self,
        grid_size_m: int | None = None,
    ) -> pd.DataFrame:
        """
        Get unique (lat, lon) locations from ground truth.

        Args:
            grid_size_m: Filter to specific grid resolution (optional)

        Returns:
            DataFrame with columns: latitude, longitude, source_file,
            mean_canopy_height, grid_size_m
        """
        df = self.df

        if grid_size_m is not None:
            if "grid_size_m" not in df.columns:
                raise ValueError("grid_size_m column not in ground truth data")
            df = df[df["grid_size_m"] == grid_size_m]

        if df.empty:
            return pd.DataFrame(
                columns=["latitude", "longitude", "source_file", "mean_canopy_height"]
            )

        agg_dict = {"canopy_height": "mean"}
        if "source_file" in df.columns:
            agg_dict["source_file"] = "first"
        if "grid_size_m" in df.columns:
            agg_dict["grid_size_m"] = "first"

        grouped = df.groupby(["latitude", "longitude"]).agg(agg_dict).reset_index()
        grouped = grouped.rename(columns={"canopy_height": "mean_canopy_height"})

        return grouped

    def get_canopy_height(
        self,
        lat: float,
        lon: float,
        grid_size_m: int | None = None,
    ) -> float | None:
        """
        Get canopy height for specific location.

        Args:
            lat: Latitude (required)
            lon: Longitude (required)
            grid_size_m: Specific grid resolution (optional)

        Returns:
            Canopy height value or None if not found

        Raises:
            ValueError: If lat/lon not provided
        """
        if lat is None or lon is None:
            raise ValueError("lat and lon must be provided")

        mask = (self.df["latitude"] == lat) & (self.df["longitude"] == lon)

        if grid_size_m is not None:
            if "grid_size_m" not in self.df.columns:
                raise ValueError("grid_size_m column not in ground truth data")
            mask = mask & (self.df["grid_size_m"] == grid_size_m)

        matches = self.df[mask]

        if matches.empty:
            return None

        return float(matches["canopy_height"].iloc[0])

    def create_training_sample(
        self,
        catalog: Sentinel2Catalog,
        lat: float,
        lon: float,
        lidar_date: datetime,
        patch_size_m: float,
        tolerance_days: int | None = None,
    ) -> TrainingSample | None:
        """
        Create training sample by fetching Sentinel-2 and ground truth.

        Args:
            catalog: Initialized Sentinel2Catalog instance (required)
            lat: Latitude (required)
            lon: Longitude (required)
            lidar_date: Date of LiDAR capture (required)
            patch_size_m: Patch size in meters (required)
            tolerance_days: Date search window (optional, but recommended)

        Returns:
            TrainingSample or None if Sentinel-2 not available

        Raises:
            ValueError: If required parameters missing
        """
        if catalog is None:
            raise ValueError("catalog must be provided")
        if lat is None or lon is None:
            raise ValueError("lat and lon must be provided")
        if lidar_date is None:
            raise ValueError("lidar_date must be provided")
        if patch_size_m is None:
            raise ValueError("patch_size_m must be provided")

        canopy_height = self.get_canopy_height(lat, lon)
        if canopy_height is None:
            return None

        sentinel_patch = catalog.get_patch(
            lat=lat,
            lon=lon,
            date=lidar_date,
            size_m=patch_size_m,
            tolerance_days=tolerance_days,
        )

        if sentinel_patch is None:
            return None

        source_file = ""
        if "source_file" in self.df.columns:
            match = self.df[
                (self.df["latitude"] == lat) & (self.df["longitude"] == lon)
            ]
            if not match.empty:
                source_file = str(match["source_file"].iloc[0])

        return TrainingSample(
            sentinel_patch=sentinel_patch,
            canopy_height=canopy_height,
            latitude=lat,
            longitude=lon,
            lidar_source_file=source_file,
        )

    def create_training_dataset(
        self,
        catalog: Sentinel2Catalog,
        lidar_date: datetime,
        patch_size_m: float,
        tolerance_days: int | None = None,
        max_samples: int | None = None,
        grid_size_m: int | None = None,
    ) -> list[TrainingSample]:
        """
        Create training dataset from all ground truth locations.

        Args:
            catalog: Initialized Sentinel2Catalog (required)
            lidar_date: Date of LiDAR capture (required)
            patch_size_m: Patch size in meters (required)
            tolerance_days: Date search window (optional)
            max_samples: Limit number of samples (optional)
            grid_size_m: Filter to specific grid resolution (optional)

        Returns:
            List of successfully created TrainingSample objects
        """
        locations = self.get_unique_locations(grid_size_m=grid_size_m)

        if max_samples is not None:
            locations = locations.head(max_samples)

        samples = []
        for _, row in locations.iterrows():
            sample = self.create_training_sample(
                catalog=catalog,
                lat=row["latitude"],
                lon=row["longitude"],
                lidar_date=lidar_date,
                patch_size_m=patch_size_m,
                tolerance_days=tolerance_days,
            )
            if sample is not None:
                samples.append(sample)

        return samples
