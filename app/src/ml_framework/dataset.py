"""PyTorch Dataset and spatial splitting for canopy height prediction."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from .ground_truth_connector import GroundTruthConnector


def resize_transform(target_h: int, target_w: int) -> Callable[[np.ndarray], np.ndarray]:
    """
    Return a transform that resizes patch (C, H, W) to (C, target_h, target_w).
    Handles mixed patch sizes for batching.
    """

    def _resize(x: np.ndarray) -> np.ndarray:
        if x.shape[1] == target_h and x.shape[2] == target_w:
            return x
        t = torch.from_numpy(x).unsqueeze(0)  # (1, C, H, W)
        t = torch.nn.functional.interpolate(
            t, size=(target_h, target_w), mode="bilinear", align_corners=False
        )
        return t.squeeze(0).numpy()

    return _resize
from .sentinel2_catalog import Sentinel2Patch

# Full band list for Sentinel-2. Patches should be downloaded with all bands;
# models then select their subset at load time.
ALL_SENTINEL_BANDS = [
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "B8A",
    "B9",
    "B11",
    "B12",
]


class CanopyHeightDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset for canopy height prediction from cached Sentinel-2 patches.

    Reads .npz patches from a directory, matches each to ground truth via
    lat/lon, selects the band subset required by the model, and optionally
    applies a transform (e.g. normalization).
    """

    def __init__(
        self,
        patches_dir: Path,
        ground_truth: GroundTruthConnector,
        bands: list[str],
        all_bands: list[str],
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
        grid_size_m: int | None = None,
        location_filter: pd.DataFrame | None = None,
    ) -> None:
        """
        Initialize the dataset.

        Args:
            patches_dir: Directory containing .npz patch files.
            ground_truth: Connector for canopy height lookups.
            bands: Subset of bands to use (from ModelSpec).
            all_bands: Full band list patches were saved with (must be superset of bands).
            transform: Optional transform applied to patch data (C, H, W).
            grid_size_m: Filter ground truth to this resolution.
            location_filter: If provided, only include patches whose (lat,lon) is
                in this DataFrame. Must have 'latitude' and 'longitude' columns.
        """
        self.patches_dir = Path(patches_dir)
        self.ground_truth = ground_truth
        self.bands = bands
        self.all_bands = list(all_bands)
        self.transform = transform
        self.grid_size_m = grid_size_m

        # Build set of allowed (lat, lon) for filtering (round to 6 decimals)
        self._allowed_locations: set[tuple[float, float]] | None = None
        if location_filter is not None:
            if "latitude" not in location_filter.columns or "longitude" not in location_filter.columns:
                raise ValueError("location_filter must have 'latitude' and 'longitude' columns")
            self._allowed_locations = {
                (round(float(row["latitude"]), 6), round(float(row["longitude"]), 6))
                for _, row in location_filter.iterrows()
            }

        # Resolve band indices: where does each requested band appear in all_bands?
        missing = set(bands) - set(all_bands)
        if missing:
            raise ValueError(f"bands {missing} not in all_bands")
        self._band_indices = [self.all_bands.index(b) for b in bands]

        # Scan patches and keep only those with matching ground truth
        self._valid_entries: list[tuple[Path, float]] = []
        for npz_path in sorted(self.patches_dir.glob("*.npz")):
            try:
                patch = Sentinel2Patch.load(npz_path)
            except Exception:
                continue

            # Filter by location if specified
            if self._allowed_locations is not None:
                key = (round(float(patch.centroid_lat), 6), round(float(patch.centroid_lon), 6))
                if key not in self._allowed_locations:
                    continue

            # Check patch has required bands
            patch_bands = patch.bands.tolist() if hasattr(patch.bands, "tolist") else list(patch.bands)
            if not set(self.bands).issubset(set(patch_bands)):
                continue

            height = ground_truth.get_canopy_height(
                patch.centroid_lat,
                patch.centroid_lon,
                grid_size_m=grid_size_m,
            )
            if height is None:
                continue

            self._valid_entries.append((npz_path, float(height)))

    def __len__(self) -> int:
        return len(self._valid_entries)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float]:
        npz_path, height = self._valid_entries[idx]
        patch = Sentinel2Patch.load(npz_path)

        # Get band indices relative to this patch's band order
        patch_bands = patch.bands.tolist() if hasattr(patch.bands, "tolist") else list(patch.bands)
        indices = [patch_bands.index(b) for b in self.bands]

        x = patch.data[indices].copy().astype(np.float32)

        if self.transform is not None:
            x = self.transform(x)

        return torch.from_numpy(x), height


def spatial_train_val_test_split(
    locations: pd.DataFrame,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    block_size_degrees: float = 0.01,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split locations into train/val/test using spatial blocking.

    Groups locations into spatial blocks based on floor(lat/block_size) and
    floor(lon/block_size), then assigns entire blocks to splits. This prevents
    data leakage from spatial autocorrelation (nearby grid cells are correlated).

    Args:
        locations: DataFrame with "latitude" and "longitude" columns.
        val_fraction: Fraction of blocks for validation.
        test_fraction: Fraction of blocks for test.
        block_size_degrees: Size of spatial blocks in degrees.
        seed: Random seed for reproducibility.

    Returns:
        (train_locations, val_locations, test_locations)
    """
    if "latitude" not in locations.columns or "longitude" not in locations.columns:
        raise ValueError("locations must have 'latitude' and 'longitude' columns")

    if val_fraction < 0 or val_fraction >= 1:
        raise ValueError("val_fraction must be in [0, 1)")
    if test_fraction < 0 or test_fraction >= 1:
        raise ValueError("test_fraction must be in [0, 1)")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction must be < 1")

    rng = random.Random(seed)

    # Assign each location to a block
    blocks = (
        (locations["latitude"] // block_size_degrees).astype(int).astype(str)
        + "_"
        + (locations["longitude"] // block_size_degrees).astype(int).astype(str)
    )
    locations = locations.copy()
    locations["_block"] = blocks

    # Get unique blocks and shuffle
    unique_blocks = locations["_block"].unique().tolist()
    rng.shuffle(unique_blocks)

    n = len(unique_blocks)
    n_val = max(1, int(n * val_fraction))
    n_test = max(1, int(n * test_fraction))
    n_train = n - n_val - n_test

    if n_train <= 0:
        raise ValueError(
            f"Not enough blocks for split: {n} blocks, "
            f"val={n_val}, test={n_test}. Reduce val/test fractions or block_size."
        )

    val_blocks = set(unique_blocks[:n_val])
    test_blocks = set(unique_blocks[n_val : n_val + n_test])
    train_blocks = set(unique_blocks[n_val + n_test :])

    train_df = locations[locations["_block"].isin(train_blocks)].drop(columns=["_block"])
    val_df = locations[locations["_block"].isin(val_blocks)].drop(columns=["_block"])
    test_df = locations[locations["_block"].isin(test_blocks)].drop(columns=["_block"])

    return train_df, val_df, test_df
