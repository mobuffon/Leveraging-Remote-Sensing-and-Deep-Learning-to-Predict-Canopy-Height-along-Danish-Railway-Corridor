"""Band-wise normalization for Sentinel-2 patches."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dataset import CanopyHeightDataset


class BandNormalizer:
    """
    Per-band mean/std normalizer fit on training data.

    Prevents data leakage: fit only on training set, then apply the same
    stats to val/test and inference.
    """

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None  # shape (num_bands,)
        self.std: np.ndarray | None = None  # shape (num_bands,)
        self._num_bands: int | None = None

    def fit(self, dataset: CanopyHeightDataset) -> BandNormalizer:
        """
        Compute mean and std per band from dataset.

        Uses online accumulation to handle patches with different spatial sizes
        (e.g. mixed 35x34 and 7x6 patches in the same cache).

        Args:
            dataset: Training dataset. Iterates over all samples.

        Returns:
            self for chaining.
        """
        from .sentinel2_catalog import Sentinel2Patch

        num_bands = len(dataset.bands)
        band_sum = np.zeros(num_bands, dtype=np.float64)
        band_sum_sq = np.zeros(num_bands, dtype=np.float64)
        band_count = np.zeros(num_bands, dtype=np.float64)

        for i in range(len(dataset)):
            npz_path, _ = dataset._valid_entries[i]
            patch_obj = Sentinel2Patch.load(npz_path)
            patch_bands = (
                patch_obj.bands.tolist()
                if hasattr(patch_obj.bands, "tolist")
                else list(patch_obj.bands)
            )
            indices = [patch_bands.index(b) for b in dataset.bands]
            x = patch_obj.data[indices].astype(np.float64)

            # Per-band: sum over spatial dims (H, W)
            for c in range(num_bands):
                flat = x[c].flatten()
                valid = flat[~np.isnan(flat)]
                if len(valid) > 0:
                    band_sum[c] += np.sum(valid)
                    band_sum_sq[c] += np.sum(valid**2)
                    band_count[c] += len(valid)

        self.mean = np.where(band_count > 0, band_sum / band_count, 0.0).astype(np.float32)
        variance = np.where(
            band_count > 0,
            (band_sum_sq / band_count) - (self.mean.astype(np.float64) ** 2),
            0.0,
        )
        self.std = np.sqrt(np.maximum(variance, 0)).astype(np.float32)
        self._num_bands = num_bands

        # Avoid division by zero
        self.std = np.where(self.std < 1e-8, 1.0, self.std)

        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """
        Normalize array of shape (C, H, W).

        Args:
            x: Patch data, shape (num_bands, height, width).

        Returns:
            Normalized array, same shape.
        """
        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizer not fit. Call fit() first.")
        if x.shape[0] != len(self.mean):
            raise ValueError(
                f"Expected {len(self.mean)} bands, got {x.shape[0]}"
            )
        return (x - self.mean[:, None, None]) / self.std[:, None, None]

    def save(self, path: Path) -> None:
        """
        Save mean/std to JSON for reproducibility.

        Args:
            path: Output file path.
        """
        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizer not fit. Call fit() first.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        obj = {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }
        with open(path, "w") as f:
            json.dump(obj, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> BandNormalizer:
        """
        Load normalizer from JSON.

        Args:
            path: Path to saved stats.

        Returns:
            BandNormalizer instance with loaded stats.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Normalizer stats not found: {path}")
        with open(path) as f:
            obj = json.load(f)
        norm = cls()
        norm.mean = np.array(obj["mean"], dtype=np.float32)
        norm.std = np.array(obj["std"], dtype=np.float32)
        norm._num_bands = len(norm.mean)
        return norm
