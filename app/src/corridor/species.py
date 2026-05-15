"""
Phase 2b: Species Inference
============================
Run the trained TreeSatAI MLP or ResNet18 over corridor_s2_composite.tif,
predict tree genus for each GT point, map genus → species_group, and
enrich corridor_gt.parquet with the result.

Usage:
    python -m src.corridor.species                          # ResNet, download from S3
    python -m src.corridor.species --model mlp              # MLP
    python -m src.corridor.species --model-path /path/to/treesat_resnet.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as tv_models

from .config import DEFAULT_LINE_NAME, TREESAT_TO_RISK_GROUP, corridor_paths

# ── Constants ─────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_DIR = REPO_ROOT / "data" / "models" / "treesat_s2"
S3_BUCKET = "canopy-height-dat"
S3_PREFIX = "models/treesat_s2"

# Standard TreeSatAI S2 L2A reflectance scale (divide raw DN by this)
S2_SCALE = 10_000.0

# MLP patch size: 6×6 → flattened 432 features (12 bands × 36 pixels)
MLP_PATCH_PX = 6

# ResNet patch size: 20×20 (standard TreeSatAI S2 patch at 10 m)
RESNET_PATCH_PX = 20

# TreeSatAI 15 genera, sorted alphabetically — these are the model output classes
TREESAT_CLASSES: list[str] = [
    "Abies", "Acer", "Alnus", "Betula", "Fagus",
    "Fraxinus", "Larix", "Picea", "Pinus", "Populus",
    "Prunus", "Pseudotsuga", "Quercus", "Robinia", "Tilia",
]

NUM_CLASSES = len(TREESAT_CLASSES)   # 15
NUM_BANDS = 12


# ── Model definitions ─────────────────────────────────────────────────────────

class _TreeSatMLP(nn.Module):
    """3-layer MLP matching the saved treesat_mlp.pt checkpoint."""

    def __init__(self, in_features: int = MLP_PATCH_PX ** 2 * NUM_BANDS,
                 num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 512)
        self.head = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in_features)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return self.head(x)


class _TreeSatResNet(nn.Module):
    """ResNet18 with 12-band first conv, matching treesat_resnet.pt checkpoint."""

    def __init__(self, in_channels: int = NUM_BANDS,
                 num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.model = tv_models.resnet18(weights=None)
        self.model.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.model.fc = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ── Model loading ──────────────────────────────────────────────────────────────

def _local_model_path(model_name: str) -> Path:
    return DEFAULT_MODEL_DIR / f"treesat_{model_name}.pt"


def _ensure_model_local(model_name: str) -> Path:
    """Return local path to model weights, downloading from S3 if needed."""
    local = _local_model_path(model_name)
    if local.exists():
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    s3_key = f"{S3_PREFIX}/treesat_{model_name}.pt"
    print(f"  Downloading s3://{S3_BUCKET}/{s3_key} → {local} …")
    import subprocess
    result = subprocess.run(
        ["aws", "s3", "cp", f"s3://{S3_BUCKET}/{s3_key}", str(local)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to download model from S3:\n{result.stderr}"
        )
    return local


def load_model(
    model_name: str = "resnet",
    model_path: str | Path | None = None,
    device: torch.device | None = None,
) -> tuple[nn.Module, int]:
    """
    Load a TreeSat model from a local path or S3.

    Returns (model, patch_size_px).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model_path is None:
        model_path = _ensure_model_local(model_name)

    state_dict = torch.load(str(model_path), map_location="cpu")

    if model_name == "resnet":
        model = _TreeSatResNet()
        patch_px = RESNET_PATCH_PX
    elif model_name == "mlp":
        model = _TreeSatMLP()
        patch_px = MLP_PATCH_PX
    else:
        raise ValueError(f"model_name must be 'resnet' or 'mlp', got {model_name!r}")

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model.to(device)
    print(f"  Loaded {model_name.upper()} from {model_path}  (device={device})")
    return model, patch_px


# ── Patch extraction ───────────────────────────────────────────────────────────

def _extract_patches(
    s2_data: np.ndarray,
    transform,
    xs_utm: np.ndarray,
    ys_utm: np.ndarray,
    patch_px: int,
) -> np.ndarray:
    """
    Extract square patches centred on each (x_utm, y_utm) point.

    Parameters
    ----------
    s2_data : (12, H, W) float32 array of normalised S2 values
    transform : rasterio Affine transform
    xs_utm, ys_utm : UTM coordinates of GT points
    patch_px : patch side length in pixels

    Returns
    -------
    patches : (N, 12, patch_px, patch_px) float32
    valid_mask : (N,) bool — False if the point falls outside the raster
    """
    from rasterio.transform import rowcol

    _, h, w = s2_data.shape
    half = patch_px // 2
    n = len(xs_utm)
    patches = np.zeros((n, NUM_BANDS, patch_px, patch_px), dtype=np.float32)
    valid_mask = np.ones(n, dtype=bool)

    # Reflect-pad the full raster once to handle edge points safely
    pad = half + 1
    padded = np.pad(s2_data, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")

    rows, cols = rowcol(transform, xs_utm, ys_utm)

    for i, (row, col) in enumerate(zip(rows, cols)):
        # Check point falls within original raster
        if row < 0 or row >= h or col < 0 or col >= w:
            valid_mask[i] = False
            continue

        # Offset into padded array
        pr, pc = row + pad, col + pad
        r0, r1 = pr - half, pr - half + patch_px
        c0, c1 = pc - half, pc - half + patch_px
        patches[i] = padded[:, r0:r1, c0:c1]

    return patches, valid_mask


# ── Inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(
    model: nn.Module,
    patches: np.ndarray,
    patch_px: int,
    batch_size: int = 512,
    device: torch.device | None = None,
) -> np.ndarray:
    """
    Run batched forward pass and return softmax probabilities.

    Parameters
    ----------
    patches : (N, 12, patch_px, patch_px)

    Returns
    -------
    probs : (N, NUM_CLASSES) float32 — softmax probabilities
    """
    import torch.nn.functional as F

    if device is None:
        device = next(model.parameters()).device

    n = len(patches)
    probs = np.empty((n, NUM_CLASSES), dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = torch.from_numpy(patches[start:end]).to(device)  # (B, 12, H, W)

        if isinstance(model, _TreeSatMLP):
            batch = batch.flatten(1)   # (B, 432)

        logits = model(batch)                          # (B, 15)
        probs[start:end] = F.softmax(logits, dim=1).cpu().numpy()

    return probs


# ── Species mapping ────────────────────────────────────────────────────────────

def genus_to_species_group(genus: str) -> str:
    """Map a TreeSatAI genus name to a ForestGALES risk group."""
    return TREESAT_TO_RISK_GROUP.get(genus, "other_broadleaf")


# ── Main ──────────────────────────────────────────────────────────────────────

def predict_species(
    gt_parquet: str | Path | None = None,
    s2_tif: str | Path | None = None,
    output_parquet: str | Path | None = None,
    line_name: str = DEFAULT_LINE_NAME,
    model_name: str = "resnet",
    model_path: str | Path | None = None,
    batch_size: int = 512,
    device: str | None = None,
) -> pd.DataFrame:
    """
    Run TreeSatAI species inference over the corridor and enrich corridor_gt.parquet.

    TIF selection priority (auto-detected when s2_tif is not specified):
        1. Summer + winter seasonal TIFs if both exist → probabilities averaged
        2. Summer TIF only if it exists
        3. Falls back to the single-date composite (corridor_s2_composite.tif)

    Adds columns:
        predicted_genus   (str)  — TreeSatAI genus prediction, e.g. "Picea"
        species_group     (str)  — ForestGALES risk group, e.g. "spruce"

    Returns the enriched DataFrame (also saved to output_parquet).
    """
    import rasterio

    paths = corridor_paths(line_name, REPO_ROOT)
    if gt_parquet is None:
        gt_parquet = paths["gt_parquet"]
    if output_parquet is None:
        output_parquet = paths["gt_parquet"]   # enrich in-place
    gt_parquet = Path(gt_parquet)
    output_parquet = Path(output_parquet)

    # Resolve which S2 TIF(s) to use
    if s2_tif is not None:
        s2_tifs = [Path(s2_tif)]
    else:
        summer = paths["s2_summer_tif"]
        winter = paths["s2_winter_tif"]
        if summer.exists() and winter.exists():
            s2_tifs = [summer, winter]
        elif summer.exists():
            s2_tifs = [summer]
        else:
            s2_tifs = [paths["s2_tif"]]

    _device = torch.device(device) if device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )

    print(f"\n{'='*60}")
    print(f"VegRisk — Species Inference  (model={model_name})")
    print(f"{'='*60}\n")

    # ── Load GT points ─────────────────────────────────────────────────────────
    print("[1/5] Loading corridor GT …")
    df = pd.read_parquet(gt_parquet)
    print(f"  {len(df):,} points")

    # ── Load S2 composites ─────────────────────────────────────────────────────
    print(f"\n[2/5] Loading S2 composite(s) … ({len(s2_tifs)} TIF(s))")
    xs = df["x_utm"].to_numpy()
    ys = df["y_utm"].to_numpy()

    # ── Load model ─────────────────────────────────────────────────────────────
    print("\n[3/5] Loading model …")
    model, patch_px = load_model(model_name, model_path, _device)

    # ── Extract patches & run inference per TIF, accumulate probabilities ──────
    print(f"\n[4/5] Extracting {patch_px}×{patch_px} px patches for {len(df):,} points …")
    combined_valid = np.ones(len(df), dtype=bool)
    accumulated_probs = np.zeros((len(df), NUM_CLASSES), dtype=np.float32)

    for tif_path in s2_tifs:
        print(f"  TIF: {tif_path.name}")
        with rasterio.open(tif_path) as src:
            s2_raw = src.read().astype(np.float32)  # (12, H, W)
            transform = src.transform
            print(f"    Shape: {s2_raw.shape}  CRS: {src.crs}")

        s2_norm = s2_raw / S2_SCALE
        print(f"    Reflectance range: {s2_norm.min():.4f} – {s2_norm.max():.4f}")

        patches, valid_mask = _extract_patches(s2_norm, transform, xs, ys, patch_px)
        combined_valid &= valid_mask
        n_invalid = (~valid_mask).sum()
        if n_invalid > 0:
            print(f"    WARNING: {n_invalid} points outside extent — will be 'unknown'")

        probs = run_inference(model, patches, patch_px, batch_size, _device)
        accumulated_probs += probs

    # Average probabilities across TIFs, then take argmax
    avg_probs = accumulated_probs / len(s2_tifs)

    # ── Run inference ──────────────────────────────────────────────────────────
    print(f"\n[5/5] Averaging probabilities across {len(s2_tifs)} TIF(s) and classifying …")
    class_indices = avg_probs.argmax(axis=1)
    print(f"  Done.")

    # ── Map predictions to genus and species_group ─────────────────────────────
    genera = np.array([TREESAT_CLASSES[i] for i in class_indices])
    genera[~combined_valid] = "unknown"

    df = df.copy()
    df["predicted_genus"] = genera
    df["species_group"] = [
        genus_to_species_group(g) if g != "unknown" else "unknown"
        for g in genera
    ]

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\nGenus distribution:")
    for genus, count in (
        pd.Series(genera).value_counts().items()
    ):
        sg = genus_to_species_group(genus) if genus != "unknown" else "unknown"
        print(f"  {genus:15s} ({sg:15s}): {count:6,}  ({count/len(df)*100:.1f}%)")

    # ── Save ───────────────────────────────────────────────────────────────────
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)
    print(f"\nSaved → {output_parquet}")

    return df


# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run TreeSatAI species inference over the corridor S2 composite."
    )
    p.add_argument("--line-name", default=DEFAULT_LINE_NAME)
    p.add_argument("--gt-parquet", default=None, help="Override input path")
    p.add_argument("--s2-tif", default=None, help="Override S2 composite path")
    p.add_argument("--output", default=None, help="Override output path")
    p.add_argument(
        "--model", default="resnet", choices=["resnet", "mlp"],
        help="Which trained model to use (default: resnet)",
    )
    p.add_argument(
        "--model-path", default=None,
        help="Path to .pt weights file. If omitted, downloads from S3.",
    )
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--device", default=None, help="e.g. 'cpu', 'cuda', 'mps'")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    predict_species(
        gt_parquet=args.gt_parquet,
        s2_tif=args.s2_tif,
        output_parquet=args.output,
        line_name=args.line_name,
        model_name=args.model,
        model_path=args.model_path,
        batch_size=args.batch_size,
        device=args.device,
    )
