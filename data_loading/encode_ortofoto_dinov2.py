"""Encode 2025 12.5 cm GeoDanmark orthophotos into a compact 2.5 m DINOv2 feature cache.

Pipeline (two passes):

  Pass 1 — fit a global PCA (default 32 dims) on a random sample of DINOv2 ViT-B/14
           patch tokens drawn from all requested blocks.
  Pass 2 — encode every 1 km tile of each block, project the 768-D tokens through
           the fitted PCA, and stitch into a per-block ``(4000, 4000, pca_dims)``
           float16 cube that pairs one-to-one with the existing AlphaEarth cache
           at the 2.5 m grid (identical ``(row_off, col_off)`` slicing convention).

Why this layout
---------------
* The 12.5 cm RGB orthophotos are downsampled to ~17.86 cm/px (5600×5600 per
  1 km tile) so the DINOv2 14 px patch grid lands exactly on the 2.5 m grid,
  producing 400×400 patch tokens per 1 km tile.
* Per 10 km block: 10×10 tiles × 400² patches = a 4000×4000 grid at 2.5 m.
* The raster orientation of the output cube matches the rest of the repo
  (row 0 = north, col 0 = west). Slice a 1 km training tile with
  ``cube[row_off*400:(row_off+1)*400, col_off*400:(col_off+1)*400, :]``.

CLI
---
    conda run -n canopy-height python data_loading/encode_ortofoto_dinov2.py \\
        --blocks 614_65 614_66 615_65 615_66 \\
        --year 2025 \\
        --bearer-token "$DATAFORSYNINGEN_BEARER_TOKEN"

The bearer token is short-lived; pass via ``--bearer-token`` or via the
``DATAFORSYNINGEN_BEARER_TOKEN`` environment variable.
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import random
import re
import shutil
import sys
import time
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image
from sklearn.decomposition import PCA
from tqdm import tqdm

try:
    import rasterio
    from rasterio.io import MemoryFile
except ImportError as err:
    raise SystemExit(
        "rasterio is required. Install the project conda env (`canopy-height`)."
    ) from err

warnings.filterwarnings("ignore", category=UserWarning, module="dinov2")
warnings.filterwarnings("ignore", category=FutureWarning)

log = logging.getLogger("encode_ortofoto_dinov2")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATAFORSYNINGEN_URL = (
    "https://api.dataforsyningen.dk/rest/fildownload/v1.0/ortofoto/12_5CM/"
    "10km_{year}_{block}_TIF_UTM32-ETRS89.zip"
)

# ImageNet stats for DINOv2 (3-channel natural RGB pretraining).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Orthophoto native tile size and target resize so that 14 px patches land on 2.5 m.
TILE_NATIVE_PX = 8000          # 12.5 cm × 8000 = 1 km
TILE_RESIZED_PX = 5600         # 14 px × 400 = 5600 → 400 patches per 1 km at 2.5 m
PATCH_SIDE = 14                # DINOv2 patch size
PATCHES_PER_TILE = 400         # TILE_RESIZED_PX / PATCH_SIDE = 400
BLOCK_PATCHES = 4000           # 10 × 400 (one 10 km block at 2.5 m)

# DINOv2 native crop = 518 = 37×14. A 560×560 crop (40×40 patches) also works via
# positional-embedding interpolation and tiles 5600 exactly (10×10), avoiding the
# overlap-stitching complications mentioned in the task plan.
ENCODE_TILE_PX = 560
ENCODE_TILE_PATCHES = ENCODE_TILE_PX // PATCH_SIDE  # = 40
ENCODE_TILES_PER_SIDE = TILE_RESIZED_PX // ENCODE_TILE_PX  # = 10

# 1 km TIF filename pattern emitted by Dataforsyningen:
# e.g. "2025_6140_650_TIF_UTM32-ETRS89.tif". We don't strictly parse it — the bounds
# come from the GeoTIFF transform itself — but we use a permissive regex to find TIFs.
TIF_GLOB_PATTERNS = ("*.tif", "*.TIF", "*.tiff", "*.TIFF")


def _is_tif_member(name: str) -> bool:
    lower = name.lower()
    return lower.endswith(".tif") or lower.endswith(".tiff")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--blocks", nargs="+", required=True, help="Block ids e.g. 614_65 614_66")
    p.add_argument("--year", type=int, default=2025)
    p.add_argument("--encoder", default="dinov2_vitb14_reg")
    p.add_argument("--pca-dims", type=int, default=32)
    p.add_argument("--tmp-dir", default="data/_tmp/ortofoto")
    p.add_argument("--out-dir", default="data/dino_2_5m")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--skip-existing", action=argparse.BooleanOptionalAction, default=True,
        help="Skip encoding blocks whose output NPZ already exists.",
    )
    p.add_argument("--keep-raw", action="store_true", help="Keep zip + extracted TIFs after encoding.")
    p.add_argument("--pca-sample-tiles-per-block", type=int, default=10)
    p.add_argument("--pca-pixels-per-tile", type=int, default=2500)
    p.add_argument("--bearer-token", default=None,
                   help="Bearer token for api.dataforsyningen.dk. "
                        "Falls back to $DATAFORSYNINGEN_BEARER_TOKEN.")
    p.add_argument("--batch-size", type=int, default=16, help="Encode micro-batch size (560² crops).")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--log-level", default="INFO")
    return p


def _resolve_bearer_token(arg_value: str | None) -> str:
    token = arg_value or os.environ.get("DATAFORSYNINGEN_BEARER_TOKEN")
    if not token:
        raise SystemExit(
            "Bearer token required. Pass --bearer-token or set "
            "DATAFORSYNINGEN_BEARER_TOKEN in the environment."
        )
    return token


# ---------------------------------------------------------------------------
# Download / extract
# ---------------------------------------------------------------------------

def _download_block_zip(block: str, year: int, token: str, zip_path: Path,
                        chunk_mb: int = 8) -> float:
    """Stream-download one block zip. Returns size in GB."""
    url = DATAFORSYNINGEN_URL.format(year=year, block=block) + f"?bearertoken={token}"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = zip_path.with_suffix(zip_path.suffix + ".partial")

    with requests.get(url, stream=True, timeout=(30, 300)) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        got = 0
        with open(tmp_path, "wb") as fh, tqdm(
            total=total, unit="B", unit_scale=True, unit_divisor=1024,
            desc=f"download {block}", leave=False,
        ) as bar:
            for chunk in r.iter_content(chunk_size=chunk_mb * 1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                got += len(chunk)
                bar.update(len(chunk))
    tmp_path.replace(zip_path)
    return zip_path.stat().st_size / 1e9


def _list_zip_tifs(zip_path: Path) -> list[str]:
    with zipfile.ZipFile(zip_path) as zf:
        names = [m.filename for m in zf.infolist() if _is_tif_member(m.filename)]
    return sorted(names)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def block_extent_utm(block_id: str) -> tuple[int, int, int, int]:
    """``block_id = "<N>_<E>"`` → ``(left, bottom, right, top)`` in EPSG:25832.

    ``SW = (E*10000, N*10000)``; block side = 10 km. Matches AE / GT / S1.
    """
    n_str, e_str = block_id.split("_")
    n, e = int(n_str), int(e_str)
    left = e * 10_000
    bottom = n * 10_000
    return left, bottom, left + 10_000, bottom + 10_000


def _tile_offset_in_block(left: float, top: float, block_left: int, block_top: int
                          ) -> tuple[int, int]:
    """Return ``(row_off, col_off)`` of a 1 km tile within its block.

    ``row_off = 0`` at the top (north), ``col_off = 0`` at the left (west).
    """
    col_off = int(round((left - block_left) / 1000.0))
    row_off = int(round((block_top - top) / 1000.0))
    return row_off, col_off


# ---------------------------------------------------------------------------
# TIF → DINOv2 patch tokens
# ---------------------------------------------------------------------------

def _open_rasterio(tif_source: Path | bytes):
    """Return a context manager yielding an open rasterio dataset.

    ``tif_source`` is either a file path or an in-memory bytes blob (e.g. from
    a zip member stream).
    """
    if isinstance(tif_source, (bytes, bytearray, memoryview)):
        mem = MemoryFile(bytes(tif_source))
        dataset = mem.open()

        class _Ctx:
            def __enter__(self_inner):
                return dataset

            def __exit__(self_inner, exc_type, exc, tb):
                dataset.close()
                mem.close()

        return _Ctx()
    return rasterio.open(tif_source)


def _read_rgb_tile(tif_source: Path | bytes
                   ) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Read R, G, B bands → ``(8000, 8000, 3)`` uint8 and bounds ``(left, bottom, right, top)``."""
    with _open_rasterio(tif_source) as src:
        band_count = src.count
        if band_count < 3:
            raise ValueError(f"{tif_source} has {band_count} bands (<3); cannot form RGB.")
        # GeoDanmark orthophotos use band order (R, G, B, NIR). Confirm with dtype=uint8.
        rgb = src.read(indexes=(1, 2, 3), out_dtype="uint8")  # (3, H, W)
        rgb = np.transpose(rgb, (1, 2, 0))  # (H, W, 3)
        left, bottom, right, top = src.bounds
        crs = src.crs
    if rgb.shape[0] != TILE_NATIVE_PX or rgb.shape[1] != TILE_NATIVE_PX:
        # Some deliveries may come at 8001 or similar due to rounding; resize to 8000 first.
        img = Image.fromarray(rgb)
        img = img.resize((TILE_NATIVE_PX, TILE_NATIVE_PX), Image.LANCZOS)
        rgb = np.asarray(img)
    if crs is not None and crs.to_epsg() != 25832:
        raise ValueError(f"{tif_source}: CRS {crs} is not EPSG:25832.")
    return rgb, (float(left), float(bottom), float(right), float(top))


def _read_zip_tif_bytes(zip_path: Path, member: str) -> bytes:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as fh:
            return fh.read()


def _resize_rgb_for_encoder(rgb_uint8: np.ndarray) -> np.ndarray:
    """``(8000, 8000, 3)`` uint8 → ``(TILE_RESIZED_PX, TILE_RESIZED_PX, 3)`` float32 in [0,1], ImageNet-normalised."""
    img = Image.fromarray(rgb_uint8).resize((TILE_RESIZED_PX, TILE_RESIZED_PX), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr


@torch.inference_mode()
def _encode_tile_768(model: torch.nn.Module, tile_chw: torch.Tensor,
                     batch_size: int) -> torch.Tensor:
    """Encode a ``(3, 5600, 5600)`` tensor by 10×10 non-overlapping 560² crops.

    Returns ``(400, 400, 768)`` float16 tensor on CPU.
    """
    device = next(model.parameters()).device
    assert tile_chw.shape == (3, TILE_RESIZED_PX, TILE_RESIZED_PX), tile_chw.shape

    crops: list[torch.Tensor] = []
    for i in range(ENCODE_TILES_PER_SIDE):
        for j in range(ENCODE_TILES_PER_SIDE):
            y0 = i * ENCODE_TILE_PX
            x0 = j * ENCODE_TILE_PX
            crops.append(tile_chw[:, y0:y0 + ENCODE_TILE_PX, x0:x0 + ENCODE_TILE_PX])
    stack = torch.stack(crops, dim=0)  # (100, 3, 560, 560)

    out = torch.empty(
        ENCODE_TILES_PER_SIDE * ENCODE_TILES_PER_SIDE,
        ENCODE_TILE_PATCHES * ENCODE_TILE_PATCHES,
        model.embed_dim,
        dtype=torch.float16,
    )
    for start in range(0, stack.shape[0], batch_size):
        end = min(start + batch_size, stack.shape[0])
        batch = stack[start:end].to(device=device, dtype=torch.float16, non_blocking=True)
        feats = model.forward_features(batch)["x_norm_patchtokens"]  # (B, 1600, 768)
        out[start:end] = feats.detach().to(dtype=torch.float16).cpu()

    # Reshape (100, 1600, 768) → (400, 400, 768) in raster order.
    out = out.view(
        ENCODE_TILES_PER_SIDE, ENCODE_TILES_PER_SIDE,
        ENCODE_TILE_PATCHES, ENCODE_TILE_PATCHES,
        model.embed_dim,
    )
    out = out.permute(0, 2, 1, 3, 4).contiguous().view(
        ENCODE_TILES_PER_SIDE * ENCODE_TILE_PATCHES,
        ENCODE_TILES_PER_SIDE * ENCODE_TILE_PATCHES,
        model.embed_dim,
    )
    return out


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def _load_dinov2(encoder: str, device: str) -> torch.nn.Module:
    log.info("Loading DINOv2 weights: %s", encoder)
    model = torch.hub.load("facebookresearch/dinov2", encoder, trust_repo=True, verbose=False)
    model = model.to(device=device, dtype=torch.float16).eval()
    return model


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------

@dataclass
class BlockState:
    block: str
    zip_path: Path
    members: list[str]


def _prepare_block_zip(block: str, year: int, token: str, tmp_root: Path) -> BlockState:
    """Ensure the block zip is on disk; list its TIF members without extracting."""
    zip_path = tmp_root / f"{block}.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 1e6:
        size_gb = _download_block_zip(block, year, token, zip_path)
        log.info("[%s] downloaded zip %.2f GB → %s", block, size_gb, zip_path)
    else:
        log.info("[%s] reuse existing zip %s (%.2f GB)",
                 block, zip_path, zip_path.stat().st_size / 1e9)
    members = _list_zip_tifs(zip_path)
    if len(members) < 100:
        raise RuntimeError(f"[{block}] expected 100 TIFs in zip, found {len(members)}")
    return BlockState(block=block, zip_path=zip_path, members=members)


def _classify_tile(bounds_ltrb: tuple[float, float, float, float], block_id: str, name: str
                   ) -> tuple[int, int]:
    """Return (row_off, col_off) for a 1 km TIF relative to its block (0-9, top-left origin)."""
    left, _bottom, _right, top = bounds_ltrb
    block_left, _block_bottom, _block_right, block_top = block_extent_utm(block_id)
    row_off, col_off = _tile_offset_in_block(left, top, block_left, block_top)
    if not (0 <= row_off <= 9 and 0 <= col_off <= 9):
        raise ValueError(
            f"{name}: (row_off, col_off) = ({row_off}, {col_off}) "
            f"outside block {block_id} extent."
        )
    return row_off, col_off


# ---------------------------------------------------------------------------
# Pass 1 — fit global PCA
# ---------------------------------------------------------------------------

def _fit_global_pca(
    block_states: list[BlockState],
    model: torch.nn.Module, pca_dims: int,
    sample_tiles_per_block: int, sample_pixels_per_tile: int,
    batch_size: int, rng: random.Random,
) -> PCA:
    samples: list[np.ndarray] = []
    for state in block_states:
        members = state.members
        if len(members) < sample_tiles_per_block:
            raise RuntimeError(
                f"[{state.block}] only {len(members)} members, need {sample_tiles_per_block}")
        chosen = rng.sample(members, sample_tiles_per_block)
        log.info("[pca] sampling %d tiles from %s", sample_tiles_per_block, state.block)
        for name in tqdm(chosen, desc=f"pca {state.block}", leave=False):
            blob = _read_zip_tif_bytes(state.zip_path, name)
            rgb, _bounds = _read_rgb_tile(blob)
            norm = _resize_rgb_for_encoder(rgb)
            tile_chw = torch.from_numpy(norm).permute(2, 0, 1).contiguous()
            feats = _encode_tile_768(model, tile_chw, batch_size=batch_size)  # (400,400,768) fp16 cpu
            flat = feats.reshape(-1, feats.shape[-1]).numpy()
            idx = rng.sample(range(flat.shape[0]),
                             k=min(sample_pixels_per_tile, flat.shape[0]))
            samples.append(flat[idx].astype(np.float32))
            del feats, tile_chw, norm, rgb, blob

    total = int(sum(s.shape[0] for s in samples))
    log.info("[pca] fitting PCA(%d) on %d token samples (dim=%d)",
             pca_dims, total, samples[0].shape[1])
    X = np.concatenate(samples, axis=0)
    pca = PCA(n_components=pca_dims, copy=False)
    t0 = time.time()
    pca.fit(X)
    log.info("[pca] fitted in %.1fs; explained variance ratio sum = %.3f",
             time.time() - t0, float(pca.explained_variance_ratio_.sum()))
    return pca


# ---------------------------------------------------------------------------
# Pass 2 — encode, project, stitch, save
# ---------------------------------------------------------------------------

def _encode_and_save_block(
    state: BlockState, block_id: str, year: int, encoder_name: str,
    model: torch.nn.Module, pca_mean: np.ndarray, pca_components: np.ndarray,
    out_dir: Path, pca_rel_path: str, pca_dims: int, batch_size: int,
    keep_raw: bool,
) -> Path:
    out_path = out_dir / f"DINOv2B_{block_id}_patch2_5m.npz"
    block_left, block_bottom, block_right, block_top = block_extent_utm(block_id)

    cube = np.zeros((BLOCK_PATCHES, BLOCK_PATCHES, pca_dims), dtype=np.float16)
    members = state.members
    log.info("[%s] encoding %d tiles → %s", block_id, len(members), out_path.name)

    pca_mean_t = torch.from_numpy(pca_mean.astype(np.float32))                      # (768,)
    pca_comp_t = torch.from_numpy(pca_components.astype(np.float32)).t().contiguous()  # (768, pca_dims)

    t_enc = 0.0
    seen = set()
    for name in tqdm(members, desc=f"encode {block_id}"):
        blob = _read_zip_tif_bytes(state.zip_path, name)
        rgb, bounds = _read_rgb_tile(blob)
        del blob
        row_off, col_off = _classify_tile(bounds, block_id, name)
        if (row_off, col_off) in seen:
            log.warning("[%s] duplicate tile at (%d,%d) from %s", block_id, row_off, col_off, name)
        seen.add((row_off, col_off))

        norm = _resize_rgb_for_encoder(rgb)
        tile_chw = torch.from_numpy(norm).permute(2, 0, 1).contiguous()
        del norm, rgb

        t0 = time.time()
        feats_768 = _encode_tile_768(model, tile_chw, batch_size=batch_size)  # (400,400,768) fp16 cpu
        del tile_chw
        flat = feats_768.reshape(-1, feats_768.shape[-1]).to(torch.float32)
        scores = (flat - pca_mean_t) @ pca_comp_t                              # (160000, pca_dims)
        scores = scores.reshape(PATCHES_PER_TILE, PATCHES_PER_TILE, pca_dims).to(torch.float16)
        t_enc += time.time() - t0

        r0 = row_off * PATCHES_PER_TILE
        c0 = col_off * PATCHES_PER_TILE
        cube[r0:r0 + PATCHES_PER_TILE, c0:c0 + PATCHES_PER_TILE, :] = scores.numpy()

        del feats_768, flat, scores
        gc.collect()

    if len(seen) != 100:
        raise RuntimeError(f"[{block_id}] expected 100 unique (row, col) tiles, got {len(seen)}")
    if not np.isfinite(cube).all():
        raise RuntimeError(f"[{block_id}] non-finite values detected in final cube")

    out_dir.mkdir(parents=True, exist_ok=True)
    # np.savez auto-appends ``.npz`` if missing; keep the tmp name ending in ``.npz``
    # so the final rename is lossless.
    tmp_out = out_path.with_name(out_path.stem + ".tmp" + out_path.suffix)
    np.savez(
        tmp_out,
        embeddings=cube,
        block_id=np.array(block_id),
        encoder=np.array(encoder_name),
        preprocessing=np.array(f"resize{TILE_NATIVE_PX}to{TILE_RESIZED_PX}_imagenet_norm"),
        pixel_size_m=np.array(2.5, dtype=np.float32),
        crs=np.array("EPSG:25832"),
        left=np.array(float(block_left)),
        bottom=np.array(float(block_bottom)),
        right=np.array(float(block_right)),
        top=np.array(float(block_top)),
        acquisition_year=np.array(year, dtype=np.int64),
        pca_dims=np.array(pca_dims, dtype=np.int64),
        pca_path=np.array(pca_rel_path),
        tile_shape=np.array([PATCHES_PER_TILE, PATCHES_PER_TILE], dtype=np.int64),
        block_shape=np.array([BLOCK_PATCHES, BLOCK_PATCHES], dtype=np.int64),
    )
    tmp_out.replace(out_path)
    size_gb = out_path.stat().st_size / 1e9
    log.info("[%s] wrote %s (%.2f GB); encode wall-time %.1fs (%.2f tiles/s)",
             block_id, out_path.name, size_gb, t_enc, len(members) / max(t_enc, 1e-6))

    if not keep_raw and state.zip_path.exists():
        log.info("[%s] cleanup: removing %s", block_id, state.zip_path)
        state.zip_path.unlink()

    return out_path


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    token = _resolve_bearer_token(args.bearer_token)

    tmp_root = Path(args.tmp_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    tmp_root.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    pca_path = out_dir / "pca.npz"
    pca_rel = pca_path.name  # lives next to each block NPZ inside ``out_dir``.

    blocks_todo = list(args.blocks)
    if args.skip_existing:
        not_yet = []
        for b in blocks_todo:
            candidate = out_dir / f"DINOv2B_{b}_patch2_5m.npz"
            if candidate.exists():
                log.info("[%s] skip-existing: %s already present", b, candidate.name)
            else:
                not_yet.append(b)
        blocks_todo = not_yet
    if not blocks_todo and pca_path.exists():
        log.info("Nothing to do; all blocks and PCA already present.")
        return 0

    # Ensure input blocks available (PCA fit *and* full encoding both need them).
    if not blocks_todo:
        log.info("All blocks cached; regenerating missing PCA is not supported here.")
        return 0

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    if device != args.device:
        log.warning("CUDA not available; falling back to CPU (expect very slow encoding).")

    model = _load_dinov2(args.encoder, device=device)
    if model.embed_dim != 768:
        log.warning("Encoder %s has embed_dim=%d (expected 768)", args.encoder, model.embed_dim)

    rng = random.Random(args.seed)

    # Ensure all block zips are downloaded up front so Pass 1 + Pass 2 can both stream
    # from them without re-downloading.
    block_states: list[BlockState] = [
        _prepare_block_zip(b, args.year, token, tmp_root) for b in blocks_todo
    ]

    # Pass 1 — fit PCA (or load if cached).
    if pca_path.exists():
        log.info("Loading cached PCA from %s", pca_path)
        npz = np.load(pca_path, allow_pickle=True)
        pca_mean = npz["mean"].astype(np.float32)
        pca_comp = npz["components"].astype(np.float32)
        if pca_comp.shape[0] != args.pca_dims:
            log.warning("Cached PCA has %d dims, requested %d; using cached value.",
                        pca_comp.shape[0], args.pca_dims)
            args.pca_dims = int(pca_comp.shape[0])
    else:
        pca = _fit_global_pca(
            block_states, model, args.pca_dims,
            args.pca_sample_tiles_per_block, args.pca_pixels_per_tile,
            args.batch_size, rng,
        )
        np.savez(
            pca_path,
            mean=pca.mean_.astype(np.float32),
            components=pca.components_.astype(np.float32),
            explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32),
            fit_samples=np.array(
                args.pca_sample_tiles_per_block * args.pca_pixels_per_tile * len(blocks_todo),
                dtype=np.int64),
            fit_block_ids=np.array(blocks_todo),
            encoder=np.array(args.encoder),
        )
        log.info("Saved PCA → %s", pca_path)
        pca_mean = pca.mean_.astype(np.float32)
        pca_comp = pca.components_.astype(np.float32)

    # Pass 2 — encode + project + save, per block.
    summary: list[dict] = []
    for state in block_states:
        t0 = time.time()
        out_path = _encode_and_save_block(
            state, state.block, args.year, args.encoder, model, pca_mean, pca_comp,
            out_dir, pca_rel, args.pca_dims, args.batch_size, args.keep_raw,
        )
        summary.append({
            "block": state.block,
            "out": str(out_path),
            "elapsed_s": time.time() - t0,
        })

    total_s = sum(s["elapsed_s"] for s in summary)
    log.info("Done. %d blocks in %.1fs total (%.1fs avg).",
             len(summary), total_s, total_s / max(len(summary), 1))
    for s in summary:
        log.info("  %s — %.1fs — %s", s["block"], s["elapsed_s"], Path(s["out"]).name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
