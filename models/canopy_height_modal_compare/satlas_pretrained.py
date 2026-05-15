"""Load Satlas Pretrain Swin (and other) foundation weights with a **local disk cache**.

The ``satlaspretrain_models`` package's ``Weights.get_pretrained_model`` issues a
fresh HTTP download to HuggingFace on **every** call, so each training run can
spend many minutes re-fetching a large checkpoint. This module stores the
``.pth`` under a cache directory and reuses it.

Environment
-----------
``SATLAS_WEIGHTS_PATH``
    If set, load this ``.pth`` path directly (no download, no cache).
``CANOPY_SATLAS_CACHE``
    Directory for cached checkpoints (default: ``~/.cache/canopy_height/satlas``).
"""

from __future__ import annotations

import logging
import os
import urllib.error
import urllib.request
from pathlib import Path

import torch

from satlaspretrain_models.model import Model
from satlaspretrain_models.utils import SatlasPretrain_weights

_DEFAULT_UA = "canopy-height-v2/1.0 (satlas cache)"


def _default_cache_dir() -> Path:
    env = os.environ.get("CANOPY_SATLAS_CACHE", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "canopy_height" / "satlas"


def _url_to_cache_name(url: str) -> str:
    path = url.split("?", 1)[0].rstrip("/")
    name = path.rsplit("/", 1)[-1]
    return name if name.endswith(".pth") else "weights.pth"


def _download_to_path(url: str, dest: Path, log: logging.Logger | None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if part.is_file():
        part.unlink()
    if log:
        log.info(f"Downloading Satlas checkpoint (first time or cache missing) → {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": _DEFAULT_UA})
    try:
        with urllib.request.urlopen(req, timeout=600) as resp, open(part, "wb") as out:
            while True:
                chunk = resp.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    except (urllib.error.URLError, OSError) as e:
        if part.is_file():
            part.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download Satlas weights from {url!r}: {e}") from e
    os.replace(part, dest)


def _ensure_cached_file(url: str, cache_path: Path, log: logging.Logger | None) -> None:
    if cache_path.is_file():
        return
    lock_path = cache_path.with_suffix(cache_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as lock_fp:
        try:
            import fcntl

            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        except (ImportError, AttributeError):
            pass
        if cache_path.is_file():
            return
        _download_to_path(url, cache_path, log)


def load_satlas_foundation_model(
    model_identifier: str,
    *,
    map_location: str | torch.device = "cpu",
    log: logging.Logger | None = None,
) -> Model:
    """Instantiate ``satlaspretrain_models.model.Model`` with pretrained backbone weights.

    Same contract as ``Weights().get_pretrained_model(model_identifier, device=...)``
    for backbone-only models (no FPN, no head), but uses a disk cache after the
    first download.
    """
    if model_identifier not in SatlasPretrain_weights:
        raise ValueError(f"Unknown Satlas model_identifier {model_identifier!r}")

    info = SatlasPretrain_weights[model_identifier]
    url = info["url"]

    direct = os.environ.get("SATLAS_WEIGHTS_PATH", "").strip()
    if direct:
        wpath = Path(direct).expanduser()
        if not wpath.is_file():
            raise FileNotFoundError(f"SATLAS_WEIGHTS_PATH is not a file: {wpath}")
    else:
        wpath = _default_cache_dir() / _url_to_cache_name(url)
        _ensure_cached_file(url, wpath, log)

    if log:
        log.info(f"Loading Satlas weights from disk: {wpath}")

    dev = torch.device(map_location) if isinstance(map_location, str) else map_location
    try:
        weights = torch.load(wpath, map_location=dev, weights_only=True)
    except TypeError:
        weights = torch.load(wpath, map_location=dev)
    except Exception:
        weights = torch.load(wpath, map_location=dev, weights_only=False)

    return Model(
        info["num_channels"],
        info["multi_image"],
        info["backbone"],
        fpn=False,
        head=None,
        num_categories=None,
        weights=weights,
    )


def warm_cache(
    model_identifier: str = "Sentinel2_SwinB_SI_MS",
    *,
    log: logging.Logger | None = None,
) -> Path:
    """Download pretrained weights to the disk cache if missing. Does not load into memory."""
    if model_identifier not in SatlasPretrain_weights:
        raise ValueError(f"Unknown Satlas model_identifier {model_identifier!r}")
    info = SatlasPretrain_weights[model_identifier]
    url = info["url"]
    direct = os.environ.get("SATLAS_WEIGHTS_PATH", "").strip()
    if direct:
        p = Path(direct).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"SATLAS_WEIGHTS_PATH is not a file: {p}")
        return p
    wpath = _default_cache_dir() / _url_to_cache_name(url)
    _ensure_cached_file(url, wpath, log)
    return wpath


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _log = logging.getLogger("satlas_cache")
    mid = os.environ.get("SATLAS_MODEL_ID", "Sentinel2_SwinB_SI_MS").strip() or "Sentinel2_SwinB_SI_MS"
    out = warm_cache(mid, log=_log)
    sz_mb = out.stat().st_size / (1024 * 1024)
    print(f"Ready: {out} ({sz_mb:.1f} MiB)")
