"""Helpers for input-channel attribution on saved canopy-height U-Net checkpoints."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data_pipeline import GT_GRID_BY_SUFFIX, S1_BANDS, S2_KEEP_BANDS
from .heavy_unet_02_02 import HeavyUNet, HeavyUNetConfig
from .heavy_unet_02_02_dropout import HeavyUNetConfigDropout, HeavyUNetDropout
from .model_unet import LightUNet
from .model_unet_dropout import LightUNetDropout


def channel_labels(variant: str, n_ae: int, ae_band_names: list[str] | None) -> list[str]:
    """Human-readable names in stack order (matches ``ModalDataset``)."""
    names = ae_band_names if ae_band_names is not None else [f"AE_{i}" for i in range(n_ae)]
    if variant == "s2_only":
        return list(S2_KEEP_BANDS)
    if variant == "s1_only":
        return list(S1_BANDS)
    if variant == "ae_only":
        return list(names[:n_ae])
    out: list[str] = []
    if "ae" in variant:
        out.extend(names[:n_ae])
    if "s1" in variant:
        out.extend(S1_BANDS)
    if "s2" in variant:
        out.extend(S2_KEEP_BANDS)
    return out


_CONFIG_GT_RESOLUTION_RX = re.compile(
    r"GT resolution:\*\*\s*`(_[^`]+)`",
    re.IGNORECASE,
)


def read_gt_suffix_for_checkpoint(ckpt_path: Path) -> str:
    """Training GT suffix for attribution: ``CONFIG.md`` next to the ``.pt``, else payload, else ``10m``."""
    variant_dir = ckpt_path.parent
    cfg_md = variant_dir / "CONFIG.md"
    if cfg_md.is_file():
        txt = cfg_md.read_text(encoding="utf-8", errors="replace")
        m = _CONFIG_GT_RESOLUTION_RX.search(txt)
        if m:
            raw = m.group(1).strip()
            if raw.startswith("_"):
                raw = raw[1:]
            if raw in GT_GRID_BY_SUFFIX:
                return raw
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except (RuntimeError, OSError, EOFError):
        return "10m"
    if isinstance(raw, dict):
        gs = raw.get("gt_suffix")
        if isinstance(gs, str) and gs in GT_GRID_BY_SUFFIX:
            return gs
    return "10m"


def load_checkpoint_training_meta(ckpt_path: Path) -> dict[str, Any]:
    """Training metadata bundled with saved weights (Heavy/Light explore notebooks).

    Keys may include ``variant``, ``gt_suffix``, ``gt_grid_size``, ``n_folds``,
    ``fold_index``, ``in_channels``. Missing keys mean the caller should fall back
    to ``CONFIG.md`` or path heuristics.
    """
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except (RuntimeError, OSError, EOFError) as e:
        raise RuntimeError(
            f"Cannot read checkpoint (file incomplete or corrupted): {ckpt_path}\n"
            "Re-download or copy the `.pt` again (e.g. `aws s3 cp … --checksum-mode ENABLED` "
            "or verify size after transfer). "
            f"Original error: {e}"
        ) from e
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for k in (
        "variant",
        "gt_suffix",
        "gt_grid_size",
        "n_folds",
        "fold_index",
        "in_channels",
        "ae_unit_range",
        "dropout",
    ):
        if k in raw:
            out[k] = raw[k]
    return out


def discover_checkpoint_files(checkpoints_root: Path) -> list[tuple[str, Path]]:
    """Return (label, path) for each U-Net ``.pt`` under ``checkpoints_root``.

    - **V1 layout:** ``run_*/<variant>/{light,heavy}_unet.pt``
    - **V2 / V3 layout:** ``<run_id>/{light,heavy}_unet.pt`` (no ``run_`` prefix)
    """
    out: list[tuple[str, Path]] = []
    seen: set[Path] = set()

    def add(label: str, p: Path) -> None:
        r = p.resolve()
        if r in seen:
            return
        seen.add(r)
        out.append((label, p))

    if not checkpoints_root.is_dir():
        return out
    for run_dir in sorted(checkpoints_root.glob("run_*")):
        if not run_dir.is_dir():
            continue
        for variant_dir in sorted(run_dir.iterdir()):
            if not variant_dir.is_dir():
                continue
            for name in ("heavy_unet.pt", "light_unet.pt"):
                p = variant_dir / name
                if p.is_file():
                    add(f"{run_dir.name}/{variant_dir.name} — {name}", p)
                    break
    for sub in sorted(checkpoints_root.iterdir()):
        if not sub.is_dir() or sub.name.startswith("run_") or sub.name.startswith("."):
            continue
        for name in ("light_unet.pt", "heavy_unet.pt"):
            p = sub / name
            if p.is_file():
                add(f"{sub.name} — {name}", p)
    return out


def _infer_upsample_factor_heavy(sd: dict[str, torch.Tensor]) -> int:
    has1 = any(k.startswith("sr.1.") for k in sd)
    has0 = any(k.startswith("sr.0.") for k in sd)
    if has1:
        return 4
    if has0:
        return 2
    return 1


def _infer_depth(sd: dict[str, torch.Tensor]) -> int:
    idxs: list[int] = []
    for k in sd:
        if not k.startswith("downs."):
            continue
        parts = k.split(".")
        if len(parts) > 1 and parts[1].isdigit():
            idxs.append(int(parts[1]))
    return max(idxs) + 1 if idxs else 4


def _state_dict_looks_like_dropout_variant(sd: dict) -> bool:
    """Dropout checkpoints have a Dropout2d at ``enc0.net.3`` (no ``.weight``); second conv is ``.4``."""
    if "enc0.net.0.weight" not in sd:
        return False
    w3 = sd.get("enc0.net.3.weight")
    w4 = sd.get("enc0.net.4.weight")
    return w3 is None and isinstance(w4, torch.Tensor) and w4.dim() == 4


def load_model_from_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    *,
    architecture: str = "auto",
    dropout_fallback: float = 0.1,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load ``LightUNet`` / ``HeavyUNet`` or their dropout variants.

    ``architecture``:
    - ``"auto"`` — use ``meta["dropout"] > 0`` if present, else infer from ``state_dict``.
    - ``"base"`` — no dropout layers (legacy checkpoints).
    - ``"dropout"`` — ``LightUNetDropout`` / ``HeavyUNetDropout``; dropout rate from
      ``meta["dropout"]`` or ``dropout_fallback``.
    """
    try:
        raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    except (RuntimeError, OSError, EOFError) as e:
        raise RuntimeError(
            f"Cannot load model weights (checkpoint incomplete or corrupted): {ckpt_path}\n"
            "Re-download or re-save the `.pt`. "
            f"Original error: {e}"
        ) from e
    if isinstance(raw, dict) and "state_dict" in raw:
        meta = raw
        sd = raw["state_dict"]
    else:
        meta = {}
        sd = raw
    if not isinstance(sd, dict):
        raise TypeError(f"Unexpected checkpoint at {ckpt_path}")

    w0 = sd["enc0.net.0.weight"]
    in_ch = int(w0.shape[1])
    base_filters = int(w0.shape[0])
    kernel_size = int(w0.shape[-1])
    depth = _infer_depth(sd)

    is_heavy = any(k.startswith("bottleneck.") for k in sd)
    meta_dropout = float(meta.get("dropout", 0.0) or 0.0)

    if architecture == "base":
        use_dropout = False
    elif architecture == "dropout":
        use_dropout = True
    else:
        use_dropout = meta_dropout > 0 or _state_dict_looks_like_dropout_variant(sd)

    drp = meta_dropout if meta_dropout > 0 else float(dropout_fallback)
    if use_dropout and drp <= 0:
        drp = float(dropout_fallback)

    if is_heavy:
        uf = _infer_upsample_factor_heavy(sd)
        if use_dropout:
            cfg = HeavyUNetConfigDropout(
                in_channels=in_ch,
                base_filters=base_filters,
                depth=depth,
                kernel_size=kernel_size,
                dropout=drp,
            )
            model = HeavyUNetDropout(cfg, upsample_factor=uf)
        else:
            cfg = HeavyUNetConfig(
                in_channels=in_ch,
                base_filters=base_filters,
                depth=depth,
                kernel_size=kernel_size,
            )
            model = HeavyUNet(cfg, upsample_factor=uf)
    else:
        if use_dropout:
            model = LightUNetDropout(
                in_ch,
                base_filters=base_filters,
                depth=depth,
                kernel_size=kernel_size,
                dropout=drp,
            )
        else:
            model = LightUNet(
                in_ch,
                base_filters=base_filters,
                depth=depth,
                kernel_size=kernel_size,
            )

    model.load_state_dict(sd, strict=True)
    model.to(device)
    # Training notebooks call ``evaluate()``, which sets this; inference must too
    # or BatchNorm uses batch stats and metrics explode vs CONFIG/test MAE.
    model.eval()
    return model, meta


def grad_times_input_channel_importance(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """Mean over batch and space of ``|∂L/∂x_c| · |x_c|``; shape ``(C,)``."""
    model.eval()
    x = x.detach().clone().requires_grad_(True)
    pred = model(x)
    if pred.shape != y.shape:
        pred = F.interpolate(pred, size=y.shape[-2:], mode="bilinear", align_corners=False)
    loss = F.l1_loss(pred, y)
    loss.backward()
    if x.grad is None:
        raise RuntimeError("Input gradient is None")
    g = x.grad
    imp = (g.abs() * x.detach().abs()).mean(dim=(0, 2, 3))
    return imp


def aggregate_importance(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    *,
    max_batches: int,
) -> torch.Tensor:
    """Average channel importance over up to ``max_batches`` batches."""
    n_batches = 0
    acc: torch.Tensor | None = None
    model.eval()
    for i, (xb, yb) in enumerate(loader):
        if i >= max_batches:
            break
        xb = xb.to(device)
        yb = yb.to(device)
        model.zero_grad(set_to_none=True)
        imp = grad_times_input_channel_importance(model, xb, yb)
        acc = imp if acc is None else acc + imp
        n_batches += 1
    if acc is None or n_batches == 0:
        raise RuntimeError("No batches processed")
    return acc / float(n_batches)


# Marimo `band_focus_explore` notebook: one figure slot per model (duplicate cells if you need more).
BAND_FOCUS_MAX_MODELS = 16


def plot_band_importance_figure(run: dict, split_name: str):
    """Horizontal bar chart of normalized per-channel scores for one checkpoint."""
    import matplotlib.pyplot as plt
    import numpy as np

    raw_names = run["names"]
    s = np.asarray(run["scores"], dtype=np.float64)
    s = s / (s.sum() + 1e-12)
    order = np.argsort(s)
    s = s[order]
    ordered = [raw_names[i] for i in order]
    h = max(3.0, 0.28 * len(ordered))
    fig, ax = plt.subplots(1, 1, figsize=(10, h))
    ax.barh(ordered, s, color="steelblue")
    ax.set_xlim(0.0, max(0.15, float(s.max()) * 1.15))
    gt = run.get("gt_suffix", "")
    gt_bit = f" · GT `_{gt}`" if gt else ""
    ax.set_title(f"{run['label']}\n({run.get('variant', '')}){gt_bit} — `{split_name}`")
    ax.set_xlabel("normalized importance (sum = 1)")
    fig.suptitle("Gradient × |input| channel attribution", y=1.02)
    fig.tight_layout()
    return fig


def attribution_wide_markdown_table(attribution_results: list[dict[str, Any]]) -> str:
    """Markdown table: rows = models, columns = model, variant, GT, factor_1, value_1, … (ranked by score)."""
    import numpy as np

    if not attribution_results:
        return "_(No results.)_"
    max_pairs = 0
    rows_data: list[dict[str, Any]] = []
    for one in attribution_results:
        names = list(one["names"])
        s = np.asarray(one["scores"], dtype=np.float64)
        s = s / (s.sum() + 1e-12)
        order = np.argsort(s)[::-1]
        pairs = [(str(names[i]), float(s[i])) for i in order]
        max_pairs = max(max_pairs, len(pairs))
        rows_data.append(
            {
                "label": str(one["label"]),
                "variant": str(one.get("variant", "")),
                "gt_suffix": str(one.get("gt_suffix", "")),
                "pairs": pairs,
            }
        )
    header = "| model | variant | GT |"
    sep = "|---|---|---|"
    for k in range(1, max_pairs + 1):
        header += f" factor_{k} | value_{k} |"
        sep += "|---|---|"
    lines = [header, sep]
    for row in rows_data:
        lab = row["label"].replace("|", "\\|")
        line = f"| `{lab}` | `{row['variant']}` | `{row['gt_suffix']}` |"
        for k in range(max_pairs):
            if k < len(row["pairs"]):
                name, val = row["pairs"][k]
                name_esc = name.replace("|", "\\|")
                line += f" `{name_esc}` | {val:.6f} |"
            else:
                line += " | |"
        lines.append(line)
    return "\n".join(lines)
