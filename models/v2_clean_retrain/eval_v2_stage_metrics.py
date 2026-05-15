#!/usr/bin/env python3
"""Re-evaluate completed v2 U-Net runs with consistent metrics (post-hoc).

**Split:** metrics are computed only on the **temporal test set** (``ae_year ==
embed_year``), matching ``train_unet.py`` / ``summary.json`` test evaluation — not
train or validation tiles. ``build_all_tiles`` only loads the catalog; inference
uses ``ModalDataset(test_tiles, ...)``.

Computes for each run:
- ``train_log_residuals`` — same as ``evaluate_residuals_style`` (GT ≥ 1.5 m, no NDVI
  filter) — matches headline ``summary.json`` / training log when eval used full tiles.
- ``height_only`` — finite NDVI + GT ≥ 1.5 m (matches ``testset_residuals_combined_masks``).
- ``height_building`` — same as height_only, excluding v2 building-footprint pixels
  (``v2_building_mask_{gt}.npz``), comparable to the ~1.6 m style diagnostics.
- ``height_ndvi`` — height_only plus NDVI ≥ :data:`v2_config.NDVI_THRESHOLD`.

Output: ``eval_artifacts/V2_PHASE_METRICS.csv`` and JSON lines per run.

Usage (repo root, with ``models`` on PYTHONPATH or from repo root)::

  cd /path/to/canopy-heightv2
  python models/v2_clean_retrain/eval_v2_stage_metrics.py --phase 1
  python models/v2_clean_retrain/eval_v2_stage_metrics.py --run-ids v2_light_ae_s1_10m v2_light_ae_s1_5m
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Repo: parent of v2_clean_retrain/ is models/
V2_ROOT = Path(__file__).resolve().parent
REPO_ROOT = V2_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "models"))

from canopy_height_modal_compare.band_focus_utils import load_model_from_checkpoint
from canopy_height_modal_compare.data_pipeline import (
    S2_KEEP_BANDS,
    ModalDataset,
    build_all_tiles,
    evaluate_residuals_style,
    gt_grid_size,
)
from v2_clean_retrain.v2_config import (
    AE_BANDS,
    AE_DIR,
    GT_DIR,
    HEIGHT_MIN_M,
    MASK_DIR,
    NDVI_THRESHOLD,
    S1_DIR,
    S1_MULTIDAY_DIR,
    S2_DIR,
    EVAL_DIR,
    V2UNetConfig,
    run_by_id,
    runs_for_stage,
)


NIR_I = S2_KEEP_BANDS.index("nir")
RED_I = S2_KEEP_BANDS.index("red")
EPS = 1e-6


def _v2_building_map(gt_suffix: str) -> dict[str, np.ndarray]:
    p = MASK_DIR / f"v2_building_mask_{gt_suffix}.npz"
    if not p.is_file():
        return {}
    z = np.load(p)
    return {k: np.asarray(z[k], dtype=bool) for k in z.files}


def _checkpoint_path(run) -> Path | None:
    d = run.checkpoint_dir
    if run.architecture == "HeavyUNet":
        if run.dropout and run.dropout > 0:
            cand = d / "heavy_unet_dropout.pt"
        else:
            cand = d / "heavy_unet.pt"
    else:
        if run.dropout and run.dropout > 0:
            cand = d / "light_unet_dropout.pt"
        else:
            cand = d / "light_unet.pt"
    return cand if cand.is_file() else None


def _test_tiles_for_run(run, cfg: V2UNetConfig, s1_dir: str, s1_multiday: bool):
    """Same **test** split as ``train_unet.py``: temporal holdout (``ae_year == embed_year``).

    ``build_all_tiles`` must see the full inventory to build tile dicts; we only pass
    **test** tiles into ``ModalDataset`` — no train/val pixels in the reported metrics.
    """
    all_tiles, _ = build_all_tiles(
        s2_dir=str(S2_DIR),
        s1_dir=s1_dir,
        gt_dir=str(GT_DIR),
        ae_dir=str(AE_DIR),
        gt_suffix=run.gt_suffix,
        ae_bands=list(AE_BANDS),
        embed_year=int(cfg.embed_year),
        variants=[run.variant],
        max_tiles_per_block=0,
        seed=int(cfg.seed),
        ae_unit_range=bool(cfg.ae_unit_range),
        s1_use_multiday=s1_multiday,
    )
    return [t for t in all_tiles if t.get("ae_year") == int(cfg.embed_year)]


def _run_metrics_for_run(
    run,
    device: torch.device,
    batch_size: int,
) -> dict:
    cfg = V2UNetConfig()
    s1_multiday = "multiday" in run.run_id
    s1_dir = str(S1_MULTIDAY_DIR) if s1_multiday else str(S1_DIR)

    ckpt = _checkpoint_path(run)
    if ckpt is None:
        return {"run_id": run.run_id, "error": f"missing checkpoint under {run.checkpoint_dir}"}

    test_tiles = _test_tiles_for_run(run, cfg, s1_dir, s1_multiday)
    if not test_tiles:
        return {"run_id": run.run_id, "error": "empty test_tiles"}

    ds = ModalDataset(test_tiles, run.variant, n_ae=len(AE_BANDS), augment=False)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    model, _meta = load_model_from_checkpoint(ckpt, device, architecture="auto")
    model.eval()

    # 1) Training-consistent residuals (matches evaluate_residuals_style / summary.json MAE for ≥1.5 m)
    r_style = evaluate_residuals_style(model, dl, device)

    # 2) Re-run inference, flatten, build marimo-style masks
    p_parts, g_parts = [], []
    m_h_parts, m_ndvi_parts, m_b_parts = [], [], []
    bmap = _v2_building_map(run.gt_suffix)

    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            if pred.shape != yb.shape:
                pred = F.interpolate(
                    pred, yb.shape[-2:], mode="bilinear", align_corners=False
                )
            p_parts.append(pred.cpu().numpy().ravel())
            g_parts.append(yb.cpu().numpy().ravel())

        # Per-tile metadata for masks (same order as ModalDataset)
        for i, t in enumerate(test_tiles):
            gt = np.asarray(t["gt"], dtype=np.float32)
            s2 = np.asarray(t["s2"], dtype=np.float32)
            nir, red = s2[NIR_I], s2[RED_I]
            ndvi = (nir - red) / np.maximum(nir + red, EPS)
            m_h = np.isfinite(gt) & np.isfinite(ndvi) & (gt >= HEIGHT_MIN_M)
            m_n = ndvi >= NDVI_THRESHOLD
            tile_id = f"{t['block']}_{int(t['tile_row'])}_{int(t['tile_col'])}"
            m_b = np.asarray(bmap.get(tile_id, np.zeros(gt.shape, dtype=bool)), dtype=bool)
            if m_b.shape != gt.shape:
                m_b = np.zeros(gt.shape, dtype=bool)
            m_h_parts.append(m_h.ravel())
            m_ndvi_parts.append(m_n.ravel())
            m_b_parts.append(m_b.ravel())

    p = np.concatenate(p_parts) if p_parts else np.array([], dtype=np.float32)
    g = np.concatenate(g_parts) if g_parts else np.array([], dtype=np.float32)
    m_h_all = np.concatenate(m_h_parts)
    m_ndvi_all = np.concatenate(m_ndvi_parts)
    m_b_all = np.concatenate(m_b_parts)
    n = min(len(p), len(g), len(m_h_all))
    p, g = p[:n], g[:n]
    m_h_all = m_h_all[:n]
    m_ndvi_all = m_ndvi_all[:n]
    m_b_all = m_b_all[:n]

    def _mae_me(mask: np.ndarray) -> tuple[float, float, int]:
        if not np.any(mask):
            return float("nan"), float("nan"), 0
        r = p[mask] - g[mask]
        return float(np.mean(np.abs(r))), float(np.mean(r)), int(mask.sum())

    m_height_only = m_h_all
    m_height_ndvi = m_h_all & m_ndvi_all
    m_height_building = m_h_all & (~m_b_all)
    m_combined = m_h_all & m_ndvi_all & (~m_b_all)

    row = {
        "run_id": run.run_id,
        "variant": run.variant,
        "gt_suffix": run.gt_suffix,
        "gt_grid": gt_grid_size(run.gt_suffix),
        "n_test_tiles": len(test_tiles),
        "train_log_MAE_ge_1.5m": r_style["MAE"],
        "train_log_MAE_veg_ge_2m": r_style.get("MAE_veg", float("nan")),
        "train_log_n_ge_1.5m": r_style.get("n_pixels_ge_veg_min", 0),
    }
    for name, mask in [
        ("height_only_ndvi_screen", m_height_only),
        ("height_ndvi", m_height_ndvi),
        ("height_building_v2", m_height_building),
        ("combined_height_ndvi_nobuild", m_combined),
    ]:
        mae, me, npx = _mae_me(mask)
        row[f"{name}_MAE"] = mae
        row[f"{name}_ME"] = me
        row[f"{name}_n_pixels"] = npx
        if name == "height_only_ndvi_screen":
            row["retained_vs_height_pct"] = (
                100.0 * float(mask.sum()) / max(1, int(m_h_all.sum()))
            )

    return row


def main() -> None:
    p = argparse.ArgumentParser(description="V2 post-hoc metrics for completed runs")
    p.add_argument("--phase", type=int, default=None, help="e.g. 1 for all stage-1 runs")
    p.add_argument(
        "--run-ids", nargs="*", default=None, help="Specific run_id(s); overrides --phase"
    )
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()

    if args.run_ids:
        runs = [run_by_id(r) for r in args.run_ids]
        runs = [r for r in runs if r is not None]
        if len(runs) != len(args.run_ids):
            missing = set(args.run_ids) - {r.run_id for r in runs if r}
            print("ERROR: unknown run_id(s):", missing, file=sys.stderr)
            sys.exit(1)
    elif args.phase is not None:
        runs = runs_for_stage(args.phase)
    else:
        print("ERROR: pass --phase N or --run-ids ...", file=sys.stderr)
        sys.exit(1)

    runs = [r for r in runs if r.architecture in ("LightUNet", "HeavyUNet")]
    if not runs:
        print("ERROR: no U-Net runs to evaluate (Swin is not supported here).", file=sys.stderr)
        sys.exit(1)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = EVAL_DIR / "V2_PHASE_METRICS.csv"
    out_jsonl = EVAL_DIR / "V2_PHASE_METRICS.jsonl"

    rows: list[dict] = []
    for run in runs:
        print(f"--- {run.run_id} ---", flush=True)
        try:
            row = _run_metrics_for_run(run, device, args.batch_size)
        except Exception as e:
            row = {"run_id": run.run_id, "error": str(e)}
        print(json.dumps(row, indent=2, default=str), flush=True)
        rows.append(row)

    if rows:
        out_jsonl.write_text(
            "\n".join(json.dumps(r, default=str) for r in rows) + "\n", encoding="utf-8"
        )
    # Simple CSV (flatten; skip error rows' NaNs)
    if rows:
        import csv

        keys: set[str] = set()
        for r in rows:
            keys |= set(r.keys())
        fieldnames = sorted(keys)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fieldnames})
        print(f"Wrote {out_csv} and {out_jsonl} ({len(rows)} runs)", flush=True)


if __name__ == "__main__":
    main()
