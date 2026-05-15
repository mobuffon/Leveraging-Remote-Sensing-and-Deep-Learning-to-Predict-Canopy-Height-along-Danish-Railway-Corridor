#!/usr/bin/env python3
"""AlphaEarth embedding variance vs GT canopy height bins (saturation / collapse diagnostic).

Loads GT ``GT_1km_<block>_10m.parquet`` pixels, attaches per-pixel AE channels from
``AEEmb_<block>_y<year>_patch10.npz`` (same pairing as training via ``ae_tile_from_patches``),
bins by GT height, and reports std per embedding dim per bin — plus optional bar + heatmap plot.

Example::

    conda run -n canopy-height python scripts/check_ae_embedding_variance_by_gt_height.py \\
        --ae-dir \"predictions/data/ae_embeddings_10px\" \\
        --parquet-glob \"predictions/data/gt_1km/GT_1km_*_10m.parquet\" \\
        --embed-year 2024 \\
        --out-prefix \"predictions/gt_predicted/swin_multimodal_ae_s1_10m_20260416_212959/ae_saturation_gt_bins\"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "models"))

from canopy_height_modal_compare.data_pipeline import ae_tile_from_patches  # noqa: E402
from visualize_gt_pred_errors import src_to_offsets  # noqa: E402

_AE_RX = re.compile(r"^AEEmb_(\d+_\d+)_y(\d+)_patch10\.npz$")


def resolve_ae_npz(ae_dir: Path, block_id: str, embed_year: int) -> Path:
    pairs: list[tuple[int, Path]] = []
    for p in sorted(ae_dir.glob(f"AEEmb_{block_id}_y*_patch10.npz")):
        m = _AE_RX.match(p.name)
        if not m:
            continue
        pairs.append((int(m.group(2)), p))
    if not pairs:
        raise FileNotFoundError(f"No AEEmb_{block_id}_y*_patch10.npz under {ae_dir}")
    pref = [pr for pr in pairs if pr[0] == embed_year]
    year, path = pref[-1] if pref else pairs[-1]
    return path


def collect_pixels_one_block(
    gt_path: Path,
    *,
    ae_dir: Path,
    embed_year: int,
    ae_unit_range: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (gt_height [N], embeddings [N, n_ae]) for one block parquet."""
    m = re.match(r"^GT_1km_(\d+_\d+)_10m\.parquet$", gt_path.name)
    if not m:
        raise ValueError(f"Expected GT_1km_<block>_10m.parquet, got {gt_path.name}")
    block_id = m.group(1)
    ae_npz = resolve_ae_npz(ae_dir, block_id, embed_year)
    z = np.load(ae_npz, mmap_mode="r")
    patches = z["patches"]
    if patches.ndim != 5:
        raise ValueError(f"{ae_npz}: patches.shape {patches.shape}")
    # Typically (100,100,10,10,n_ae); infer n_ae from last axis
    n_ae = int(patches.shape[-1])

    gt_df = pd.read_parquet(
        gt_path,
        columns=["source_file", "row_index", "col_index", "canopy_height_m"],
    )

    gt_parts: list[np.ndarray] = []
    emb_parts: list[np.ndarray] = []

    for sf, grp in gt_df.groupby("source_file", sort=True):
        bi, bj = src_to_offsets(str(sf), block_id)
        emb_tile = ae_tile_from_patches(
            np.asarray(patches, dtype=np.float32),
            bi,
            bj,
            n_ae,
            unit_range=ae_unit_range,
        )
        ri = grp["row_index"].to_numpy(np.int64)
        ci = grp["col_index"].to_numpy(np.int64)
        gh = grp["canopy_height_m"].to_numpy(np.float32)
        sel = emb_tile[:, ri, ci].astype(np.float32).T
        gt_parts.append(gh)
        emb_parts.append(sel)

    gt_h = np.concatenate(gt_parts, axis=0)
    X = np.vstack(emb_parts)
    return gt_h, X


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--ae-dir",
        type=Path,
        required=True,
        help="Folder with AEEmb_<block>_y<year>_patch10.npz",
    )
    p.add_argument(
        "--parquet-glob",
        type=str,
        required=True,
        help='Quoted glob of GT parquets (e.g. predictions/.../GT_1km_*_10m.parquet)',
    )
    p.add_argument("--embed-year", type=int, default=2024, help="Preferred AE year (fallback to newest).")
    p.add_argument(
        "--ae-unit-range",
        action="store_true",
        help="Map AE to [0,1] like training (default: raw clipped [-2,2]).",
    )
    p.add_argument(
        "--out-prefix",
        type=Path,
        required=True,
        help="Output path prefix (no extension): writes .png, .csv, .json",
    )
    args = p.parse_args()

    ae_dir = (REPO_ROOT / args.ae_dir).resolve() if not args.ae_dir.is_absolute() else args.ae_dir

    glob_pat = args.parquet_glob.strip()
    gp = Path(glob_pat)
    if not gp.is_absolute():
        gp = REPO_ROOT / glob_pat
    paths = sorted(gp.parent.glob(gp.name))

    if not paths:
        sys.exit(f"No parquet files matched glob {glob_pat!r}")

    gh_all: list[np.ndarray] = []
    X_all: list[np.ndarray] = []
    meta_rows: list[dict] = []

    for gt_path in paths:
        try:
            gh, X = collect_pixels_one_block(
                gt_path,
                ae_dir=ae_dir,
                embed_year=args.embed_year,
                ae_unit_range=args.ae_unit_range,
            )
        except Exception as e:
            print(f"⚠️  skip {gt_path.name}: {e}")
            continue
        gh_all.append(gh)
        X_all.append(X)
        meta_rows.append(
            {
                "parquet": gt_path.name,
                "n_pixels": int(len(gh)),
                "n_ae": int(X.shape[1]),
            }
        )

    if not gh_all:
        sys.exit("No blocks loaded successfully.")

    gt_height = np.concatenate(gh_all, axis=0)
    X = np.vstack(X_all)
    n_ae = X.shape[1]
    embed_cols = [f"alpha_{i}" for i in range(n_ae)]

    finite = np.isfinite(gt_height) & np.all(np.isfinite(X), axis=1)
    gt_height = gt_height[finite]
    X = X[finite]

    bins = [0, 5, 10, 15, 20, float("inf")]
    labels = ["0-5m", "5-10m", "10-15m", "15-20m", ">20m"]
    df = pd.DataFrame(X, columns=embed_cols)
    df["gt_height"] = gt_height.astype(np.float64)
    df["height_bin"] = pd.cut(df["gt_height"], bins=bins, labels=labels, right=False, include_lowest=True)

    std_per_bin = df.groupby("height_bin", observed=False)[embed_cols].std()

    mean_std_per_bin = std_per_bin.mean(axis=1)
    ratio = (
        float(mean_std_per_bin.iloc[-1] / mean_std_per_bin.iloc[2])
        if len(mean_std_per_bin) >= 3 and mean_std_per_bin.iloc[2] > 0
        else float("nan")
    )

    out_prefix = (
        REPO_ROOT / args.out_prefix if not Path(args.out_prefix).is_absolute() else Path(args.out_prefix)
    ).resolve()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    std_per_bin.to_csv(f"{out_prefix}_std_per_bin.csv")

    manifest = {
        "n_pixels": int(len(df)),
        "n_ae": n_ae,
        "embed_year_preferred": args.embed_year,
        "ae_unit_range": args.ae_unit_range,
        "blocks": meta_rows,
        "mean_std_per_bin": mean_std_per_bin.astype(float).to_dict(),
        "ratio_mean_std_above20m_vs_10to15m": ratio,
    }
    Path(f"{out_prefix}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(labels, mean_std_per_bin.values, color="steelblue")
    axes[0].set_title("Mean AE std per GT height bin")
    axes[0].set_ylabel("Mean std across dims")
    axes[0].set_xlabel("GT height bin")
    axes[0].tick_params(axis="x", rotation=25)

    im = axes[1].imshow(std_per_bin.values, aspect="auto", cmap="viridis")
    axes[1].set_yticks(range(len(labels)))
    axes[1].set_yticklabels(labels)
    axes[1].set_xlabel("Embedding dimension index")
    axes[1].set_title("Std per AE dim × height bin (dark = low variance)")
    plt.colorbar(im, ax=axes[1])
    fig.tight_layout()
    fig.savefig(f"{out_prefix}.png", dpi=150)
    plt.close(fig)

    print(std_per_bin.to_string())
    print()
    print(f"Mean std per bin:\n{mean_std_per_bin.to_string()}")
    print(f"\nratio(mean_std_>20m / mean_std_10–15m): {ratio:.4f}")
    print(f"\nSaved:\n  {out_prefix}.png\n  {out_prefix}_std_per_bin.csv\n  {out_prefix}_manifest.json")


if __name__ == "__main__":
    main()
