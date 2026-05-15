#!/usr/bin/env python3
"""
DHM / CHM gap diagnostic for Lunderskov–Esbjerg corridor (parent tile 614_47).

Mirrors ``dhm_chm_pipeline (2).ipynb``: downloads DSM+DTM zips from Dataforsyningen,
unpacks, pairs 1 km GeoTIFFs, computes CHM (DSM − DTM), resamples to 10 m, and
reports whether gaps come from missing files, nodata in source rasters, or pipeline issues.

Authentication
--------------
Set a bearer token (same as the notebook):

    export DATAFORSYNINGEN_BEARER_TOKEN="your_jwt_here"

Usage
-----
    conda run -n canopy-height python data_loading/dhm_chm_gap_diagnostic.py
    conda run -n canopy-height python data_loading/dhm_chm_gap_diagnostic.py --force-download
    conda run -n canopy-height python data_loading/dhm_chm_gap_diagnostic.py --skip-download
    conda run -n canopy-height python data_loading/dhm_chm_gap_diagnostic.py \\
        --token-notebook \"data_loading/dhm_chm_pipeline (2).ipynb\"

Outputs (default under repo ``data_loading/artifacts/dhm_gap_diag/``):
    REPORT.md   — text summary
    chm_panels.png — CHM (10 m) maps for focus tiles
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import os
import shutil
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.transform import Affine, from_bounds

# -----------------------------------------------------------------------------
# Defaults (EPSG:25832 1 km indices inside 10 km block 614_47)
# -----------------------------------------------------------------------------

PARENT_BLOCK_ID = "614_47"
TARGET_RES_M = 10.0

# (tile_row, tile_col, label) — row/col match DSM_1km_<row>_<col>.tif naming
FOCUS_TILES: list[tuple[int, int, str]] = [
    (6146, 469, "gap1 — 6146_469 (city edge, lower km N)"),
    (6147, 469, "gap1 — 6147_469 (city edge, upper km N)"),
    (6146, 470, "reference — 6146_470 (adjacent east, expected coverage)"),
    (6146, 474, "gap2 — 6146_474 (harbour strip)"),
    (6146, 476, "gap2 — 6146_476 (harbour mid)"),
    (6146, 478, "gap2 — 6146_478 (harbour east)"),
]

DSM_URL = (
    "https://api.dataforsyningen.dk/rest/fildownload/v1.0/"
    "danmarks_hoejdemodel/overflade/"
    "DSM_{block}_TIF_UTM32-ETRS89.zip?bearertoken={token}"
)
DTM_URL = (
    "https://api.dataforsyningen.dk/rest/fildownload/v1.0/"
    "danmarks_hoejdemodel/terraen/"
    "DTM_{block}_TIF_UTM32-ETRS89.zip?bearertoken={token}"
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_token_from_notebook(nb_path: Path) -> str:
    """Read the first non-comment ``BEARER_TOKEN = \"...\"`` assignment from a pipeline .ipynb."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        for line in "".join(cell.get("source", [])).splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if stripped.startswith("BEARER_TOKEN = "):
                rest = stripped.split("=", 1)[1].strip()
                if rest.startswith('"'):
                    return rest.strip('"').strip()
                raise ValueError(f"Could not parse BEARER_TOKEN line in {nb_path}")
    raise ValueError(f"No BEARER_TOKEN assignment found in {nb_path}")


def jwt_expiry_hint(token: str) -> str:
    try:
        parts = token.split(".")
        if len(parts) < 2:
            return "JWT has no payload segment."
        p = parts[1]
        pad = "=" * (-len(p) % 4)
        payload = json.loads(base64.urlsafe_b64decode(p + pad))
        exp = payload.get("exp")
        if exp is None:
            return "JWT payload has no exp claim."
        dt = datetime.fromtimestamp(float(exp), tz=timezone.utc)
        now = datetime.now(timezone.utc)
        if now > dt:
            return f"Token exp was {dt.isoformat()} (UTC); now is {now.isoformat()} — likely expired."
        return f"Token exp is {dt.isoformat()} (UTC); not expired yet — 403 may be subscription or malformed token."
    except Exception as exc:
        return f"Could not decode JWT payload ({exc})."


def default_out_dir() -> Path:
    return repo_root() / "data_loading" / "artifacts" / "dhm_gap_diag"


def download_zip(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {dest.name} …")
    resp = requests.get(url, stream=True, timeout=600)
    resp.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(1 << 20):
            f.write(chunk)
    if dest.stat().st_size <= 0:
        raise RuntimeError(f"empty download: {dest}")
    print(f"  saved {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def unpack_zip(zp: Path, out_dir: Path, label: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("*.tif")) or any(out_dir.rglob("*.tif")):
        print(f"  already unpacked: {label}/")
        return
    print(f"  unpacking {zp.name} → {label}/ …")
    with zipfile.ZipFile(zp) as zf:
        for k, name in enumerate(zf.namelist(), 1):
            zf.extract(name, out_dir)
            if k % 50 == 0 or k == len(zf.namelist()):
                print(f"    {k}/{len(zf.namelist())}", end="\r")
        print()


def find_1km_tif(folder: Path, kind: str, row: int, col: int) -> Path | None:
    stem = f"{kind}_1km_{row}_{col}.tif"
    for p in folder.rglob(stem):
        if p.is_file():
            return p
    return None


def zip_has_member(zp: Path, substring: str) -> bool:
    with zipfile.ZipFile(zp) as zf:
        return any(substring in n for n in zf.namelist())


def raster_valid_mask(arr: np.ndarray, nodata: float | None) -> np.ndarray:
    ok = np.isfinite(arr)
    if nodata is not None:
        ok &= arr != nodata
    return ok


def compute_chm_from_paths(dsm_path: Path, dtm_path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(dsm_path) as ds:
        dsm = ds.read(1, out_dtype="float32")
        prof = ds.profile.copy()
        nd_dsm = ds.nodata
    with rasterio.open(dtm_path) as dt:
        dtm = dt.read(1, out_dtype="float32")
        nd_dtm = dt.nodata

    bad = ~np.isfinite(dsm) | ~np.isfinite(dtm)
    if nd_dsm is not None:
        bad |= dsm == nd_dsm
    if nd_dtm is not None:
        bad |= dtm == nd_dtm

    chm = np.maximum(dsm - dtm, 0.0).astype(np.float32)
    chm[bad] = 0.0
    prof.update(dtype="float32", count=1, nodata=0.0)
    del dsm, dtm
    return chm, prof


def resample_to_target(chm: np.ndarray, profile: dict, target_res_m: float) -> tuple[np.ndarray, Affine]:
    tf = profile["transform"]
    h, w = chm.shape
    left, top = tf.c, tf.f
    right = left + w * tf.a
    bottom = top + h * tf.e

    new_w = round(abs(right - left) / target_res_m)
    new_h = round(abs(top - bottom) / target_res_m)
    new_tf = from_bounds(left, bottom, right, top, new_w, new_h)

    with MemoryFile() as mf:
        with mf.open(
            driver="GTiff",
            height=h,
            width=w,
            count=1,
            dtype="float32",
            crs=profile["crs"],
            transform=tf,
        ) as tmp:
            tmp.write(chm, 1)
        with mf.open() as src:
            out = src.read(1, out_shape=(new_h, new_w), resampling=Resampling.bilinear)
    return out.astype(np.float32), new_tf


@dataclass
class TileDiag:
    row: int
    col: int
    label: str
    dsm_path: str | None = None
    dtm_path: str | None = None
    in_dsm_zip: bool = False
    in_dtm_zip: bool = False
    dsm_valid_frac: float | None = None
    dtm_valid_frac: float | None = None
    chm10_max: float | None = None
    chm10_mean: float | None = None
    chm10_frac_gt_1m: float | None = None
    diagnosis: str = ""
    chm10: np.ndarray | None = None
    chm10_transform: object | None = None
    err: str | None = None


def diagnose_tile(
    dsm_dir: Path,
    dtm_dir: Path,
    dsm_zip: Path,
    dtm_zip: Path,
    row: int,
    col: int,
    label: str,
) -> TileDiag:
    out = TileDiag(row=row, col=col, label=label)
    key = f"_1km_{row}_{col}.tif"
    out.in_dsm_zip = zip_has_member(dsm_zip, f"DSM{key}") or zip_has_member(dsm_zip, f"DSM_1km_{row}_{col}")
    out.in_dtm_zip = zip_has_member(dtm_zip, f"DTM{key}") or zip_has_member(dtm_zip, f"DTM_1km_{row}_{col}")

    dsm_p = find_1km_tif(dsm_dir, "DSM", row, col)
    dtm_p = find_1km_tif(dtm_dir, "DTM", row, col)
    root = repo_root()
    if dsm_p:
        try:
            out.dsm_path = str(dsm_p.relative_to(root))
        except ValueError:
            out.dsm_path = str(dsm_p)
    if dtm_p:
        try:
            out.dtm_path = str(dtm_p.relative_to(root))
        except ValueError:
            out.dtm_path = str(dtm_p)

    if dsm_p is None or dtm_p is None:
        parts = []
        if not out.in_dsm_zip:
            parts.append("DSM GeoTIFF not listed in DSM zip")
        elif dsm_p is None:
            parts.append("DSM zip lists file but TIF not found after unpack (check zip layout)")
        if not out.in_dtm_zip:
            parts.append("DTM GeoTIFF not listed in DTM zip")
        elif dtm_p is None:
            parts.append("DTM zip lists file but TIF not found after unpack")
        out.diagnosis = "; ".join(parts) if parts else "Missing DSM or DTM path"
        return out

    try:
        with rasterio.open(dsm_p) as ds:
            dsm = ds.read(1, out_dtype="float32")
            nd = ds.nodata
            v = raster_valid_mask(dsm, nd)
            out.dsm_valid_frac = float(np.mean(v))
        with rasterio.open(dtm_p) as dt:
            dtm = dt.read(1, out_dtype="float32")
            nd = dt.nodata
            v = raster_valid_mask(dtm, nd)
            out.dtm_valid_frac = float(np.mean(v))
        del dsm, dtm

        chm, prof = compute_chm_from_paths(dsm_p, dtm_p)
        chm10, tf = resample_to_target(chm, prof, TARGET_RES_M)
        out.chm10 = chm10
        out.chm10_transform = tf
        out.chm10_max = float(np.max(chm10))
        out.chm10_mean = float(np.mean(chm10))
        out.chm10_frac_gt_1m = float(np.mean(chm10 > 1.0))
        del chm

        if (out.dsm_valid_frac or 0) < 0.01 or (out.dtm_valid_frac or 0) < 0.01:
            out.diagnosis = (
                "Source DSM/DTM are almost entirely nodata/invalid — LiDAR gap or water/masked area in DHM product."
            )
        elif out.chm10_max < 0.05 and out.chm10_frac_gt_1m < 0.001:
            out.diagnosis = (
                "Rasters valid but CHM ≈ 0 everywhere — bare ground/water/flat surface, not a download failure."
            )
        else:
            out.diagnosis = "Tile has usable elevation signal; CHM shows vegetation/building height variation."
    except Exception as e:
        out.err = str(e)
        out.diagnosis = f"Error reading or computing CHM: {e}"

    return out


def write_report(
    out_dir: Path,
    block_id: str,
    diags: list[TileDiag],
    dsm_zip: Path,
    dtm_zip: Path,
) -> Path:
    lines = [
        f"# DHM gap diagnostic — {block_id}",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Downloads",
        "",
        f"- DSM zip: `{dsm_zip}` ({dsm_zip.stat().st_size / 1e6:.1f} MB)",
        f"- DTM zip: `{dtm_zip}` ({dtm_zip.stat().st_size / 1e6:.1f} MB)",
        "",
        f"- Figure: `chm_panels.png` in this folder (maps + validity bar chart).",
        "",
        "## Per-tile findings",
        "",
        "| tile | DSM in zip | DTM in zip | DSM valid | DTM valid | CHM₁₀ max | CHM₁₀ mean | frac(CHM>1m) | Diagnosis |",
        "|------|------------|------------|-----------|-----------|-----------|------------|--------------|-----------|",
    ]
    for d in diags:
        lines.append(
            "| {r}_{c} | {izd} | {izt} | {vfdsm} | {vfdtm} | {mx} | {mn} | {f1} | {dx} |".format(
                r=d.row,
                c=d.col,
                izd="yes" if d.in_dsm_zip else "no",
                izt="yes" if d.in_dtm_zip else "no",
                vfdsm=f"{d.dsm_valid_frac:.3f}" if d.dsm_valid_frac is not None else "—",
                vfdtm=f"{d.dtm_valid_frac:.3f}" if d.dtm_valid_frac is not None else "—",
                mx=f"{d.chm10_max:.3f}" if d.chm10_max is not None else "—",
                mn=f"{d.chm10_mean:.3f}" if d.chm10_mean is not None else "—",
                f1=f"{d.chm10_frac_gt_1m:.3f}" if d.chm10_frac_gt_1m is not None else "—",
                dx=(d.diagnosis[:120] + "…") if len(d.diagnosis) > 120 else d.diagnosis,
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- If **DSM in zip** / **DTM in zip** is **no**, the 1 km product was not shipped for that cell — "
            "redownload will not create it; this is a Dataforsyningen coverage gap.",
            "- If zips contain the TIFs but **DSM valid** or **DTM valid** is ~0, the files exist but elevation is "
            "nodata — typical for unsurveyed areas or sea.",
            "- If validity is good but **CHM₁₀** stays near zero, terrain is flat or open — your dashboard may still "
            "look “empty” if it hides zeros.",
            "",
        ]
    )
    report_path = out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {report_path}")
    return report_path


def plot_panels(diags: list[TileDiag], block_id: str, out_png: Path) -> None:
    n = len(diags)
    ncols = 3
    nrows_maps = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(5 * ncols, 4.2 * nrows_maps + 2.8))
    gs = fig.add_gridspec(nrows_maps + 1, ncols, height_ratios=[1] * nrows_maps + [0.55], hspace=0.4, wspace=0.32)

    vmin, vmax = 0.0, 25.0
    for i, d in enumerate(diags):
        r, c = divmod(i, ncols)
        ax = fig.add_subplot(gs[r, c])
        ax.set_aspect("equal")
        title = f"{d.row}_{d.col}\n{d.label.split(' — ')[0]}"
        if d.chm10 is not None and d.chm10_transform is not None:
            tf = d.chm10_transform
            h, w = d.chm10.shape
            left = tf.c
            top = tf.f
            right = left + w * tf.a
            bottom = top + h * tf.e
            im = ax.imshow(
                d.chm10,
                origin="upper",
                extent=(left, right, top, bottom),
                cmap="YlGn",
                vmin=vmin,
                vmax=vmax,
            )
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="CHM (m)")
        else:
            ax.text(0.5, 0.5, d.diagnosis or d.err or "no data", ha="center", va="center", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")

    for j in range(n, nrows_maps * ncols):
        r, c = divmod(j, ncols)
        ax = fig.add_subplot(gs[r, c])
        ax.axis("off")

    ax_bar = fig.add_subplot(gs[nrows_maps, :])
    labels = [f"{d.row}_{d.col}" for d in diags]
    x = np.arange(len(labels))
    w = 0.35
    dsm_v = [d.dsm_valid_frac if d.dsm_valid_frac is not None else 0.0 for d in diags]
    dtm_v = [d.dtm_valid_frac if d.dtm_valid_frac is not None else 0.0 for d in diags]
    ax_bar.bar(x - w / 2, dsm_v, width=w, label="DSM valid frac", color="steelblue", alpha=0.85)
    ax_bar.bar(x + w / 2, dtm_v, width=w, label="DTM valid frac", color="peru", alpha=0.85)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, rotation=25, ha="right")
    ax_bar.set_ylim(0, 1.05)
    ax_bar.set_ylabel("Fraction valid pixels")
    ax_bar.set_title("Source raster validity (before CHM mask)")
    ax_bar.legend(loc="upper right", fontsize=9)
    ax_bar.grid(axis="y", alpha=0.3)

    fig.suptitle(f"DHM gap diagnostic — CHM @ {TARGET_RES_M:.0f} m, block {block_id}", fontsize=14, y=0.995)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DHM/CHM diagnostic for corridor gap tiles.")
    parser.add_argument("--block-id", default=PARENT_BLOCK_ID, help="10 km DHM block id, e.g. 614_47")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Directory for zips + unpack (default: <repo>/data/raw_dhm_gap_diagnostic/<block>)",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Report + figure output directory")
    parser.add_argument("--force-download", action="store_true", help="Delete existing zips and re-download")
    parser.add_argument("--skip-download", action="store_true", help="Only unpack/analyze existing zips in work-dir")
    parser.add_argument(
        "--token-notebook",
        type=Path,
        default=None,
        help="Load BEARER_TOKEN from this .ipynb (overrides env if set)",
    )
    args = parser.parse_args()

    token = os.environ.get("DATAFORSYNINGEN_BEARER_TOKEN", "").strip()
    if args.token_notebook is not None:
        nb_path = args.token_notebook if args.token_notebook.is_absolute() else repo_root() / args.token_notebook
        token = load_token_from_notebook(nb_path)
        print(f"Loaded token from {nb_path}")
    block_id = args.block_id
    work_dir = args.work_dir or (repo_root() / "data" / "raw_dhm_gap_diagnostic" / block_id)
    raw_block = work_dir
    dsm_zip = raw_block / f"DSM_{block_id}.zip"
    dtm_zip = raw_block / f"DTM_{block_id}.zip"
    dsm_unpack = raw_block / "DSM"
    dtm_unpack = raw_block / "DTM"
    out_dir = args.out_dir or default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Work dir: {work_dir}")
    print(f"Output:   {out_dir}")

    if args.force_download:
        for z in (dsm_zip, dtm_zip):
            if z.exists():
                z.unlink()
        if dsm_unpack.exists():
            shutil.rmtree(dsm_unpack)
        if dtm_unpack.exists():
            shutil.rmtree(dtm_unpack)

    if not args.skip_download:
        if not token:
            raise SystemExit(
                "Set DATAFORSYNINGEN_BEARER_TOKEN in the environment (JWT from Dataforsyningen), "
                "or use --skip-download if zips are already under work-dir."
            )
        try:
            if not dsm_zip.exists():
                download_zip(DSM_URL.format(block=block_id, token=token), dsm_zip)
            else:
                print(f"  using cached {dsm_zip.name}")
            if not dtm_zip.exists():
                download_zip(DTM_URL.format(block=block_id, token=token), dtm_zip)
            else:
                print(f"  using cached {dtm_zip.name}")
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 403:
                raise SystemExit(
                    "Dataforsyningen returned 403 Forbidden (token rejected).\n"
                    f"{jwt_expiry_hint(token)}\n"
                    "Generate a new JWT from your Dataforsyningen account and update the notebook or env."
                ) from e
            raise
    else:
        if not dsm_zip.exists() or not dtm_zip.exists():
            raise SystemExit(f"--skip-download requires both:\n  {dsm_zip}\n  {dtm_zip}")

    unpack_zip(dsm_zip, dsm_unpack, "DSM")
    unpack_zip(dtm_zip, dtm_unpack, "DTM")

    n_dsm = len(list(dsm_unpack.rglob("DSM_1km_*.tif")))
    n_dtm = len(list(dtm_unpack.rglob("DTM_1km_*.tif")))
    print(f"\nUnpacked 1 km tiles: DSM={n_dsm}, DTM={n_dtm} (expect 100 each for a full 10×10 km block)")

    diags: list[TileDiag] = []
    for row, col, label in FOCUS_TILES:
        print(f"\n--- {row}_{col} — {label} ---")
        d = diagnose_tile(dsm_unpack, dtm_unpack, dsm_zip, dtm_zip, row, col, label)
        diags.append(d)
        print(f"  DSM in zip: {d.in_dsm_zip}, DTM in zip: {d.in_dtm_zip}")
        if d.dsm_valid_frac is not None:
            print(f"  DSM valid frac: {d.dsm_valid_frac:.4f}, DTM valid frac: {d.dtm_valid_frac:.4f}")
        if d.chm10_max is not None:
            print(f"  CHM 10 m max: {d.chm10_max:.3f}, mean: {d.chm10_mean:.3f}, frac>1m: {d.chm10_frac_gt_1m:.4f}")
        print(f"  → {d.diagnosis}")
        gc.collect()

    write_report(out_dir, block_id, diags, dsm_zip, dtm_zip)
    plot_panels(diags, block_id, out_dir / "chm_panels.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
