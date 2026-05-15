#!/usr/bin/env python3
"""Build PNG triple panels + HTML slideshow from worst-tiles CSV (from visualize_gt_pred_errors).

Reads ``worst_1km_tiles_by_*_topN.csv``, merges GT + prediction parquets per row, renders the same
GT | Prediction | |error| figure as :func:`visualize_gt_pred_errors.save_tile_triple_figure`, and
writes ``index.html`` with Prev / Next (keyboard ← →).

Example::

    conda run -n canopy-height python scripts/worst_tiles_slide_deck.py \\
        --csv "predictions/gt_predicted/swin_multimodal_ae_s1_10m_20260416_212959/_viz_gt_pred_errors/worst_1km_tiles_by_max_abs_err_top40.csv" \\
        --gt-dir "predictions/data/gt_1km" \\
        --pred-dir "predictions/gt_predicted/swin_multimodal_ae_s1_10m_20260416_212959"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from visualize_gt_pred_errors import (  # noqa: E402
    attach_eval_mask_columns,
    load_building_mask_npz,
    parse_pred_filename,
    save_tile_triple_figure,
    src_to_offsets,
)


def merge_gt_pred(gt_path: Path, pred_path: Path) -> pd.DataFrame:
    gt = pd.read_parquet(gt_path)
    pr = pd.read_parquet(pred_path)
    cols = ["source_file", "row_index", "col_index"]
    for c in cols + ["canopy_height_m"]:
        if c not in gt.columns or c not in pr.columns:
            raise ValueError(f"Missing column {c} in GT or prediction ({pred_path.name})")
    gt_m = gt.rename(columns={"canopy_height_m": "gt_m"})
    pr_m = pr.rename(columns={"canopy_height_m": "pred_m"})
    merged = gt_m.merge(pr_m[["source_file", "row_index", "col_index", "pred_m"]], on=cols, how="inner")
    if len(merged) == 0:
        raise ValueError(f"{pred_path.name}: no overlapping rows between GT and prediction")
    merged["err_m"] = merged["pred_m"].astype(np.float64) - merged["gt_m"].astype(np.float64)
    merged["abs_err_m"] = merged["err_m"].abs()
    return merged


def subset_for_tile_rank_row(merged: pd.DataFrame, row: pd.Series) -> pd.DataFrame:
    """Match CSV tile_row/tile_col to parquet ``source_file`` via ``src_to_offsets`` (formats differ)."""
    block_id = str(row["block_id"]).strip()
    ti_want = int(row["tile_row"])
    tj_want = int(row["tile_col"])
    tsf = str(row.get("tile_source_file", "")).strip()
    sf_series = merged["source_file"].astype(str).str.strip()
    sub = merged[sf_series == tsf]
    if len(sub) > 0:
        return sub
    for sf, sub_g in merged.groupby("source_file", sort=True):
        try:
            bi, bj = src_to_offsets(str(sf), block_id)
        except ValueError:
            continue
        if bi == ti_want and bj == tj_want:
            return sub_g
    sample = merged["source_file"].iloc[0] if len(merged) else "?"
    raise ValueError(
        f"No tile matching block={block_id!r} tile ({ti_want},{tj_want}) "
        f"(tile_source_file={tsf!r}; sample source_file={sample!r})"
    )


def detect_rank_metric(df: pd.DataFrame) -> tuple[str, str]:
    if "rank_max_ae" in df.columns and "max_abs_err_m" in df.columns:
        return "rank_max_ae", "max_abs_err_m"
    if "rank_mean_ae" in df.columns and "mean_abs_err_m" in df.columns:
        return "rank_mean_ae", "mean_abs_err_m"
    raise ValueError(
        "CSV must have columns rank_max_ae + max_abs_err_m or rank_mean_ae + mean_abs_err_m"
    )


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Worst tiles — slide deck</title>
  <style>
    :root {{
      font-family: system-ui, sans-serif;
      background: #111;
      color: #eee;
    }}
    body {{
      margin: 0;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
    }}
    header {{
      padding: 0.75rem 1rem;
      width: 100%;
      box-sizing: border-box;
      background: #1a1a1a;
      border-bottom: 1px solid #333;
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      align-items: center;
      justify-content: space-between;
    }}
    header h1 {{
      margin: 0;
      font-size: 1rem;
      font-weight: 600;
    }}
    .nav {{
      display: flex;
      gap: 0.5rem;
      align-items: center;
    }}
    button {{
      padding: 0.4rem 0.85rem;
      font-size: 0.95rem;
      cursor: pointer;
      border-radius: 6px;
      border: 1px solid #555;
      background: #2a2a2a;
      color: #eee;
    }}
    button:hover {{ background: #383838; }}
    button:disabled {{
      opacity: 0.45;
      cursor: not-allowed;
    }}
    .hint {{ font-size: 0.8rem; color: #888; }}
    main {{
      flex: 1;
      padding: 1rem;
      width: 100%;
      max-width: 1200px;
      box-sizing: border-box;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 0.75rem;
    }}
    figure {{
      margin: 0;
      width: 100%;
      text-align: center;
    }}
    figure img {{
      max-width: 100%;
      height: auto;
      border-radius: 8px;
      box-shadow: 0 8px 32px rgba(0,0,0,0.5);
    }}
    .caption {{
      max-width: 100%;
      text-align: left;
      font-size: 0.9rem;
      line-height: 1.45;
      background: #1e1e1e;
      padding: 0.75rem 1rem;
      border-radius: 8px;
      border: 1px solid #333;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .caption a {{ color: #7cb8ff; }}
  </style>
</head>
<body>
  <header>
    <h1 id="slideTitle">Worst tiles</h1>
    <div class="nav">
      <button type="button" id="btnPrev">← Prev</button>
      <span id="counter"></span>
      <button type="button" id="btnNext">Next →</button>
      <span class="hint">← → keys</span>
    </div>
  </header>
  <main>
    <figure>
      <img id="slideImg" alt="" src="" />
    </figure>
    <div class="caption" id="slideCaption"></div>
  </main>
  <script>
    const SLIDES = __SLIDES_JSON__;
    let i = 0;
    function render() {{
      const s = SLIDES[i];
      document.getElementById("slideImg").src = s.image;
      document.getElementById("slideImg").alt = s.title || "";
      document.getElementById("slideTitle").textContent = s.title || ("Slide " + (i + 1));
      document.getElementById("slideCaption").innerHTML = s.htmlCaption;
      document.getElementById("counter").textContent = (i + 1) + " / " + SLIDES.length;
      document.getElementById("btnPrev").disabled = i <= 0;
      document.getElementById("btnNext").disabled = i >= SLIDES.length - 1;
    }}
    document.getElementById("btnPrev").onclick = () => {{ if (i > 0) {{ i--; render(); }} }};
    document.getElementById("btnNext").onclick = () => {{ if (i < SLIDES.length - 1) {{ i++; render(); }} }};
    document.addEventListener("keydown", (e) => {{
      if (e.key === "ArrowLeft") {{ document.getElementById("btnPrev").click(); }}
      if (e.key === "ArrowRight") {{ document.getElementById("btnNext").click(); }}
    }});
    render();
  </script>
</body>
</html>
"""


def main() -> None:
    p = argparse.ArgumentParser(description="HTML slide deck for worst-tiles CSV triple panels.")
    p.add_argument("--csv", type=Path, required=True, help="worst_1km_tiles_by_*_topN.csv path.")
    p.add_argument("--gt-dir", type=Path, required=True, help="Ground-truth parquet folder.")
    p.add_argument("--pred-dir", type=Path, required=True, help="Prediction parquet folder.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output folder (PNG tiles + index.html). Default: <csv_parent>/slide_deck",
    )
    p.add_argument("--limit", type=int, default=0, help="Max slides (0 = all rows).")
    p.add_argument(
        "--vmin-max-height",
        type=str,
        default=None,
        help='Optional fixed GT/Pred color scale "vmin,vmax" in metres (e.g. "0,45").',
    )
    p.add_argument(
        "--gt-min-m",
        type=float,
        default=None,
        help="Same as visualize_gt_pred_errors: GT≥ threshold (m); triple uses NaN outside mask.",
    )
    p.add_argument(
        "--exclude-buildings",
        action="store_true",
        help="Exclude OSM building pixels (v2_building_mask_<suffix>.npz).",
    )
    p.add_argument(
        "--building-mask-dir",
        type=Path,
        default=None,
        help="Directory with v2_building_mask_<suffix>.npz (default: predictions/masks).",
    )
    args = p.parse_args()

    csv_path = (REPO_ROOT / args.csv).resolve() if not args.csv.is_absolute() else args.csv
    gt_dir = (REPO_ROOT / args.gt_dir).resolve() if not args.gt_dir.is_absolute() else args.gt_dir
    pred_dir = (REPO_ROOT / args.pred_dir).resolve() if not args.pred_dir.is_absolute() else args.pred_dir

    gt_min_m = args.gt_min_m
    exclude_buildings = args.exclude_buildings
    building_mask_dir: Path | None = None
    if exclude_buildings:
        building_mask_dir = args.building_mask_dir
        if building_mask_dir is None:
            building_mask_dir = REPO_ROOT / "predictions/masks"
        elif not building_mask_dir.is_absolute():
            building_mask_dir = (REPO_ROOT / building_mask_dir).resolve()
        else:
            building_mask_dir = building_mask_dir.resolve()

    mask_npz_cache: dict[str, dict[str, np.ndarray]] = {}

    def mask_dict_for_suffix(suffix: str) -> dict[str, np.ndarray] | None:
        if not exclude_buildings:
            return None
        assert building_mask_dir is not None
        if suffix not in mask_npz_cache:
            mp = building_mask_dir / f"v2_building_mask_{suffix}.npz"
            if not mp.is_file():
                sys.exit(f"--exclude-buildings requires {mp}")
            mask_npz_cache[suffix] = load_building_mask_npz(mp)
        return mask_npz_cache[suffix]

    masked_eval = gt_min_m is not None or exclude_buildings

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = csv_path.parent / "slide_deck"
    else:
        out_dir = (REPO_ROOT / out_dir).resolve() if not out_dir.is_absolute() else out_dir

    triple_max_height: tuple[float, float] | None = None
    if args.vmin_max_height:
        parts = [float(x.strip()) for x in args.vmin_max_height.split(",")]
        if len(parts) != 2:
            sys.exit("--vmin-max-height expects two comma-separated floats")
        triple_max_height = (parts[0], parts[1])

    df = pd.read_csv(csv_path)
    rank_col, metric_col = detect_rank_metric(df)
    lim = int(args.limit)
    if lim > 0:
        df = df.head(lim)

    tiles_subdir = out_dir / "tiles"
    tiles_subdir.mkdir(parents=True, exist_ok=True)

    merged_cache: dict[str, pd.DataFrame] = {}
    slides: list[dict] = []

    for idx, row in df.iterrows():
        pq_name = str(row["parquet_file"]).strip()
        tile_sf = str(row["tile_source_file"]).strip()
        gt_path = gt_dir / pq_name
        pred_path = pred_dir / pq_name
        if not gt_path.is_file():
            print(f"⚠️  Skip — missing GT: {gt_path}")
            continue
        if not pred_path.is_file():
            print(f"⚠️  Skip — missing prediction: {pred_path}")
            continue

        if pq_name not in merged_cache:
            merged_base = merge_gt_pred(gt_path, pred_path)
            if masked_eval:
                pf = parse_pred_filename(pq_name)
                if not pf:
                    print(f"⚠️  Skip — bad parquet name for masking: {pq_name}")
                    continue
                bid, suf = pf
                merged_cache[pq_name] = attach_eval_mask_columns(
                    merged_base,
                    bid,
                    mask_dict=mask_dict_for_suffix(suf),
                    gt_min_m=gt_min_m,
                    exclude_buildings=exclude_buildings,
                )
            else:
                merged_cache[pq_name] = merged_base

        merged = merged_cache[pq_name]

        try:
            sub = subset_for_tile_rank_row(merged, row)
        except ValueError as e:
            print(f"⚠️  {e}")
            continue

        slide_idx = len(slides) + 1
        png_name = f"slide_{slide_idx:03d}.png"
        png_rel = f"tiles/{png_name}"
        out_png = tiles_subdir / png_name

        rk = row.get(rank_col, slide_idx)
        met = row.get(metric_col, float("nan"))
        lon = row.get("longitude_wgs84_deg", np.nan)
        lat = row.get("latitude_wgs84_deg", np.nan)
        omap = str(row.get("osm_zoom14_url", "") or "").strip()
        blk = row.get("block_id", "")
        tr = row.get("tile_row", "")
        tc = row.get("tile_col", "")

        if masked_eval and "gt_plot" in sub.columns:
            triple_cols = ("gt_plot", "pred_plot", "abs_err_plot")
            tn = []
            if gt_min_m is not None:
                tn.append(f"GT≥{gt_min_m:g} m")
            if exclude_buildings:
                tn.append("exclude buildings")
            deck_extra_eval = "eval: " + "; ".join(tn)
        else:
            triple_cols = ("gt_m", "pred_m", "abs_err_m")
            deck_extra_eval = None

        extra_bits = []
        if deck_extra_eval:
            extra_bits.append(deck_extra_eval)
        extra_bits.append(
            f"{metric_col}: {float(met):.3g} m · lon/lat {float(lon):.5f}, {float(lat):.5f}"
            if np.isfinite(lon) and np.isfinite(lat)
            else f"{metric_col}: {float(met):.3g} m"
        )
        extra_title = "\n".join(extra_bits)

        save_tile_triple_figure(
            sub,
            out_png,
            vmin_max_height=triple_max_height,
            extra_title=extra_title,
            triple_cols=triple_cols,
        )

        title = f"{rk}. {tile_sf} ({pq_name}) — {metric_col}={float(met):.3g} m"

        cap_lines = [
            f"<strong>{title}</strong>",
            f"block {blk}, tile row/col ({tr}, {tc})",
            f"{metric_col}: {float(met):.6g} m",
        ]
        if masked_eval:
            cap_lines.append(deck_extra_eval or "masked eval")
        if np.isfinite(lon) and np.isfinite(lat):
            cap_lines.append(f"WGS84: {float(lon):.6f}, {float(lat):.6f}")
        if omap:
            cap_lines.append(f'<a href="{omap}" target="_blank" rel="noopener">OpenStreetMap</a>')
        html_caption = "<br/>".join(cap_lines)

        slides.append({"image": png_rel, "title": title, "htmlCaption": html_caption})

    if not slides:
        sys.exit("No slides generated — check CSV paths and parquet folders.")

    html_out = out_dir / "index.html"
    payload = json.dumps(slides)
    html_body = _HTML_TEMPLATE.replace("__SLIDES_JSON__", payload)
    html_out.write_text(html_body, encoding="utf-8")

    print(f"Wrote {len(slides)} PNGs under {tiles_subdir}")
    print(f"Open file://{html_out}")


if __name__ == "__main__":
    main()
