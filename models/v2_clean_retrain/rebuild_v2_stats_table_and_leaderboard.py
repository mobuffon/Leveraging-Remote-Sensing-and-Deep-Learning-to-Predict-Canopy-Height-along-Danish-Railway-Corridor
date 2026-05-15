#!/usr/bin/env python3
"""Rebuild V2_STATS_TABLE.{csv,md} and V2_STATS_LEADERBOARD.{csv,md} from checkpoint artifacts.

Reads each ``checkpoints/<run_id>/`` directory with ``summary.json`` (+ optional
``test_report.json``, ``training_history.csv``) and writes wide + narrow tables
next to the checkpoints, matching the column layout of the existing exports.

Usage (repo root)::

  conda run -n canopy-height python models/v2_clean_retrain/rebuild_v2_stats_table_and_leaderboard.py
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

V2_ROOT = Path(__file__).resolve().parent
CKPT = V2_ROOT / "checkpoints"
TABLE_CSV = CKPT / "V2_STATS_TABLE.csv"
TABLE_MD = CKPT / "V2_STATS_TABLE.md"
LEADER_CSV = CKPT / "V2_STATS_LEADERBOARD.csv"
LEADER_MD = CKPT / "V2_STATS_LEADERBOARD.md"

TABLE_COLS = [
    "run_id",
    "done",
    "has_config",
    "final_epoch",
    "history_rows",
    "summary_run_id",
    "summary_architecture",
    "summary_variant",
    "summary_gt_suffix",
    "summary_in_channels",
    "summary_depth",
    "summary_base_filters",
    "summary_dropout",
    "summary_s1_multiday",
    "summary_building_mask",
    "summary_epochs_run",
    "summary_val_selection",
    "summary_best_val_score",
    "summary_best_val_mae",
    "summary_best_val_mae_veg",
    "summary_test_mae",
    "summary_test_mae_ge1_5m",
    "summary_test_rmse",
    "summary_test_r2",
    "summary_test_me",
    "summary_test_mae_veg",
    "summary_n_pixels_ge1_5m",
    "summary_training_time_s",
    "summary_timestamp",
    "summary_test_mae_ge1_5m_excl_buildings",
    "summary_test_mae_all_ge0_excl_buildings",
    "last_epoch",
    "last_train_loss",
    "last_lr",
    "last_val_MAE",
    "last_val_RMSE",
    "last_val_R2",
    "last_val_MAE_veg",
    "summary_n_s2",
    "summary_n_aux",
    "excl_all_me",
    "excl_ge1_5m_mae",
    "excl_ge1_5m_rmse",
    "excl_ge1_5m_me",
    "excl_ge1_5m_r2",
    "excl_ge1_5m_n_pixels",
    "excl_ge1_5m_mae_bin_5",
    "excl_ge1_5m_mae_bin_10",
    "excl_ge1_5m_mae_bin_15",
    "excl_ge1_5m_mae_bin_20",
    "excl_ge1_5m_mae_bin_25",
    "excl_ge1_5m_mae_bin_30",
]

LEADER_COLS = [
    "run_id",
    "summary_architecture",
    "summary_variant",
    "summary_gt_suffix",
    "summary_in_channels",
    "summary_n_aux",
    "summary_building_mask",
    "summary_s1_multiday",
    "done",
    "summary_test_mae",
    "summary_test_mae_ge1_5m",
    "summary_test_rmse",
    "summary_test_r2",
    "summary_best_val_mae",
    "final_epoch",
    "summary_training_time_s",
]


def has_weights(d: Path) -> bool:
    for n in (
        "heavy_unet.pt",
        "light_unet.pt",
        "heavy_unet_dropout.pt",
        "light_unet_dropout.pt",
    ):
        if (d / n).is_file():
            return True
    return False


def _mbf_get(mbf: dict, k: int) -> float | str:
    if not mbf:
        return ""
    v = mbf.get(str(k))
    if v is None:
        v = mbf.get(k)
    if v is None:
        return ""
    fv = float(v)
    return fv if math.isfinite(fv) else ""


def _last_history_row(hist_path: Path) -> dict[str, str]:
    if not hist_path.is_file():
        return {}
    with hist_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k: (v if v is not None else "") for k, v in rows[-1].items()}


def _history_row_count(hist_path: Path) -> int:
    if not hist_path.is_file():
        return 0
    with hist_path.open(encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


def row_from_checkpoint_dir(d: Path) -> dict[str, object] | None:
    sp = d / "summary.json"
    if not sp.is_file():
        if d.name.startswith("v2_"):
            return {c: "" for c in TABLE_COLS} | {
                "run_id": d.name,
                "done": False,
                "has_config": (d / "CONFIG.md").is_file(),
            }
        return None

    s = json.loads(sp.read_text(encoding="utf-8"))
    out: dict[str, object] = {c: "" for c in TABLE_COLS}
    out["run_id"] = d.name
    out["done"] = (d / "DONE").is_file() or has_weights(d)
    out["has_config"] = (d / "CONFIG.md").is_file()

    hist_path = d / "training_history.csv"
    out["history_rows"] = float(_history_row_count(hist_path))
    last = _last_history_row(hist_path)
    if last:
        out["last_epoch"] = last.get("epoch", "")
        out["last_train_loss"] = last.get("train_loss", "")
        out["last_lr"] = last.get("lr", "")
        out["last_val_MAE"] = last.get("val_MAE", "")
        out["last_val_RMSE"] = last.get("val_RMSE", "")
        out["last_val_R2"] = last.get("val_R2", "")
        out["last_val_MAE_veg"] = last.get("val_MAE_veg", "")

    for k, v in s.items():
        if k == "run_id":
            out["summary_run_id"] = v
        else:
            out["summary_" + k] = v

    fe = s.get("epochs_run")
    if fe is not None:
        out["final_epoch"] = float(fe)
    elif last.get("epoch"):
        try:
            out["final_epoch"] = float(last["epoch"])
        except (TypeError, ValueError):
            out["final_epoch"] = ""

    tr_path = d / "test_report.json"
    if tr_path.is_file():
        tr = json.loads(tr_path.read_text(encoding="utf-8"))
        excl = tr.get("excluding_building_pixels") or {}
        ex0 = excl.get("all_gt_ge_0") or {}
        ex15 = excl.get("gt_ge1_5m") or {}
        me0 = ex0.get("ME")
        out["excl_all_me"] = float(me0) if me0 is not None and np.isfinite(float(me0)) else ""
        out["excl_ge1_5m_mae"] = ex15.get("MAE", "")
        out["excl_ge1_5m_rmse"] = ex15.get("RMSE", "")
        out["excl_ge1_5m_me"] = ex15.get("ME", "")
        out["excl_ge1_5m_r2"] = ex15.get("R2", "")
        out["excl_ge1_5m_n_pixels"] = ex15.get("n_pixels", "")
        mbf = ex15.get("mae_by_gt_floor") or {}
        out["excl_ge1_5m_mae_bin_5"] = _mbf_get(mbf, 5)
        out["excl_ge1_5m_mae_bin_10"] = _mbf_get(mbf, 10)
        out["excl_ge1_5m_mae_bin_15"] = _mbf_get(mbf, 15)
        out["excl_ge1_5m_mae_bin_20"] = _mbf_get(mbf, 20)
        out["excl_ge1_5m_mae_bin_25"] = _mbf_get(mbf, 25)
        out["excl_ge1_5m_mae_bin_30"] = _mbf_get(mbf, 30)

    if "summary_n_s2" not in out or out["summary_n_s2"] == "":
        out["summary_n_s2"] = s.get("n_s2", "")
    if "summary_n_aux" not in out or out["summary_n_aux"] == "":
        out["summary_n_aux"] = s.get("n_aux", "")

    return out


def _csv_val(v: object) -> object:
    if v is None:
        return ""
    if isinstance(v, float) and not np.isfinite(v):
        return ""
    if isinstance(v, bool):
        return v
    return v


def _md_cell(x: object) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        xf = float(x)
        s = f"{xf:.4f}".rstrip("0").rstrip(".")
        return s if s != "-0" else "0"
    return str(x)


def _fmt_md(rows: list[dict], cols: list[str]) -> str:
    widths = [len(c) for c in cols]
    str_rows: list[list[str]] = []
    for r in rows:
        str_rows.append([_md_cell(r.get(c)) for c in cols])
        for i, _c in enumerate(cols):
            widths[i] = max(widths[i], len(str_rows[-1][i]))
    sep = "|" + "|".join(":" + "-" * (w + 2) + ":" for w in widths) + "|"
    head = "| " + " | ".join(f"{cols[i]:<{widths[i]}}" for i in range(len(cols))) + " |"
    body = "\n".join(
        "| " + " | ".join(f"{str_rows[ri][i]:<{widths[i]}}" for i in range(len(cols))) + " |"
        for ri in range(len(str_rows))
    )
    return "\n".join([head, sep, body]) + "\n"


def _leader_sort_key(r: dict) -> tuple:
    v = r.get("summary_test_mae_ge1_5m")
    if v == "" or v is None:
        return (2, math.inf, str(r.get("run_id", "")))
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return (2, math.inf, str(r.get("run_id", "")))
    if not math.isfinite(fv):
        return (2, math.inf, str(r.get("run_id", "")))
    return (0, fv, str(r.get("run_id", "")))


def main() -> None:
    rows: list[dict[str, object]] = []
    for d in sorted(CKPT.iterdir(), key=lambda p: p.name):
        if not d.is_dir():
            continue
        r = row_from_checkpoint_dir(d)
        if r:
            rows.append(r)

    rows.sort(key=lambda r: str(r.get("run_id", "")))

    with TABLE_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TABLE_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _csv_val(r.get(k)) for k in TABLE_COLS})

    TABLE_MD.write_text(_fmt_md(rows, TABLE_COLS), encoding="utf-8")

    leader_rows = []
    for r in rows:
        lr = {c: r.get(c, "") for c in LEADER_COLS}
        leader_rows.append(lr)
    leader_rows.sort(key=_leader_sort_key)

    with LEADER_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEADER_COLS, extrasaction="ignore")
        w.writeheader()
        for r in leader_rows:
            w.writerow({k: _csv_val(r.get(k)) for k in LEADER_COLS})

    LEADER_MD.write_text(_fmt_md(leader_rows, LEADER_COLS), encoding="utf-8")

    print(
        f"Wrote {len(rows)} table rows -> {TABLE_CSV}\n{TABLE_MD}\n"
        f"Wrote {len(leader_rows)} leaderboard rows -> {LEADER_CSV}\n{LEADER_MD}"
    )


if __name__ == "__main__":
    main()
