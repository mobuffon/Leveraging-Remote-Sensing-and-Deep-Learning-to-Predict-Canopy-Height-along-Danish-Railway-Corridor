"""Shared helpers for the thesis data-exploration scripts.

All section scripts import REPO_ROOT, paths, line metadata, plotting style.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = REPO_ROOT / "app"
OUT_DIR = APP_ROOT / "thesis_data_exploration"
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TBL_DIR.mkdir(parents=True, exist_ok=True)

# Line metadata — slug, display name, colour
LINES = [
    ("vendsysselbanen",      "Vendsysselbanen",      "#1f77b4"),
    ("oestjyske_laengdebane", "Østjyske Længdebane", "#d62728"),
]

# Predictions root and the 6 v2 model variants → native resolution
PREDICTIONS_ROOT = APP_ROOT / "predictions"
MODELS = [
    ("v2_heavy_ae_s1_10m",              10),
    ("v2_1_heavy_multiday_ae_s1_10m",   10),
    ("v2_light_ae_s1_10m_nomask",       10),
    ("v2_heavy_ae_s1_5m",                5),
    ("v2_1_heavy_multiday_ae_s1_5m",     5),
    ("v2_light_ae_s1_2_5m",            2.5),
]

# Mikkelsen 6-class soil labels
MIKKELSEN_SOIL_LABEL = {
    1: "Brown earth",
    2: "BE-ironpan",
    3: "Podzol",
    4: "Ironpan",
    5: "BE/Gley intergrade",
    6: "Peaty gley",
    7: "Calcareous",
    8: "Littoral",
}
MIKKELSEN_SOIL_COLOR = {
    1: "#8c564b",  # brown
    3: "#ff7f0e",  # podzol orange
    5: "#17becf",  # BE/gley intergrade teal
    6: "#2ca02c",  # peaty gley green
}

# C_reg lookup (mirror of stormfald.py table, Norway spruce)
C_REG_NORWAY_SPRUCE = {
    (1, 1): 142, (1, 2): 110,
    (2, 1): 120, (2, 2):  90,
    (3, 1): 102, (3, 2):  80,
    (4, 1):  80, (4, 2):  62,
    (5, 1):  88, (5, 2):  68,
    (6, 1):  56, (6, 2):  42,
}

# Mikkelsen 15 m branch split
BRANCH_THRESHOLD = 15.0

# Plot style
def init_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 140,
        "savefig.bbox": "tight",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

def corridor_gt_path(slug: str) -> Path:
    return APP_ROOT / "data" / "corridor" / slug / "corridor_gt.parquet"

def corridor_grid_path(slug: str, res: float) -> Path:
    if res == 2.5:
        return APP_ROOT / "data" / "corridor" / slug / "corridor_grid_2_5m.parquet"
    return APP_ROOT / "data" / "corridor" / slug / f"corridor_grid_{int(res)}m.parquet"

def prediction_grid_path(model: str, res: float) -> Path:
    if res == 2.5:
        return PREDICTIONS_ROOT / model / "corridor_grid_2_5m.parquet"
    return PREDICTIONS_ROOT / model / f"corridor_grid_{int(res)}m.parquet"

def savefig(name: str, fig=None):
    """Save a figure under figures/<name>.png."""
    if fig is None:
        fig = plt.gcf()
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
