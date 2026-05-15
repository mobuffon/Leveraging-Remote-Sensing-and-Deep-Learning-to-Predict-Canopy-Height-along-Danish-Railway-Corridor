"""V2 clean retrain — frozen configuration.

Single source of truth for all v2 hyperparameters.  Every training and
evaluation notebook imports from here; no magic numbers elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_ROOT = Path(__file__).resolve().parent

# ── Paths ──────────────────────────────────────────────────────────────────

DATA_DIR = REPO_ROOT / "data"
S2_DIR = DATA_DIR / "s2_1km"
S1_DIR = DATA_DIR / "s1_1km"
S1_MULTIDAY_DIR = DATA_DIR / "s1_multiday_1km"
GT_DIR = DATA_DIR / "gt_1km"
AE_DIR = DATA_DIR / "ae_embeddings_10px"
MASK_DIR = V2_ROOT / "masks"
CHECKPOINT_DIR = V2_ROOT / "checkpoints"
EVAL_DIR = V2_ROOT / "eval_artifacts"

# Building footprints for training / eval: **only** the frozen NPZ files under
# ``MASK_DIR`` (``v2_building_mask_{10m,5m,2_5m}.npz``). There is no configured
# GeoJSON or intermediate WKB cache in v2; regenerate NPZ with
# ``fetch_and_rebuild_building_masks.py`` and replace those files, or sync from S3.

# ── Frozen defaults ────────────────────────────────────────────────────────

AE_BANDS: list[str] = [
    "A58", "A57", "A35", "A55", "A15", "A07", "A45", "A42", "A49", "A20",
]

GT_SUFFIXES: list[str] = ["10m", "5m", "2_5m"]

# ── Evaluation constants ───────────────────────────────────────────────────

HEIGHT_MIN_M: float = 1.5
VEG_MIN_M: float = 2.0
NDVI_THRESHOLD: float = 0.3
BIN_EDGES: list[float] = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0]
MAX_SAMPLES_PER_BIN: int = 25_000


@dataclass(frozen=True)
class V2Shared:
    """Parameters shared across all v2 training runs."""

    seed: int = 0
    embed_year: int = 2024
    prediction_year: int = 2025
    ae_unit_range: bool = True
    s1_inventory: Literal["single", "multiday"] = "single"
    augmentation: bool = False
    max_tiles_per_block: int = 0
    n_folds: int = 0
    patience: int = 5
    scheduler: str = "cosine"
    scheduler_min_lr_frac: float = 0.01
    lr_warmup_frac: float = 0.0
    gradient_clip: float = 1.0
    use_gradient_loss: bool = False
    grad_lambda: float = 0.0
    use_bias_penalty: bool = False
    bias_lambda: float = 0.0
    building_mask: bool = True


@dataclass(frozen=True)
class V2UNetConfig(V2Shared):
    """U-Net (Light + Heavy) training configuration."""

    epochs: int = 40
    batch_size: int = 8
    lr: float = 0.002
    weight_decay: float = 1e-4
    loss_fn: str = "mse"
    use_bin_weights: bool = True
    base_filters: int = 32
    depth: int = 4
    kernel_size: int = 3


@dataclass(frozen=True)
class V2SwinConfig(V2Shared):
    """Swin multimodal training configuration."""

    epochs: int = 40
    batch_size: int = 2
    lr: float = 0.001
    weight_decay: float = 1e-4
    loss_fn: str = "l1"
    use_bin_weights: bool = False
    # DataLoader workers (CUDA only); overlap parquet I/O with GPU. Tune with --override-num-workers.
    num_workers: int = 6


# ── Run matrix ─────────────────────────────────────────────────────────────

@dataclass
class TrainingRun:
    """Describes a single training run in the v2 matrix."""

    run_id: str
    architecture: Literal["LightUNet", "HeavyUNet", "SwinMultiModal"]
    variant: str
    gt_suffix: str
    dropout: float = 0.0
    phase: int = 1

    @property
    def checkpoint_dir(self) -> Path:
        return CHECKPOINT_DIR / self.run_id

    @property
    def mask_path(self) -> Path:
        return MASK_DIR / f"v2_building_mask_{self.gt_suffix}.npz"

    @property
    def eval_npz_path(self) -> Path:
        return EVAL_DIR / f"{self.run_id}_eval.npz"

    @property
    def eval_json_path(self) -> Path:
        return EVAL_DIR / f"{self.run_id}_eval.json"


TRAINING_MATRIX: list[TrainingRun] = [
    # Stage 0 — 10m mask ablation (both 10m runs; test_report.json + summary.json to choose mask)
    TrainingRun("v2_light_ae_s1_10m", "LightUNet", "ae_s1", "10m", phase=0),
    TrainingRun("v2_light_ae_s1_10m_nomask", "LightUNet", "ae_s1", "10m", phase=0),
    # Stage 1 — Light U-Net exploration (5m + ae_only 10m/5m; 10m ae_s1 is stage 0 only)
    TrainingRun("v2_light_ae_only_10m", "LightUNet", "ae_only", "10m", phase=1),
    TrainingRun("v2_light_ae_s1_5m", "LightUNet", "ae_s1", "5m", phase=1),
    TrainingRun("v2_light_ae_only_5m", "LightUNet", "ae_only", "5m", phase=1),
    # Stage 2 — Heavy U-Net, pre-selected variants
    TrainingRun("v2_heavy_ae_s1_10m", "HeavyUNet", "ae_s1", "10m", phase=2),
    TrainingRun("v2_heavy_ae_s1_5m", "HeavyUNet", "ae_s1", "5m", phase=2),
    TrainingRun("v2_heavy_ae_s1_s2_5m", "HeavyUNet", "ae_s1_s2", "5m", phase=2),
    TrainingRun("v2_heavy_ae_only_10m", "HeavyUNet", "ae_only", "10m", phase=2),
    TrainingRun("v2_light_multiday_ae_s1_10m", "LightUNet", "ae_s1", "10m", phase=2),
    # Stage 3 — Architecture variants + 2.5m extension
    TrainingRun("v2_heavy_ae_s1_2_5m", "HeavyUNet", "ae_s1", "2_5m", phase=3),
    TrainingRun("v2_heavy_depth5_ae_s1_10m", "HeavyUNet", "ae_s1", "10m", phase=3),
    TrainingRun("v2_heavy_wide48_ae_s1_10m", "HeavyUNet", "ae_s1", "10m", phase=3),
    TrainingRun("v2_heavy_lr001_ae_s1_10m", "HeavyUNet", "ae_s1", "10m", phase=3),
    TrainingRun("v2_heavy_dropout_ae_s1_10m", "HeavyUNet", "ae_s1", "10m", dropout=0.15, phase=3),
    # Stage 3b — follow-up Light/Heavy (run manually / optional stage script; fills matrix gaps)
    TrainingRun("v2_heavy_ae_s1_s2_10m", "HeavyUNet", "ae_s1_s2", "10m", phase=3),
    TrainingRun("v2_heavy_ae_only_5m", "HeavyUNet", "ae_only", "5m", phase=3),
    TrainingRun("v2_heavy_dropout_ae_s1_5m", "HeavyUNet", "ae_s1", "5m", dropout=0.15, phase=3),
    TrainingRun("v2_1_heavy_ae_s1_10m", "HeavyUNet", "ae_s1", "10m", phase=3),
    TrainingRun("v2_1_heavy_ae_s1_5m", "HeavyUNet", "ae_s1", "5m", phase=3),
    TrainingRun("v2_1_heavy_multiday_ae_s1_5m", "HeavyUNet", "ae_s1", "5m", phase=3),
    TrainingRun("v2_1_heavy_multiday_ae_s1_10m", "HeavyUNet", "ae_s1", "10m", phase=3),
    # v2.1 Light + multi-day S1 (same bin-weight cap as v2_1_light_*; use multiday S1 inventory).
    TrainingRun("v2_1_light_multiday_ae_s1_10m", "LightUNet", "ae_s1", "10m", phase=3),
    TrainingRun("v2_1_light_multiday_ae_s1_5m", "LightUNet", "ae_s1", "5m", phase=3),
    # Light + multiday S1 + uncapped inverse-sqrt bin weights (``_binuncap`` → see ``height_bin_weight_max_ratio``).
    TrainingRun("v2_1_light_multiday_ae_s1_10m_binuncap", "LightUNet", "ae_s1", "10m", phase=3),
    TrainingRun("v2_1_light_multiday_ae_s1_5m_binuncap", "LightUNet", "ae_s1", "5m", phase=3),
    # v2.1-style bin weights (max_ratio=25) on Light; loss stays MSE (see train_unet.py).
    TrainingRun("v2_1_light_ae_s1_10m", "LightUNet", "ae_s1", "10m", phase=3),
    TrainingRun("v2_1_light_ae_s1_5m", "LightUNet", "ae_s1", "5m", phase=3),
    # v2.2 — fine-tune from matching v2_1 checkpoint: lr=5e-4, patience=10 (except
    # ``v2_2_heavy_multiday_ae_s1_5m``: max_epochs=60, patience=15; see ``unet_*_for_run``).
    TrainingRun("v2_2_light_ae_s1_10m", "LightUNet", "ae_s1", "10m", phase=3),
    TrainingRun("v2_2_heavy_ae_s1_10m", "HeavyUNet", "ae_s1", "10m", phase=3),
    TrainingRun("v2_2_light_ae_s1_5m", "LightUNet", "ae_s1", "5m", phase=3),
    TrainingRun("v2_2_heavy_ae_s1_5m", "HeavyUNet", "ae_s1", "5m", phase=3),
    # v2.2 multi-day S1 — parents are matching v2_1_*_multiday_* runs.
    TrainingRun("v2_2_light_multiday_ae_s1_10m", "LightUNet", "ae_s1", "10m", phase=3),
    TrainingRun("v2_2_heavy_multiday_ae_s1_10m", "HeavyUNet", "ae_s1", "10m", phase=3),
    TrainingRun("v2_2_light_multiday_ae_s1_5m", "LightUNet", "ae_s1", "5m", phase=3),
    TrainingRun("v2_2_heavy_multiday_ae_s1_5m", "HeavyUNet", "ae_s1", "5m", phase=3),
    TrainingRun("v2_light_dropout_ae_s1_10m", "LightUNet", "ae_s1", "10m", dropout=0.15, phase=3),
    TrainingRun("v2_light_ae_s1_2_5m", "LightUNet", "ae_s1", "2_5m", phase=3),
    # Stage 4 — Swin encoder
    TrainingRun("v2_swin_s2only_10m", "SwinMultiModal", "s2_only", "10m", phase=4),
    TrainingRun("v2_swin_s2only_5m", "SwinMultiModal", "s2_only", "5m", phase=4),
    TrainingRun("v2_swin_s2only_2_5m", "SwinMultiModal", "s2_only", "2_5m", phase=4),
    TrainingRun("v2_swin_ae_s1_10m", "SwinMultiModal", "ae_s1", "10m", phase=4),
    TrainingRun("v2_swin_ae_s1_5m", "SwinMultiModal", "ae_s1", "5m", phase=4),
    TrainingRun("v2_swin_ae_s1_2_5m", "SwinMultiModal", "ae_s1", "2_5m", phase=4),
]

PHASE5_KFOLD_CANDIDATES: list[TrainingRun] = [
    # Populated after Stage 4 decision gate; placeholders for top finalists
    # e.g. best Heavy 10m, Swin ae_s1 5m, Swin ae_s1 2.5m
]

# v2_2 fine-tune: continue from these v2_1 runs (same arch / resolution / single-day S1).
V2_2_FINETUNE_PARENT: dict[str, str] = {
    "v2_2_light_ae_s1_10m": "v2_1_light_ae_s1_10m",
    "v2_2_heavy_ae_s1_10m": "v2_1_heavy_ae_s1_10m",
    "v2_2_light_ae_s1_5m": "v2_1_light_ae_s1_5m",
    "v2_2_heavy_ae_s1_5m": "v2_1_heavy_ae_s1_5m",
    "v2_2_light_multiday_ae_s1_10m": "v2_1_light_multiday_ae_s1_10m",
    "v2_2_heavy_multiday_ae_s1_10m": "v2_1_heavy_multiday_ae_s1_10m",
    "v2_2_light_multiday_ae_s1_5m": "v2_1_light_multiday_ae_s1_5m",
    "v2_2_heavy_multiday_ae_s1_5m": "v2_1_heavy_multiday_ae_s1_5m",
}
V2_2_FINETUNE_LR: float = 5e-4
V2_2_FINETUNE_PATIENCE: int = 10
# Longer schedule for heavy multiday 5m fine-tune only (other v2_2 runs keep defaults above).
V2_2_HEAVY_MULTIDAY_5M_MAX_EPOCHS: int = 60
V2_2_HEAVY_MULTIDAY_5M_PATIENCE: int = 15


# ── Helpers ────────────────────────────────────────────────────────────────

def get_s1_dir(inventory: str = "single") -> Path:
    return S1_MULTIDAY_DIR if inventory == "multiday" else S1_DIR


def mask_path_for(gt_suffix: str) -> Path:
    return MASK_DIR / f"v2_building_mask_{gt_suffix}.npz"


def height_bin_weight_max_ratio(run_id: str) -> float:
    """Cap on inverse-sqrt bin weights (see ``HeightBinWeighter``).

    Runs whose id ends with ``_binuncap`` disable the upper clip (weights still ≥ 1
    after normalisation).  v2.1 / v2.2 Light runs otherwise use 25 to match the
    heavy v2.1 recipe; all other U-Net runs use 10.
    """
    if run_id.endswith("_binuncap"):
        return float("inf")
    if run_id.startswith("v2_1_light_") or run_id.startswith("v2_2_light_"):
        return 25.0
    return 10.0


def finetune_parent_run_id(run_id: str) -> str | None:
    """Parent ``run_id`` whose ``.pt`` checkpoint v2_2 loads by default."""
    return V2_2_FINETUNE_PARENT.get(run_id)


def unet_lr_for_run(run_id: str, override: float | None, default_lr: float) -> float:
    if override is not None:
        return float(override)
    if run_id.startswith("v2_2_"):
        return float(V2_2_FINETUNE_LR)
    return float(default_lr)


def unet_patience_for_run(run_id: str, override: int | None, default_patience: int) -> int:
    if override is not None:
        return int(override)
    if run_id == "v2_2_heavy_multiday_ae_s1_5m":
        return int(V2_2_HEAVY_MULTIDAY_5M_PATIENCE)
    if run_id.startswith("v2_2_"):
        return int(V2_2_FINETUNE_PATIENCE)
    return int(default_patience)


def unet_epochs_for_run(run_id: str, override: int | None, default_epochs: int) -> int:
    if override is not None:
        return int(override)
    if run_id == "v2_2_heavy_multiday_ae_s1_5m":
        return int(V2_2_HEAVY_MULTIDAY_5M_MAX_EPOCHS)
    return int(default_epochs)


def checkpoint_payload_extras(run: TrainingRun) -> dict:
    """Extra metadata fields to store in every v2 `.pt` file."""
    return {
        "v2": True,
        "building_mask": True,
        "building_mask_path": str(run.mask_path),
        "seed": V2Shared.seed,
        "ae_unit_range": V2Shared.ae_unit_range,
        "dropout": run.dropout,
    }


def runs_for_architecture(arch: str) -> list[TrainingRun]:
    return [r for r in TRAINING_MATRIX if r.architecture == arch]


def runs_for_resolution(gt_suffix: str) -> list[TrainingRun]:
    return [r for r in TRAINING_MATRIX if r.gt_suffix == gt_suffix]


def runs_for_stage(stage: int) -> list[TrainingRun]:
    return [r for r in TRAINING_MATRIX if r.phase == stage]


def run_by_id(run_id: str) -> TrainingRun | None:
    all_runs = TRAINING_MATRIX + PHASE5_KFOLD_CANDIDATES
    for r in all_runs:
        if r.run_id == run_id:
            return r
    return None


def eval_summary_csv_path() -> Path:
    return EVAL_DIR / "V2_EVAL_SUMMARY.csv"
