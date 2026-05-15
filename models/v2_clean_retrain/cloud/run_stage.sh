#!/usr/bin/env bash
# run_stage.sh — Run all training jobs for a given stage
# Usage: bash run_stage.sh <stage_number> [--dry-run]
#
# Skips any run that already has a DONE file.
# Uploads all completed checkpoints to S3 after the stage finishes.
#
# Required env: S3_BUCKET (optional but recommended)
set -euo pipefail

STAGE="${1:-}"
DRY_RUN="${2:-}"

if [[ -z "$STAGE" ]]; then
    echo "Usage: bash run_stage.sh <0|1|2|3|4> [--dry-run]"
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CLOUD_DIR="$REPO_ROOT/models/v2_clean_retrain/cloud"
if command -v python >/dev/null 2>&1; then
    PYTHON="python"
else
    PYTHON="python3"
fi

S3_BUCKET="${S3_BUCKET:-}"
S3_ARG=""
if [[ -n "$S3_BUCKET" ]]; then
    S3_ARG="--s3-bucket $S3_BUCKET"
fi

echo "=== Stage $STAGE — $(date -u) ==="
echo "Repo: $REPO_ROOT"
[[ -n "$DRY_RUN" ]] && echo "(DRY RUN — no training will run)"

# ── Helper: run one training job ─────────────────────────────────────────────
run_unet() {
    local run_id="$1"
    shift
    local extra_args="$*"
    local done_file="$REPO_ROOT/models/v2_clean_retrain/checkpoints/$run_id/DONE"

    if [[ -f "$done_file" ]]; then
        echo "SKIP  $run_id (DONE file present)"
        return 0
    fi

    echo ""
    echo ">>> START $run_id  $(date -u)"
    [[ -n "$DRY_RUN" ]] && echo "(dry-run: would run: $PYTHON $CLOUD_DIR/train_unet.py --run-id $run_id $extra_args $S3_ARG)" && return 0

    $PYTHON "$CLOUD_DIR/train_unet.py" --run-id "$run_id" $extra_args $S3_ARG
    echo "<<< DONE  $run_id  $(date -u)"
}

run_swin() {
    local run_id="$1"
    shift
    local extra_args="$*"
    local done_file="$REPO_ROOT/models/v2_clean_retrain/checkpoints/$run_id/DONE"

    if [[ -f "$done_file" ]]; then
        echo "SKIP  $run_id (DONE file present)"
        return 0
    fi

    echo ""
    echo ">>> START $run_id  $(date -u)"
    local swin_xtra="${SWIN_EXTRA_ARGS:-}"
    local _swf="${SWIN_EXTRA_ARGS_FILE:-$CLOUD_DIR/swin_extra_args}"
    if [[ -f "$_swf" ]]; then
        swin_xtra="${swin_xtra} $(tr -d '\r' < "$_swf" | tr '\n' ' ')"
    fi
    [[ -n "$DRY_RUN" ]] && echo "(dry-run: would run: $PYTHON $CLOUD_DIR/train_swin.py --run-id $run_id $extra_args $swin_xtra $S3_ARG)" && return 0

    $PYTHON "$CLOUD_DIR/train_swin.py" --run-id "$run_id" $extra_args $swin_xtra $S3_ARG
    echo "<<< DONE  $run_id  $(date -u)"
}

# ── Stage definitions ─────────────────────────────────────────────────────────

case "$STAGE" in

0)
    echo "--- Stage 0: 10m building-mask ablation (Light ae_s1) — test_report.json compare ---"
    run_unet v2_light_ae_s1_10m
    run_unet v2_light_ae_s1_10m_nomask --no-mask
    ;;

1)
    echo "--- Stage 1: Light U-Net exploration (10m + 5m) ---"
    run_unet v2_light_ae_s1_10m
    run_unet v2_light_ae_only_10m
    run_unet v2_light_ae_s1_5m
    run_unet v2_light_ae_only_5m
    ;;

2)
    echo "--- Stage 2: Heavy U-Net + multiday comparison (10m + 5m) ---"
    run_unet v2_heavy_ae_s1_10m
    run_unet v2_heavy_ae_s1_5m
    run_unet v2_heavy_ae_s1_s2_5m
    run_unet v2_heavy_ae_only_10m
    run_unet v2_light_multiday_ae_s1_10m --s1-multiday
    ;;

3)
    echo "--- Stage 3: Architecture variants + 2.5m extension ---"
    # 2.5m extension with default config
    run_unet v2_heavy_ae_s1_2_5m
    # Architecture variants at 10m (fast feedback)
    run_unet v2_heavy_depth5_ae_s1_10m  --override-depth 5
    run_unet v2_heavy_wide48_ae_s1_10m  --override-base-filters 48
    run_unet v2_heavy_lr001_ae_s1_10m   --override-lr 0.001
    run_unet v2_heavy_dropout_ae_s1_10m --override-dropout 0.15
    # Optional: 2.5m with best S1+S2 variant if it won at 5m
    # Uncomment if ae_s1_s2 was competitive in stage 2:
    # run_unet v2_heavy_ae_s1_s2_2_5m
    ;;

4)
    echo "--- Stage 4: Swin encoder (S2-only + multimodal) ---"
    run_swin v2_swin_s2only_10m
    run_swin v2_swin_s2only_5m
    run_swin v2_swin_s2only_2_5m
    run_swin v2_swin_ae_s1_10m
    run_swin v2_swin_ae_s1_5m
    run_swin v2_swin_ae_s1_2_5m
    ;;

*)
    echo "ERROR: Unknown stage '$STAGE'. Use 0, 1, 2, 3, or 4."
    exit 1
    ;;

esac

echo ""
echo "=== Stage $STAGE complete — $(date -u) ==="

# ── Final S3 sync ──────────────────────────────────────────────────────────────
if [[ -n "$S3_BUCKET" && -z "$DRY_RUN" ]]; then
    echo "Syncing all checkpoints to S3 ..."
    bash "$REPO_ROOT/models/v2_clean_retrain/cloud/sync_checkpoints_to_s3.sh"
fi

# Print stage summary
CKPT_BASE="$REPO_ROOT/models/v2_clean_retrain/checkpoints"
if [[ -d "$CKPT_BASE" ]]; then
    echo ""
    echo "--- Completed runs (DONE files): ---"
    find "$CKPT_BASE" -name "DONE" -exec dirname {} \; | xargs -I{} basename {} | sort
fi
