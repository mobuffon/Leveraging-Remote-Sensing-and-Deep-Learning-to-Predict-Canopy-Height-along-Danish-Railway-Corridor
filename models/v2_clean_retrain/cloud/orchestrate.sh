#!/usr/bin/env bash
# orchestrate.sh — Full autonomous pipeline: setup → stage 1 → 2 → 3 → 4 → S3
#
# Usage:
#   bash models/v2_clean_retrain/cloud/orchestrate.sh
#   bash models/v2_clean_retrain/cloud/orchestrate.sh 2>&1 | tee /workspace/orchestrate.log
#
# Safe to interrupt and re-run: already-completed runs are skipped via DONE files.
# Set STAGES env var to run a subset: STAGES="1 2" bash orchestrate.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CLOUD_DIR="$REPO_ROOT/models/v2_clean_retrain/cloud"
if command -v python >/dev/null 2>&1; then
    PYTHON="python"
else
    PYTHON="python3"
fi

START_TIME=$(date -u)
echo "================================================================"
echo "  Canopy Height V2 — Full Training Pipeline"
echo "  Start: $START_TIME"
echo "  Repo:  $REPO_ROOT"
echo "================================================================"

# ── Validate environment ──────────────────────────────────────────────────────
if [[ -z "${S3_BUCKET:-}" ]]; then
    echo "ERROR: S3_BUCKET is not set. Aborting."
    exit 1
fi
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-eu-west-1}"
echo "AWS region: $AWS_DEFAULT_REGION"
echo "S3 bucket:  $S3_BUCKET"
echo ""

# ── Step 0: Setup (idempotent) ────────────────────────────────────────────────
SETUP_DONE="$REPO_ROOT/models/v2_clean_retrain/.setup_done"
if [[ ! -f "$SETUP_DONE" ]]; then
    echo "=== Step 0: Setup ==="
    bash "$CLOUD_DIR/setup_vast.sh"
    touch "$SETUP_DONE"
    echo "Setup complete."
else
    echo "=== Step 0: Setup already done — skipping ==="
fi
echo ""

# ── Stages to run ─────────────────────────────────────────────────────────────
# Stage 0 = 10m with vs without building mask (see test_report.json). Then 1–4.
STAGES="${STAGES:-0 1 2 3 4}"

for STAGE in $STAGES; do
    echo "================================================================"
    echo "  STAGE $STAGE — $(date -u)"
    echo "================================================================"
    bash "$CLOUD_DIR/run_stage.sh" "$STAGE"
    echo ""

    # Upload after each stage so partial results are safe even if later stages fail
    if [[ -n "$S3_BUCKET" ]]; then
        echo "--- Syncing stage $STAGE checkpoints to S3 ---"
        bash "$CLOUD_DIR/sync_checkpoints_to_s3.sh"
    fi
    echo ""
done

# ── Final summary ─────────────────────────────────────────────────────────────
echo "================================================================"
echo "  ALL STAGES COMPLETE"
echo "  Start:  $START_TIME"
echo "  Finish: $(date -u)"
echo "================================================================"
echo ""

CKPT_BASE="$REPO_ROOT/models/v2_clean_retrain/checkpoints"
if [[ -d "$CKPT_BASE" ]]; then
    echo "Completed runs:"
    find "$CKPT_BASE" -name "summary.json" | sort | while read -r f; do
        run=$(basename "$(dirname "$f")")
        mae=$($PYTHON -c "import json; d=json.load(open('$f')); print(f\"{d['test_mae_ge1_5m']:.3f}\")" 2>/dev/null || echo "?")
        echo "  $run  MAE(≥1.5m)=$mae"
    done
fi

echo ""
echo "Download results:"
echo "  aws s3 sync s3://${S3_BUCKET}/canopy-heightv2/v2_checkpoints/ ./v2_checkpoints/"
