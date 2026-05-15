#!/usr/bin/env bash
# sync_checkpoints_to_s3.sh — Push all completed v2 checkpoints to S3
# Safe to run at any time; uses --exact-timestamps (no re-upload of unchanged files)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CKPT_DIR="$REPO_ROOT/models/v2_clean_retrain/checkpoints"
S3_TARGET="s3://${S3_BUCKET}/canopy-heightv2/v2_checkpoints"

echo "=== Uploading v2 checkpoints to S3 ==="
echo "Source: $CKPT_DIR"
echo "Target: $S3_TARGET"

if [[ ! -d "$CKPT_DIR" ]]; then
    echo "Checkpoint directory does not exist yet: $CKPT_DIR"
    exit 0
fi

aws s3 sync "$CKPT_DIR" "$S3_TARGET" \
    --exact-timestamps \
    --no-progress

done_count=$(find "$CKPT_DIR" -name "DONE" | wc -l)
echo "Uploaded checkpoints. Completed runs: $done_count"
echo "=== Upload complete ==="
