#!/usr/bin/env bash
# sync_data_from_s3.sh — Pull all training data from S3 to local disk
# Idempotent: uses --exact-timestamps so only changed files are re-downloaded
#
# To upload v2 building masks (canonical NPZ only, not Overpass cache): see
#   models/v2_clean_retrain/cloud/sync_v2_masks_to_s3.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DATA_DIR="$REPO_ROOT/data"
MASK_DIR="$REPO_ROOT/models/v2_clean_retrain/masks"

S3_DATA="s3://${S3_BUCKET}/data"
S3_MASKS="s3://${S3_BUCKET}/canopy-heightv2/v2_masks"

echo "=== Syncing data from S3 ==="
echo "Data source:  $S3_DATA"
echo "Masks source: $S3_MASKS"
echo "Data target:  $DATA_DIR"
echo "Mask target:  $MASK_DIR"
echo ""

mkdir -p \
    "$DATA_DIR/s2_1km" \
    "$DATA_DIR/s1_1km" \
    "$DATA_DIR/s1_multiday_1km" \
    "$DATA_DIR/gt_1km" \
    "$DATA_DIR/s2_mosaic" \
    "$DATA_DIR/s1_mosaic" \
    "$DATA_DIR/gt_mosaic" \
    "$DATA_DIR/ae_embeddings_10px" \
    "$MASK_DIR"

sync_dir() {
    local src="$1"
    local dst="$2"
    local label="$3"
    echo "Syncing $label ..."
    aws s3 sync "$src" "$dst" \
        --exact-timestamps \
        --no-progress \
        --exclude "*.tmp"
    local n
    n=$(find "$dst" -type f | wc -l)
    echo "  Done: $n files in $dst"
}

sync_dir "$S3_DATA/s2_1km"              "$DATA_DIR/s2_1km"              "S2 1km tiles"
sync_dir "$S3_DATA/s1_1km"              "$DATA_DIR/s1_1km"              "S1 single-day 1km tiles"
sync_dir "$S3_DATA/gt_1km"              "$DATA_DIR/gt_1km"              "GT 1km tiles (all resolutions)"
sync_dir "$S3_DATA/ae_embeddings_10px"  "$DATA_DIR/ae_embeddings_10px"  "AlphaEarth embeddings"

# Multi-day S1 only if data exists
if aws s3 ls "$S3_DATA/s1_multiday_1km/" > /dev/null 2>&1; then
    sync_dir "$S3_DATA/s1_multiday_1km" "$DATA_DIR/s1_multiday_1km" "S1 multi-day 1km tiles"
else
    echo "Skipping s1_multiday_1km (not found in S3 — stage 2 multiday run will not work)"
fi

# Mosaic data only if exists (needed for Swin stage 4)
if aws s3 ls "$S3_DATA/s2_mosaic/" > /dev/null 2>&1; then
    sync_dir "$S3_DATA/s2_mosaic" "$DATA_DIR/s2_mosaic" "S2 mosaic tiles (Swin)"
    sync_dir "$S3_DATA/s1_mosaic" "$DATA_DIR/s1_mosaic" "S1 mosaic tiles (Swin)"
    sync_dir "$S3_DATA/gt_mosaic" "$DATA_DIR/gt_mosaic" "GT mosaic tiles (Swin)"
else
    echo "Skipping mosaic data (not found in S3 — Swin stage 4 will not work)"
fi

# Building masks
echo "Syncing v2 building masks ..."
aws s3 sync "$S3_MASKS/" "$MASK_DIR/" --exact-timestamps --no-progress
for f in v2_building_mask_10m.npz v2_building_mask_5m.npz v2_building_mask_2_5m.npz; do
    if [[ ! -f "$MASK_DIR/$f" ]]; then
        echo "  WARNING: $f not found in S3. Build it with build_training_masks.py first."
    else
        echo "  OK: $MASK_DIR/$f"
    fi
done

echo ""
echo "=== Data sync complete ==="
