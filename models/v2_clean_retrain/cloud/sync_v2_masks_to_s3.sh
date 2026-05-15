#!/usr/bin/env bash
# sync_v2_masks_to_s3.sh — Push canonical v2 building masks to S3 (not OSM / build caches)
#
# Uploads only: v2_building_mask_*.npz, rebuild_summary_*.json (if present), MASK_PIXEL_FRACTIONS.md
# Does not upload: osm_block_cache/, build_*/, building_wkb_by_block/
#
# Usage:
#   export S3_BUCKET=your-bucket
#   aws sso login   # or ensure credentials
#   bash models/v2_clean_retrain/cloud/sync_v2_masks_to_s3.sh
#
# Download on another host (see also sync_data_from_s3.sh):
#   aws s3 sync s3://${S3_BUCKET}/canopy-heightv2/v2_masks/ models/v2_clean_retrain/masks/ --exact-timestamps
set -euo pipefail

if [[ -z "${S3_BUCKET:-}" ]]; then
    echo "ERROR: S3_BUCKET is not set.  export S3_BUCKET=your-bucket"
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
MASK_DIR="$REPO_ROOT/models/v2_clean_retrain/masks"
S3_TARGET="s3://${S3_BUCKET}/canopy-heightv2/v2_masks"

echo "=== Uploading v2 masks (NPZ + small metadata; skipping caches) ==="
echo "Source:  $MASK_DIR"
echo "Target:  $S3_TARGET"
echo ""

if [[ ! -d "$MASK_DIR" ]]; then
    echo "ERROR: Mask directory not found: $MASK_DIR"
    exit 1
fi

# Ensure prefix exists
aws s3api head-bucket --bucket "$S3_BUCKET" 2>/dev/null || {
    echo "WARNING: could not head bucket $S3_BUCKET (check credentials/region). Continuing..."
}

n=0
shopt -s nullglob
for f in "$MASK_DIR"/v2_building_mask_*.npz; do
    base=$(basename "$f")
    echo "  -> $base"
    aws s3 cp "$f" "$S3_TARGET/$base" --no-progress
    n=$((n + 1))
done
if [[ $n -eq 0 ]]; then
    echo "ERROR: no v2_building_mask_*.npz in $MASK_DIR"
    exit 1
fi

for f in "$MASK_DIR"/rebuild_summary_*.json; do
    base=$(basename "$f")
    echo "  -> $base"
    aws s3 cp "$f" "$S3_TARGET/$base" --no-progress
done

if [[ -f "$MASK_DIR/MASK_PIXEL_FRACTIONS.md" ]]; then
    echo "  -> MASK_PIXEL_FRACTIONS.md"
    aws s3 cp "$MASK_DIR/MASK_PIXEL_FRACTIONS.md" "$S3_TARGET/MASK_PIXEL_FRACTIONS.md" --no-progress
fi

echo ""
echo "=== S3 object list (v2 mask prefix) ==="
aws s3 ls "$S3_TARGET/" | head -20
echo "=== v2 mask upload complete ($n npz file(s)) ==="
