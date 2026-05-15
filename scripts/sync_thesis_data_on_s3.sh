#!/usr/bin/env bash
# Populate s3://canopy-height-dat/thesis_data/ by copying ONLY from existing keys
# on the same bucket (no laptop upload). Re-run safe: sync is incremental.
#
# Usage:
#   export AWS_PROFILE=...   # if needed
#   bash scripts/sync_thesis_data_on_s3.sh
#
# Prerequisites: aws cli v2, s3:GetObject + s3:PutObject + ListBucket on canopy-height-dat.

set -euo pipefail

BUCKET="${S3_BUCKET:-canopy-height-dat}"
SRC="s3://${BUCKET}"
DST="${SRC}/thesis_data"

echo "=== thesis_data on S3: ${DST}/ ==="
echo ""

echo ">>> app_data/README.md (placeholder)"
printf '%s\n' \
  "# thesis_data/app_data" \
  "" \
  "Partner-supplied corridor / Marimo inputs (logical \`app/data/\`)." \
  "Populate this prefix when artefacts are ready. No copy performed by this script." \
  | aws s3 cp - "${DST}/app_data/README.md" --no-progress

echo ">>> models/v2_checkpoints/  <=  canopy-heightv2/v2_checkpoints/"
aws s3 sync \
  "${SRC}/canopy-heightv2/v2_checkpoints/" \
  "${DST}/models/v2_checkpoints/" \
  --no-progress

echo ">>> train_test_data/  <=  data/  (exclude dino_2_5m/)"
aws s3 sync \
  "${SRC}/data/" \
  "${DST}/train_test_data/" \
  --exclude "dino_2_5m/*" \
  --no-progress

echo ">>> predictions_data/data/gt_1km/  <=  predictions_copy/data/gt_1km/"
aws s3 sync \
  "${SRC}/predictions_copy/data/gt_1km/" \
  "${DST}/predictions_data/data/gt_1km/" \
  --no-progress

echo ">>> predictions_data/data/s1_1km/"
aws s3 sync \
  "${SRC}/predictions_copy/data/s1_1km/" \
  "${DST}/predictions_data/data/s1_1km/" \
  --no-progress

echo ">>> predictions_data/data/s2_1km/"
aws s3 sync \
  "${SRC}/predictions_copy/data/s2_1km/" \
  "${DST}/predictions_data/data/s2_1km/" \
  --no-progress

echo ">>> predictions_data/data/ae_embeddings_10px/"
aws s3 sync \
  "${SRC}/predictions_copy/data/ae_embeddings_10px/" \
  "${DST}/predictions_data/data/ae_embeddings_10px/" \
  --no-progress

if aws s3 ls "${SRC}/predictions_copy/data/s1_multiday_1km/" >/dev/null 2>&1; then
  echo ">>> predictions_data/data/s1_multiday_1km/"
  aws s3 sync \
    "${SRC}/predictions_copy/data/s1_multiday_1km/" \
    "${DST}/predictions_data/data/s1_multiday_1km/" \
    --no-progress
else
  echo ">>> (skip) predictions_copy/data/s1_multiday_1km/ not on S3"
fi

echo ">>> predictions_data/gt_predicted/  <=  predictions_copy/gt_predicted/"
aws s3 sync \
  "${SRC}/predictions_copy/gt_predicted/" \
  "${DST}/predictions_data/gt_predicted/" \
  --no-progress

echo ">>> predictions_data/masks/from_predictions_copy/"
aws s3 sync \
  "${SRC}/predictions_copy/masks/" \
  "${DST}/predictions_data/masks/from_predictions_copy/" \
  --no-progress

echo ">>> predictions_data/masks/v2_masks/  <=  canopy-heightv2/v2_masks/"
aws s3 sync \
  "${SRC}/canopy-heightv2/v2_masks/" \
  "${DST}/predictions_data/masks/v2_masks/" \
  --no-progress

echo ""
echo "=== Done. List top-level thesis_data: ==="
aws s3 ls "${DST}/"
