#!/usr/bin/env bash
# Pull checkpoint runs and small model trees from s3://canopy-height-dat into this repo.
# Uses `aws s3 sync` (only fetches missing / newer objects by default).
#
# Does NOT sync full training parquets (s2_1km, gt_1km, …) — those are huge; use
# download_data.sh for corridor + TreeSat, or sync specific prefixes yourself.
#
# Prerequisites: AWS CLI + credentials with read access to the bucket.
#
# Usage (from repo root):
#   ./scripts/pull_s3_runs_and_models.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
S3="s3://canopy-height-dat"

echo "Repo: $REPO_ROOT"
echo ""

echo "==> UNet + Swin runs → models/canopy_height_checkpoints/ (exclude treesat_s2)"
mkdir -p models/canopy_height_checkpoints
aws s3 sync "$S3/models/" models/canopy_height_checkpoints/ \
  --exclude "treesat_s2/*" \
  --no-progress

echo ""
echo "==> TreeSat weights → data/models/treesat_s2/"
mkdir -p data/models/treesat_s2
aws s3 sync "$S3/models/treesat_s2/" data/models/treesat_s2/ --no-progress

echo ""
echo "==> Extra models under data/models/ (lightcnn, dino, …) → data/models/"
mkdir -p data/models
aws s3 sync "$S3/data/models/" data/models/ --no-progress

echo ""
echo "==> High-canopy expert runs → models/high_canopy_expert_checkpoints/"
mkdir -p models/high_canopy_expert_checkpoints
aws s3 sync "$S3/data/high_canopy_expert/" models/high_canopy_expert_checkpoints/ --no-progress

echo ""
echo "Done."
