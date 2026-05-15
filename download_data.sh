#!/usr/bin/env bash
# download_data.sh — Download pre-processed corridor grids and model weights from S3.
#
# This gives you everything needed to launch the dashboard without re-running
# the full pipeline.
#
# Prerequisites:
#   - AWS CLI installed and configured (aws configure)
#   - Access to s3://canopy-height-dat
#
# Usage:
#   ./download_data.sh

set -euo pipefail

S3_BUCKET="s3://canopy-height-dat"

echo "VegRisk — downloading data from S3"
echo ""

# ── Corridor grid parquets (required for dashboard) ───────────────────────────
echo "▶ Corridor grids (dashboard data) …"
aws s3 sync \
    "$S3_BUCKET/data/corridor/" \
    "data/corridor/" \
    --exclude "*" \
    --include "corridor_grid_*.parquet" \
    --no-progress
echo "  ✓ Corridor grids saved to data/corridor/"

echo ""

# ── TreeSatAI model weights (required for species inference) ──────────────────
echo "▶ TreeSatAI model weights …"
mkdir -p data/models/treesat_s2
aws s3 sync \
    "$S3_BUCKET/models/treesat_s2/" \
    "data/models/treesat_s2/" \
    --no-progress
echo "  ✓ Model weights saved to data/models/treesat_s2/"

echo ""
echo "Done. Launch the dashboard:"
echo "  python -m marimo run app.marimo.py"
