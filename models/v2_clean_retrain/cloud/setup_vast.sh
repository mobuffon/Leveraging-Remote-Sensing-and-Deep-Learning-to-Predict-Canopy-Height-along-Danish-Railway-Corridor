#!/usr/bin/env bash
# setup_vast.sh — One-time setup on a fresh Vast.ai PyTorch instance
# Run from repo root: bash models/v2_clean_retrain/cloud/setup_vast.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CLOUD_DIR="$REPO_ROOT/models/v2_clean_retrain/cloud"
if command -v python >/dev/null 2>&1; then
    PYTHON="python"
else
    PYTHON="python3"
fi

echo "=== Canopy Height V2 — Vast.ai Setup ==="
echo "Repo root: $REPO_ROOT"
echo "Timestamp: $(date -u)"

# ── 1. Verify required env vars ─────────────────────────────────────────────
if [[ -z "${S3_BUCKET:-}" ]]; then
    echo "ERROR: Environment variable S3_BUCKET is not set."
    echo "  export S3_BUCKET=your-bucket-name"
    exit 1
fi
# AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY are optional if ~/.aws/credentials is configured
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-eu-west-1}"

# ── 2. Install Python dependencies ──────────────────────────────────────────
echo ""
echo "--- Step 1/4: Installing Python packages ---"
pip install --quiet \
    awscli \
    boto3 \
    pyarrow \
    pandas \
    scikit-learn \
    matplotlib \
    tqdm \
    shapely \
    pyproj \
    satlaspretrain-models --no-deps

echo "Python packages installed."
$PYTHON -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

# ── 3. Verify AWS access ─────────────────────────────────────────────────────
echo ""
echo "--- Step 2/4: Verifying AWS access ---"
aws s3 ls "s3://${S3_BUCKET}/data/" > /dev/null 2>&1 || {
    echo "ERROR: Cannot access s3://${S3_BUCKET}/data/"
    echo "Check your AWS credentials and bucket name."
    exit 1
}
echo "AWS access OK."

# ── 4. Sync data from S3 ─────────────────────────────────────────────────────
echo ""
echo "--- Step 3/4: Syncing training data from S3 ---"
bash "$CLOUD_DIR/sync_data_from_s3.sh"

# ── 5. Sanity check ──────────────────────────────────────────────────────────
echo ""
echo "--- Step 4/4: Sanity check ---"
$PYTHON - <<'PYEOF'
import sys
from pathlib import Path

import os
repo = Path(os.environ.get("REPO_ROOT", Path.cwd()))
sys.path.insert(0, str(repo / "models"))

from canopy_height_modal_compare.data_pipeline import build_all_tiles
from v2_clean_retrain.v2_config import S2_DIR, S1_DIR, GT_DIR, AE_DIR, MASK_DIR

checks = [
    ("S2 data", S2_DIR),
    ("S1 data", S1_DIR),
    ("GT data", GT_DIR),
    ("AE embeddings", AE_DIR),
    ("Building masks", MASK_DIR),
]
all_ok = True
for name, path in checks:
    count = len(list(path.glob("*"))) if path.exists() else 0
    status = "OK" if count > 0 else "MISSING"
    if count == 0:
        all_ok = False
    print(f"  {status:8s} {name}: {path} ({count} files)")

mask_files = [
    MASK_DIR / "v2_building_mask_10m.npz",
    MASK_DIR / "v2_building_mask_5m.npz",
    MASK_DIR / "v2_building_mask_2_5m.npz",
]
for m in mask_files:
    if not m.exists():
        print(f"  MISSING  Mask: {m}")
        all_ok = False
    else:
        print(f"  OK       Mask: {m.name}")

if not all_ok:
    print("\nERROR: Some data is missing. Check S3 sync.")
    sys.exit(1)

print("\nAll data present. Setup complete.")
PYEOF

echo ""
echo "=== Setup complete. Ready to run training. ==="
echo "Next step: bash models/v2_clean_retrain/cloud/run_stage.sh 1"
