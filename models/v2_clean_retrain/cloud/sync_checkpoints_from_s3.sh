#!/usr/bin/env bash
# sync_checkpoints_from_s3.sh — Pull v2 checkpoints from S3 (reverse of sync_checkpoints_to_s3.sh)
#
# Uses the same prefix as training uploads:
#   s3://${S3_BUCKET}/canopy-heightv2/v2_checkpoints/<run_id>/...
#
# Usage (repo root or anywhere):
#   export S3_BUCKET=your-bucket
#   bash models/v2_clean_retrain/cloud/sync_checkpoints_from_s3.sh
#
# Optional: only pull *.pt files (smaller) when logs/json already exist locally:
#   bash models/v2_clean_retrain/cloud/sync_checkpoints_from_s3.sh --weights-only
#
# Reads S3_BUCKET from $REPO_ROOT/.env if unset (parses KEY=value only; does not source
# the file). Configure AWS via profile, env, or `aws configure`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CKPT_DIR="$REPO_ROOT/models/v2_clean_retrain/checkpoints"

WEIGHTS_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --weights-only|-w) WEIGHTS_ONLY=1 ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

cd "$REPO_ROOT"

# Do not `source` the whole .env here — it may contain non-shell lines. Only lift S3_BUCKET.
if [[ -z "${S3_BUCKET:-}" && -f "$REPO_ROOT/.env" ]]; then
  _bucket="$(
    ENV_PATH="$REPO_ROOT/.env" python3 <<'PY'
import os, pathlib, re

path = pathlib.Path(os.environ["ENV_PATH"])
if not path.is_file():
    raise SystemExit(0)
for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    m = re.match(r"^(?:export\s+)?S3_BUCKET\s*=\s*(.*)$", line)
    if not m:
        continue
    v = m.group(1).strip()
    if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
        v = v[1:-1]
    print(v)
    break
PY
  )" || true
  if [[ -n "${_bucket:-}" ]]; then
    export S3_BUCKET="$_bucket"
  fi
fi

if [[ -z "${S3_BUCKET:-}" ]]; then
  echo "ERROR: S3_BUCKET is not set. Export it or add it to $REPO_ROOT/.env"
  exit 1
fi

S3_SOURCE="s3://${S3_BUCKET}/canopy-heightv2/v2_checkpoints"

echo "=== Downloading v2 checkpoints from S3 ==="
echo "Source: $S3_SOURCE"
echo "Target: $CKPT_DIR"
if [[ "$WEIGHTS_ONLY" -eq 1 ]]; then
  echo "Mode:   weights only (*.pt)"
else
  echo "Mode:   full tree (same as upload)"
fi
echo ""

mkdir -p "$CKPT_DIR"

sync_args=(
  "$S3_SOURCE"
  "$CKPT_DIR"
  --exact-timestamps
  --no-progress
)

if [[ "$WEIGHTS_ONLY" -eq 1 ]]; then
  sync_args+=(--exclude "*" --include "*.pt")
fi

aws s3 sync "${sync_args[@]}"

pt_count=$(find "$CKPT_DIR" -name "*.pt" -type f | wc -l | tr -d " ")
echo ""
echo "=== Download complete ==="
echo "Total *.pt files under checkpoints: $pt_count"
