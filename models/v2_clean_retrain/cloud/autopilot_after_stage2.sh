#!/usr/bin/env bash
# Wait for an in-flight `run_stage.sh 2` to finish, then run the full pipeline via
# orchestrate.sh (default STAGES="0 1 2 3 4"). Per-run DONE files skip completed work.
#
# Usage (repo root, with S3_BUCKET set or workspace .env):
#   nohup bash models/v2_clean_retrain/cloud/autopilot_after_stage2.sh >> /workspace/v2_autopilot.log 2>&1 &
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CLOUD_DIR="$REPO_ROOT/models/v2_clean_retrain/cloud"
LOG="${V2_AUTOPILOT_LOG:-/workspace/v2_autopilot.log}"

cd "$REPO_ROOT"

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck source=/dev/null
  . "$REPO_ROOT/.env"
  set +a
fi

if [[ -z "${S3_BUCKET:-}" ]]; then
  echo "ERROR: S3_BUCKET is not set and $REPO_ROOT/.env not loaded. Aborting."
  exit 1
fi

exec 200>/tmp/v2_canopy_height_autopilot.lock
if ! flock -n 200; then
  echo "$(date -u) Autopilot lock busy — another instance is running. Exit."
  exit 0
fi

exec >>"$LOG" 2>&1

echo "================================================================"
echo "  V2 autopilot  start: $(date -u)"
echo "  Repo: $REPO_ROOT"
echo "================================================================"

# Match both `bash models/.../run_stage.sh 2` and `bash /abs/path/.../run_stage.sh 2`
# (do not use only $CLOUD_DIR — processes often show a relative path).
echo "$(date -u) Waiting for any in-flight: cloud/run_stage.sh 2 ..."
while pgrep -f "cloud/run_stage.sh 2" >/dev/null 2>&1; do
  echo "$(date -u) ... still waiting for stage 2 runner"
  sleep 120
done
echo "$(date -u) Stage 2 runner finished (or was not running)."

echo "$(date -u) Starting full orchestrate.sh (STAGES=${STAGES:-0 1 2 3 4}) ..."
bash "$CLOUD_DIR/orchestrate.sh"

echo "================================================================"
echo "  V2 autopilot  finish: $(date -u)"
echo "================================================================"
