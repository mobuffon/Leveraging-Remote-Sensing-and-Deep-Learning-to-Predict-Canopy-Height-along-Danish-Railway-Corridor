#!/usr/bin/env bash
# Sequential v2_2 fine-tune: 10m Light → 10m Heavy → 5m Light → 5m Heavy.
# Inherits weights from matching v2_1 checkpoints; lr=5e-4, patience=10; early stop on **val loss**
# (--val-selection loss), not val MAE.
#
# Runs on the machine that executes this script (needs GPU + data). Closing your laptop will
# kill the job unless the shell keeps running — use one of:
#   - Run on a remote GPU (Modal, EC2, etc.) with this repo + data.
#   - nohup:  nohup bash scripts/run_v2_2_finetune_sequential.sh > v2_2_nohup.log 2>&1 &
#   - tmux/screen: start a session, run this script inside it, detach.
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

TRAIN_PY="${REPO_ROOT}/models/v2_clean_retrain/cloud/train_unet.py"
RUNNER=(conda run -n canopy-height python "${TRAIN_PY}")
CKPT_ROOT="${REPO_ROOT}/models/v2_clean_retrain/checkpoints"

# v2_2_light_ae_s1_5m needs this parent; train it first if the .pt is absent.
LIGHT5_PARENT="${CKPT_ROOT}/v2_1_light_ae_s1_5m/light_unet.pt"
if [[ ! -f "${LIGHT5_PARENT}" ]]; then
  echo "Missing parent ${LIGHT5_PARENT} — training v2_1_light_ae_s1_5m first."
  "${RUNNER[@]}" --run-id v2_1_light_ae_s1_5m
fi

ORDER=(
  v2_2_light_ae_s1_10m
  v2_2_heavy_ae_s1_10m
  v2_2_light_ae_s1_5m
  v2_2_heavy_ae_s1_5m
)

echo "Repo: ${REPO_ROOT}"
echo "Runs: ${ORDER[*]}"
echo "Started: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"

for run_id in "${ORDER[@]}"; do
  echo "========== ${run_id} =========="
  "${RUNNER[@]}" --run-id "${run_id}" --val-selection loss
done

echo "All v2_2 jobs finished OK: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
