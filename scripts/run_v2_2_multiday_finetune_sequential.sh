#!/usr/bin/env bash
# Sequential v2_2 **multi-day S1** fine-tune: 10m Light → 10m Heavy → 5m Light → 5m Heavy.
# Parents: v2_1_light_multiday_* / v2_1_heavy_multiday_*; lr & patience from v2_config (v2_2).
# Early stopping: val loss (--val-selection loss). Multiday inventory is implied by run_id
# (``_multiday_``) or use --s1-multiday explicitly below for clarity.
#
# Preflight: trains any missing v2_1_light_multiday or v2_1_heavy_multiday parent checkpoints
# before starting the v2_2 chain.
#
# nohup example:
#   nohup bash scripts/run_v2_2_multiday_finetune_sequential.sh >> models/v2_clean_retrain/checkpoints/v2_2_multiday_chain_nohup.log 2>&1 &
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

TRAIN_PY="${REPO_ROOT}/models/v2_clean_retrain/cloud/train_unet.py"
RUNNER=(conda run -n canopy-height python "${TRAIN_PY}")
CKPT_ROOT="${REPO_ROOT}/models/v2_clean_retrain/checkpoints"

ensure_parent() {
  local run_id="$1"
  local ckpt_name="$2"
  local path="${CKPT_ROOT}/${run_id}/${ckpt_name}"
  if [[ ! -f "${path}" ]]; then
    echo "Missing parent ${path} — training ${run_id} first."
    "${RUNNER[@]}" --run-id "${run_id}"
  fi
}

# v2_2 Light multiday fine-tunes need Light parents; Heavy need Heavy parents.
ensure_parent "v2_1_light_multiday_ae_s1_10m" "light_unet.pt"
ensure_parent "v2_1_light_multiday_ae_s1_5m" "light_unet.pt"
ensure_parent "v2_1_heavy_multiday_ae_s1_10m" "heavy_unet.pt"
ensure_parent "v2_1_heavy_multiday_ae_s1_5m" "heavy_unet.pt"

ORDER=(
  v2_2_light_multiday_ae_s1_10m
  v2_2_heavy_multiday_ae_s1_10m
  v2_2_light_multiday_ae_s1_5m
  v2_2_heavy_multiday_ae_s1_5m
)

echo "Repo: ${REPO_ROOT}"
echo "Runs: ${ORDER[*]}"
echo "Started: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"

for run_id in "${ORDER[@]}"; do
  echo "========== ${run_id} =========="
  "${RUNNER[@]}" --run-id "${run_id}" --val-selection loss
done

echo "All v2_2 multiday jobs finished OK: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
