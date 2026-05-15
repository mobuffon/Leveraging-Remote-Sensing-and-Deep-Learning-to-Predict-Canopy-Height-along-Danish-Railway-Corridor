#!/usr/bin/env bash
# =============================================================================
# Copy the whole repo tree, skipping large / bulky file types.
#
# Strategy
# --------
# 1. rsync copies everything under SRC (same layout in DST).
# 2. Always skip: common rasters, model weights, columnar/tabular dumps, archives.
# 3. rsync --max-size skips *any* file bigger than the threshold (see MAX_SIZE).
#
# Disk: a full copy including `.git/` needs many GB free. If the volume is nearly
# full, set INCLUDE_GIT=0 and/or point DST at an external drive (export DST=...).
#
# Edit MAX_SIZE, SRC, DST, and the --exclude list, then:
#   bash scripts/copy_repo_lightweight_template.sh
#
# Dry-run: set RSYNC_OPTS=(--dry-run) in this file (see below).
# =============================================================================
set -euo pipefail

SRC="${SRC:-/Users/mobuffon/code/thesis/canopy-heightv2}"
DST="${DST:-${SRC%/}_no_large_files}"

# Skip files larger than this (rsync suffix: k, m, g, t). Catches large CSV/JSON/GeoJSON,
# big .npy, etc. Small *.csv under the limit still copy.
MAX_SIZE="${MAX_SIZE:-5m}"

INCLUDE_GIT="${INCLUDE_GIT:-0}"
RSYNC_OPTS=() # e.g. RSYNC_OPTS=(--dry-run) to preview

EXTRA_EXCLUDES=()

mkdir -p "${DST}"

GIT_EXCLUDES=()
if [[ "${INCLUDE_GIT}" != "1" ]]; then
  GIT_EXCLUDES=( --exclude ".git/" )
fi

EXTRA_RSYNC=()
if ((${#EXTRA_EXCLUDES[@]} > 0)); then
  for _pat in "${EXTRA_EXCLUDES[@]}"; do
    EXTRA_RSYNC+=( --exclude "$_pat" )
  done
fi

# macOS system rsync often lacks --info=progress2; --progress is portable.
rsync -a "${RSYNC_OPTS[@]}" --progress --max-size="${MAX_SIZE}" \
  "${GIT_EXCLUDES[@]}" \
  "${EXTRA_RSYNC[@]}" \
  --exclude ".DS_Store" \
  --exclude ".cursor/" \
  --exclude ".venv/" \
  --exclude "venv/" \
  --exclude "env/" \
  --exclude ".env" \
  --exclude "__pycache__/" \
  --exclude "*.py[cod]" \
  --exclude ".ipynb_checkpoints/" \
  --exclude "**/__marimo__/" \
  --exclude "*.pt" \
  --exclude "*.pth" \
  --exclude "*.ckpt" \
  --exclude "*.safetensors" \
  --exclude "*.onnx" \
  --exclude "*.parquet" \
  --exclude "*.parq" \
  --exclude "*.geoparquet" \
  --exclude "*.feather" \
  --exclude "*.ipc" \
  --exclude "*.npz" \
  --exclude "*.tif" \
  --exclude "*.tiff" \
  --exclude "*.gtiff" \
  --exclude "*.vrt" \
  --exclude "*.img" \
  --exclude "*.png" \
  --exclude "*.jpg" \
  --exclude "*.jpeg" \
  --exclude "*.webp" \
  --exclude "*.gif" \
  --exclude "*.bmp" \
  --exclude "*.ico" \
  --exclude "*.zip" \
  --exclude "*.7z" \
  --exclude "*.tar" \
  --exclude "*.tar.gz" \
  --exclude "*.tgz" \
  --exclude "*.h5" \
  --exclude "*.hdf5" \
  --exclude "*.zarr" \
  --exclude "pipeline_run*.log" \
  --exclude "risk_eval_*.log" \
  "${SRC}/" "${DST}/"

echo "Done. Destination: ${DST}"
echo "Used --max-size=${MAX_SIZE} (raise/lower to keep or drop more non-extension files)."
if [[ "${INCLUDE_GIT}" == "1" ]]; then
  echo "Tip: cd \"${DST}\" && git status"
else
  echo "Copied without .git (INCLUDE_GIT=0). Clone from GitHub or re-run with INCLUDE_GIT=1 when you have free disk."
fi
