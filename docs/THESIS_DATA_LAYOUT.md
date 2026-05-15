# Thesis data layout (`thesis_data/`)

This document defines the **target directory tree** for large artefacts. The same layout is populated on **`s3://canopy-height-dat/thesis_data/`** (server-side copies only; no laptop upload required for the bulk of ML data).

**Re-run / refresh:** `bash scripts/sync_thesis_data_on_s3.sh` (same bucket; incremental `aws s3 sync`).

Code may still expect legacy paths (`data/`, `predictions/`, `app/data/`); wire those with symlinks or environment variables when you adopt this layout.

---

## Live on AWS (canonical)

| Prefix | Contents |
|--------|----------|
| `s3://canopy-height-dat/thesis_data/models/v2_checkpoints/` | Full copy of `canopy-heightv2/v2_checkpoints/` |
| `s3://canopy-height-dat/thesis_data/train_test_data/` | Copy of `data/` **excluding** top-level `dino_2_5m/*` |
| `s3://canopy-height-dat/thesis_data/predictions_data/data/` | Only `gt_1km/`, `s1_1km/`, `s2_1km/`, `ae_embeddings_10px/` from `predictions_copy/data/` (`s1_multiday_1km/` skipped if absent on S3) |
| `s3://canopy-height-dat/thesis_data/predictions_data/gt_predicted/` | Full copy of `predictions_copy/gt_predicted/` |
| `s3://canopy-height-dat/thesis_data/predictions_data/masks/from_predictions_copy/` | `predictions_copy/masks/` |
| `s3://canopy-height-dat/thesis_data/predictions_data/masks/v2_masks/` | `canopy-heightv2/v2_masks/` |
| `s3://canopy-height-dat/thesis_data/app_data/README.md` | Placeholder until partner fills `app_data/` |

Approximate totals after first full sync: **~10k objects**, **~32 GiB** under `thesis_data/` (varies as sources grow).

**Note:** `train_test_data/` may still contain paths such as `train_test_data/models/dino_ae_fusion_2_5m/` copied from `data/models/`; that is **not** the excluded `data/dino_2_5m/` raster tree. To also exclude small fusion checkpoints, extend `scripts/sync_thesis_data_on_s3.sh`.

---

## Directory tree

```text
thesis_data/
├── models/                      # weights & large model artefacts
├── train_test_data/             # ML train/test stack (repo-root `data/` equivalent)
├── predictions_data/            # inference stack (“predictions” world)
│   ├── data/
│   ├── gt_predicted/
│   └── masks/
└── app_data/                    # corridor / Marimo (`app/data/` equivalent) — partner, later
```

---

## Fill rules by subtree

### `thesis_data/models/`

- **On S3:** full server-side copy from `s3://canopy-height-dat/canopy-heightv2/v2_checkpoints/` → `thesis_data/models/v2_checkpoints/`.
- **Optional laptop merge:** if you later add checkpoints only on disk, `aws s3 sync` from laptop to `thesis_data/models/v2_checkpoints/` with your preferred overwrite policy.

### `thesis_data/train_test_data/`

- **On S3:** `aws s3 sync` from `s3://canopy-height-dat/data/` → `thesis_data/train_test_data/` with **`--exclude "dino_2_5m/*"`** (drops the large `data/dino_2_5m/` raster NPZs only).

### `thesis_data/predictions_data/data/`

- **On S3:** selective server-side sync from `predictions_copy/data/` for **`gt_1km/`**, **`s1_1km/`**, **`s2_1km/`**, **`ae_embeddings_10px/`** only (no `raw/`, no `*_mosaic/`, no `*_patches/`). **`s1_multiday_1km/`** is synced if that prefix exists on the bucket.

### `thesis_data/predictions_data/gt_predicted/`

- **On S3:** full copy from `predictions_copy/gt_predicted/` (includes parquets, viz trees, and `_archive_train_test_mirror/` if present). To save space later, delete or re-sync with `--exclude` patterns for `_viz_gt_pred_errors/**`.

### `thesis_data/predictions_data/masks/`

- **On S3:** `from_predictions_copy/` ← `predictions_copy/masks/`; `v2_masks/` ← `canopy-heightv2/v2_masks/` (canonical NPZs + small sidecars).

### `thesis_data/app_data/`

- **Later** — supplied by your thesis partner: corridor outputs, wind, soil, OSM, gap fills, etc. Logical equivalent of **`app/data/`** in the running project.

---

## Policy summary

| Subtree | On S3 (`thesis_data/…`) | Rule |
|---------|-------------------------|------|
| `models/v2_checkpoints/` | Copy from `canopy-heightv2/v2_checkpoints/` | Optional laptop merge later |
| `train_test_data/` | Copy from `data/` | **Exclude** `dino_2_5m/*` |
| `predictions_data/data/` | Subtrees from `predictions_copy/data/` | **Only** `gt_1km`, `s1_1km`, `s2_1km`, `ae_embeddings_10px` |
| `predictions_data/gt_predicted/` | Copy from `predictions_copy/gt_predicted/` | Full tree |
| `predictions_data/masks/` | `predictions_copy/masks` + `canopy-heightv2/v2_masks` | Two subfolders |
| `app_data/` | README placeholder | Partner fills later |

---

## Example sync commands (adjust paths and bucket)

```bash
export THESIS_DATA_ROOT="/path/to/thesis_data"
export S3="s3://canopy-height-dat"

# train_test_data: from AWS, exclude dino_2_5m
mkdir -p "${THESIS_DATA_ROOT}/train_test_data"
aws s3 sync "${S3}/data/" "${THESIS_DATA_ROOT}/train_test_data/" \
  --exclude "dino_2_5m/*" --no-progress

# models: from AWS v2 checkpoints (then merge laptop gaps manually)
mkdir -p "${THESIS_DATA_ROOT}/models"
aws s3 sync "${S3}/canopy-heightv2/v2_checkpoints/" "${THESIS_DATA_ROOT}/models/v2_checkpoints/" --no-progress

# predictions_data/* : rsync or cp from laptop per rules above (no single AWS prefix)
```

---

## Related inventory

Corridor pipeline file dependencies are described separately (see `app/PIPELINE_FILES_INVENTORY_260514.md` in this repo until renamed/moved).
