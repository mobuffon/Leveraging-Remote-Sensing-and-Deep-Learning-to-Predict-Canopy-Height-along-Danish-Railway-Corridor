# Master thesis — codebase

This repository is the **codebase** for the MSc thesis:

**Scalable Vegetation Risk Screening for Railway Infrastructure**  
*Leveraging Remote Sensing and Deep Learning to Predict Canopy Height along Danish Railway Corridors*

| | |
|--|--|
| **Students** | Moritz Kremmer (175862), Jasper Schwietring (175857), Moritz von Buchwaldt (175877) |
| **Programme** | MSc Business Administration and Data Science |
| **Supervisor** | Prof. Raghava Rao Mukkamala |

It supports remote-sensing **modeling** (Sentinel-1/2, Alphaearth embeddings, CHM ground truth) and an **interactive Marimo app** for corridor-scale exploration and evaluation (`app.marimo.py`, `app/`). Large training data, checkpoints, and prediction stacks live **off-repo** in an AWS S3 Bucket.

The repository is structured as following:

| Area | Where |
|------|--------|
| Canopy height modeling | `models/` (e.g. `v2_clean_retrain/`), `src/`, root notebooks — canopy height prediction modeling |
| Canopy height inference | `predictions/` — inference of canopy height for risk modeling |
| Risk pipeline & app | `app/`, `app/thesis_data_exploration/`, `app/risk_eval/` — handles risk pipeline after canopy height prediction |
| Pipelines & one-offs | `scripts/`, `run_pipeline.sh`, `download_data.sh` |
| Data prep / downloads | `data_loading/` |
| Layout of large artefacts | `docs/THESIS_DATA_LAYOUT.md` |
| AWS credits template (for thesis zip) | `docs/AWS_CREDITS.template.md` |
| Lightweight tree copy | `scripts/copy_repo_lightweight_template.sh` |

## Environment

```bash
conda env create -f environment.yml   # env name: canopy-height
conda activate canopy-height
```

## Bulk data (AWS)
All large data artefacts (training data, checkpoints, prediction stacks) must be downloaded from AWS S3 before running any pipeline or app.

| Local path | S3 prefix |
|---|---|
| `data/` | `thesis_data/train_test_data/` |
| `predictions/data/gt_1km/` | `thesis_data/predictions_data/data/gt_1km/` |
| `predictions/data/s1_1km/` | `thesis_data/predictions_data/data/s1_1km/` |
| `predictions/data/s2_1km/` | `thesis_data/predictions_data/data/s2_1km/` |
| `predictions/data/ae_embeddings_10px/` | `thesis_data/predictions_data/data/ae_embeddings_10px/` |
| `predictions/gt_predicted/` | `thesis_data/predictions_data/gt_predicted/` |
| `predictions/masks/` | `thesis_data/predictions_data/masks/from_predictions_copy/` |
| `canopy-heightv2/v2_checkpoints/` | `thesis_data/models/v2_checkpoints/` |
| `canopy-heightv2/v2_masks/` | `thesis_data/predictions_data/masks/v2_masks/` |
| `app/data/` | `thesis_data/app_data/` |

`s3://canopy-height-dat/thesis_data/`


```bash
export AWS_PROFILE=your-profile   # optional
mkdir -p thesis_data
aws s3 sync s3://canopy-height-dat/thesis_data/ ./thesis_data/ --no-progress
```

Then add the corresponding data **next to each `data_placeholder.md`** in this repo (each file says which directory to populate). Subpaths on S3 vs local names are summarised in `docs/THESIS_DATA_LAYOUT.md`.

**Disclaimer:** Formal **AWS credits / acknowledgement** text is **not** committed here. Add `docs/AWS_CREDITS.md` only inside the **thesis submission zip** (copy from `docs/AWS_CREDITS.template.md`). That filename is in `.gitignore`.

## Marimo app

With `app/data/` (and any other inputs your branch expects) in place, run from the repo root, e.g. `marimo edit app.marimo.py` (see `environment.yml` for `marimo`).
