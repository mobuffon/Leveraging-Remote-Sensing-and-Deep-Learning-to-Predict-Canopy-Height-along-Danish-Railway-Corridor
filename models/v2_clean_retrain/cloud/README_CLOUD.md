# Cloud execution — Vast.ai + S3

## Always back up to S3 (required for safety)

**Set `S3_BUCKET` in the environment** before training. If it is set:

1. **After every successful run**, `train_unet.py` / `train_swin.py` run `aws s3 sync` of that run’s folder to:
  `s3://$S3_BUCKET/canopy-heightv2/v2_checkpoints/<run_id>/`
2. **After every stage** (`run_stage.sh`) and **after each stage in** `orchestrate.sh`, the full checkpoint tree is synced again via `sync_checkpoints_to_s3.sh` (catches any edge case, idempotent).
3. If a run prints `WARNING: S3 upload failed`, the run is still on local disk; **re-run**:
  `bash models/v2_clean_retrain/cloud/sync_checkpoints_to_s3.sh`

**Manual runs only:** call training with `--s3-bucket "$S3_BUCKET"` or ensure `S3_BUCKET` is exported (scripts pass it for you). Never rely on the instance disk as the only copy.

**What is not auto-uploaded:** raw input under repo `data/` (that lives in `s3://$S3_BUCKET/data/` already). This pipeline uploads **v2 training outputs** under `v2_checkpoints/`.

**`checkpoints/AGENT_PROGRESS.md`** is not created by the training scripts — append a row after each stage, failure, or manual change; it syncs with `sync_checkpoints_to_s3.sh`.

**After a stage completes (U‑Net runs):** run aligned metrics for gate decisions:

`python models/v2_clean_retrain/eval_v2_stage_metrics.py --phase 1`  
→ writes `models/v2_clean_retrain/eval_artifacts/V2_PHASE_METRICS.csv`. See `PHASE_DECISIONS_TEMPLATE.md`.

---

## Progress, resume, and handoff

**Resume without guesswork (built in):** each finished run has `checkpoints/<run_id>/DONE`. Re-run `run_stage.sh N` or `orchestrate.sh` — completed runs are skipped.

**For humans + next agent, maintain:**


| Artifact                            | What it’s for                                                                                                      |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `NEXT_SESSION.md` (repo `models/v2_clean_retrain/`) | **Handoff:** copy-paste agent prompt, restore checklist, resume commands after a machine swap or overnight stop.   |
| `checkpoints/AGENT_PROGRESS.md`     | Append-only: stage start/end, failures, **any repo or env change** (so you can diff mentally if something breaks). |
| `TRAINING_TREE.md` (Decision log)   | Optional but thesis-useful: which variant won per gate after you review metrics.                                   |
| `orchestrate.log` (if you `tee` it) | Full stdout from the last full pipeline.                                                                           |
| Per run                             | `train.log`, `summary.json` — already under each `run_id/`.                                                        |


After editing `AGENT_PROGRESS.md`, **sync once** (or it goes up with the next full `run_stage` / `orchestrate` S3 pass):

`bash models/v2_clean_retrain/cloud/sync_checkpoints_to_s3.sh`

---

## Prerequisites

- PyTorch 2.x + CUDA image
- `export S3_BUCKET=...` `export AWS_ACCESS_KEY_ID=...` `export AWS_SECRET_ACCESS_KEY=...` `export AWS_DEFAULT_REGION=...` (match bucket region)
- Repo cloned, cwd at repo root

## One-time setup

```bash
bash models/v2_clean_retrain/cloud/setup_vast.sh
```

## Run stages (skips runs that already have `checkpoints/<run_id>/DONE`)

```bash
bash models/v2_clean_retrain/cloud/run_stage.sh 1
bash models/v2_clean_retrain/cloud/run_stage.sh 2
# …
```

## Full pipeline

```bash
bash models/v2_clean_retrain/cloud/orchestrate.sh 2>&1 | tee /workspace/orchestrate.log
```

## S3 layout

- **Input data (read):** `s3://$S3_BUCKET/data/...`
- **Masks (read):** `s3://$S3_BUCKET/canopy-heightv2/v2_masks/`
- **Checkpoints (write):** `s3://$S3_BUCKET/canopy-heightv2/v2_checkpoints/`

## Per-run layout on disk and in S3

`models/v2_clean_retrain/checkpoints/<run_id>/` — weights, `CONFIG.md`, `training_history.csv`, `learning_curves.png`, `summary.json`, `DONE`, `train.log`.

## Troubleshooting

- **S3 errors:** check credentials, region, and `S3_BUCKET`.
- **OOM:** e.g. `--override-batch-size 4` on the Python entrypoints.
- Re-sync anytime: `bash models/v2_clean_retrain/cloud/sync_checkpoints_to_s3.sh`

