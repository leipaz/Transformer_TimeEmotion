# Transformer_TimeEmotion

Pipeline for daily sensor data → HMM hidden states → transformer forecasting → downstream classifiers (emotion, PHQ9, …).

All generated artifacts share a run id **`stamp`** (e.g. `sim01`).

## Setup

```bash
bash scripts/setup_venv.sh
source .venv/bin/activate
bash scripts/check_gpu.sh   # optional; step 6 uses GPU if CUDA is available
```

Dependencies: `requirements.txt` (single `.venv` at repo root).

## Pipeline overview

Orchestrator: **`bash scripts/run_pipeline.sh`**

**Flow (high level):**

1. Standardize raw daily CSVs.
2. Split users by phase (`hmm` / `trans` / `class`).
3. Train a 7-state HMM on `hmm` users → impute missing days for `trans` and `class`.
4. Build sliding-window posterior sequences from imputed data.
5. Train a transformer (30 encoder + 20 decoder days) on `trans` posteriors.
6. On `class` posteriors: run the trained transformer → flatten last N days of features → train sklearn/XGBoost classifiers (`emotion`, `phq9`, …).

| Step | Name | Device | Output (examples) |
|------|------|--------|-------------------|
| 1 | Preprocess | CPU | `data/daily_sum/daily_summary_standardized_{stamp}.csv` |
| 2 | Split by user phase | CPU | `daily_train_{hmm,trans,class}_standardized_{stamp}.csv` |
| 3 | Train HMM | CPU | `HMM/models/hmm_7_states_{stamp}.p` |
| 4 | HMM imputation | CPU | `*_imp_normalizedprobs_log_fechasseguidas.csv` |
| 5 | Posterior sequences | CPU | `data/sequences_posteriors/posterior_log_dates_{N}prev_*_{stamp}_*.csv` |
| 6 | Train transformer (30+20) | **GPU** (if CUDA) | `Transformer_timeseries/models/transformer_30_20_hidden_{stamp}.pt` |
| 7 | Train classifiers | **CPU** | `classification/models/{clf}_{task}_{N}prev_{stamp}.pkl` |

**User phases** (`assignments.csv`: `id`, `phase`):

- `hmm` — HMM training
- `trans` — transformer (posterior window **50** days, config 30 encoder + 20 decoder)
- `class` — classification (posterior window **task-specific**, default **31** days)

Step 5 builds `trans` posteriors always; `class` posteriors only when step 7 runs (or when `--posterior-window-class` is set for step 5).

**Step 7 tasks:** `emotion` (valence classes from `emotions_valence_pred`), `phq9` (binary from `score_phq9` > 10). Classifiers: `xgb`, `rf`, `mlp`, `svc` (GridSearchCV).

## Quick start

```bash
bash scripts/run_pipeline.sh \
  --stamp sim01 \
  --raw daily_summary_pyectoJosu.csv \
  --assignments assignments_sim01.csv \
  --posterior-window-trans 50 \
  --posterior-window-class 31 \
  --steps 1,2,3,4,5,6,7 \
  --tasks emotion \
  --classifiers xgb
```

Run only what you need:

```bash
# HMM + imputation + posteriors
bash scripts/run_pipeline.sh --stamp sim01 --raw ... --assignments ... --steps 1,2,3,4,5

# Transformer only (after 1–5)
bash scripts/run_pipeline.sh --stamp sim01 --steps 6

# Classifiers only (after 1–6)
bash scripts/run_pipeline.sh --stamp sim01 --steps 7 \
  --posterior-window-class 31 --tasks emotion --classifiers xgb,rf
```

## Useful flags

| Flag | Purpose |
|------|---------|
| `--stamp` | Run id on all outputs |
| `--steps` | Comma-separated `1`–`7` or names (`preprocess`, `train_hmm`, `train_transformer`, `classifiers`, …) |
| `--posterior-window-trans` | Lookback days for transformer (default **50**) |
| `--posterior-window-class` | Lookback days for classification (default **31** when step 7 runs) |
| `--tasks` | Step 7: `emotion`, `phq9` (comma-separated) |
| `--classifiers` | Step 7: `xgb`, `rf`, `mlp`, `svc` |
| `--classification-n-prev-days` | Step 7: last N days of features (default **7**) |
| `--cuda-device` | Step 6: e.g. `2` or `0,1` (sets `CUDA_VISIBLE_DEVICES`) |
| `--log-training` | CSV / plots / TensorBoard under `logs/{stamp}/` |
| `--use-pretrained-hmm` | Step 3: skip training (smoke tests) |

Alias: `bash scripts/run_classification.sh` = `run_pipeline.sh --steps 7`.

## GPU and CPU (no manual switching)

You do **not** need to change GPU settings between steps. The pipeline handles devices automatically:

| Component | Device | Notes |
|-----------|--------|--------|
| HMM (step 3) | CPU | hmmlearn |
| Transformer training (step 6) | GPU if CUDA available | `--cuda-device N` or `USE_CUDA=0` for CPU |
| Transformer inference in step 7 | CPU | loads saved weights on CPU |
| XGBoost (step 7) | CPU always | trained in an isolated subprocess so it does not conflict with PyTorch CUDA after step 6 |
| RF / MLP / SVC (step 7) | CPU | `GridSearchCV` with `n_jobs=-1` |

Force transformer on CPU: `USE_CUDA=0 bash scripts/run_pipeline.sh ...`

XGBoost does **not** use the GPU in this project. Cross-validation for XGB is parallelized on CPU cores inside its subprocess (`n_jobs=-1` on `GridSearchCV`).

## Training logs

With `--log-training`:

- HMM: `logs/{stamp}/hmm/`
- Transformer: `logs/{stamp}/transformer/` (+ `tensorboard --logdir logs/{stamp}/transformer`)

Without it, transformer loss plot: `Transformer_timeseries/train_transformer/train_results/`.

## Layout

| Folder | Role |
|--------|------|
| `pipeline/` | Numbered steps 1–7 and shared config |
| `pre_processing/` | Standardization helpers |
| `HMM/` | HMM library and models |
| `Transformer_timeseries/` | Transformer model and training |
| `classification/` | Classifier scripts and utilities |
| `classification_eval/` | Evaluation notebooks/scripts |
| `scripts/` | `run_pipeline.sh`, `setup_venv.sh`, `check_gpu.sh` |
| `data/` | Local data (gitignored by default) |

## Data and Git

`data/`, `.venv/`, `logs/`, and large checkpoints are gitignored. Document or ship datasets separately for public clones.

Paths are resolved from the repo root via `setup_paths.py` (`TRANSFORMER_TIMEEMOTION_ROOT` optional).

## Legacy scripts

Older entry points under `classification/` and `Transformer_timeseries/train_transformer/` remain for reference. Prefer **`run_pipeline.sh`** with `--stamp` for new runs.
