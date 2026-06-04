# Transformer_TimeEmotion

Time-series and emotion modeling pipeline (HMM imputation, transformer, classification).

## Layout

| Folder | Role |
|--------|------|
| `classification/` | Classifier training and utilities |
| `classification_eval/` | Evaluation and interpretability |
| `data/` | Local datasets (not versioned by default; see below) |
| `HMM/` | HMM imputation and posterior generation |
| `metadata/` | Auxiliary metadata (e.g. user lists) |
| `pre_processing/` | Standardization and data preparation |
| `Transformer_timeseries/` | Transformer model and training |

## Pipeline

1. Create the virtualenv (gitignored `.venv/`) from the single `requirements.txt`:

   ```bash
   bash scripts/setup_venv.sh
   source .venv/bin/activate
   bash scripts/check_gpu.sh   # CUDA needs /dev/nvidia-uvm on the server
   ```

2. **Numbered pipeline** (pretrain HMM + trans/class posteriors), with a run **`stamp`** on model and outputs:

   ```bash
   # assignments.csv: columns id, phase  (phase = hmm | trans | class)
   bash scripts/run_pipeline.sh \
     --stamp myrun01 \
     --raw daily_summary_a.csv,daily_summary_b.csv \
     --assignments assignments.csv \
     --steps 1,2,3,4,5
   ```

   | Step | What |
   |------|------|
   | 1 | `pipeline/1_preprocess.py` — standardize → `daily_summary_standardized_{stamp}.csv` |
   | 2 | `pre_processing/data_split_phases_byid.py` — → `daily_train_{hmm,trans,class}_standardized_{stamp}.csv` |
   | 3 | `pipeline/3_train_hmm.py` — → `HMM/models/hmm_7_states_{stamp}.p` |
   | 4 | `pipeline/4_hmm_imputation.py` — trans/class → `*_imp_normalizedprobs_log_fechasseguidas.csv` |
   | 5 | `pipeline/5_generate_posteriors.py` — → `data/sequences_posteriors/posterior_log_dates_*` |

   After step 5, train the transformer on the **trans** posterior CSV; classification uses **class**.

   Single steps: `python pipeline/1_preprocess.py --stamp X --raw file.csv` or `--steps 4,5` after HMM exists.

3. `Transformer_timeseries/` — transformer (`scripts/run_train_gpu.sh` when CUDA works)
4. `classification/` / `classification_eval/` — evaluation

## Data and GitHub

The `data/` directory is large. For a public repository, keep it out of git (see `.gitignore`) and document how to obtain the files or use Git LFS.

## Paths

Data, model, and result paths are relative to the repository root via `setup_paths.py`:

- `module_path` — repository root (directory containing `setup_paths.py`)
- `setup_paths.project_path("data", ...)` — files under `data/`
- `TRANSFORMER_TIMEEMOTION_ROOT` — optional environment variable when the clone lives elsewhere
