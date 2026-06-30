#!/usr/bin/env bash
# Submit pipeline in two chained SLURM jobs:
#   1) CPU  steps 1–5  (batch)
#   2) GPU  steps 6–8  (gpu-batch, starts after 1–5 succeeds)
#
# Usage:
#   cd /lustre/uc3m/gts_c3_cluster_1-12/lpaz/Transformer_TimeEmotion
#   bash scripts/submit_pipeline.sh
#
# Override defaults:
#   STAMP=vq_vaee_trans RAW=daily_summary_eb2prod_may26.csv bash scripts/submit_pipeline.sh
#   STEPS_GPU=6 bash scripts/submit_pipeline.sh          # only transformer on GPU
#   STEPS_GPU=6,7,8 bash scripts/submit_pipeline.sh      # default GPU block
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

# --- edit these if needed ---
export STAMP="${STAMP:-vq_vaee_trans}"
export RAW="${RAW:-daily_summary_eb2prod_may26.csv}"
export MODELS_DIR="${MODELS_DIR:-models/${STAMP}}"
export VENV_DIR="${VENV_DIR:-/lustre/uc3m/gts_c3_cluster_1-12/lpaz/venvs/transformer_timeemotion}"
export POSTERIOR_WINDOW_TRANS="${POSTERIOR_WINDOW_TRANS:-50}"
export POSTERIOR_WINDOW_CLASS="${POSTERIOR_WINDOW_CLASS:-31}"
export TASKS="${TASKS:-emotion}"
export CLASSIFIERS="${CLASSIFIERS:-xgb}"
export TRANSFORMER_EPOCHS="${TRANSFORMER_EPOCHS:-50}"
export LOG_TRAINING="${LOG_TRAINING:-1}"

if [[ ! -f "data/daily_sum/${RAW}" ]]; then
  echo "ERROR: missing data/daily_sum/${RAW}" >&2
  exit 1
fi
if [[ ! -f "data/daily_sum/user_splits.csv" ]]; then
  echo "ERROR: missing data/daily_sum/user_splits.csv" >&2
  exit 1
fi
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "ERROR: venv not found at ${VENV_DIR}" >&2
  exit 1
fi

echo "=== Submit chained pipeline ==="
echo "STAMP=$STAMP"
echo "RAW=$RAW"
echo "MODELS_DIR=$MODELS_DIR"
echo ""

JOB_CPU="$(sbatch --parsable scripts/slurm_steps_1_5.slurm)"
echo "CPU job (steps 1–5): $JOB_CPU"

JOB_GPU="$(sbatch --parsable --dependency="afterok:${JOB_CPU}" scripts/slurm_steps_6_8.slurm)"
echo "GPU job (steps 6–8): $JOB_GPU  [waits for $JOB_CPU]"

echo ""
echo "Monitor:"
echo "  squeue -u \$USER"
echo "  tail -f logs/slurm_tte_1_5_${JOB_CPU}.out"
echo "  tail -f logs/slurm_tte_6_8_${JOB_GPU}.out"
