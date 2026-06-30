#!/bin/bash
#SBATCH --job-name=tte_1_5
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

# Pipeline steps 1–5 (CPU): preprocess → split → HMM → impute → posteriors
#
# Submit alone:
#   export STAMP=vq_vaee_trans RAW=daily_summary_eb2prod_may26.csv
#   sbatch scripts/slurm_steps_1_5.slurm
#
# Or use the chained launcher:
#   bash scripts/submit_pipeline.sh

set -euo pipefail

REPO_ROOT="/lustre/uc3m/gts_c3_cluster_1-12/lpaz/Transformer_TimeEmotion"
VENV_DIR="${VENV_DIR:-/lustre/uc3m/gts_c3_cluster_1-12/lpaz/venvs/transformer_timeemotion}"

STAMP="${STAMP:?Set STAMP, e.g. export STAMP=vq_vaee_trans}"
RAW="${RAW:?Set RAW CSV basename in data/daily_sum/, e.g. daily_summary_eb2prod_may26.csv}"
MODELS_DIR="${MODELS_DIR:-models/${STAMP}}"
POSTERIOR_WINDOW_TRANS="${POSTERIOR_WINDOW_TRANS:-50}"
POSTERIOR_WINDOW_CLASS="${POSTERIOR_WINDOW_CLASS:-31}"
N_INIT="${N_INIT:-2}"
N_ITER="${N_ITER:-50}"
LOG_TRAINING="${LOG_TRAINING:-1}"

cd "${REPO_ROOT}"
mkdir -p logs

if [[ -f /etc/profile.d/modules.sh ]]; then
  # shellcheck source=/dev/null
  source /etc/profile.d/modules.sh
fi
module load python/3.10.19

export VENV_DIR
# shellcheck source=/dev/null
source "${VENV_DIR}/bin/activate"

echo "=== Job info (CPU 1–5) ==="
echo "JobID: ${SLURM_JOB_ID:-local}"
echo "Node:  $(hostname)"
echo "Start: $(date)"
echo "STAMP=$STAMP RAW=$RAW MODELS_DIR=$MODELS_DIR"

PIPELINE_ARGS=(
  --stamp "${STAMP}"
  --raw "${RAW}"
  --models-dir "${MODELS_DIR}"
  --posterior-window-trans "${POSTERIOR_WINDOW_TRANS}"
  --posterior-window-class "${POSTERIOR_WINDOW_CLASS}"
  --steps 1,2,3,4,5
  --n-init "${N_INIT}"
  --n-iter "${N_ITER}"
)

if [[ "${LOG_TRAINING}" == "1" ]]; then
  PIPELINE_ARGS+=(--log-training)
fi

echo ""
echo "=== Pipeline 1–5 ==="
bash scripts/run_pipeline.sh "${PIPELINE_ARGS[@]}"

echo ""
echo "End: $(date)"
