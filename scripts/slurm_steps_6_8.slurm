#!/bin/bash
#SBATCH --job-name=tte_6_8
#SBATCH --partition=gpu-batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

# Pipeline steps 6 (transformer, GPU) + 7 (classifiers, CPU) + 8 (export features, CPU).
#
# Submit (edit STAMP and paths first):
#   cd /lustre/uc3m/gts_c3_cluster_1-12/lpaz/Transformer_TimeEmotion
#   mkdir -p logs
#   export STAMP=pvqvae
#   export MODELS_DIR=models/pvqvae
#   sbatch scripts/slurm_steps_6_8.slurm
#
# Or override at submit time:
#   STAMP=pvqvae TASKS=emotion CLASSIFIERS=xgb sbatch scripts/slurm_steps_6_8.slurm

set -euo pipefail

REPO_ROOT="/lustre/uc3m/gts_c3_cluster_1-12/lpaz/Transformer_TimeEmotion"
VENV_DIR="${VENV_DIR:-/lustre/uc3m/gts_c3_cluster_1-12/lpaz/venvs/transformer_timeemotion}"

STAMP="${STAMP:?Set STAMP before sbatch, e.g. export STAMP=vq_vaee_trans}"
MODELS_DIR="${MODELS_DIR:-models/${STAMP}}"
POSTERIOR_WINDOW_TRANS="${POSTERIOR_WINDOW_TRANS:-50}"
POSTERIOR_WINDOW_CLASS="${POSTERIOR_WINDOW_CLASS:-31}"
TASKS="${TASKS:-emotion}"
CLASSIFIERS="${CLASSIFIERS:-xgb}"
TRANSFORMER_EPOCHS="${TRANSFORMER_EPOCHS:-50}"
LOG_TRAINING="${LOG_TRAINING:-1}"

cd "${REPO_ROOT}"
mkdir -p logs

if [[ -f /etc/profile.d/modules.sh ]]; then
  # shellcheck source=/dev/null
  source /etc/profile.d/modules.sh
fi
module load python/3.10.19 cuda/12.8
export VENV_DIR
# shellcheck source=/dev/null
source "${VENV_DIR}/bin/activate"

echo "=== Job info ==="
echo "JobID: ${SLURM_JOB_ID:-local}"
echo "Node:  $(hostname)"
echo "Start: $(date)"
echo "STAMP=$STAMP MODELS_DIR=$MODELS_DIR"
nvidia-smi || true
python -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"

echo ""
echo "=== Prerequisites ==="
bash scripts/check_prerequisites.sh \
  --stamp "${STAMP}" \
  --models-dir "${MODELS_DIR}" \
  --posterior-window-trans "${POSTERIOR_WINDOW_TRANS}" \
  --posterior-window-class "${POSTERIOR_WINDOW_CLASS}"

PIPELINE_ARGS=(
  --stamp "${STAMP}"
  --models-dir "${MODELS_DIR}"
  --posterior-window-trans "${POSTERIOR_WINDOW_TRANS}"
  --posterior-window-class "${POSTERIOR_WINDOW_CLASS}"
  --steps 6,7,8
  --tasks "${TASKS}"
  --classifiers "${CLASSIFIERS}"
  --transformer-epochs "${TRANSFORMER_EPOCHS}"
  --cuda-device 0
)

if [[ "${LOG_TRAINING}" == "1" ]]; then
  PIPELINE_ARGS+=(--log-training)
fi

echo ""
echo "=== Pipeline 6,7,8 ==="
bash scripts/run_pipeline.sh "${PIPELINE_ARGS[@]}"

echo ""
echo "End: $(date)"
