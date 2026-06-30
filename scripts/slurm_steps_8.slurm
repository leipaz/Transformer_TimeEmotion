#!/bin/bash
#SBATCH --job-name=tte_8
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

# Step 8 only: export posteriors + embeddings per user-split task (no classifiers).
#
# Examples:
#   export STAMP=vq_vaee_trans TASKS=emotion_inter,emotion_intra
#   sbatch scripts/slurm_steps_8.slurm
#
#   export TASKS=phq9_users FEATURE_TARGETS_CSV=data/external/phq9_labels.csv
#   sbatch scripts/slurm_steps_8.slurm

set -euo pipefail

REPO_ROOT="/lustre/uc3m/gts_c3_cluster_1-12/lpaz/Transformer_TimeEmotion"
VENV_DIR="${VENV_DIR:-/lustre/uc3m/gts_c3_cluster_1-12/lpaz/venvs/transformer_timeemotion}"

STAMP="${STAMP:?export STAMP=vq_vaee_trans}"
MODELS_DIR="${MODELS_DIR:-models/${STAMP}}"
TASKS="${TASKS:-emotion_inter,emotion_intra,emotion_all,phq9,whodas,suicide}"
POSTERIOR_WINDOW_CLASS="${POSTERIOR_WINDOW_CLASS:-31}"
FEATURE_TARGETS_CSV="${FEATURE_TARGETS_CSV:-}"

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

PIPELINE_ARGS=(
  --stamp "${STAMP}"
  --models-dir "${MODELS_DIR}"
  --posterior-window-class "${POSTERIOR_WINDOW_CLASS}"
  --steps 8
  --tasks "${TASKS}"
  --feature-formats posteriors,embeddings
)

if [[ -n "${FEATURE_TARGETS_CSV}" ]]; then
  PIPELINE_ARGS+=(--feature-targets-csv "${FEATURE_TARGETS_CSV}")
fi

echo "=== Step 8 export ==="
echo "STAMP=$STAMP TASKS=$TASKS"
bash scripts/run_pipeline.sh "${PIPELINE_ARGS[@]}"
