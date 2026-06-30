#!/usr/bin/env bash
# Submit step-8 event exports (one SLURM job per task group).
#
# Each output CSV row:
#   user, date, <task label columns>, p_d0_s0.. / e_d0_0..
#
# Usage:
#   export VENV_DIR=... STAMP=vq_vaee_trans
#   bash scripts/submit_steps_8_events.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

export STAMP="${STAMP:-vq_vaee_trans}"
export MODELS_DIR="${MODELS_DIR:-models/${STAMP}}"
export VENV_DIR="${VENV_DIR:-/lustre/uc3m/gts_c3_cluster_1-12/lpaz/venvs/transformer_timeemotion}"

submit() {
  local name="$1"
  local tasks="$2"
  local mem="${3:-64G}"
  local time="${4:-12:00:00}"
  local jid
  jid="$(sbatch --parsable \
    --partition=batch \
    --cpus-per-task=8 \
    --mem="${mem}" \
    --time="${time}" \
    --job-name="tte8_${name}" \
    --output="logs/slurm_tte8_${name}_%j.out" \
    --error="logs/slurm_tte8_${name}_%j.err" \
    --export=ALL,STAMP,MODELS_DIR,VENV_DIR,TASKS="${tasks}" \
    scripts/slurm_steps_8.slurm)"
  echo "  ${name} (TASKS=${tasks}) -> job ${jid}"
}

echo "STAMP=${STAMP}"
echo "Submitting step-8 event exports..."

submit small "phq9,whodas,suicide" 32G 4:00:00
submit intra "emotion_intra" 128G 1-00:00:00
submit inter "emotion_inter" 128G 2-00:00:00
submit all "emotion_all" 128G 2-00:00:00

echo ""
echo "Monitor: squeue -u \$USER"
