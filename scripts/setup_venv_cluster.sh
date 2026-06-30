#!/usr/bin/env bash
# Cluster venv outside the repo (lustre). Same deps as setup_venv.sh.
#
# Usage (login or compute node):
#   bash scripts/setup_venv_cluster.sh
#   VENV_DIR=/lustre/.../lpaz/venvs/transformer_timeemotion bash scripts/setup_venv_cluster.sh
#
# Then activate:
#   source /lustre/uc3m/gts_c3_cluster_1-12/lpaz/venvs/transformer_timeemotion/bin/activate
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DEFAULT_VENV="/lustre/uc3m/gts_c3_cluster_1-12/lpaz/venvs/transformer_timeemotion"
VENV_DIR="${VENV_DIR:-$DEFAULT_VENV}"

if [[ -f /etc/profile.d/modules.sh ]]; then
  # shellcheck source=/dev/null
  source /etc/profile.d/modules.sh
fi

if type module >/dev/null 2>&1; then
  module load python/3.10.19 cuda/12.8
fi

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON=python
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
  else
    echo "No python found. Run: module load python/3.10.19" >&2
    exit 1
  fi
fi
echo "Using: $($PYTHON --version)"
echo "VENV_DIR=$VENV_DIR"

mkdir -p "$(dirname "$VENV_DIR")"
if [[ -d "$VENV_DIR" ]]; then
  echo "Venv already exists at $VENV_DIR (remove it to recreate)"
else
  $PYTHON -m venv "$VENV_DIR"
fi

# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

pip install -U pip wheel "setuptools>=70,<81"
pip install -r requirements.txt

echo ""
echo "=== CUDA check (GPU node only) ==="
python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available())" || true

echo ""
echo "Done."
echo "  export VENV_DIR=$VENV_DIR"
echo "  source $VENV_DIR/bin/activate"
echo "  bash scripts/check_prerequisites.sh --stamp <STAMP>"
