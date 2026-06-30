#!/usr/bin/env bash
# Create .venv and install from requirements.txt (gitignored).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -f /etc/profile.d/modules.sh ]]; then
  # shellcheck source=/dev/null
  source /etc/profile.d/modules.sh
  module load python/3.10.19 2>/dev/null || true
fi

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON=python
  else
    PYTHON=python3
  fi
fi
VENV_DIR="${VENV_DIR:-.venv}"

echo "Using: $($PYTHON --version)"
$PYTHON -m venv "$VENV_DIR"
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

pip install -U pip wheel setuptools
pip install -r requirements.txt

echo ""
echo "CUDA check (needs /dev/nvidia-uvm on the server):"
python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available())"

echo ""
echo "Done. Activate with: source $VENV_DIR/bin/activate"
