#!/usr/bin/env bash
# Train with GPU when CUDA works. Uses repo .venv by default.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export USE_CUDA=1
export USE_MULTI_GPU=1

if [[ ! -e /dev/nvidia-uvm ]]; then
  echo "ERROR: /dev/nvidia-uvm missing. Ask admin: nvidia-modprobe -u -c=0"
  exit 1
fi

source "${VENV_DIR:-$ROOT/.venv}/bin/activate"

python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'"
exec python Transformer_timeseries/train_transformer/train_trans_30_20.py "$@"
