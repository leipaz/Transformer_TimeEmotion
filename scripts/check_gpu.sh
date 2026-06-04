#!/usr/bin/env bash
# Quick check: system GPU nodes + PyTorch CUDA (run after: source .venv/bin/activate)
set -euo pipefail

echo "=== Device nodes ==="
for d in /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidiactl /dev/nvidia0; do
  if [[ -e "$d" ]]; then
    echo "OK  $d"
  else
    echo "MISSING  $d"
  fi
done

echo ""
echo "=== nvidia-smi ==="
if command -v nvidia-smi &>/dev/null; then
  nvidia-smi -L
else
  echo "nvidia-smi not found"
fi

echo ""
echo "=== PyTorch (.venv) ==="
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  "$ROOT/.venv/bin/python" -c "
import torch
print('torch', torch.__version__)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device 0:', torch.cuda.get_device_name(0))
    x = torch.ones(1, device='cuda')
    print('test tensor:', x)
"
else
  echo "No .venv found. Run: bash scripts/setup_venv.sh"
fi
