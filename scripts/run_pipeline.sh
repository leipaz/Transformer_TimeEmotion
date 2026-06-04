#!/usr/bin/env bash
# Numbered pipeline: 1_preprocess → 2_split → 3_train_hmm → 4_impute → 5_posteriors
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -x "${VENV_DIR:-$ROOT/.venv}/bin/python" ]]; then
  # shellcheck source=/dev/null
  source "${VENV_DIR:-$ROOT/.venv}/bin/activate"
else
  echo "No .venv found. Run: bash scripts/setup_venv.sh"
  exit 1
fi

exec python pipeline/run_pipeline.py "$@"
