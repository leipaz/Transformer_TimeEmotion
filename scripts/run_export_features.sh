#!/usr/bin/env bash
# Step 8: export 7-day emotion features (posteriors 7×7 + embeddings 7×d_model)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# shellcheck source=/dev/null
source "${VENV_DIR:-$ROOT/.venv}/bin/activate"
exec python pipeline/run_pipeline.py --steps 8 "$@"
