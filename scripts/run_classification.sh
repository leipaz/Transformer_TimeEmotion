#!/usr/bin/env bash
# Alias for: bash scripts/run_pipeline.sh --steps 7 ...
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$ROOT/scripts/run_pipeline.sh" --steps 7 "$@"
