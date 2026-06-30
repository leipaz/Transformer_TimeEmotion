#!/usr/bin/env bash
# Verify pipeline artifacts before steps 6–8.
#
# Usage:
#   bash scripts/check_prerequisites.sh --stamp pvqvae
#   bash scripts/check_prerequisites.sh --stamp pvqvae --models-dir models/pvqvae \
#       --posterior-window-trans 50 --posterior-window-class 31
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAMP=""
MODELS_DIR=""
POSTERIOR_WINDOW_TRANS=50
POSTERIOR_WINDOW_CLASS=31

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stamp) STAMP="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --posterior-window-trans) POSTERIOR_WINDOW_TRANS="$2"; shift 2 ;;
    --posterior-window-class) POSTERIOR_WINDOW_CLASS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$STAMP" ]]; then
  echo "Usage: $0 --stamp <run_id> [--models-dir models/pvqvae]" >&2
  exit 1
fi

DATA_DIR="$ROOT/data/daily_sum"
POST_DIR="$ROOT/data/sequences_posteriors"

if [[ -n "$MODELS_DIR" ]]; then
  HMM_MODEL="$ROOT/$MODELS_DIR/hmm/hmm_7_states_${STAMP}.p"
  TRANS_MODEL="$ROOT/$MODELS_DIR/transformer/transformer_30_20_hidden_${STAMP}.pt"
else
  HMM_MODEL="$ROOT/HMM/models/hmm_7_states_${STAMP}.p"
  TRANS_MODEL="$ROOT/Transformer_timeseries/models/transformer_30_20_hidden_${STAMP}.pt"
fi

STEM_TRANS="daily_train_trans_standardized_${STAMP}"
STEM_CLASS="daily_train_class_standardized_${STAMP}"

check() {
  local label="$1"
  local path="$2"
  if [[ -f "$path" ]]; then
    local size
    size=$(du -h "$path" | cut -f1)
    echo "OK   [$label] $path ($size)"
    return 0
  fi
  echo "MISS [$label] $path"
  return 1
}

missing=0
echo "=== Prerequisites for stamp=$STAMP ==="
echo ""

echo "--- Steps 1–3 (should exist if you finished 1–5) ---"
check "1 standardized" "$DATA_DIR/daily_summary_standardized_${STAMP}.csv" || missing=$((missing + 1))
check "2 split trans" "$DATA_DIR/daily_train_trans_standardized_${STAMP}.csv" || missing=$((missing + 1))
check "2 split class" "$DATA_DIR/daily_train_class_standardized_${STAMP}.csv" || missing=$((missing + 1))
check "3 HMM model" "$HMM_MODEL" || missing=$((missing + 1))

echo ""
echo "--- Step 4 (imputation) — required for step 5+ ---"
check "4 impute trans" "$DATA_DIR/${STEM_TRANS}_imp_normalizedprobs_log_fechasseguidas.csv" || missing=$((missing + 1))
check "4 impute class" "$DATA_DIR/${STEM_CLASS}_imp_normalizedprobs_log_fechasseguidas.csv" || missing=$((missing + 1))

echo ""
echo "--- Step 5 (posteriors) — required for step 6+ ---"
POST_TRANS="$POST_DIR/posterior_log_dates_${POSTERIOR_WINDOW_TRANS}prev_${STEM_TRANS}_imp_normalizedprobs_log_fechasseguidas_emotions_valence_pred.csv"
POST_CLASS="$POST_DIR/posterior_log_dates_${POSTERIOR_WINDOW_CLASS}prev_${STEM_CLASS}_imp_normalizedprobs_log_fechasseguidas_emotions_valence_pred.csv"
check "5 posterior trans (w=$POSTERIOR_WINDOW_TRANS)" "$POST_TRANS" || missing=$((missing + 1))
check "5 posterior class (w=$POSTERIOR_WINDOW_CLASS)" "$POST_CLASS" || missing=$((missing + 1))

echo ""
echo "--- Steps 6–8 outputs (optional; OK if missing before run) ---"
check "6 transformer model" "$TRANS_MODEL" || true

echo ""
if [[ $missing -eq 0 ]]; then
  echo "All required inputs for steps 6–8 are present."
  echo "Run: bash scripts/run_pipeline.sh --stamp $STAMP --steps 6,7,8 ..."
  exit 0
fi

echo "Missing $missing required file(s)."
echo ""
echo "If step 4 files are missing:"
echo "  bash scripts/run_pipeline.sh --stamp $STAMP --steps 4"
echo ""
echo "If step 5 trans posteriors are missing:"
echo "  bash scripts/run_pipeline.sh --stamp $STAMP --steps 5 --posterior-window-trans $POSTERIOR_WINDOW_TRANS"
echo ""
echo "If step 5 class posteriors are missing (needed for step 7):"
echo "  bash scripts/run_pipeline.sh --stamp $STAMP --steps 5 \\"
echo "    --posterior-window-trans $POSTERIOR_WINDOW_TRANS --posterior-window-class $POSTERIOR_WINDOW_CLASS"
exit 1
