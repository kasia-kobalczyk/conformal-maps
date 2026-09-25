#!/usr/bin/env bash
# Figures 3 and 4 and Table 2 end to end: Qwen3-4B-Thinking outcomes, data split seed 0, five benchmarks.
#   per benchmark: 4 maps (lambda in {0, 0.1, 1, 10}) + 1 classifier, each with 10 snapshots
#   then: selection on D_val, calibration on D_calib, evaluation on D_test, and the figure.
# Usage: bash scripts/run_qwen_seed0.sh [benchmark ...]      (default: all five)
set -euo pipefail
cd "$(dirname "$0")/.."
BENCHMARKS=${@:-mmlu trivia cqa swag medmcqa}
RUNS=${RUNS:-runs}
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True

for b in $BENCHMARKS; do
  for lam in 0 0.1 1 10; do
    [ -f "$RUNS/$b/map_lam$lam/final/embeddings_test.npy" ] && continue
    python -m conformal_maps.train_map --config configs/map/$b.yaml --lam $lam --runs "$RUNS"
  done
  [ -f "$RUNS/$b/classifier/final/embeddings_test.npy" ] || \
    python -m conformal_maps.train_classifier --config configs/classifier/$b.yaml --runs "$RUNS"
done

python -m conformal_maps.evaluate --runs "$RUNS" --out results --benchmarks $BENCHMARKS
python -m conformal_maps.figure --results results
python -m conformal_maps.geometry --runs "$RUNS" --results results --benchmarks $BENCHMARKS
