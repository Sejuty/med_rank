#!/bin/zsh
# Train all candidates. Safe to re-run: finished runs are skipped,
# interrupted runs resume from their last checkpoint.
#   scripts/02_train_all.sh [--quick]
set -e
source "${0:A:h}/00_env.sh"
Q=""; [[ "$1" == "--quick" ]] && Q="--quick"
RUN=full; [[ -n "$Q" ]] && RUN=quick
OUT=outputs/$RUN

# Keep the Mac awake for the whole script, including the gaps between steps.
caffeinate -i -w $$ &

[[ -f $OUT/preds/linear_probe_s0.parquet ]] || python -m medrank.models.linear_probe $Q
for MODEL in resnet18_scratch resnet50_ft; do
  [[ -f $OUT/results/benchmark_$MODEL.json ]] || python -m medrank.train --model $MODEL --benchmark $Q
  [[ -f $OUT/results/tune_$MODEL.json ]] || python -m medrank.train --model $MODEL --tune $Q
  SEEDS=(0 1 2); [[ -n "$Q" ]] && SEEDS=(0)
  for SEED in $SEEDS; do
    [[ -f $OUT/preds/${MODEL}_s$SEED.parquet ]] || python -m medrank.train --model $MODEL --seed $SEED --resume $Q
  done
done
python -m medrank.benchmark_cost $Q
