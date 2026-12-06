#!/bin/zsh
# Everything after training, from the prediction files (minutes, not hours).
#   scripts/03_analyse.sh [--quick]
set -e
source "${0:A:h}/00_env.sh"
Q=""; [[ "$1" == "--quick" ]] && Q="--quick"
python -m medrank.analyse $Q
python -m medrank.choose $Q
python -m medrank.clusters $Q
python -m medrank.figures $Q
python -m medrank.numbers $Q | tee outputs/$([[ -n "$Q" ]] && echo quick || echo full)/results/numbers.txt
