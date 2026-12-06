#!/bin/zsh
# Source me: `source scripts/00_env.sh`
cd "${0:A:h}/.."
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1   # show progress in log files straight away
