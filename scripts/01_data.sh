#!/bin/zsh
# Download NIH ChestX-ray14 part by part into one memmap, then split by patient.
#   scripts/01_data.sh           all 12 parts (~45 GB downloaded, ~7.3 GB kept)
#   scripts/01_data.sh --quick   part 1 only, quick split
set -e
source "${0:A:h}/00_env.sh"
if [[ "$1" == "--quick" ]]; then
  python -m medrank.data.download --parts 1
  python -m medrank.data.splits --quick
else
  python -m medrank.data.download
  python -m medrank.data.splits
fi
