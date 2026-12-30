#!/bin/bash
# Run one neuron_mni.py cell on every logical NeuronCore of this instance.
# Args pass straight to neuron_mni.py.
#   scripts/trainium/workloads/run_cell.sh --cell advtrain --train-frac 0.5 --duration 600
set -eu
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
source "$HERE/../neuron_env.sh"
# Compile-cache settings from the Trainium workshop checkout, when run from inside it.
CACHE_ENV="$HERE/../../train/neuron_cache_env.sh"
if [ -f "$CACHE_ENV" ]; then source "$CACHE_ENV"; fi
exec torchrun --nproc_per_node="$NPROC" --rdzv_backend c10d --rdzv_endpoint=localhost:0 \
    --local-ranks-filter "${LOG_RANKS:-0}" --role rank --tee 3 \
    "$HERE/neuron_mni.py" --backend "$BACKEND" "$@"
