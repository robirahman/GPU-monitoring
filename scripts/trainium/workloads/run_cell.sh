#!/bin/bash
# Run one neuron_mni.py cell on all 4 logical NeuronCores with the workshop's Neuron
# env (same settings as train/run_neuron.sh). Args pass straight to neuron_mni.py.
#   telemetry/workloads/run_cell.sh --cell advtrain --train-frac 0.5 --duration 600
set -eu
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)"
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:---hbm-scratchpad-page-size=1024}"
export NEURON_SCRATCHPAD_PAGE_SIZE="${NEURON_SCRATCHPAD_PAGE_SIZE:-1024}"
export USE_NEURON_SCHEDULER_V2="${USE_NEURON_SCHEDULER_V2:-1}"
export NEURON_LOGICAL_NC_CONFIG="${NEURON_LOGICAL_NC_CONFIG:-2}"
source "$ROOT/train/neuron_cache_env.sh"
exec torchrun --nproc_per_node="${NPROC:-4}" --rdzv_backend c10d --rdzv_endpoint=localhost:0 \
    --local-ranks-filter "${LOG_RANKS:-0}" --role rank --tee 3 \
    "$ROOT/telemetry/workloads/neuron_mni.py" "$@"
