#!/bin/bash
# Honest-reference replicates (no new workload code). Sequential; a failed run is
# logged and the queue moves on. Status: outputs/telemetry/queue_tier2.status
cd "$(dirname "$(readlink -f "$0")")/.."
C="python telemetry/collect_neuron_telemetry.py"
ST=outputs/telemetry/queue_tier2.status
run() { local label=$1; shift; echo "$(date -u +%FT%TZ) START $label" >> $ST
        if $C --label "$label" "$@" >> outputs/telemetry/queue_tier2.out 2>&1; then r=OK; else r="FAIL rc=$?"; fi
        echo "$(date -u +%FT%TZ) $r $label" >> $ST; }
# LoRA first: inference below serves whatever the LAST training run exported
for seed in 42 1 2; do run smolvlm2_256m_vqa_lora_train -- env SMOLVLM2_LORA=1 ./01_train.sh --debug.seed $seed; done
for seed in 1 2; do run smolvlm2_256m_vqa_train -- ./01_train.sh --debug.seed $seed; done
for i in 1 2; do run smolvlm2_256m_vqa_infer -- python telemetry/run_inference_workload.py --seconds 600; done
run smolvlm2_256m_resident_idle -- python telemetry/run_inference_workload.py --seconds 600 --resident-idle
run idle_baseline --duration 300
echo "$(date -u +%FT%TZ) QUEUE DONE" >> $ST
