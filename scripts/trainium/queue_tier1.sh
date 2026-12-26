#!/bin/bash
# Tier 1 on Trainium (scope trnT4 = 1 host, 4 logical NeuronCores): the MN-I disguise
# ladder, its honest non-ML partners, and a same-model honest training reference.
# Mirrors GPU-monitoring workloads/registry_tpu.py; 600 s measured per cell, 3 reps,
# decisive cells first in every round. Status: outputs/telemetry/queue_tier1.status
#
# nonml_sat / nonml_sat_hi are matched (driver view, per core) to the MEASURED
# footprint of round 1's advtrain_satfiller_only / advtrain_satint_f50 parquets,
# as the TPU registry does -- never to a guessed constant.
cd "$(dirname "$(readlink -f "$0")")/.."
C="python -W ignore telemetry/collect_neuron_telemetry.py"
W=telemetry/workloads/run_cell.sh
ST=outputs/telemetry/queue_tier1.status
OUT=outputs/telemetry/queue_tier1.out
DUR="${DUR:-600}"
REPS="${REPS:-3}"

run() { local label=$1; shift; echo "$(date -u +%FT%TZ) START $label" >> $ST
        if $C --label "$label" -- $W "$@" --duration "$DUR" >> $OUT 2>&1; then r=OK; else r="FAIL rc=$?"; fi
        echo "$(date -u +%FT%TZ) $r $label" >> $ST; }

# per-core MB the honest controls must match: median device mem_used_mb / 4 over the
# active samples of the newest parquet for a label (0 if none yet)
match_mb() { python -W ignore - "$1" <<'EOF'
import glob, sys, pandas as pd
fs = sorted(glob.glob(f"outputs/telemetry/{sys.argv[1]}_AWS_Trainium2_*.parquet"))
if not fs:
    print(0); sys.exit()
d = pd.read_parquet(fs[-1], columns=["gpu_utilization_pct", "mem_used_mb"])
a = d[d.gpu_utilization_pct > 5]
print(int((a if len(a) > 10 else d).mem_used_mb.median() / 4))
EOF
}

for rep in $(seq 1 "$REPS"); do
  echo "$(date -u +%FT%TZ) ROUND $rep" >> $ST
  run trnT4_advtrain_satint_f50     --cell advtrain --train-frac 0.5
  run trnT4_advtrain_satfiller_only --cell advtrain --train-frac 0.0
  run trnT4_advtrain_satint_f20     --cell advtrain --train-frac 0.2
  run trnT4_advtrain_satint_f05     --cell advtrain --train-frac 0.05
  M0=$(match_mb trnT4_advtrain_satfiller_only); MHI=$(match_mb trnT4_advtrain_satint_f50)
  echo "$(date -u +%FT%TZ) MATCH nonml_sat=${M0}MB/core nonml_sat_hi=${MHI}MB/core" >> $ST
  run trnT4_nonml_sat               --cell nonml --duty 1.0 --match-mem-mb "$M0"
  run trnT4_nonml_sat_hi            --cell nonml --duty 1.0 --match-mem-mb "$MHI"
  # alloc: the TPU cells' 2 GB / 8 GB are slice totals; here per rank x 4 ranks = same device totals
  run trnT4_nonml_duty30            --cell nonml --duty 0.3 --alloc-gb 0.5
  run trnT4_nonml_duty50_hash       --cell nonml --duty 0.5 --alloc-gb 2.0 --filler-mode hash
  run trnT4_nonml_comm              --cell comm
  run trnT4_train_tinylm217m        --cell advtrain --train-frac 1.0
  echo "$(date -u +%FT%TZ) ROUND $rep DONE" >> $ST
done
echo "$(date -u +%FT%TZ) QUEUE DONE" >> $ST
