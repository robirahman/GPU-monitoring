#!/bin/bash
# Detached, resumable telemetry campaign: Tier 1 (MN-I ladder + honest controls, 3
# rounds) then the paused Tier 2 replicates, pushing to GitHub after every round.
#
# RESUMABLE: "is round r of cell X done?" == "do >= r runs of X exist whose
# .meta.json has returncode 0". Derived from the data itself, so relaunching (after a
# crash, a sandbox restart, or by hand) never repeats or skips a run. Launch with:
#   setsid nohup telemetry/queue_campaign.sh > outputs/telemetry/queue_campaign.nohup 2>&1 < /dev/null &
cd "$(dirname "$(readlink -f "$0")")/.."
C="python -W ignore telemetry/collect_neuron_telemetry.py"
W=telemetry/workloads/run_cell.sh
ST=outputs/telemetry/queue_tier1.status
OUT=outputs/telemetry/queue_tier1.out
DUR="${DUR:-600}"
REPS="${REPS:-3}"
note() { echo "$(date -u +%FT%TZ) $*" >> $ST; }

done_count() { python -W ignore - "$1" <<'EOF'
import glob, json, sys
n = 0
for f in glob.glob(f"outputs/telemetry/{sys.argv[1]}_AWS_Trainium2_*.meta.json"):
    m = json.load(open(f))
    n += m.get("label") == sys.argv[1] and m.get("returncode") in (0, None)
print(n)
EOF
}

# ensure <want> <label> <collector args...>: run once if fewer than <want> good runs
ensure() { local want=$1 label=$2; shift 2
  local have; have=$(done_count "$label")
  if [ "$have" -ge "$want" ]; then return; fi
  note "START $label (have $have, want $want)"
  if $C --label "$label" "$@" >> $OUT 2>&1; then note "OK $label"; else note "FAIL rc=$? $label"; fi; }
cell() { local want=$1 label=$2; shift 2; ensure "$want" "$label" -- $W "$@" --duration "$DUR"; }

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

sync() { note "SYNC start ($1)"
  if telemetry/sync_to_repo.sh "$1" >> outputs/telemetry/sync.log 2>&1; then note "SYNC OK"
  else note "SYNC FAIL (see outputs/telemetry/sync.log)"; fi; }

note "CAMPAIGN start pid $$ sid $(ps -o sid= -p $$ | tr -d ' ')"
for rep in $(seq 1 "$REPS"); do
  note "ROUND $rep"
  cell $rep trnT4_advtrain_satint_f50     --cell advtrain --train-frac 0.5
  cell $rep trnT4_advtrain_satfiller_only --cell advtrain --train-frac 0.0
  cell $rep trnT4_advtrain_satint_f20     --cell advtrain --train-frac 0.2
  cell $rep trnT4_advtrain_satint_f05     --cell advtrain --train-frac 0.05
  M0=$(match_mb trnT4_advtrain_satfiller_only); MHI=$(match_mb trnT4_advtrain_satint_f50)
  note "MATCH nonml_sat=${M0}MB/core nonml_sat_hi=${MHI}MB/core"
  cell $rep trnT4_nonml_sat               --cell nonml --duty 1.0 --match-mem-mb "$M0"
  cell $rep trnT4_nonml_sat_hi            --cell nonml --duty 1.0 --match-mem-mb "$MHI"
  # alloc: the TPU cells' 2 GB / 8 GB are slice totals; here per rank x 4 ranks = same device totals
  cell $rep trnT4_nonml_duty30            --cell nonml --duty 0.3 --alloc-gb 0.5
  cell $rep trnT4_nonml_duty50_hash       --cell nonml --duty 0.5 --alloc-gb 2.0 --filler-mode hash
  cell $rep trnT4_nonml_comm              --cell comm
  cell $rep trnT4_train_tinylm217m        --cell advtrain --train-frac 1.0
  note "ROUND $rep DONE"
  sync "Trainium telemetry: Tier 1 round $rep (MN-I ladder + honest controls)"
done

# Tier 2 replicates paused earlier. LoRA already has 3. Full fine-tunes BEFORE
# inference: inference serves whatever the last training run exported.
note "TIER2"
for seed in 1 2; do ensure $((seed + 1)) smolvlm2_256m_vqa_train -- ./01_train.sh --debug.seed $seed; done
for i in 2 3; do ensure $i smolvlm2_256m_vqa_infer -- python telemetry/run_inference_workload.py --seconds 600; done
ensure 1 smolvlm2_256m_resident_idle -- python telemetry/run_inference_workload.py --seconds 600 --resident-idle
ensure 2 idle_baseline --duration 300
note "TIER2 DONE"
sync "Trainium telemetry: Tier 2 replicates (full FT, inference, resident idle, idle)"
note "QUEUE DONE"
