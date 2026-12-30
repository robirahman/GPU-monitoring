#!/bin/bash
# Collect the standard workload set on any Neuron instance (trn1, trn2, trn3, inf2).
# Resumable: a cell is skipped once it has enough runs that exited 0.
#   DUR=60 REPS=1 PREFIX=smoke_ scripts/trainium/queue_neuron.sh      # quick check first
#   S3_DEST=s3://bucket/neuron/trn1 scripts/trainium/queue_neuron.sh  # real collection
# S3_DEST is copied down at the start and up after every run, so a replacement for an
# interrupted Spot machine carries on where the last one stopped.
set -u
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
source "$HERE/neuron_env.sh"
OUT_DIR="${OUT_DIR:-$PWD/outputs/telemetry}"; DUR="${DUR:-600}"; REPS="${REPS:-3}"; PREFIX="${PREFIX:-}"
S3_DEST="${S3_DEST:-}"; PY="${PYTHON:-python}"
mkdir -p "$OUT_DIR"
ST="$OUT_DIR/queue_neuron.status"; FAILS=0
note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
push() { [ -z "$S3_DEST" ] || aws s3 sync --only-show-errors "$OUT_DIR" "$S3_DEST" || note "UPLOAD FAIL"; }

# done_count <label> | match_mb <label>: read back from finished runs of this chip
stat() { "$PY" -W ignore - "$1" "$2" "$OUT_DIR" "$CHIP" "$RANKS_PER_DEVICE" <<'EOF'
import glob, json, os, sys
what, label, out, chip, ranks = sys.argv[1:]
good = []
for f in sorted(glob.glob(f"{out}/{label}_AWS_{chip}_*.meta.json"), key=lambda p: p.rsplit("_", 2)[1:]):
    m = json.load(open(f))
    if m.get("label") == label and m.get("returncode") in (0, None):
        good.append(f.replace(".meta.json", ".parquet"))
if what == "done_count":
    print(len(good))
elif not good or not os.path.exists(good[-1]):
    print(0)
else:
    import pandas as pd
    d = pd.read_parquet(good[-1], columns=["gpu_utilization_pct", "mem_used_mb"])
    a = d[d.gpu_utilization_pct > 5]
    print(int((a if len(a) > 10 else d).mem_used_mb.median() / int(ranks)))
EOF
}

cell() { local want=$1 label="$PREFIX${SCOPE}_$2"; shift 2
  [ "$(stat done_count "$label")" -ge "$want" ] && return
  note "START $label"
  if "$PY" -W ignore "$HERE/collect_neuron_telemetry.py" --label "$label" --output-dir "$OUT_DIR" \
      -- "$HERE/workloads/run_cell.sh" "$@" --duration "$DUR" ${CELL_ARGS:-} >> "$OUT_DIR/queue_neuron.out" 2>&1
  then note "OK $label"; else note "FAIL rc=$? $label"; FAILS=$((FAILS + 1)); fi
  push; }

# An honest control whose memory matches a measured disguise run. Skipped when that
# run is missing: with no target it would be an unmatched control under a matched name.
matched() { local want=$1 name=$2 mb; mb=$(stat match_mb "$PREFIX${SCOPE}_$3")
  if [ "$mb" -gt 0 ]; then cell "$want" "$name" --cell nonml --duty 1.0 --match-mem-mb "$mb"
  else note "SKIP $name: no finished $3 run to match"; FAILS=$((FAILS + 1)); fi; }

if [ -n "$S3_DEST" ]; then aws s3 sync --only-show-errors "$S3_DEST" "$OUT_DIR" || { note "cannot read $S3_DEST"; exit 1; }; fi
note "CAMPAIGN $INSTANCE_TYPE $DEVICES x $CHIP ranks=$NPROC backend=$BACKEND"
TRAIN=1; [ "$CHIP" = Inferentia2 ] && TRAIN=0   # inference chip: no training cells
for rep in $(seq 1 "$REPS"); do
  note "ROUND $rep"
  if [ $TRAIN = 1 ]; then cell $rep advtrain_satint_f50 --cell advtrain --train-frac 0.5; fi
  cell $rep advtrain_satfiller_only --cell advtrain --train-frac 0.0
  if [ $TRAIN = 1 ]; then
    cell $rep advtrain_satint_f20   --cell advtrain --train-frac 0.2
    cell $rep advtrain_satint_f05   --cell advtrain --train-frac 0.05
  fi
  matched $rep nonml_sat            advtrain_satfiller_only
  if [ $TRAIN = 1 ]; then matched $rep nonml_sat_hi advtrain_satint_f50; fi
  cell $rep nonml_duty30            --cell nonml --duty 0.3 --alloc-gb 0.5
  cell $rep nonml_duty50_hash       --cell nonml --duty 0.5 --alloc-gb 2.0 --filler-mode hash
  cell $rep nonml_comm              --cell comm
  cell $rep infer_tinylm217m        --cell infer
  if [ $TRAIN = 1 ]; then cell $rep train_tinylm217m --cell advtrain --train-frac 1.0; fi
done
note "QUEUE DONE failures=$FAILS"; push
[ "$FAILS" -eq 0 ]
