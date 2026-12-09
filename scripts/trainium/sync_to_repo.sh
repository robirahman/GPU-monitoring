#!/bin/bash
# Copy FINISHED runs (parquet written) + current scripts into the GPU-monitoring clone,
# commit, and push branch `trainium`. Token: ~/.gh_pat, read only by the askpass helper.
#   telemetry/sync_to_repo.sh "commit subject"
set -eu
SRC="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
T="$SRC/outputs/telemetry"
R="${REPO:-/tmp/ext/gpu-monitoring/repo}"
D="$R/data/trainium"
mkdir -p "$D/raw" "$D/run_logs" "$R/scripts/trainium/workloads"

for pq in "$T"/*_AWS_Trainium2_*.parquet; do
  stem="$(basename "$pq" .parquet)"
  cp -u "$pq" "$T/$stem.meta.json" "$D/"
  [ -f "$T/$stem.workload.log" ] && cp -u "$T/$stem.workload.log" "$D/run_logs/"
  if [ -f "$T/$stem.neuron_monitor.jsonl" ] && [ ! -f "$D/raw/$stem.neuron_monitor.jsonl.gz" ]; then
    gzip -9c "$T/$stem.neuron_monitor.jsonl" > "$D/raw/$stem.neuron_monitor.jsonl.gz"
  fi
done
cp -u "$SRC"/telemetry/*.py "$SRC"/telemetry/*.sh "$SRC/telemetry/README.md" "$R/scripts/trainium/"
cp -u "$SRC"/telemetry/workloads/*.py "$SRC"/telemetry/workloads/*.sh "$R/scripts/trainium/workloads/"
[ -f "$T/comparison.md" ] && cp -u "$T/comparison.md" "$R/docs/trainium_telemetry_comparison.md"

cd "$R"
git add data/trainium scripts/trainium docs/trainium_telemetry_comparison.md
if ! git diff --cached --quiet; then
  git commit -q -m "${1:-Trainium telemetry: add finished runs}" \
                -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
fi
GIT_ASKPASS=/tmp/ext/askpass.sh GIT_TERMINAL_PROMPT=0 git push -u origin trainium 2>&1 \
  | grep -vE "^remote: *$" | tail -6
git log --oneline -3
