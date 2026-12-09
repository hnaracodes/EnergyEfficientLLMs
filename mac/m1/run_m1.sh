#!/bin/bash
# M1 (Mac-scale candidate pool, P0b-lite): BF16 sampling on mac/m1/m1_tasks.json (75 pool200 training-repo
# tasks, pilot20 excluded) x 4 attempts at 8 slots (6 from 7 Dec, to free memory), with the energy logger running
# throughout and 2-minute idle baselines at both ends. Runs the local runner (proxy_pilot/run_proxy.py, which #20
# ports to scripts/p0_run_attempts.py) unchanged. Resumable: rerun it (attempts already in runs/attempts.jsonl are
# skipped; energy.jsonl is appended to).
#
# Usage, from anywhere: RUNNER=<proxy_pilot folder> mac/m1/run_m1.sh
# Needs #8 (grader) and #21 (energy logger) in this tree, and OUT/../tasks.jsonl (the R2E-Gym-Subset rows of the
# M1 tasks, from the runner's fetch_tasks.py). PYTHON defaults to python, OUT to outputs/m1/runs.
set -u
: "${RUNNER:?set RUNNER to the local runner folder (run_proxy.py, summarize.py)}"
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
OUT=${OUT:-outputs/m1/runs}
TASKS=$(dirname "$OUT")/tasks.jsonl
LIST=mac/m1/m1_tasks.json
# Energy is only valid on mains power (docs/07_mac_scale.md, note of 2 Dec).
if ! pmset -g batt | grep -q "AC Power"; then
  echo "refusing to start: pmset -g batt does not report 'AC Power'" >&2
  exit 1
fi
# A missing image would be pulled inside an attempt's setup; pre-pull instead.
missing=0
for img in $("$PY" -c "import json; print(' '.join(json.load(open('$LIST'))['ids']))"); do
  docker image inspect "$img" >/dev/null 2>&1 || { echo "missing image: $img" >&2; missing=$((missing + 1)); }
done
if [ "$missing" -gt 0 ]; then echo "refusing to start: $missing images not pulled" >&2; exit 1; fi
mkdir -p "$OUT"
pmset -g batt | head -1 | sed "s/^/power at start $(date -u +%FT%TZ): /"
"$PY" -m qtrace.energy_mac.logger "$OUT/energy.jsonl" &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null' EXIT
echo "idle baseline start $(date -u +%FT%TZ)"; sleep 120
echo "BF16 start $(date -u +%FT%TZ)"
PYTHONPATH="$PWD" "$PY" "$RUNNER/run_proxy.py" --profiles BF16 \
  --tasks-file "$TASKS" --task-list "$LIST" --attempts 4 --slots 6 --out "$OUT"
echo "idle baseline end $(date -u +%FT%TZ)"; sleep 120
"$PY" "$RUNNER/summarize.py" "$OUT/attempts.jsonl" > "$OUT/summary.txt" 2>&1
echo "M1 done $(date -u +%FT%TZ)"
