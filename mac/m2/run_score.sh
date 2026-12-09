#!/bin/bash
# Power-guarded scoring: starts only on AC power; if the Mac goes to battery and reaches 20% or less,
# stops the helper and the scorer (score_q3.py resumes from its scores.jsonl).
# Usage: mac/m2/run_score.sh <attempts.jsonl> --kl-score <helper> --gguf-dir <dir> [score_q3.py options]
# PYTHON defaults to python.
set -u
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
pmset -g batt | grep -q "AC Power" || { echo "refusing to start: not on AC Power" >&2; exit 1; }
caffeinate -is "$PY" mac/m2/score_q3.py "$@" &
PID=$!
while kill -0 "$PID" 2>/dev/null; do
  b=$(pmset -g batt)
  if ! grep -q "AC Power" <<<"$b"; then
    pct=$(grep -oE '[0-9]+%' <<<"$b" | head -1 | tr -d %)
    if [ "${pct:-100}" -le 20 ]; then
      echo "battery at ${pct}%: stopping scoring $(date -u +%FT%TZ)"
      pkill -TERM -f "mac/m2/score_q3.py"; pkill -TERM -f "kl_score"; kill -TERM "$PID" 2>/dev/null
      wait; exit 2
    fi
  fi
  sleep 30
done
wait "$PID"
