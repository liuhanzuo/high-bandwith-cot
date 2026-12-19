#!/usr/bin/env bash
# One step of the tau-bench queue, meant to be called by the hourly cron (2026-12-13).
# Prints a status block: what is in flight, what finished, what it started. Idempotent — it never starts a
# second copy of anything, so calling it while a run is going only reports.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RES=/jfs/liuhanzuo/cot-research/tau/results
S=/jfs/liuhanzuo/cot-research/swe/serve
QUEUE=("airS airline" "retS retail")

if pgrep -f "tau2 run --domain" >/dev/null || pgrep -f "run_split\.sh (k2|ar) " >/dev/null; then
  echo "IN_FLIGHT"
  grep -h "Status:" /tmp/tau_airS-*.log /tmp/tau_retS-*.log 2>/dev/null | tail -4
  exit 0
fi

down=""
for n in tau-k2 tau-ar; do
  u=$(python3 -c "import json;print(json.load(open('$S/$n/READY.json'))['url'])" 2>/dev/null || true)
  if [ -z "${u:-}" ] || ! curl -s --max-time 5 "$u/" >/dev/null; then down="$down $n"; fi
done
if [ -n "$down" ]; then echo "BLOCKED servers down:$down"; exit 0; fi

started=""
for stage in "${QUEUE[@]}"; do
  set -- $stage
  p=$1; d=$2
  if [ ! -f "$RES/$p-k2.done" ] || [ ! -f "$RES/$p-ar.done" ]; then
    for arm in k2 ar; do
      [ -f "$RES/$p-$arm.done" ] && continue
      setsid nohup bash "$HERE/run_split.sh" "$arm" "$d" "$p-$arm" 4 \
        >> "/tmp/tau_$p-$arm.driver.log" 2>&1 < /dev/null &
      started="$started $p-$arm"
    done
    echo "STARTED$started ($d, 50/114 tasks, 4 processes per arm)"
    break
  fi
done
[ -z "$started" ] && echo "QUEUE_DONE"

for p in airS retS; do
  [ -f "$RES/$p-k2.done" ] && [ -f "$RES/$p-ar.done" ] || continue
  for arm in k2 ar; do
    printf "SCORE %s-%s: " "$p" "$arm"
    python3 "$HERE/score.py" "$RES/$p-$arm-c"* 2>/dev/null | head -1 || echo "score failed"
  done
done
