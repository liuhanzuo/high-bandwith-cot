#!/usr/bin/env bash
# Split one tau2-bench domain across N single-conversation processes (2026-12-13).
# Each process gets its own output dir, so each gets its own shim session namespace: two conversations never
# share an upstream session, which prefix-matching would otherwise do when two tasks open with the same text.
# Usage: run_split.sh ARM DOMAIN PREFIX [N] [extra tau2 run args...]
set -uo pipefail
ARM=${1:?ARM}; DOM=${2:?DOMAIN}; PRE=${3:?PREFIX}; N=${4:-4}; shift 4
HERE=$(cd "$(dirname "$0")" && pwd)
S=/jfs/liuhanzuo/cot-research/swe/serve
PORT=${SHIM_PORT:-9100}

# one shim for all the processes; run_arm.sh's own check would race when they start together
if ! curl -s --max-time 2 http://127.0.0.1:$PORT/ >/dev/null; then
  K2=$(python3 -c "import json;print(json.load(open('$S/tau-k2/READY.json'))['url'])")
  AR=$(python3 -c "import json;print(json.load(open('$S/tau-ar/READY.json'))['url'])")
  setsid nohup python3 "$HERE/shim.py" --port $PORT --upstream k2=$K2 --upstream ar=$AR \
    > /tmp/tau_shim_$PORT.log 2>&1 < /dev/null &
  for i in $(seq 1 40); do curl -s --max-time 1 http://127.0.0.1:$PORT/ >/dev/null && break; sleep 0.5; done
fi

mapfile -t ALL < <(/jfs/liuhanzuo/venvs/agent-eval/bin/python - "$DOM" <<'PY'
import json, sys
t = json.load(open(f'/jfs/liuhanzuo/datasets/tau2-bench/data/tau2/domains/{sys.argv[1]}/tasks.json'))
print('\n'.join(str(x['id']) for x in t))
PY
)
echo "$DOM: ${#ALL[@]} tasks over $N processes"

pids=(); names=()
for i in $(seq 0 $((N-1))); do
  chunk=()
  for j in "${!ALL[@]}"; do (( j % N == i )) && chunk+=("${ALL[j]}"); done
  [ ${#chunk[@]} -eq 0 ] && continue
  out="$PRE-c$i"
  names+=("$out")
  CONC=1 setsid bash "$HERE/run_arm.sh" "$ARM" "$DOM" "${chunk[*]}" "$out" "$@" \
    > "/tmp/tau_$out.log" 2>&1 < /dev/null &
  pids+=($!)
done

fail=0
for k in "${!pids[@]}"; do
  if wait "${pids[$k]}"; then st=0; else st=$?; fail=$((fail+1)); fi
  echo "  ${names[$k]}: exit $st"
done
echo "chunks done, failures: $fail"
echo "$fail" > "/jfs/liuhanzuo/cot-research/tau/results/$PRE.done"
