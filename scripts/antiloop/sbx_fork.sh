#!/usr/bin/env bash
# Fork-sampling devbox driver (2026-12-05): high-temperature 27B servers run as 1-GPU cluster jobs
# (submit_server_job.sh NAME --temperature 1.0 ...); this CPU devbox runs the memory watchdog and one fork_sample.py
# shard per server (replay + alternatives + continuations all in sandboxes here). Stops the servers at the end.
# Usage: sbx_fork.sh FORKRUN SERVER_NAMES(comma) [fork_sample.py args, e.g. --states-parallel 2]
set -uo pipefail
FRUN=$1; NAMES=$2; shift 2
PY=/jfs/liuhanzuo/venvs/swebench/bin/python
S=/jfs/liuhanzuo/cot-research/swe/serve; L=/jfs/liuhanzuo/cot-research/antiloop/logs/fork-$FRUN
mkdir -p /scratch/gym/img /scratch/gym/tmp /scratch/gym/oomkills $L
log(){ echo "$(date -u +%FT%H:%M:%S) $*"; }
cd /home/high-bandwith-cot/scripts/antiloop
$PY -u mem_watchdog.py --log $L/watchdog.log > $L/watchdog.out 2>&1 < /dev/null &
WD=$!
names=(${NAMES//,/ }); N=${#names[@]}; pids=()
for i in "${!names[@]}"; do
  n=${names[$i]}
  ( for t in $(seq 1 240); do [ -f $S/$n/READY.json ] && break; sleep 15; done
    [ -f $S/$n/READY.json ] || { log "$n never ready"; exit 1; }
    U=$(python3 -c "import json;print(json.load(open('$S/$n/READY.json'))['url'])"); log "shard $i on $n at $U"
    $PY -u fork_sample.py --rollouts gym1000-ar-nudge3 --run $FRUN --url $U --shard $i --num-shards $N "$@" > $L/fork_s$i.log 2>&1
    log "shard $i exited: $(tail -1 $L/fork_s$i.log | head -c 200)" ) &
  pids+=($!)
done
wait "${pids[@]}"
for n in "${names[@]}"; do touch $S/$n/STOP; done
kill $WD 2>/dev/null; log "done"
