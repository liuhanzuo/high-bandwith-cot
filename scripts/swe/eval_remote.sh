#!/usr/bin/env bash
# CPU-devbox side of a SWE-bench Verified eval arm (2026-12-05): the 27B server runs as a 1-GPU cluster job
# (scripts/antiloop/submit_server_job.sh NAME [--lora DIR]); this devbox runs the memory watchdog, the Verified
# sandboxes and the agent. Waits for the server's READY.json, runs the agent, writes STOP.
# Usage: eval_remote.sh NAME IDS CONC [run_swe_agent.py args, e.g. --loop-nudge 3 --loop-stop 15]
set -uo pipefail
NAME=$1; IDS=$2; CONC=$3; shift 3
D=/jfs/liuhanzuo/cot-research/swe/serve/$NAME; L=/jfs/liuhanzuo/cot-research/swe/logs; mkdir -p $L /scratch/gym/oomkills
log(){ echo "$(date -u +%FT%H:%M:%S) $*"; }
cd /home/high-bandwith-cot/scripts/swe
if ! ps -eo args | grep -v grep | grep -q "mem_watchdog.py"; then
  /jfs/liuhanzuo/venvs/swebench/bin/python -u ../antiloop/mem_watchdog.py --log $L/watchdog_eval_$(hostname).log > /dev/null 2>&1 < /dev/null &
  log "watchdog started $!"
fi
for i in $(seq 1 480); do [ -f $D/READY.json ] && break; [ -f $D/FATAL.json ] && { log "server fatal"; exit 1; }; sleep 15; done
[ -f $D/READY.json ] || { log "server never became ready"; exit 1; }
U=$(python3 -c "import json;print(json.load(open('$D/READY.json'))['url'])"); log "server ready at $U"
/jfs/liuhanzuo/venvs/swebench/bin/python -u run_swe_agent.py --arm dense --url $U --output $NAME --ids $IDS \
  --concurrency $CONC --max-calls 100 --task-hours 4 "$@"
log "agent finished: $(head -c 400 /jfs/liuhanzuo/cot-research/swe/results/$NAME/SUMMARY.json 2>/dev/null)"
touch $D/STOP; log "STOP written"
