#!/usr/bin/env bash
# Wait for an already-running server's READY.json (dev-box driver died, server still loading), then run the agent.
# Usage: run_agent_when_ready.sh NAME IDS CONC
set -uo pipefail
NAME=$1; IDS=$2; CONC=$3
D=/jfs/liuhanzuo/cot-research/swe/serve/$NAME
log(){ echo "$(date -u +%FT%H:%M:%S) $*"; }
for i in $(seq 1 240); do
  [ -f $D/READY.json ] && break
  [ -f $D/FATAL.json ] && { log "server fatal before ready"; exit 1; }
  sleep 15
done
[ -f $D/READY.json ] || { log "server never became ready"; exit 1; }
U=$(python3 -c "import json;print(json.load(open('$D/READY.json'))['url'])"); log "server ready at $U"
cd /home/high-bandwith-cot/scripts/swe
/jfs/liuhanzuo/venvs/swebench/bin/python -u run_swe_agent.py --arm dense --url $U --output $NAME --ids $IDS \
  --concurrency $CONC --max-calls 100 --task-hours 4
log "agent finished: $(head -c 400 /jfs/liuhanzuo/cot-research/swe/results/$NAME/SUMMARY.json 2>/dev/null)"
touch $D/STOP; log "STOP written"
