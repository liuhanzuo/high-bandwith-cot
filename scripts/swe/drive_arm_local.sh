#!/usr/bin/env bash
# Dev-box driver: start the block-decoding server for one arm on one local GPU, run the agent on an id list, stop it.
# Usage: [AGENT_EXTRA='--loop-nudge 3 --loop-stop 15'] drive_arm_local.sh NAME MODE GPU IDS CONC [server args...]
set -uo pipefail
NAME=$1; MODE=$2; GPU=$3; IDS=$4; CONC=$5; shift 5
D=/jfs/liuhanzuo/cot-research/swe/serve/$NAME; L=/jfs/liuhanzuo/cot-research/swe/logs; mkdir -p $D $L
log(){ echo "$(date -u +%FT%H:%M:%S) $*"; }
rm -f $D/READY.json $D/STOP $D/FATAL.json          # never pick up a previous run's server
CUDA_VISIBLE_DEVICES=$GPU setsid nohup bash /home/high-bandwith-cot/scripts/jobs/swe_server.sh $NAME $MODE "$@" \
  > $L/server_$NAME.out 2>&1 < /dev/null &
log "server started on GPU $GPU (pid $!)"
sleep 30                                            # the python child starts a moment after the shell
for i in $(seq 1 240); do
  [ -f $D/READY.json ] && break
  [ -f $D/FATAL.json ] && { log "server fatal before ready"; exit 1; }
  pgrep -f "[b]lock_server.py.*serve/$NAME/" >/dev/null || { log "server process gone before ready"; exit 1; }
  sleep 15
done
[ -f $D/READY.json ] || { log "server never became ready"; exit 1; }
U=$(python3 -c "import json;print(json.load(open('$D/READY.json'))['url'])"); log "server ready at $U"
cd /home/high-bandwith-cot/scripts/swe
/jfs/liuhanzuo/venvs/swebench/bin/python -u run_swe_agent.py --arm dense --url $U --output $NAME --ids $IDS \
  --concurrency $CONC --max-calls 100 --task-hours 4 ${AGENT_EXTRA:-}
log "agent finished: $(head -c 400 /jfs/liuhanzuo/cot-research/swe/results/$NAME/SUMMARY.json 2>/dev/null)"
touch $D/STOP; log "STOP written"
