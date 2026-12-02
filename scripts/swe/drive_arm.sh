#!/usr/bin/env bash
# Dev-box driver: submit the server job for one arm, wait for READY, run the agent on an id list, then stop the server.
# Usage: drive_arm.sh NAME MODE IDS CONCURRENCY [server args...]
set -uo pipefail
NAME=$1; MODE=$2; IDS=$3; CONC=$4; shift 4
URL=https://ml.xiaoaojianghu.fun; IMG=547641909884.dkr.ecr.ap-south-2.amazonaws.com/einsia-b300/devbox:0.1.1
D=/jfs/liuhanzuo/cot-research/swe/serve/$NAME; L=/jfs/liuhanzuo/cot-research/swe/logs; mkdir -p $L
log(){ echo "$(date -u +%FT%H:%M:%S) $*"; }
JOB=hbcot-swe-$NAME
cmd="bash /home/high-bandwith-cot/scripts/jobs/swe_server.sh $NAME $MODE $*"
python3 -c "import json,sys;print(json.dumps({'name':sys.argv[1],'nodes':1,'gpus':1,'retries':0,'idle_minutes':240,'group':'navers-model-rsi-others','image':sys.argv[2],'command':['bash','-c',sys.argv[3]]}))" "$JOB" "$IMG" "$cmd" > /tmp/$JOB.json
rm -f $D/READY.json $D/STOP $D/FATAL.json          # never pick up a previous run's server
resp=$(curl -s --max-time 30 -X POST -H "Authorization: Bearer $(cat /var/run/ml/token)" -H 'Content-Type: application/json' $URL/api/v1/jobs --data @/tmp/$JOB.json)
log "submit $(echo "$resp" | head -c 200)"
echo "$resp" | grep -q '"state"' || { log "submission failed; not starting the agent"; exit 1; }
for i in $(seq 1 1440); do [ -f $D/READY.json ] && break; [ -f $D/FATAL.json ] && { log "server fatal before ready"; exit 1; }; sleep 30; done
[ -f $D/READY.json ] || { log "server never became ready"; exit 1; }
U=$(python3 -c "import json;print(json.load(open('$D/READY.json'))['url'])"); log "server ready at $U"
for i in $(seq 1 20); do curl -s --max-time 10 $U >/dev/null && break; sleep 15; done
cd /home/high-bandwith-cot/scripts/swe
/jfs/liuhanzuo/venvs/swebench/bin/python -u run_swe_agent.py --arm dense --url $U --output $NAME --ids $IDS --concurrency $CONC --max-calls 100 --task-hours 4
log "agent finished: $(cat /jfs/liuhanzuo/cot-research/swe/results/$NAME/SUMMARY.json 2>/dev/null | head -c 300)"
touch $D/STOP; log "STOP written"
