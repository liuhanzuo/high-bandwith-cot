#!/usr/bin/env bash
# 1-GPU cluster job: branch sampling at loop states (fork_sample.py) with its own AR server (high temperature for diverse
# alternatives) and its own sandboxes on the job's local disk. Exits when its shard of loop states is done.
# Usage (job command): bash fork_job.sh SHARD N RUN [fork_sample.py args, e.g. --limit 2]
#   env: TEMP (server temperature, default 1.0), TOPP (0.95), TOPK (40), ROLLOUTS (gym1000-ar-nudge3)
set -uo pipefail
SHARD=$1; N=$2; RUN=$3; shift 3
TEMP=${TEMP:-1.0}; TOPP=${TOPP:-0.95}; TOPK=${TOPK:-40}; ROLLOUTS=${ROLLOUTS:-gym1000-ar-nudge3}
export HOME=/home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
A=/home/high-bandwith-cot/scripts/antiloop; PY=/jfs/liuhanzuo/venvs/swebench/bin/python
TAG=${ML_JOB_NAME:-fork-$RUN-s$SHARD}
L=/jfs/liuhanzuo/cot-research/antiloop/logs/job-$TAG; NAME=antiloop-$TAG; S=/jfs/liuhanzuo/cot-research/swe/serve/$NAME
mkdir -p $L /scratch/gym/img /scratch/gym/tmp
log(){ echo "$(date -u +%FT%H:%M:%S) $*"; }
log "fork shard $SHARD/$N run $RUN on $(hostname)"
( sudo -n apt-get update -qq && sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq -o Dpkg::Options::=--force-confold \
    singularity-container skopeo ) > $L/apt.log 2>&1 || { log "apt failed"; tail -5 $L/apt.log; exit 1; }
rm -f $S/READY.json $S/STOP $S/FATAL.json
bash /home/high-bandwith-cot/scripts/jobs/swe_server.sh $NAME ar --port 8720 --temperature $TEMP --top-p $TOPP --top-k $TOPK > $L/server.out 2>&1 &
SRV=$!
for i in $(seq 1 120); do [ -f $S/READY.json ] && break; [ -f $S/FATAL.json ] && { log "server fatal"; exit 1; }; sleep 15; done
[ -f $S/READY.json ] || { log "server never ready"; exit 1; }
U=$(python3 -c "import json;print(json.load(open('$S/READY.json'))['url'])"); log "server ready at $U"
cd $A
$PY -u fork_sample.py --rollouts $ROLLOUTS --run $RUN --url $U --shard $SHARD --num-shards $N "$@" > $L/fork.log 2>&1
log "fork_sample exited: $(tail -1 $L/fork.log | head -c 300)"
touch $S/STOP
for i in $(seq 1 20); do kill -0 $SRV 2>/dev/null || break; sleep 3; done; kill $SRV 2>/dev/null
log "done"
