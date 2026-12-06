#!/usr/bin/env bash
# 1-GPU cluster job: self-contained anti-loop rollout worker (2026-12-04; keeps the agent, sandboxes and image builds
# off the shared devboxes). Installs singularity, starts an AR block server on the job's GPU, prefetches + validates the
# SWE-Gym images of its shard on the job's local disk, runs the agent on that shard, then stops the server and exits.
# Shard SHARD of N = tasks whose index in the list is SHARD mod N; results go to the shared rollout dir (rerun-safe).
# Usage (job command): bash rollout_job.sh SHARD N RUN [extra run_gym_agent.py args]
#   env: CONC (tasks in flight, default 8), PF_WORKERS (3), PF_AHEAD (16), LIMIT (first k tasks of the shard; smoke test)
set -uo pipefail
SHARD=$1; N=$2; RUN=$3; shift 3
CONC=${CONC:-8}; PF_WORKERS=${PF_WORKERS:-3}; PF_AHEAD=${PF_AHEAD:-16}; LIMIT=${LIMIT:-0}
export HOME=/home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
A=/home/high-bandwith-cot/scripts/antiloop; PY=/jfs/liuhanzuo/venvs/swebench/bin/python
TASKS=${TASKS:-/jfs/liuhanzuo/cot-research/antiloop/tasks/gym1000_s20261204.json}
R=/jfs/liuhanzuo/cot-research/antiloop/rollouts/$RUN; L=/jfs/liuhanzuo/cot-research/antiloop/logs/job-$RUN-s$SHARD
NAME=antiloop-$RUN-s$SHARD; S=/jfs/liuhanzuo/cot-research/swe/serve/$NAME; DONE=$R/PREFETCH_DONE.s$SHARD.json
mkdir -p $L $R /scratch/gym/img /scratch/gym/tmp /scratch/antiloop
log(){ echo "$(date -u +%FT%H:%M:%S) $*"; }
python3 - "$TASKS" $SHARD $N $LIMIT > /scratch/antiloop/tasks.json <<'PY'
import json, sys
ids = json.load(open(sys.argv[1])); s, n, k = map(int, sys.argv[2:5])
mine = [i for j, i in enumerate(ids) if j % n == s]
print(json.dumps(mine[:k] if k else mine))
PY
log "shard $SHARD/$N: $(python3 -c "import json;print(len(json.load(open('/scratch/antiloop/tasks.json'))))") tasks; host $(hostname)"
( sudo -n apt-get update -qq && sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq -o Dpkg::Options::=--force-confold \
    singularity-container skopeo ) > $L/apt.log 2>&1 || { log "apt failed"; tail -5 $L/apt.log; exit 1; }
log "singularity $(singularity --version)"
rm -f $S/READY.json $S/STOP $S/FATAL.json $DONE
bash /home/high-bandwith-cot/scripts/jobs/swe_server.sh $NAME ar --port 8720 > $L/server.out 2>&1 &
SRV=$!
cd $A
$PY -u prefetch_gym.py --tasks /scratch/antiloop/tasks.json --run-dir $R --ahead $PF_AHEAD --workers $PF_WORKERS \
    --done-file $DONE > $L/prefetch.log 2>&1 &
PF=$!
log "server shell $SRV, prefetcher $PF"
$PY -u run_gym_agent.py --servers $NAME --tasks /scratch/antiloop/tasks.json --output $RUN --concurrency $CONC \
    --max-calls 100 --task-hours 4 --prefetch-done $DONE "$@" > $L/agent.log 2>&1
log "agent exited: $(tail -1 $L/agent.log | head -c 300)"
touch $S/STOP; kill $PF 2>/dev/null
for i in $(seq 1 20); do kill -0 $SRV 2>/dev/null || break; sleep 3; done; kill $SRV 2>/dev/null
log "done"
