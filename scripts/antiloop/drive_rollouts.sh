#!/usr/bin/env bash
# Anti-loop rollouts: run the image prefetcher (background) and the agent; servers (started with serve_local.sh /
# submit_server_job.sh) join as soon as their READY.json appears. At the end: STOP to every server, stop the
# prefetcher, write ANALYSIS.json.
# Usage: [PREFETCH_ARGS="--ahead 110"] drive_rollouts.sh RUN TASKS SERVER_NAMES(comma-separated) [run_gym_agent.py args, e.g. --loop-nudge 3]
set -uo pipefail
RUN=$1; TASKS=$2; NAMES=$3; shift 3
S=/jfs/liuhanzuo/cot-research/swe/serve; R=/jfs/liuhanzuo/cot-research/antiloop/rollouts/$RUN; L=/jfs/liuhanzuo/cot-research/antiloop/logs
mkdir -p $R $L
PY=/jfs/liuhanzuo/venvs/swebench/bin/python; cd /home/high-bandwith-cot/scripts/antiloop
log(){ echo "$(date -u +%FT%H:%M:%S) $*"; }
rm -f $R/PREFETCH_DONE.json
setsid nohup $PY -u prefetch_gym.py --tasks $TASKS --run-dir $R ${PREFETCH_ARGS:-} > $L/prefetch_$RUN.log 2>&1 < /dev/null &
PF=$!; log "prefetcher pid $PF (log $L/prefetch_$RUN.log)"
$PY -u run_gym_agent.py --servers $NAMES --tasks $TASKS --output $RUN --concurrency 24 --max-calls 100 --task-hours 4 "$@"
log "agent finished: $(head -c 400 $R/SUMMARY.json 2>/dev/null)"
for n in ${NAMES//,/ }; do touch $S/$n/STOP; done; log "STOP written to $NAMES"
kill $PF 2>/dev/null; log "prefetcher $PF stopped"
$PY analyze_rollouts.py $R --json $R/ANALYSIS.json > /dev/null 2>&1; log "analysis in $R/ANALYSIS.json"
