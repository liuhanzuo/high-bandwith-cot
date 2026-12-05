#!/usr/bin/env bash
# Sandbox devbox driver (2026-12-05): the 27B servers run as separate 1-GPU cluster jobs (submit_server_job.sh); this
# devbox runs the memory watchdog, the image prefetcher, the agent and all sandboxes, so a runaway sandbox can only
# hit this devbox. At the end: STOP to its servers, stop prefetcher and watchdog.
# Usage: sbx_driver.sh RUN TASKS SERVER_NAMES(comma) TAG [extra run_gym_agent.py args]
set -uo pipefail
RUN=$1; TASKS=$2; NAMES=$3; TAG=$4; shift 4
PY=/jfs/liuhanzuo/venvs/swebench/bin/python
L=/jfs/liuhanzuo/cot-research/antiloop/logs/sbx-$TAG; R=/jfs/liuhanzuo/cot-research/antiloop/rollouts/$RUN
S=/jfs/liuhanzuo/cot-research/swe/serve; DONE=$R/PREFETCH_DONE.$TAG.json
mkdir -p /scratch/gym/img /scratch/gym/tmp /scratch/gym/oomkills $L $R
log(){ echo "$(date -u +%FT%H:%M:%S) $*"; }
cd /home/high-bandwith-cot/scripts/antiloop
$PY -u mem_watchdog.py --log $L/watchdog.log > $L/watchdog.out 2>&1 < /dev/null &
WD=$!
rm -f $DONE
$PY -u prefetch_gym.py --tasks $TASKS --run-dir $R --ahead 48 --workers 6 --done-file $DONE > $L/prefetch.log 2>&1 < /dev/null &
PF=$!
log "host $(hostname) watchdog $WD prefetcher $PF servers $NAMES"
$PY -u run_gym_agent.py --servers $NAMES --tasks $TASKS --output $RUN --max-calls 100 --task-hours 4 --prefetch-done $DONE "$@" \
  > $L/agent.log 2>&1
log "agent exited: $(tail -1 $L/agent.log | head -c 300)"
for n in ${NAMES//,/ }; do touch $S/$n/STOP; done
kill $PF $WD 2>/dev/null
log "done"
