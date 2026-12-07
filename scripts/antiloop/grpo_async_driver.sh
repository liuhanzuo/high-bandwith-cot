#!/usr/bin/env bash
# Sandbox dev box side of async GRPO (2026-12-07): memory watchdog + grpo_async_rollouts.py; at the end STOP to its servers.
# Usage: grpo_async_driver.sh PLAN NAME SERVERS(comma) FROM_STEP TAKE OF [grpo_async_rollouts.py args]
set -uo pipefail
PLAN=$1; NAME=$2; SERVERS=$3; FROM=$4; TAKE=$5; OF=$6; shift 6
PY=/jfs/liuhanzuo/venvs/swebench/bin/python
RUN=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['run'])" "$PLAN")
L=/jfs/liuhanzuo/cot-research/antiloop/logs/grpo-$RUN-async-$NAME; S=/jfs/liuhanzuo/cot-research/swe/serve
mkdir -p /scratch/gym/img /scratch/gym/tmp /scratch/gym/oomkills $L
cd /home/high-bandwith-cot/scripts/antiloop
$PY -u mem_watchdog.py --log $L/watchdog.log > $L/watchdog.out 2>&1 < /dev/null &
WD=$!
echo "$(date -u +%FT%H:%M:%S) host $(hostname) watchdog $WD" >> $L/rollouts.log
$PY -u grpo_async_rollouts.py --plan "$PLAN" --name $NAME --servers $SERVERS --from-step $FROM --take $TAKE --of $OF "$@" \
  >> $L/rollouts.log 2>&1 < /dev/null
echo "$(date -u +%FT%H:%M:%S) controller exited $?" >> $L/rollouts.log
for n in ${SERVERS//,/ }; do touch $S/$n/STOP; done
kill $WD 2>/dev/null
