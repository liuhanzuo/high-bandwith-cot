#!/usr/bin/env bash
# Sandbox dev box side of GRPO (2026-12-07): memory watchdog + grpo_rollouts.py for one part of the plan.
# Usage: grpo_driver.sh PLAN PART PARTS [grpo_rollouts.py args]   (logs: antiloop/logs/grpo-<run>-p<PART>/)
set -uo pipefail
PLAN=$1; PART=$2; PARTS=$3; shift 3
PY=/jfs/liuhanzuo/venvs/swebench/bin/python
RUN=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['run'])" "$PLAN")
L=/jfs/liuhanzuo/cot-research/antiloop/logs/grpo-$RUN-p$PART
mkdir -p /scratch/gym/img /scratch/gym/tmp /scratch/gym/oomkills $L
cd /home/high-bandwith-cot/scripts/antiloop
$PY -u mem_watchdog.py --log $L/watchdog.log > $L/watchdog.out 2>&1 < /dev/null &
WD=$!
echo "$(date -u +%FT%H:%M:%S) host $(hostname) watchdog $WD" >> $L/rollouts.log
$PY -u grpo_rollouts.py --plan "$PLAN" --part $PART --parts $PARTS "$@" >> $L/rollouts.log 2>&1 < /dev/null
echo "$(date -u +%FT%H:%M:%S) controller exited $?" >> $L/rollouts.log
kill $WD 2>/dev/null
