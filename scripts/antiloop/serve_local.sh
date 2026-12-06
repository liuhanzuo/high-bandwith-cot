#!/usr/bin/env bash
# Dev-box AR server for the anti-loop rollouts on one free local GPU (scripts/jobs/swe_server.sh, not modified).
# Usage: serve_local.sh NAME GPU PORT [block_server args, e.g. --session-budget-gib 30 --token-budget 600000]
set -uo pipefail
NAME=$1; GPU=$2; PORT=$3; shift 3
L=/jfs/liuhanzuo/cot-research/antiloop/logs; mkdir -p $L
CUDA_VISIBLE_DEVICES=$GPU setsid nohup bash /home/high-bandwith-cot/scripts/jobs/swe_server.sh $NAME ar --port $PORT "$@" \
  > $L/server_$NAME.out 2>&1 < /dev/null &
echo "server $NAME on GPU $GPU port $PORT: shell pid $!"
