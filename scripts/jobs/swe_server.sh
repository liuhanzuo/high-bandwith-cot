#!/usr/bin/env bash
# 1-GPU job: block-decoding chat server for the SWE-bench agent. Usage: swe_server.sh NAME MODE [server args]
set -euo pipefail
NAME=${1:?NAME}; MODE=${2:?MODE}; shift 2
cd /home/high-bandwith-cot
export HOME=/home PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=/jfs/liuhanzuo/cot-research/swe/serve/$NAME
mkdir -p "$D"; rm -f "$D/READY.json" "$D/STOP"
/jfs/liuhanzuo/venvs/a3/bin/python -u scripts/swe/block_server.py --mode "$MODE" --ready-file "$D/READY.json" "$@" 2>&1 \
  | grep --line-buffered -v "Loading weights\|FutureWarning\|outputs = func\|causal_conv1d" | tee "$D/server.log"
