#!/usr/bin/env bash
# 1-GPU job: GRPO-style RL for a K-slot block CoT checkpoint. Usage: gsm8k_block_rl.sh TAG INIT_DIR K [extra args]
set -euo pipefail
TAG=${1:?TAG}; INIT=${2:?INIT_DIR}; K=${3:?K}; shift 3
cd /home/high-bandwith-cot
export PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTHONDONTWRITEBYTECODE=1
OUT=/jfs/liuhanzuo/cot-research/gsm8k/rl-$TAG
mkdir -p "$OUT"
/jfs/liuhanzuo/venvs/a3/bin/python scripts/gsm8k_block_rl.py --init-dir "$INIT" --k "$K" --output-dir "$OUT" "$@" 2>&1 \
  | grep --line-buffered -v "Loading weights\|FutureWarning\|outputs = func" | tee "$OUT/train.log"
