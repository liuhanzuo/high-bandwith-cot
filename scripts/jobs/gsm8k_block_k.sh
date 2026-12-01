#!/usr/bin/env bash
# 1-GPU job: train + evaluate K-slot block CoT on GSM8K. Usage: gsm8k_block_k.sh K TAG [extra args]
# TAG "indep" keeps the original output path blocks-k$K; other tags write blocks-$TAG-k$K.
set -euo pipefail
K=${1:?K}; TAG=${2:?TAG}; shift 2
cd /home/high-bandwith-cot
export PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTHONDONTWRITEBYTECODE=1
if [ "$TAG" = indep ]; then OUT=/jfs/liuhanzuo/cot-research/gsm8k/blocks-k$K; else OUT=/jfs/liuhanzuo/cot-research/gsm8k/blocks-$TAG-k$K; fi
mkdir -p "$OUT"
/jfs/liuhanzuo/venvs/a3/bin/python scripts/gsm8k_block_train.py --k "$K" --output-dir "$OUT" "$@" 2>&1 | tee "$OUT/train.log"
