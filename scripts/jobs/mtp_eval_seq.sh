#!/usr/bin/env bash
# Evaluate a trained MTP head with the standard tests, one after another (single GPU with >= ~60 GiB free, or a job).
# Usage: mtp_eval_seq.sh <dir with mtp_head.pt>   -> chain-eval.json, swe-offline.json, adaptive-k4.json (+ .log each)
set -uo pipefail
D=${1:?dir}; W=$D/mtp_head.pt
cd /home/high-bandwith-cot
export HOME=/home PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/jfs/liuhanzuo/venvs/a3/bin/python
$PY -u scripts/mtp_chain_eval.py --mtp-weights $W --ks 2 3 4 --output $D/chain-eval.json > $D/chain-eval.log 2>&1
$PY -u scripts/swe_offline_eval.py --mtp-weights $W --checkpoints /jfs/liuhanzuo/cot-research/gsm8k/blocks-27b-gen-mtp-k2 \
  --output $D/swe-offline.json > $D/swe-offline.log 2>&1
$PY -u scripts/adaptive_k_eval.py --mtp-weights $W --kmax 4 --taus 0.9 0.7 --output $D/adaptive-k4.json > $D/adaptive-k4.log 2>&1
echo done > $D/EVAL_DONE
