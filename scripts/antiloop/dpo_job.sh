#!/usr/bin/env bash
# 1-GPU cluster job: build anti-loop DPO pairs (fork states + natural DeLoop pairs) and train a LoRA on the 27B backbone.
# Usage: dpo_job.sh ROUND FORKRUNS(comma) [dpo_train.py args]   -> /jfs/liuhanzuo/cot-research/antiloop/dpo/<ROUND>/
set -uo pipefail
ROUND=$1; FORKS=$2; shift 2
export HOME=/home PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
O=/jfs/liuhanzuo/cot-research/antiloop/dpo/$ROUND; mkdir -p $O
cd /home/high-bandwith-cot/scripts/antiloop
/jfs/liuhanzuo/venvs/swebench/bin/python build_dpo_pairs.py --forks ${FORKS//,/ } --deloop gym1000-ar-nudge3 \
  --output $O/pairs.jsonl > $O/pairs.log 2>&1 || { cat $O/pairs.log; exit 1; }
cat $O/pairs.log
/jfs/liuhanzuo/venvs/a3/bin/python -u dpo_train.py --pairs $O/pairs.jsonl --output-dir $O "$@" > $O/train.log 2>&1
echo "train exit $?"; tail -2 $O/train.log
