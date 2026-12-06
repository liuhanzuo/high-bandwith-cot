#!/usr/bin/env bash
# N-GPU job: compress Qwen3-8B's correct GSM8K train traces into equations-only form.
set -euo pipefail
cd /home/high-bandwith-cot/scripts
export PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTHONDONTWRITEBYTECODE=1
N=${NUM_GPUS:-2}; OUT=/jfs/liuhanzuo/cot-research/gsm8k
mkdir -p /scratch/gen
for i in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=$i /jfs/liuhanzuo/venvs/a3/bin/python gsm8k_compress.py \
    --traces $OUT/qwen3-8b-nothink-train.jsonl --shard $i --num-shards $N \
    --output /scratch/gen/eq-shard$i.jsonl > /scratch/gen/eq-shard$i.log 2>&1 &
done
wait
for i in $(seq 0 $((N-1))); do tail -1 /scratch/gen/eq-shard$i.log; cp /scratch/gen/eq-shard$i.log $OUT/; done
cat /scratch/gen/eq-shard*.jsonl > $OUT/qwen3-8b-equations-train.jsonl
