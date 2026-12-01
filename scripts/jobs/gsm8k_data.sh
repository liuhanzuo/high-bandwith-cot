#!/usr/bin/env bash
# N-GPU job: self-distilled GSM8K traces (train+test) and equations-only compression for one model.
# Usage: MODEL=/jfs/hf/Qwen/Qwen3.8-27B OUT=/jfs/.../gsm8k-27b NUM_GPUS=2 bash gsm8k_data.sh
set -euo pipefail
cd /home/high-bandwith-cot/scripts
export PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTHONDONTWRITEBYTECODE=1 HOME=/home
PY=/jfs/liuhanzuo/venvs/a3/bin/python
N=${NUM_GPUS:-2}; MODEL=${MODEL:?MODEL}; OUT=${OUT:?OUT}; BS=${BATCH_SIZE:-256}
mkdir -p "$OUT" /scratch/gen
for split in train test; do
  for i in $(seq 0 $((N-1))); do
    CUDA_VISIBLE_DEVICES=$i $PY gsm8k_generate.py --model "$MODEL" --data /jfs/liuhanzuo/datasets/gsm8k/$split.jsonl \
      --batch-size $BS --shard $i --num-shards $N --output /scratch/gen/$split-shard$i.jsonl > /scratch/gen/$split-shard$i.log 2>&1 &
  done
  wait
  for i in $(seq 0 $((N-1))); do tail -1 /scratch/gen/$split-shard$i.log; cp /scratch/gen/$split-shard$i.log "$OUT/"; done
  cat /scratch/gen/$split-shard*.jsonl > "$OUT/traces-$split.jsonl"
done
for i in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=$i $PY gsm8k_compress.py --model "$MODEL" --traces "$OUT/traces-train.jsonl" \
    --batch-size $BS --shard $i --num-shards $N --output /scratch/gen/eq-shard$i.jsonl > /scratch/gen/eq-shard$i.log 2>&1 &
done
wait
for i in $(seq 0 $((N-1))); do tail -1 /scratch/gen/eq-shard$i.log; cp /scratch/gen/eq-shard$i.log "$OUT/"; done
cat /scratch/gen/eq-shard*.jsonl > "$OUT/equations-train.jsonl"
$PY - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
for name in ("traces-train", "traces-test", "equations-train"):
    rows = [json.loads(l) for l in open(f"{out}/{name}.jsonl")]
    kept = [r for r in rows if r["correct"] and not r["truncated"]]
    print(json.dumps({"file": name, "rows": len(rows), "accuracy_or_kept": len(kept) / len(rows),
                      "mean_tokens_kept": sum(r["completion_tokens"] for r in kept) / max(1, len(kept))}))
PY
