#!/usr/bin/env bash
# N-GPU job: self-distilled traces on an arbitrary prompt file + equations-only compression.
# Usage: MODEL=... DATA=/jfs/.../train.jsonl OUT=/jfs/.../dir NUM_GPUS=4 MAX_NEW=1024 bash distill_data.sh
set -euo pipefail
cd /home/high-bandwith-cot/scripts
export PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTHONDONTWRITEBYTECODE=1 HOME=/home
PY=/jfs/liuhanzuo/venvs/a3/bin/python
N=${NUM_GPUS:-4}; MODEL=${MODEL:?}; OUT=${OUT:?}; DATA=${DATA:?}; BS=${BATCH_SIZE:-128}; MAX_NEW=${MAX_NEW:-1024}
mkdir -p "$OUT" /scratch/gen
for i in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=$i $PY gsm8k_generate.py --model "$MODEL" --data "$DATA" --max-new-tokens $MAX_NEW \
    --batch-size $BS --shard $i --num-shards $N --output /scratch/gen/tr-shard$i.jsonl > /scratch/gen/tr-shard$i.log 2>&1 &
done
wait
for i in $(seq 0 $((N-1))); do tail -1 /scratch/gen/tr-shard$i.log; cp /scratch/gen/tr-shard$i.log "$OUT/"; done
cat /scratch/gen/tr-shard*.jsonl > "$OUT/traces-train.jsonl"
for i in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=$i $PY gsm8k_compress.py --model "$MODEL" --traces "$OUT/traces-train.jsonl" \
    --batch-size 96 --shard $i --num-shards $N --output /scratch/gen/eq-shard$i.jsonl > /scratch/gen/eq-shard$i.log 2>&1 &
done
wait
for i in $(seq 0 $((N-1))); do tail -1 /scratch/gen/eq-shard$i.log; cp /scratch/gen/eq-shard$i.log "$OUT/"; done
cat /scratch/gen/eq-shard*.jsonl > "$OUT/equations-train.jsonl"
$PY - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
for name in ("traces-train", "equations-train"):
    rows = [json.loads(l) for l in open(f"{out}/{name}.jsonl")]
    kept = [r for r in rows if r["correct"] and not r["truncated"]]
    print(json.dumps({"file": name, "rows": len(rows), "kept": len(kept),
                      "mean_tokens_kept": sum(r["completion_tokens"] for r in kept) / max(1, len(kept))}))
PY
