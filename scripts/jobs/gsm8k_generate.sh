#!/usr/bin/env bash
# 4-GPU job: Qwen3-8B non-thinking CoT on GSM8K train (self-distillation) and test (AR baseline).
set -euo pipefail
cd /home/high-bandwith-cot
export PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTHONDONTWRITEBYTECODE=1
PY=/jfs/liuhanzuo/venvs/a3/bin/python
OUT=/jfs/liuhanzuo/cot-research/gsm8k
mkdir -p "$OUT" /scratch/gen
N=${NUM_GPUS:-4}
for split in train test; do
  for i in $(seq 0 $((N-1))); do
    CUDA_VISIBLE_DEVICES=$i $PY scripts/gsm8k_generate.py --data /jfs/liuhanzuo/datasets/gsm8k/$split.jsonl \
      --shard $i --num-shards $N --output /scratch/gen/$split-shard$i.jsonl > /scratch/gen/$split-shard$i.log 2>&1 &
  done
  wait
  for i in $(seq 0 $((N-1))); do tail -1 /scratch/gen/$split-shard$i.log; done
  cat /scratch/gen/$split-shard*.jsonl > "$OUT/qwen3-8b-nothink-$split.jsonl"
  cp /scratch/gen/$split-shard*.log "$OUT/"
done
$PY - <<'PY'
import json
for split in ("train", "test"):
    rows = [json.loads(l) for l in open(f"/jfs/liuhanzuo/cot-research/gsm8k/qwen3-8b-nothink-{split}.jsonl")]
    acc = sum(r["correct"] for r in rows) / len(rows)
    toks = sum(r["completion_tokens"] for r in rows) / len(rows)
    print(json.dumps({"split": split, "count": len(rows), "accuracy": acc, "mean_completion_tokens": toks,
                      "truncated": sum(r["truncated"] for r in rows)}))
PY
