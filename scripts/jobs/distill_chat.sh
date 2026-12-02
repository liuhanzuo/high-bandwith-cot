#!/usr/bin/env bash
# N-GPU job: Qwen3.8-27B non-thinking self-distillation of chat prompts (tulu) and agentic contexts (SWE-smith).
set -euo pipefail
cd /home/high-bandwith-cot
export HOME=/home PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTHONDONTWRITEBYTECODE=1
PY=/jfs/liuhanzuo/venvs/a3/bin/python; N=${NUM_GPUS:-2}; IN=/jfs/liuhanzuo/datasets/general-mix; OUT=/jfs/liuhanzuo/cot-research/general-27b
mkdir -p $OUT /scratch/gen
for spec in tulu_prompts:2048:4000 swe_smith_contexts:1024:12000; do
  IFS=: read name maxnew maxctx <<< "$spec"
  [ -s $OUT/$name.distilled.jsonl ] && { echo "skip $name (done)"; continue; }
  for i in $(seq 0 $((N-1))); do
    CUDA_VISIBLE_DEVICES=$i $PY scripts/distill_chat.py --data $IN/$name.jsonl --output /scratch/gen/$name-$i.jsonl \
      --max-new-tokens $maxnew --max-context $maxctx --shard $i --num-shards $N > /scratch/gen/$name-$i.log 2>&1 &
  done
  wait
  for i in $(seq 0 $((N-1))); do tail -1 /scratch/gen/$name-$i.log; cp /scratch/gen/$name-$i.log $OUT/; done
  cat /scratch/gen/$name-*.jsonl > $OUT/$name.distilled.jsonl
done
$PY - <<'PY'
import json
for name in ("tulu_prompts", "swe_smith_contexts"):
    rows = [json.loads(l) for l in open(f"/jfs/liuhanzuo/cot-research/general-27b/{name}.distilled.jsonl")]
    ok = [r for r in rows if not r["truncated"]]
    print(json.dumps({"file": name, "rows": len(rows), "not_truncated": len(ok),
                      "mean_completion": sum(r["completion_tokens"] for r in ok) / max(1, len(ok)),
                      "mean_prompt": sum(r["prompt_tokens"] for r in ok) / max(1, len(ok))}))
PY
