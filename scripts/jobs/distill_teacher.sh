#!/usr/bin/env bash
# N-GPU job: teacher completions for one input file with scripts/distill_chat.py (sharded, one shard per GPU).
# Usage: distill_teacher.sh TEACHER INPUT OUTPUT MAX_NEW MAX_CONTEXT   (NUM_GPUS from env, default 1)
set -euo pipefail
TEACHER=$1; IN=$2; OUT=$3; MAXNEW=$4; MAXCTX=$5
cd /home/high-bandwith-cot
export HOME=/home PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/jfs/liuhanzuo/venvs/a3/bin/python; N=${NUM_GPUS:-1}; TMP=/scratch/teacher-$(basename $OUT .jsonl)
mkdir -p $TMP "$(dirname $OUT)"
pids=()
for i in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=$i $PY scripts/distill_chat.py --teacher $TEACHER --data $IN --output $TMP/part-$i.jsonl \
    --max-new-tokens $MAXNEW --max-context $MAXCTX --shard $i --num-shards $N > $TMP/part-$i.log 2>&1 &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait $p || status=1; done      # fail the job if any shard failed
for i in $(seq 0 $((N-1))); do tail -1 $TMP/part-$i.log; cp $TMP/part-$i.log "${OUT%.jsonl}.part-$i.log"; done
[ $status -eq 0 ] || { echo "a shard failed"; exit 1; }
cat $TMP/part-*.jsonl > $OUT
$PY - "$OUT" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
ok = [r for r in rows if not r["truncated"] and r["correct"]]
print(json.dumps({"file": sys.argv[1], "rows": len(rows), "kept": len(ok),
                  "mean_completion": sum(r["completion_tokens"] for r in ok) / max(1, len(ok))}))
PY
