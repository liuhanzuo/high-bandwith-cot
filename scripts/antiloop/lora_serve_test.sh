#!/usr/bin/env bash
# 1-GPU job: start block_server in AR mode with a merged LoRA, send one agent-style request, print the reply, exit.
# Usage: lora_serve_test.sh LORA_DIR
set -uo pipefail
LORA=$1; N=antiloop-loratest-${ML_JOB_NAME:-x}; S=/jfs/liuhanzuo/cot-research/swe/serve/$N; mkdir -p $S; rm -f $S/READY.json
cd /home/high-bandwith-cot
export HOME=/home PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/jfs/liuhanzuo/venvs/a3/bin/python -u scripts/swe/block_server.py --mode ar --port 8720 --ready-file $S/READY.json --lora $LORA > $S/server.log 2>&1 &
SRV=$!
for i in $(seq 1 80); do [ -f $S/READY.json ] && break; kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 $S/server.log; exit 1; }; sleep 10; done
U=$(python3 -c "import json;print(json.load(open('$S/READY.json'))['url'])"); echo "ready $U"
/jfs/liuhanzuo/venvs/swebench/bin/python - "$U" <<'PY'
import sys; sys.path.insert(0, '/home/high-bandwith-cot/scripts/swe')
import run_swe_agent as A
msgs = [dict(role='system', content=A.SYSTEM_BASE),
        dict(role='user', content=A.TASK.format(problem='`utils.add(2, 3)` returns 6 instead of 5.'))]
v = A.post(sys.argv[1] + '/v1/chat/completions', dict(model='m', messages=msgs, tools=A.TOOLS, stream=False), timeout=600)
print('REPLY:', v['choices'][0]['message']['content'][:600])
PY
kill $SRV; wait $SRV 2>/dev/null; echo done
