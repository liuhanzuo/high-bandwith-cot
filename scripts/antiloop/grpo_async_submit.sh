#!/usr/bin/env bash
# Submit the GPU side of async GRPO (2026-12-07): NSERV 1-GPU server jobs (block_server.py --lora-watch, via
# submit_server_job.sh, names grpo-<run>a-g<i>) and one 1-GPU trainer job hbcot-grpo-<run>-train (grpo_async_train.py).
# Starts from checkpoint <grpo dir>/ckpt/v<FROM>: writes async/LATEST.json for it first, so servers never serve another
# policy. Refuses if all non-rsi-* jobs (running + queued) would exceed 12 B300. Usage: grpo_async_submit.sh PLAN FROM [NSERV=3]
set -uo pipefail
PLAN=$1; FROM=$2; NSERV=${3:-3}
URL=https://ml.xiaoaojianghu.fun; IMG=547641909884.dkr.ecr.ap-south-2.amazonaws.com/einsia-b300/devbox:0.1.1
read RUN GD BASE < <(python3 -c "import json,sys;p=json.load(open(sys.argv[1]));print(p['run'],p['grpo_dir'],','.join(p['base_lora']))" "$PLAN")
CK=$GD/ckpt/v$FROM
[ -f $CK/lora/adapter_model.safetensors ] || { echo "no checkpoint $CK"; exit 1; }
used=$(curl -s --max-time 30 -H "Authorization: Bearer $(cat /var/run/ml/token)" $URL/api/v1/jobs | python3 -c "
import json,sys
d=json.load(sys.stdin); jobs=d.get('jobs',d) if isinstance(d,dict) else d
print(sum(int(j.get('gpus') or 0)*int(j.get('nodes') or 1) for j in jobs
          if not str(j.get('name','')).startswith('rsi-') and j.get('state') in ('running','queued','pending','admitted','starting')))")
[ -n "$used" ] || { echo "could not read the job list"; exit 1; }
[ $((used+NSERV+1)) -le 12 ] || { echo "non-RSI jobs already use $used B300; $((NSERV+1)) more would exceed 12; not submitting"; exit 1; }
mkdir -p $GD/async
[ -f $GD/async/LATEST.json ] || python3 -c "import json,sys,time;json.dump({'version':int(sys.argv[2]),'lora':sys.argv[1]+'/lora','time':time.time()},open(sys.argv[3],'w'))" "$CK" "$FROM" "$GD/async/LATEST.json"
cat $GD/async/LATEST.json; echo
for i in $(seq 0 $((NSERV-1))); do
  bash /home/high-bandwith-cot/scripts/antiloop/submit_server_job.sh grpo-${RUN}a-g$i --lora $BASE --lora-watch $GD/async/LATEST.json --seed $((201+i))
done
JOB=hbcot-grpo-$RUN-train
cmd="export HOME=/home PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd /home/high-bandwith-cot; /jfs/liuhanzuo/venvs/a3/bin/python -u scripts/antiloop/grpo_async_train.py --plan $PLAN --init-ckpt $CK --init-version $FROM --controllers p0,p1 >> $GD/async/train.log 2>&1"
python3 -c "import json,sys;print(json.dumps({'name':sys.argv[1],'nodes':1,'gpus':1,'retries':0,'idle_minutes':240,'group':'navers-model-rsi-others','image':sys.argv[2],'command':['bash','-c',sys.argv[3]]}))" "$JOB" "$IMG" "$cmd" > /tmp/$JOB.json
curl -s --max-time 30 -X POST -H "Authorization: Bearer $(cat /var/run/ml/token)" -H 'Content-Type: application/json' $URL/api/v1/jobs --data @/tmp/$JOB.json | head -c 200; echo
