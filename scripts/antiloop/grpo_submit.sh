#!/usr/bin/env bash
# Submit the GPU side of GRPO (grpo_job.py) as one cluster job hbcot-grpo-<run> with one GPU per PLAN server.
# Refuses if all non-rsi-* jobs (running + queued) would exceed 12 B300 (user rule 12-07). Usage: grpo_submit.sh PLAN
set -uo pipefail
PLAN=$1
URL=https://ml.xiaoaojianghu.fun; IMG=547641909884.dkr.ecr.ap-south-2.amazonaws.com/einsia-b300/devbox:0.1.1
read RUN GPUS GD < <(python3 -c "import json,sys;p=json.load(open(sys.argv[1]));print(p['run'],len(p['servers']),p['grpo_dir'])" "$PLAN")
JOB=hbcot-grpo-$RUN
used=$(curl -s --max-time 30 -H "Authorization: Bearer $(cat /var/run/ml/token)" $URL/api/v1/jobs | python3 -c "
import json,sys
d=json.load(sys.stdin); jobs=d.get('jobs',d) if isinstance(d,dict) else d
print(sum(int(j.get('gpus') or 0)*int(j.get('nodes') or 1) for j in jobs
          if not str(j.get('name','')).startswith('rsi-') and j.get('state') in ('running','queued','pending','admitted','starting')))")
[ -n "$used" ] || { echo "could not read the job list"; exit 1; }
[ $((used+GPUS)) -le 12 ] || { echo "non-RSI jobs already use $used B300; $GPUS more would exceed 12; not submitting"; exit 1; }
mkdir -p $GD
cmd="export HOME=/home PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd /home/high-bandwith-cot; /jfs/liuhanzuo/venvs/a3/bin/python -u scripts/antiloop/grpo_job.py --plan $PLAN >> $GD/job.log 2>&1"
python3 -c "import json,sys;print(json.dumps({'name':sys.argv[1],'nodes':1,'gpus':int(sys.argv[4]),'retries':0,'idle_minutes':240,'group':'navers-model-rsi-others','image':sys.argv[2],'command':['bash','-c',sys.argv[3]]}))" "$JOB" "$IMG" "$cmd" "$GPUS" > /tmp/$JOB.json
curl -s --max-time 30 -X POST -H "Authorization: Bearer $(cat /var/run/ml/token)" -H 'Content-Type: application/json' $URL/api/v1/jobs --data @/tmp/$JOB.json | head -c 400; echo
