#!/usr/bin/env bash
# Submit a 1-GPU platform job running CMD (bash -c, from /home/high-bandwith-cot, a3 venv on PATH as $PY), output to LOG
# (2026-12-09, e.g. scripts/antiloop/hyb_kl_where.py runs). Refuses if non-rsi-* jobs (running + queued) would exceed
# 12 B300 (user rule 12-07).
# Usage: gpu_job_submit.sh JOB LOG 'CMD'     e.g. gpu_job_submit.sh hbcot-klwhere2 $D/run3.log '$PY -u scripts/...'
set -uo pipefail
JOB=$1; LOG=$2; CMD=$3
URL=https://ml.xiaoaojianghu.fun; IMG=547641909884.dkr.ecr.ap-south-2.amazonaws.com/einsia-b300/devbox:0.1.1
used=$(curl -s --max-time 30 -H "Authorization: Bearer $(cat /var/run/ml/token)" $URL/api/v1/jobs | python3 -c "
import json,sys
d=json.load(sys.stdin); jobs=d.get('jobs',d) if isinstance(d,dict) else d
print(sum(int(j.get('gpus') or 0)*int(j.get('nodes') or 1) for j in jobs
          if not str(j.get('name','')).startswith('rsi-') and j.get('state') in ('running','queued','pending','admitted','starting')))")
[ -n "$used" ] || { echo "could not read the job list"; exit 1; }
[ $((used+1)) -le 12 ] || { echo "non-RSI jobs already use $used B300; not submitting"; exit 1; }
mkdir -p "$(dirname "$LOG")"
cmd="export HOME=/home PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PY=/jfs/liuhanzuo/venvs/a3/bin/python; cd /home/high-bandwith-cot; ( $CMD ) > $LOG 2>&1"
python3 -c "import json,sys;print(json.dumps({'name':sys.argv[1],'nodes':1,'gpus':1,'retries':0,'idle_minutes':120,'group':'navers-model-rsi-others','image':sys.argv[2],'command':['bash','-c',sys.argv[3]]}))" "$JOB" "$IMG" "$cmd" > /tmp/$JOB.json
echo "$cmd" | cut -c1-600
curl -s --max-time 30 -X POST -H "Authorization: Bearer $(cat /var/run/ml/token)" -H 'Content-Type: application/json' $URL/api/v1/jobs --data @/tmp/$JOB.json | head -c 200; echo
