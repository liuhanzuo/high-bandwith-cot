#!/usr/bin/env bash
# Cluster AR server for the anti-loop rollouts: one 1-GPU job hbcot-antiloop-NAME running scripts/jobs/swe_server.sh.
# Refuses if all non-rsi-* jobs (running + queued) would exceed 12 B300 (user rule 12-07). The agent on the dev box reads READY.json.
# Usage: [MODE=mtp-noverify] submit_server_job.sh NAME [extra block_server args, e.g. --temperature 1.0 --top-p 0.95 --top-k 40]
set -uo pipefail
NAME=$1; shift; EXTRA="$*"
URL=https://ml.xiaoaojianghu.fun; IMG=547641909884.dkr.ecr.ap-south-2.amazonaws.com/einsia-b300/devbox:0.1.1
JOB=hbcot-$NAME
used=$(curl -s --max-time 30 -H "Authorization: Bearer $(cat /var/run/ml/token)" $URL/api/v1/jobs | python3 -c "
import json,sys
d=json.load(sys.stdin); jobs=d.get('jobs',d) if isinstance(d,dict) else d
print(sum(int(j.get('gpus') or 0)*int(j.get('nodes') or 1) for j in jobs
          if not str(j.get('name','')).startswith('rsi-') and j.get('state') in ('running','queued','pending','admitted','starting')))")
[ -n "$used" ] || { echo "could not read the job list"; exit 1; }
[ $((used+1)) -le 12 ] || { echo "non-RSI jobs already use $used B300; not submitting"; exit 1; }
rm -f /jfs/liuhanzuo/cot-research/swe/serve/$NAME/{READY.json,STOP,FATAL.json}
cmd="export HOME=/home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; bash /home/high-bandwith-cot/scripts/jobs/swe_server.sh $NAME ${MODE:-ar} --port 8720 $EXTRA"
python3 -c "import json,sys;print(json.dumps({'name':sys.argv[1],'nodes':1,'gpus':1,'retries':0,'idle_minutes':240,'group':'navers-model-rsi-others','priority':int(sys.argv[4]),'image':sys.argv[2],'command':['bash','-c',sys.argv[3]]}))" "$JOB" "$IMG" "$cmd" "${PRIORITY:-3}" > /tmp/$JOB.json
curl -s --max-time 30 -X POST -H "Authorization: Bearer $(cat /var/run/ml/token)" -H 'Content-Type: application/json' $URL/api/v1/jobs --data @/tmp/$JOB.json | head -c 400; echo
