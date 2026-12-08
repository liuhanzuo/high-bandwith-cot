#!/usr/bin/env bash
# Submit scripts/antiloop/comp_distill_swe.py (or TRAINER=hyb_distill_swe.py) as a 1-GPU platform job JOB writing OUT (2026-12-08).
# Refuses if non-rsi-* jobs (running + queued) would exceed 12 B300 (user rule 12-07), or if OUT already has weights.
# Usage: [TRAINER=hyb_distill_swe.py] comp_distill_submit.sh JOB OUT [trainer args, globs quoted]
# e.g. on-policy round 1: comp_distill_submit.sh hbcot-comp-distill-on1 $M/comp-swe-k2-on1 --init-dir $M/comp-swe-k2 \
#        --train-runs 'grpo-c2on1-async/g*/*' --holdout $A/tasks/comp_check40.json --eval2-runs 'grpo-c2d1-async/g*/*'
set -uo pipefail
JOB=$1; OUT=$2; shift 2
URL=https://ml.xiaoaojianghu.fun; IMG=547641909884.dkr.ecr.ap-south-2.amazonaws.com/einsia-b300/devbox:0.1.1
[ -e $OUT/lora ] && { echo "$OUT/lora exists"; exit 1; }
used=$(curl -s --max-time 30 -H "Authorization: Bearer $(cat /var/run/ml/token)" $URL/api/v1/jobs | python3 -c "
import json,sys
d=json.load(sys.stdin); jobs=d.get('jobs',d) if isinstance(d,dict) else d
print(sum(int(j.get('gpus') or 0)*int(j.get('nodes') or 1) for j in jobs
          if not str(j.get('name','')).startswith('rsi-') and j.get('state') in ('running','queued','pending','admitted','starting')))")
[ -n "$used" ] || { echo "could not read the job list"; exit 1; }
[ $((used+1)) -le 12 ] || { echo "non-RSI jobs already use $used B300; not submitting"; exit 1; }
mkdir -p $OUT
ARGS=$(printf ' %q' "$@")
cmd="export HOME=/home PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd /home/high-bandwith-cot; /jfs/liuhanzuo/venvs/a3/bin/python -u scripts/antiloop/${TRAINER:-comp_distill_swe.py} --out $OUT$ARGS > $OUT/train.log 2>&1"
python3 -c "import json,sys;print(json.dumps({'name':sys.argv[1],'nodes':1,'gpus':1,'retries':0,'idle_minutes':120,'group':'navers-model-rsi-others','image':sys.argv[2],'command':['bash','-c',sys.argv[3]]}))" "$JOB" "$IMG" "$cmd" > /tmp/$JOB.json
echo "$cmd" | cut -c1-600
curl -s --max-time 30 -X POST -H "Authorization: Bearer $(cat /var/run/ml/token)" -H 'Content-Type: application/json' $URL/api/v1/jobs --data @/tmp/$JOB.json | head -c 200; echo
