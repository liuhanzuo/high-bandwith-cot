#!/usr/bin/env bash
# Submit the GPU side of compressed-history block GRPO (2026-12-08): NSERV 1-GPU servers grpo-<run>a-g<i>
# (block_server.py --mode compressed --keep-blocks --k K, DPO r1+r2 merged, MTP head PLAN.mtp_weights, block reader
# PLAN.reader_weights, --lora-watch async/LATEST.json, --return-tokens) and one 1-GPU trainer hbcot-grpo-<run>-train
# (grpo_async_train.py, PLAN.block_mode compressed). Same as grpo_block_submit.sh otherwise: refuses if all non-rsi-*
# jobs (running + queued) would exceed 12 B300; PLAN.init: the trainer starts from that checkpoint and
# async/LATEST.json (lora + mtp + reader) is written first so the servers load it before READY.
# Usage: [MAXNEW=4096] grpo_comp_submit.sh PLAN [NSERV=1]
set -uo pipefail
PLAN=$1; NSERV=${2:-1}
URL=https://ml.xiaoaojianghu.fun; IMG=547641909884.dkr.ecr.ap-south-2.amazonaws.com/einsia-b300/devbox:0.1.1
read RUN GD BASE K MTPW RDW MODE INITCK INITV < <(python3 -c "import json,sys;p=json.load(open(sys.argv[1]));i=p.get('init') or {};print(p['run'],p['grpo_dir'],','.join(p['base_lora']),p['k'],p.get('mtp_weights') or '-',p.get('reader_weights') or '-',p.get('block_mode','chain'),i.get('ckpt','-'),i.get('version',0))" "$PLAN")
[ "$MODE" = compressed ] || { echo "PLAN.block_mode is $MODE, not compressed (use grpo_block_submit.sh)"; exit 1; }
[ "$MTPW" != "-" ] && [ "$RDW" != "-" ] || { echo "PLAN needs mtp_weights and reader_weights"; exit 1; }
used=$(curl -s --max-time 30 -H "Authorization: Bearer $(cat /var/run/ml/token)" $URL/api/v1/jobs | python3 -c "
import json,sys
d=json.load(sys.stdin); jobs=d.get('jobs',d) if isinstance(d,dict) else d
print(sum(int(j.get('gpus') or 0)*int(j.get('nodes') or 1) for j in jobs
          if not str(j.get('name','')).startswith('rsi-') and j.get('state') in ('running','queued','pending','admitted','starting')))")
[ -n "$used" ] || { echo "could not read the job list"; exit 1; }
[ $((used+NSERV+1)) -le 12 ] || { echo "non-RSI jobs already use $used B300; $((NSERV+1)) more would exceed 12; not submitting"; exit 1; }
mkdir -p $GD/async
M="--mtp-weights $MTPW --reader-weights $RDW --keep-blocks"
[ -n "${MAXNEW:-}" ] && M="$M --max-new-tokens $MAXNEW"
INIT=""; [ "$INITCK" != "-" ] && INIT="--init-ckpt $INITCK --init-version $INITV"
if [ "$INITCK" != "-" ] && [ ! -f $GD/async/LATEST.json ]; then   # servers load the start checkpoint before READY
  python3 -c "
import json,sys,time,os
c=sys.argv[1]; d=dict(version=int(sys.argv[2]),lora=c+'/lora',time=time.time())
d.update({k:c+'/'+f for k,f in (('mtp','mtp_head.pt'),('reader','reader.pt')) if os.path.exists(c+'/'+f)})
json.dump(d,open(sys.argv[3],'w'),indent=1)" $INITCK $INITV $GD/async/LATEST.json
fi
for i in $(seq 0 $((NSERV-1))); do
  MODE=compressed bash /home/high-bandwith-cot/scripts/antiloop/submit_server_job.sh grpo-${RUN}a-g$i --k $K $M --lora $BASE \
    --lora-watch $GD/async/LATEST.json --return-tokens --seed $((301+i)) | head -c 120; echo
done
JOB=hbcot-grpo-$RUN-train
cmd="export HOME=/home PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd /home/high-bandwith-cot; /jfs/liuhanzuo/venvs/a3/bin/python -u scripts/antiloop/grpo_async_train.py --plan $PLAN $INIT --controllers p0 >> $GD/async/train.log 2>&1"
python3 -c "import json,sys;print(json.dumps({'name':sys.argv[1],'nodes':1,'gpus':1,'retries':0,'idle_minutes':240,'group':'navers-model-rsi-others','image':sys.argv[2],'command':['bash','-c',sys.argv[3]]}))" "$JOB" "$IMG" "$cmd" > /tmp/$JOB.json
curl -s --max-time 30 -X POST -H "Authorization: Bearer $(cat /var/run/ml/token)" -H 'Content-Type: application/json' $URL/api/v1/jobs --data @/tmp/$JOB.json | head -c 120; echo
