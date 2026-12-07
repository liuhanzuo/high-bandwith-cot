#!/usr/bin/env bash
# One-off switch from synchronous to asynchronous GRPO (2026-12-07): wait until the sync job (stopped by STOP_JOB after
# its current step) has released its GPUs, stop the sync rollout controllers, submit the async GPU jobs from the newest
# sync checkpoint and start the async controllers (hbcot-sbxa: 2 servers, 2/3 of the tasks; hbcot-sbxb: 1 server, 1/3).
# Usage: grpo_switch_async.sh PLAN SYNC_JOB
set -uo pipefail
PLAN=$1; SJOB=$2
URL=https://ml.xiaoaojianghu.fun
read RUN GD < <(python3 -c "import json,sys;p=json.load(open(sys.argv[1]));print(p['run'],p['grpo_dir'])" "$PLAN")
log(){ echo "$(date -u +%FT%H:%M:%S) $*"; }
state(){ curl -s --max-time 30 -H "Authorization: Bearer $(cat /var/run/ml/token)" $URL/api/v1/jobs | python3 -c "
import json,sys
d=json.load(sys.stdin); jobs=d.get('jobs',d) if isinstance(d,dict) else d
s=[j.get('state') for j in jobs if j.get('name')==sys.argv[1]]; print(s[0] if s else 'gone')" "$SJOB"; }
while true; do
  st=$(state)
  case "$st" in running|queued|pending|admitted|starting|"") sleep 60;; *) break;; esac
done
log "sync job $SJOB: $st; STATE $(cat $GD/STATE.json | tr -d '\n ')"
[ -f $GD/FAILED.json ] && { log "sync run FAILED: $(cat $GD/FAILED.json)"; exit 1; }
FROM=$(ls -d $GD/ckpt/v* | sed 's/.*\/v//' | while read v; do [ -f $GD/ckpt/v$v/DONE ] && echo $v; done | sort -n | tail -1)
log "newest sync checkpoint v$FROM"
for b in hbcot-sbxa hbcot-sbxb; do
  timeout 60 ssh -F ~/.ssh/${b}_config $b "pkill -f 'grpo_drive[r].sh'; pkill -f 'grpo_rollout[s].py --plan'; pkill -f 'grpo-$RUN-p[01]/watchdo[g]'; sleep 2; pgrep -fa 'grpo_rollout[s]|watchdo[g]' | head -3"
  log "$b: sync controller stopped"
done
bash /home/high-bandwith-cot/scripts/antiloop/grpo_async_submit.sh $PLAN $FROM 3 || { log "submit failed"; exit 1; }
S=/home/high-bandwith-cot/scripts/antiloop/grpo_async_driver.sh
timeout 60 ssh -F ~/.ssh/hbcot-sbxa_config hbcot-sbxa "nohup setsid bash $S $PLAN p0 grpo-${RUN}a-g0,grpo-${RUN}a-g1 $FROM 0,1 3 > /dev/null 2>&1 < /dev/null & echo started"
timeout 60 ssh -F ~/.ssh/hbcot-sbxb_config hbcot-sbxb "nohup setsid bash $S $PLAN p1 grpo-${RUN}a-g2 $FROM 2 3 > /dev/null 2>&1 < /dev/null & echo started"
log "async GRPO started from v$FROM"
