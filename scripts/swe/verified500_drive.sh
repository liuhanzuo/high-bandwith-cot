#!/usr/bin/env bash
# Dev-box controller for the 500-instance Verified run (2026-12-14): submits the per-shard 1-GPU jobs
# (scripts/swe/verified500_job.sh — server + sandboxes + instance images all inside the job), reports progress, and
# pools the shard result dirs into one directory per arm so scripts/swe/pooled_diff.py can bootstrap the paired diff.
# Every job: priority 3, group navers-model-rsi-others. Refuses if all non-rsi-* jobs (running + queued) would exceed
# 12 B300 (the user rule of 12-07), which is shared with whatever else is running.
# Usage: verified500_drive.sh submit ARM SHARD [LIMIT]  |  submitall [LIMIT]  |  status  |  pool
#        ARM = hyb2 (K=2 compressed, the main setting) | ar   SHARD = 0..3 (ids_500/s<SHARD>.json)
set -uo pipefail
URL=https://ml.xiaoaojianghu.fun; IMG=547641909884.dkr.ecr.ap-south-2.amazonaws.com/einsia-b300/devbox:0.1.1
R=/jfs/liuhanzuo/cot-research/swe; L=$R/logs/verified500
CONC=${CONC:-12}; PF_WORKERS=${PF_WORKERS:-8}
tok(){ cat /var/run/ml/token; }
used(){
  curl -s --max-time 30 -H "Authorization: Bearer $(tok)" $URL/api/v1/jobs | python3 -c "
import json,sys
d=json.load(sys.stdin); jobs=d.get('jobs',d) if isinstance(d,dict) else d
print(sum(int(j.get('gpus') or 0)*int(j.get('nodes') or 1) for j in jobs
          if not str(j.get('name','')).startswith('rsi-') and j.get('state') in ('running','queued','pending','admitted','starting')))"
}
submit(){
  local ARM=$1 SHARD=$2 LIMIT=${3:-0} NAME=swe-v500-$1${RUN_TAG:+-$RUN_TAG}-s$2
  local u; u=$(used); [ -n "$u" ] || { echo "cannot read the job list"; return 1; }
  [ $((u+1)) -le 12 ] || { echo "non-RSI jobs already use $u B300; not submitting $NAME"; return 1; }
  mkdir -p "$L"
  local cmd="export HOME=/home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; CONC=$CONC PF_WORKERS=$PF_WORKERS LIMIT=$LIMIT RUN_TAG=${RUN_TAG:-} bash /home/high-bandwith-cot/scripts/swe/verified500_job.sh $SHARD 4 $ARM"
  python3 -c "import json,sys;print(json.dumps({'name':sys.argv[1],'nodes':1,'gpus':1,'retries':0,'idle_minutes':240,'group':'navers-model-rsi-others','priority':3,'image':sys.argv[2],'command':['bash','-c',sys.argv[3]]}))" "$NAME" "$IMG" "$cmd" > /tmp/$NAME.json
  local resp; resp=$(curl -s --max-time 30 -X POST -H "Authorization: Bearer $(tok)" -H 'Content-Type: application/json' $URL/api/v1/jobs --data @/tmp/$NAME.json)
  echo "$(date -u +%FT%H:%M:%S) submit $NAME (limit $LIMIT, conc $CONC): $(echo "$resp" | head -c 220)"
}
status(){
  echo "non-RSI B300 in use: $(used)"
  curl -s --max-time 30 -H "Authorization: Bearer $(tok)" $URL/api/v1/jobs | python3 -c "
import json,sys
d=json.load(sys.stdin); jobs=d.get('jobs',d) if isinstance(d,dict) else d
for j in sorted(jobs,key=lambda j:str(j.get('name'))):
    print(f\"{j.get('name'):26s} {str(j.get('state')):10s} gpus={j.get('gpus')} {str(j.get('message') or '')[:60]}\")"
  for ARM in hyb2 ar; do
    for s in 0 1 2 3; do
      local d=$R/results/swe-v500-$ARM-s$s
      printf "%-6s s%s: %3d/125 RESULT, %d infra | %s\n" "$ARM" "$s" \
        "$(find "$d" -name RESULT.json 2>/dev/null | wc -l)" "$(find "$d" -name INFRA_ERROR.json 2>/dev/null | wc -l)" \
        "$(tail -1 "$L/swe-v500-$ARM-s$s/agent.log" 2>/dev/null | head -c 90)"
    done
  done
}
pool(){  # one results dir per arm, instances symlinked in from the four shards -> pooled_diff.py reads it as one run
  for ARM in hyb2 ar; do
    local P=$R/results/swe-v500-$ARM; mkdir -p "$P"; rm -f "$P"/* 2>/dev/null
    for s in 0 1 2 3; do for d in "$R"/results/swe-v500-$ARM-s$s/*/; do
      [ -f "$d/RESULT.json" ] && ln -sfn "${d%/}" "$P/$(basename "$d")"; done; done
    echo "pooled $ARM: $(find "$P" -name RESULT.json | wc -l) instances"
  done
}
case ${1:-} in
  submit) submit "$2" "$3" "${4:-0}";;
  submitall) for ARM in hyb2 ar; do for s in 0 1 2 3; do submit $ARM $s "${2:-0}"; sleep 2; done; done;;
  status) status;;
  pool) pool;;
  *) sed -n '1,10p' "$0";;
esac
