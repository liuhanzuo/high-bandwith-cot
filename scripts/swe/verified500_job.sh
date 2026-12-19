#!/usr/bin/env bash
# 1-GPU cluster job: one shard of the 500-instance SWE-bench Verified run for one arm (2026-12-14).
# Self-contained in the shape of scripts/antiloop/rollout_job.sh: installs singularity locally, starts the block server
# on the job's own GPU, pulls this shard's instance images onto the job's local disk, runs run_swe_agent.py on the shard,
# retries infra-broken tasks once, then stops the server. Nothing runs on the shared dev boxes.
# The two arms are the project's main setting (HANDOFF.md 12-10):
#   hyb2  K=2 compressed: --mode hybrid --k 2 --keep-blocks --block-lora, reader + trained MTP head from
#         mtp-train/comp-swe-k2-on1, the checkpoint's own LoRA at history-block positions (--lora-watch STUDENT.json),
#         DPO r1+r2 merged into the backbone (--lora). Decoded by nobody else; identical flags to swe-hybbl-on1-dpo-r2c.
#   ar    --mode ar, DPO r1+r2 merged. Identical flags to swe-ar-dpo-r2b.
# Usage (job command): bash verified500_job.sh SHARD NSHARD ARM      env: CONC (12) PF_WORKERS (8) LIMIT (0 = whole shard)
set -uo pipefail
SHARD=${1:?SHARD}; NSHARD=${2:?NSHARD}; ARM=${3:?ARM}
CONC=${CONC:-12}; PF=${PF_WORKERS:-8}; LIMIT=${LIMIT:-0}
export HOME=/home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
R=/jfs/liuhanzuo/cot-research/swe
PY=/jfs/liuhanzuo/venvs/swebench/bin/python
CK=/jfs/liuhanzuo/cot-research/mtp-train/comp-swe-k2-on1
DPO=/jfs/liuhanzuo/cot-research/antiloop/dpo/r1/lora,/jfs/liuhanzuo/cot-research/antiloop/dpo/r2/lora
NAME=swe-v500-$ARM${RUN_TAG:+-$RUN_TAG}-s$SHARD; OUT=$NAME   # RUN_TAG: smoke runs get their own result dir
D=$R/serve/$NAME; L=$R/logs/verified500/$NAME; IDS=$R/ids_500/s$SHARD.json; MINE=$L/ids.json
mkdir -p "$L" /scratch/swe/img /scratch/swe/tmp /scratch/swe/cache
log(){ echo "$(date -u +%FT%H:%M:%S) $*"; }
rm -f "$D/READY.json" "$D/STOP" "$D/FATAL.json" "$L"/PREFETCH_DONE.json
python3 - "$IDS" "$LIMIT" > "$MINE" <<'PY'
import json, sys
ids = json.load(open(sys.argv[1])); k = int(sys.argv[2])
print(json.dumps(ids[:k] if k else ids))
PY
N=$(python3 -c "import json;print(len(json.load(open('$MINE'))))")
log "arm $ARM shard $SHARD/$NSHARD: $N tasks on $(hostname), conc $CONC; ids $MINE"

# singularity + skopeo: the devbox image does not ship them (same recipe as rollout_job.sh)
command -v singularity >/dev/null || ( sudo -n apt-get update -qq && sudo -n DEBIAN_FRONTEND=noninteractive \
  apt-get install -y -qq -o Dpkg::Options::=--force-confold singularity-container skopeo ) > "$L/apt.log" 2>&1 \
  || { log "WARN apt failed; pull will fall back to manual_pull (needs skopeo)"; tail -3 "$L/apt.log"; }
log "singularity $(singularity --version 2>&1 || echo missing)"

start_server(){
  if [ "$ARM" = hyb2 ]; then
    # the checkpoint's own LoRA at history-block positions (the file GRPO/LoraSwap writes for version 0)
    python3 - "$CK" "$D/STUDENT.json" <<'PY'
import json, sys, time
ck, out = sys.argv[1], sys.argv[2]
json.dump(dict(version=0, lora=f'{ck}/lora', mtp=f'{ck}/mtp_head.pt', reader=f'{ck}/reader.pt', time=time.time()),
          open(out, 'w'), indent=1)
PY
    bash /home/high-bandwith-cot/scripts/jobs/swe_server.sh "$NAME" hybrid --port 8720 --k 2 \
      --reader-weights "$CK/reader.pt" --mtp-weights "$CK/mtp_head.pt" --keep-blocks --block-lora \
      --lora "$DPO" --lora-watch "$D/STUDENT.json" --return-tokens --seed 2 > "$L/server.out" 2>&1 &
  else
    bash /home/high-bandwith-cot/scripts/jobs/swe_server.sh "$NAME" ar --port 8720 \
      --lora "$DPO" --seed 0 > "$L/server.out" 2>&1 &
  fi
  SRV=$!
  log "server pid $SRV, log $L/server.out"
}

ready(){  # wait up to 1800 s for READY.json; 1 = never became ready
  for i in $(seq 1 120); do
    [ -f "$D/READY.json" ] && { python3 -c "import json;print(json.load(open('$D/READY.json'))['url'])"; return 0; }
    kill -0 $SRV 2>/dev/null || { log "server process died before READY"; return 1; }
    sleep 15
  done; log "server never became ready"; return 1
}

start_server
U=$(ready) || { log "FATAL: no server"; touch "$D/STOP"; exit 1; }
log "server ready at $U"
if command -v curl >/dev/null; then
  for i in $(seq 1 10); do curl -s --max-time 10 "$U" >/dev/null && break; sleep 15; done
  curl -s --max-time 10 "$U" | head -c 300; echo
fi

# instance images for this shard, with fallback pulls; the agent needs them all before it starts
for pass in 1 2 3; do
  $PY -u /home/high-bandwith-cot/scripts/swe/prefetch_images.py "$MINE" "$PF" "$L/PREFETCH_DONE.json" > "$L/prefetch.$pass.log" 2>&1
  miss=$(python3 -c "
import json; ids=json.load(open('$MINE')); import os
print(sum(not os.path.exists('/scratch/swe/img/%s/.ok'%i) for i in ids))")
  log "prefetch pass $pass: $miss of $N images missing"
  [ "$miss" = 0 ] && break
done
[ "$miss" = 0 ] || log "WARN $miss images still missing; those tasks error out and are reported as infra"
# a handful of images that will not unpack (the known xarray ones) is normal; a systemic pull failure is not --
# stop instead of writing a shard of false negatives into the result dir
if [ "$miss" -gt 5 ]; then log "FATAL: $miss of $N images missing; not running the agent"; touch "$D/FATAL.json"; exit 1; fi

run_agent(){  # one pass over the shard; finished tasks are skipped by run_swe_agent.py
  cd /home/high-bandwith-cot/scripts/swe
  $PY -u run_swe_agent.py --arm dense --url "$U" --output "$OUT" --ids "$MINE" --concurrency "$CONC" \
      --max-calls 100 --task-hours 4 >> "$L/agent.log" 2>&1
  done_n=$(find "$R/results/$OUT" -name RESULT.json 2>/dev/null | wc -l)
  log "agent pass done: $done_n/$N have RESULT.json"
}

run_agent
for pass in 1 2; do
  [ "$done_n" -ge "$N" ] && break
  if ! kill -0 $SRV 2>/dev/null; then
    log "server died with $done_n/$N done; restarting once"
    start_server; U=$(ready) || { log "FATAL: server would not restart"; break; }
  fi
  log "retry pass $pass: $((N-done_n)) tasks left"
  run_agent
done

kill -0 $SRV 2>/dev/null && { touch "$D/STOP"; sleep 20; kill $SRV 2>/dev/null; }
log "done: $(find "$R/results/$OUT" -name RESULT.json | wc -l)/$N graded, $(find "$R/results/$OUT" -name INFRA_ERROR.json | wc -l) infra"
log "server FINAL_STATS: $(cat "$D/FINAL_STATS.json" 2>/dev/null | head -c 300)"
