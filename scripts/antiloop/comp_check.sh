#!/usr/bin/env bash
# Solve-rate check of a compressed-history block checkpoint before GRPO (2026-12-08): a GRPO-shaped run without a
# trainer, so it also rehearses what the GRPO servers and controller do.
# Writes grpo/<run>/PLAN.json (one step = the tasks of TASKS, G samples each, PLAN.block_mode compressed, reward as in
# the restarted block runs) and async/LATEST.json (lora + mtp + reader of CKPT), then submits one 1-GPU server
# grpo-<run>a-g0 (block_server.py --mode compressed --keep-blocks --return-tokens; DPO r1+r2 merged; CKPT loaded
# through --lora-watch before READY, as GRPO servers do). Refuses if non-rsi-* jobs would exceed 12 B300.
# Then, on a sandbox dev box (prints the command):
#   setsid nohup bash scripts/antiloop/grpo_async_driver.sh <PLAN> p0 grpo-<run>a-g0 0 0 1 --max-ahead 100000
# Rollouts: rollouts/grpo-<run>-async/g<j>/<iid>/; the driver STOPs the server at the end
# (async/ROLLOUTS_DONE.p0.json). NSERV=2 submits grpo-<run>a-g0..g1 (same arguments, seeds 301, 302) for one controller.
# Usage: [MAXNEW=4096] [G=3] [NSERV=1] comp_check.sh RUN CKPT_DIR TASKS.json
set -uo pipefail
RUN=$1; CK=$2; TASKS=$3
A=/jfs/liuhanzuo/cot-research/antiloop; GD=$A/grpo/$RUN
for f in lora/adapter_model.safetensors mtp_head.pt reader.pt; do [ -e $CK/$f ] || { echo "$CK/$f missing"; exit 1; }; done
[ -e $GD/PLAN.json ] && { echo "$GD/PLAN.json exists"; exit 1; }
mkdir -p $GD/async
python3 - "$RUN" "$CK" "$TASKS" "${G:-3}" <<'EOF'
import json, sys, time
run, ck, tasks, G = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3])), int(sys.argv[4])
A = '/jfs/liuhanzuo/cot-research/antiloop'
plan = json.load(open(f'{A}/grpo/r3/PLAN.json'))
k = json.load(open(f'{ck}/report.json'))['args']['k']          # comp_distill_swe.py report
plan.update(run=run, created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), grpo_dir=f'{A}/grpo/{run}',
            rollout_dir=f'grpo-{run}', servers=[], k=k, block_mode='compressed', mtp_weights=f'{ck}/mtp_head.pt',
            reader_weights=f'{ck}/reader.pt', G=G, steps=[tasks], unsubmitted_credit=0.0, cut_reward=-0.5,
            init=dict(run=None, version=0, ckpt=ck, dropped_tasks=0),
            note=f'solve-rate check (no trainer) of the compressed-history checkpoint {ck} on {sys.argv[3]}')
plan.pop('guard', None)
json.dump(plan, open(f'{A}/grpo/{run}/PLAN.json', 'w'), indent=1)
json.dump(dict(version=0, lora=f'{ck}/lora', mtp=f'{ck}/mtp_head.pt', reader=f'{ck}/reader.pt', time=time.time()),
          open(f'{A}/grpo/{run}/async/LATEST.json', 'w'), indent=1)
print(json.dumps(dict(plan=f'{A}/grpo/{run}/PLAN.json', k=k, tasks=len(tasks), G=G)))
EOF
read K BASE < <(python3 -c "import json,sys;p=json.load(open(sys.argv[1]));print(p['k'],','.join(p['base_lora']))" $GD/PLAN.json)
M="--k $K --mtp-weights $CK/mtp_head.pt --reader-weights $CK/reader.pt --keep-blocks"
[ -n "${MAXNEW:-4096}" ] && M="$M --max-new-tokens ${MAXNEW:-4096}"
SERVERS=""
for i in $(seq 0 $(( ${NSERV:-1} - 1 ))); do
  MODE=compressed bash /home/high-bandwith-cot/scripts/antiloop/submit_server_job.sh grpo-${RUN}a-g$i $M --lora $BASE \
    --lora-watch $GD/async/LATEST.json --return-tokens --seed $((301 + i)) | head -c 160; echo
  SERVERS="$SERVERS${SERVERS:+,}grpo-${RUN}a-g$i"
done
echo "when the READY.json of $SERVERS (/jfs/liuhanzuo/cot-research/swe/serve/<name>/) exist, on a sandbox dev box:"
echo "  cd /home/high-bandwith-cot; setsid nohup bash scripts/antiloop/grpo_async_driver.sh $GD/PLAN.json p0 $SERVERS 0 0 1 --max-ahead 100000 > /dev/null 2>&1 < /dev/null &"
