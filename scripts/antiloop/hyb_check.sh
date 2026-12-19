#!/usr/bin/env bash
# Solve-rate check of the hybrid serving mode (2026-12-08): the turn being written is decoded as in mtp-noverify (K
# tokens per step, read back as K ordinary positions); every finished turn joins the history compressed, as in
# compressed --keep-blocks (block_server.py --mode hybrid). Training-free: the LoRA + reader of a compressed checkpoint
# (comp_distill_swe.py output) read the compressed history; MTP=pretrained (default) writes with the pretrained MTP head
# (as the write-only arm), MTP=trained with the checkpoint's head. Same setup as comp_check.sh otherwise (PLAN with one
# step = the tasks of TASKS, G samples each; servers grpo-<run>a-g<i>, seeds 301.., DPO r1+r2 merged, CKPT loaded
# through --lora-watch before READY). Refuses if non-rsi-* jobs would exceed 12 B300 (submit_server_job.sh).
# Then, on a sandbox dev box (prints the command):
#   setsid nohup bash scripts/antiloop/grpo_async_driver.sh <PLAN> p0 <servers> 0 0 1 --max-ahead 100000
# WRITEK=1: the turn written autoregressively (block_server --write-k 1), history still compressed (diagnostic).
# PLAINRECENT=N: the last N finished turns read as ordinary tokens, older ones compressed (block_server --plain-recent).
# BLOCKLORA=1: the checkpoint's LoRA only at history-block positions (block_server --block-lora, neural/masked_lora.py).
# TOOLS=all: tool responses compressed too (block_server --compress-tools); TOOLS=old: + the ones since the last turn
# read as ordinary tokens (--plain-tools) (2026-12-09); TOOLS=oldN (e.g. old3): the ones of the last N turns.
# TOOLS=reads (2026-12-10): only what is not file content compressed (block_server --compress-tools reads) -- a
# cat/sed -n/git show response stays ordinary tokens, a grep listing or a test log becomes blocks.
# GUARD=1: tool-call format guard (block_server --call-guard: after "</parameter>\n</" the next token is "function").
# HEAD=N / TAIL=N (2026-12-10, with any compress rule): every compressed tool response keeps its first/last N tokens
# as ordinary tokens, only the middle becomes blocks (block_server --keep-head/--keep-tail) -- a listing or a log
# says what it found in its first lines, and the model re-issues the call when it cannot see them.
# Usage: [MAXNEW=4096] [G=3] [NSERV=1] [MTP=pretrained|trained] [WRITEK=1] [PLAINRECENT=N] [BLOCKLORA=1] [TOOLS=all|old|reads] [GUARD=1] [HEAD=N] [TAIL=N] hyb_check.sh RUN CKPT_DIR TASKS.json
set -uo pipefail
RUN=$1; CK=$2; TASKS=$3; MTPSRC=${MTP:-pretrained}; TOOLS=${TOOLS:-none}
case $TOOLS in none|all|reads|old|old[0-9]*) ;; *) echo "TOOLS must be none, all, reads, old or oldN"; exit 1;; esac
A=/jfs/liuhanzuo/cot-research/antiloop; GD=$A/grpo/$RUN
[ "$MTPSRC" = pretrained ] || [ "$MTPSRC" = trained ] || { echo "MTP must be pretrained or trained"; exit 1; }
for f in lora/adapter_model.safetensors reader.pt report.json; do [ -e $CK/$f ] || { echo "$CK/$f missing"; exit 1; }; done
[ "$MTPSRC" = pretrained ] || [ -e $CK/mtp_head.pt ] || { echo "$CK/mtp_head.pt missing"; exit 1; }
[ -e $GD/PLAN.json ] && { echo "$GD/PLAN.json exists"; exit 1; }
mkdir -p $GD/async
python3 - "$RUN" "$CK" "$TASKS" "${G:-3}" "$MTPSRC" "${WRITEK:-}" "${PLAINRECENT:-0}" "${BLOCKLORA:-0}" "$TOOLS" "${GUARD:-0}" <<'PY'
import json, sys, time
run, ck, tasks, G, mtpsrc = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3])), int(sys.argv[4]), sys.argv[5]
writek = int(sys.argv[6]) if sys.argv[6] else None
plain_recent = int(sys.argv[7])
block_lora = sys.argv[8] == '1'
tools = sys.argv[9]
A = '/jfs/liuhanzuo/cot-research/antiloop'
plan = json.load(open(f'{A}/grpo/r3/PLAN.json'))
k = json.load(open(f'{ck}/report.json'))['args']['k']
mtp = f'{ck}/mtp_head.pt' if mtpsrc == 'trained' else None
plan.update(run=run, created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), grpo_dir=f'{A}/grpo/{run}',
            rollout_dir=f'grpo-{run}', servers=[], k=k, block_mode='hybrid', mtp_weights=mtp,
            reader_weights=f'{ck}/reader.pt', G=G, steps=[tasks], unsubmitted_credit=0.0, cut_reward=-0.5,
            init=dict(run=None, version=0, ckpt=ck, dropped_tasks=0),
            write_k=writek, plain_recent=plain_recent, block_lora=block_lora, tools=tools, call_guard=sys.argv[10] == '1',
            note=f'hybrid-mode solve-rate check (no trainer, MTP head {mtpsrc}, write_k {writek or k}, plain_recent {plain_recent}, block_lora {block_lora}, tools {tools}) of {ck} on {sys.argv[3]}')
plan.pop('guard', None)
json.dump(plan, open(f'{A}/grpo/{run}/PLAN.json', 'w'), indent=1)
latest = dict(version=0, lora=f'{ck}/lora', reader=f'{ck}/reader.pt', time=time.time())
if mtp:
    latest['mtp'] = mtp
json.dump(latest, open(f'{A}/grpo/{run}/async/LATEST.json', 'w'), indent=1)
print(json.dumps(dict(plan=f'{A}/grpo/{run}/PLAN.json', k=k, tasks=len(tasks), G=G, mtp=mtpsrc)))
PY
read K BASE < <(python3 -c "import json,sys;p=json.load(open(sys.argv[1]));print(p['k'],','.join(p['base_lora']))" $GD/PLAN.json)
M="--k $K --reader-weights $CK/reader.pt --keep-blocks --max-new-tokens ${MAXNEW:-4096}"
[ "$MTPSRC" = trained ] && M="$M --mtp-weights $CK/mtp_head.pt"
[ -n "${WRITEK:-}" ] && M="$M --write-k $WRITEK"
[ "${PLAINRECENT:-0}" -gt 0 ] && M="$M --plain-recent $PLAINRECENT"
[ "${BLOCKLORA:-0}" = 1 ] && M="$M --block-lora"
[ "${GUARD:-0}" = 1 ] && M="$M --call-guard"
case $TOOLS in all) M="$M --compress-tools";; reads) M="$M --compress-tools reads";; esac
case $TOOLS in old) M="$M --compress-tools --plain-tools";; old*) M="$M --compress-tools --plain-tools ${TOOLS#old}";; esac
case $TOOLS in none) [ "${HEAD:-0}${TAIL:-0}" = 00 ] || { echo "HEAD/TAIL need a compress rule (TOOLS=all|old|reads)"; exit 1; };; esac
[ "${HEAD:-0}" -gt 0 ] && M="$M --keep-head $HEAD"
[ "${TAIL:-0}" -gt 0 ] && M="$M --keep-tail $TAIL"
SERVERS=""
for i in $(seq 0 $(( ${NSERV:-1} - 1 ))); do
  MODE=hybrid bash /home/high-bandwith-cot/scripts/antiloop/submit_server_job.sh grpo-${RUN}a-g$i $M --lora $BASE \
    --lora-watch $GD/async/LATEST.json --return-tokens --seed $((301 + i)) | head -c 160; echo
  SERVERS="$SERVERS${SERVERS:+,}grpo-${RUN}a-g$i"
done
echo "when the READY.json of $SERVERS (/jfs/liuhanzuo/cot-research/swe/serve/<name>/) exist, on a sandbox dev box:"
echo "  cd /home/high-bandwith-cot; setsid nohup bash scripts/antiloop/grpo_async_driver.sh $GD/PLAN.json p0 $SERVERS 0 0 1 --max-ahead 100000 > /dev/null 2>&1 < /dev/null &"
