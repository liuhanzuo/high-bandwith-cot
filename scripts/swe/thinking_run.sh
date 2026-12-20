#!/usr/bin/env bash
# Thinking-mode AR on SWE-bench Verified (2026-12-16; generalised from the 3-task smoke). The account is in no
# platform group right now (no GPU jobs), so this follows the c2g2 pattern: one AR server on a dev-box card, the
# agents + sandboxes on hbcot-eval.
#   server  --mode ar, DPO r1+r2 merged (same backbone as the AR arms), --thinking, up to 32768 new tokens per call
#           (the 8192 default would end a task at the first long think: run_swe_agent stops on finish != stop; the
#           smoke had 4 calls over 8192 on django-11551), 262144 context (the model's limit), Qwen3.8
#           generation_config sampling (T 1.0, top_p 0.95, top_k 20), reasoning effort = template default (xhigh)
#           unless EFFORT is set.
#   keep    run_swe_agent.py --thinking-history keep: earlier turns' thinking goes back as reasoning_content (the
#           template keeps every turn after the issue, so this is what the model sees by default)
#   drop    --thinking-history drop: only the earlier calls go back (history renders like a thinking-off run)
# ARMS picks which arms share this one server (distinct session prefixes, same task ids). Two cards: run this
# twice, ARMS=keep on one and ARMS=drop on the other, with different PORTs.
# Rows per server (ROWS, = --max-batch) and the session-cache budget follow the card's free memory unless set;
# each arm gets ROWS / #arms agent slots. Reference points: smoke 3 rows / 24 GiB budget peaked at 63 GiB; AR r2
# (no thinking) 24 rows / 80 GiB peaked at 232 GiB.
# Usage (dev box): GPU=<card> [ARMS="keep drop"] [TAG=smoke] [IDS_FILE=ids.json] [PORT=8730] [ROWS=..] [BUDGET=..]
#                  [EFFORT=low|medium|xhigh] [HOURS=22] [OFFLINE=1] bash thinking_run.sh
#   HOURS: stop the server after this long (the platform kills a process holding a GPU for 24 h). Rerun-safe: the
#   same TAG/ARMS again skips finished tasks and restarts unfinished ones from scratch.
# Results: results/swe-think-<TAG>-<arm>; server dir serve/swe-think-<TAG>[-<arm>]; logs logs/think/<TAG>/.
# 12-20 (user: "把100次上限放宽一点, 改成500次"): MAX_CALLS (default 500, was a fixed 100) model calls per task and
# TASK_HOURS (default 20, was 8) per task. The cap is not shown to the model, so a task that ended before 100 calls ends
# the same way under 500; only the tasks cut at the cap differ. RESUME=<earlier TAG> (with IDS_FILE = its capped tasks)
# continues those from where they stopped instead of rerunning them: run_swe_agent --resume-from swe-think-<RESUME>-<arm>,
# plus --restore-history for MODE=hybrid (POST /restore: the earlier turns read as compressed blocks again).
set -uo pipefail
GPU=${GPU:?set GPU to a dev-box card with enough free memory}; TAG=${TAG:-smoke}; EFFORT=${EFFORT:-}
ARMS=${ARMS:-keep drop}; PORT=${PORT:-8730}; NEED_GIB=${NEED_GIB:-110}; HOURS=${HOURS:-22}
MAX_CALLS=${MAX_CALLS:-500}; TASK_HOURS=${TASK_HOURS:-20}; RESUME=${RESUME:-}
R=/jfs/liuhanzuo/cot-research/swe; NAME=swe-think-$TAG; L=$R/logs/think/$TAG
SUF=${SUF-$([ "$ARMS" = "keep drop" ] && echo "" || echo "-${ARMS// /-}")}; D=$R/serve/$NAME$SUF   # SUF="" from the scheduler
# MODE (default ar) and SRV_EXTRA (extra block_server args) pick the method: e.g. MODE=hybrid with --k 2 --block-lora
# --keep-blocks --reader-weights/--mtp-weights --return-tokens, or MODE=mtp-noverify --k 2 (2026-12-17). STUDENT: a
# {"version", "lora", ...} file copied to $D/STUDENT.json (after $D exists: the Verified-500 bug wrote it first) and
# served with --lora-watch; after READY the run stops unless server.log shows the adapter was applied (lora_swap).
MODE=${MODE:-ar}; SRV_EXTRA=${SRV_EXTRA:-}; STUDENT=${STUDENT:-}
DPO=/jfs/liuhanzuo/cot-research/antiloop/dpo/r1/lora,/jfs/liuhanzuo/cot-research/antiloop/dpo/r2/lora
# 12-19 (THINK_PIPELINE P5 dev): BASE=dpo (default, every earlier run) | none (original Qwen3.8-27B, no merged LoRA);
# DATA = task jsonl passed to run_swe_agent --data (default Verified; the dev set is
# /jfs/liuhanzuo/datasets/swebench_test/test.jsonl with IDS_FILE=/jfs/liuhanzuo/cot-research/swe/ids_dev100.json)
BASE=${BASE:-dpo}; DATA=${DATA:-}
# OFFLINE=1 (12-19): agent sandboxes without network and with git history cut back to the base commit (--offline,
# scripts/swe/swe_box.STRIP_FUTURE_GIT); grading stays online. Default 0 = the setting of every run before 12-19.
OFFLINE=${OFFLINE:-0}
case $BASE in dpo) LORA=(--lora "$DPO");; none) LORA=();; *) echo "BASE must be dpo or none"; exit 1;; esac
PY=/jfs/liuhanzuo/venvs/swebench/bin/python
# -n: no stdin. The remote command must be "cd ... || exit; cmd &", not "cd ... && cmd &": the && list is
# backgrounded as a subshell that keeps ssh's stdout open until the agent exits (the smoke's two arms ran one after
# the other because of this; checked on hbcot-eval 12-16: 15 s vs 1 s with a 15 s sleep).
SSH=(ssh -n -o ConnectTimeout=10 -F /home/.ssh/hbcot_eval_config hbcot-eval)
mkdir -p "$L" "$D"; rm -f "$D/READY.json" "$D/STOP"
LOG=$L/run$SUF.log
log(){ echo "$(date -u +%FT%H:%M:%S) $*" | tee -a "$LOG"; }
WATCH=()
if [ -n "$STUDENT" ]; then
  cp "$STUDENT" "$D/STUDENT.json" && [ -s "$D/STUDENT.json" ] || { log "FATAL: cannot write $D/STUDENT.json"; exit 1; }
  WATCH=(--lora-watch "$D/STUDENT.json")
fi
IDS=$L/ids.json
if [ -n "${IDS_FILE:-}" ]; then cp "$IDS_FILE" "$IDS"
elif [ ! -f "$IDS" ]; then echo '["django__django-11551", "django__django-11149", "sympy__sympy-21847"]' > "$IDS"; fi
N=$(python3 -c "import json;print(len(json.load(open('$IDS'))))")
read -ra ARM_LIST <<< "$ARMS"; NA=${#ARM_LIST[@]}

free=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i "$GPU" \
       | awk -F', ' '{print int(($1-$2)/1024)}')
[ "$free" -ge "$NEED_GIB" ] || { log "GPU $GPU has $free GiB free (< $NEED_GIB); not starting"; exit 1; }
if [ -z "${ROWS:-}" ]; then
  if   [ "$free" -ge 230 ]; then ROWS=16; BUDGET=${BUDGET:-64}
  elif [ "$free" -ge 170 ]; then ROWS=12; BUDGET=${BUDGET:-40}
  else ROWS=6; BUDGET=${BUDGET:-24}; fi
fi
BUDGET=${BUDGET:-24}; CONC=$(( ROWS / NA )); [ "$CONC" -ge 1 ] || CONC=1
log "GPU $GPU: $free GiB free; base $BASE${DATA:+, data $DATA}; mode $MODE ${SRV_EXTRA:+($SRV_EXTRA) }${STUDENT:+student $STUDENT }; arms [$ARMS]; $N tasks; rows $ROWS (agent concurrency $CONC per arm); session budget $BUDGET GiB; effort ${EFFORT:-template default}; port $PORT; tag $TAG"

CUDA_VISIBLE_DEVICES=$GPU setsid bash /home/high-bandwith-cot/scripts/jobs/swe_server.sh "$NAME$SUF" "$MODE" --port "$PORT" \
  "${LORA[@]}" --seed 0 --thinking ${EFFORT:+--reasoning-effort "$EFFORT"} --max-new-tokens 32768 \
  --max-context 262144 --temperature 1.0 --top-p 0.95 --top-k 20 \
  --session-budget-gib "$BUDGET" --max-batch "$ROWS" --prefill-chunk 4096 "${WATCH[@]}" $SRV_EXTRA \
  > "$L/server$SUF.out" 2>&1 < /dev/null &
SRV=$!
# [s]we: the regex still matches the agent's "--output swe-..." but not the remote bash -c line carrying the pattern
kill_agents(){ for H in "${ARM_LIST[@]}"; do "${SSH[@]}" "pkill -f -- '--output [s]${NAME#s}-$H '" 2>/dev/null; done; }
stop_server(){ touch "$D/STOP"; sleep 30; kill -- -$SRV 2>/dev/null; log "server stopped; FINAL_STATS: $(head -c 400 "$D/FINAL_STATS.json" 2>/dev/null)"; }
for i in $(seq 1 120); do
  [ -f "$D/READY.json" ] && break
  kill -0 $SRV 2>/dev/null || { log "FATAL: server died before READY (see $L/server$SUF.out)"; exit 1; }
  sleep 15
done
[ -f "$D/READY.json" ] || { log "FATAL: server not ready after 30 min"; stop_server; exit 1; }
U=$(python3 -c "import json;print(json.load(open('$D/READY.json'))['url'])"); log "server ready at $U"
if [ -n "$STUDENT" ]; then
  sw=$(grep -m1 '"lora_swap"' "$D/server.log")
  [ -n "$sw" ] || { log "FATAL: --lora-watch adapter not applied (no lora_swap in $D/server.log)"; stop_server; exit 1; }
  log "student adapter applied: $sw"
fi

for H in "${ARM_LIST[@]}"; do
  "${SSH[@]}" "cd /home/high-bandwith-cot/scripts/swe || exit 1; setsid nohup $PY -u run_swe_agent.py --arm dense --url $U \
     --output $NAME-$H --ids $IDS --concurrency $CONC --max-calls $MAX_CALLS --task-hours $TASK_HOURS --request-timeout 7200 \
     $([ -n "$RESUME" ] && echo "--resume-from swe-think-$RESUME-$H $([ "$MODE" = hybrid ] && echo --restore-history)") \
     --session-prefix think-$H: --thinking-history $H ${DATA:+--data $DATA} $([ "$OFFLINE" = 1 ] && echo --offline) >> $L/agent-$H.log 2>&1 < /dev/null &" \
    || log "WARN ssh returned non-zero for $H (check: pgrep -af 'output $NAME-$H' on hbcot-eval before relaunching)"
  log "agent $H launched on hbcot-eval (offline=$OFFLINE, max_calls=$MAX_CALLS, task_hours=$TASK_HOURS${RESUME:+, resume_from=swe-think-$RESUME-$H})"
done

done_count(){ find "$R/results/$NAME-$1" -name RESULT.json -o -name INFRA_ERROR.json 2>/dev/null | wc -l; }   # finished or infra
t0=$(date +%s); it=0; sleep 120
while :; do
  it=$(( it + 1 ))
  st=""; all=1; dead=""
  for H in "${ARM_LIST[@]}"; do
    c=$(done_count "$H"); st="$st $H $c/$N"; [ "$c" -ge "$N" ] && continue; all=0
    "${SSH[@]}" "pgrep -f -- '--output [s]${NAME#s}-$H ' > /dev/null" || dead="$dead $H"
  done
  [ "$all" = 1 ] && { log "all arms done:$st"; break; }
  [ -n "$dead" ] && { log "FATAL: agent gone for$dead with$st (see $L/agent-*.log)"; kill_agents; break; }
  kill -0 $SRV 2>/dev/null || { log "FATAL: server died with$st"; kill_agents; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt $(( HOURS * 3600 )) ] && { log "deadline $HOURS h:$st; agents stopped, rerun to resume"; kill_agents; break; }
  [ $(( it % 15 )) -eq 0 ] && log "progress:$st"   # about every 30 min
  sleep 120
done
stop_server
