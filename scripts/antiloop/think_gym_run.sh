#!/usr/bin/env bash
# Thinking-mode AR rollouts on SWE-Gym for the thinking pipeline (2026-12-18; experiments/THINK_PIPELINE.md).
# One arm per invocation: AR servers on dev-box cards (one per card in GPUS), the agent (run_gym_agent.py, thinking
# keep) and optionally the image prefetcher on hbcot-eval, like scripts/swe/thinking_run.sh does for Verified.
#   ARM=none  original Qwen3.8-27B (no LoRA)          ARM=dpo  DPO r1+r2 (the backbone of every earlier arm)
# Server settings = the Verified thinking arms: --thinking, 32768 new tokens per call, 262144 context, T 1.0 /
# top_p 0.95 / top_k 20; agent: 100 calls, 8 h per task, no loop nudge/stop (the loop rate is what we measure).
# Images are kept (--keep-images) because both arms run the same tasks; PREFETCH=1 on exactly one arm starts the
# prefetcher (it walks the list in order, validates gold/unpatched, --ahead covers the whole list); the other arm
# waits on its PREFETCH_DONE marker. When the agent exits, STOP goes to this arm's servers.
# Usage (dev box): ARM=none|dpo GPUS="1 3" TAG=p1 TASKS=/jfs/.../tasks/x.json PORT_BASE=8781 [PREFETCH=1]
#                  [ROWS=6] [BUDGET=24] [MAX_CALLS=500 (12-20, was 100)] [TASK_HOURS=20 (was 8)] [HOURS=22] [OFFLINE=1] bash think_gym_run.sh
# Results: antiloop/rollouts/thk-<TAG>-<ARM>/; servers swe/serve/thk-<TAG>-<ARM>-g<card>; logs antiloop/logs/thk-<TAG>/.
set -uo pipefail
ARM=${ARM:?none|dpo}; GPUS=${GPUS:?cards}; TAG=${TAG:?tag}; TASKS=${TASKS:?task list on /jfs}; PORT_BASE=${PORT_BASE:?port}
ROWS=${ROWS:-6}; BUDGET=${BUDGET:-24}; MAX_CALLS=${MAX_CALLS:-500}; TASK_HOURS=${TASK_HOURS:-20}; HOURS=${HOURS:-22}; PREFETCH=${PREFETCH:-0}
# KEEP_IMAGES=1 (default): keep each task's image after it finishes (P1: two arms on the same tasks). KEEP_IMAGES=0
# (12-19, P3 sampling: one arm, 221 tasks of ~5-10 GiB each): the agent drops the image when the task is done.
KEEP_IMAGES=${KEEP_IMAGES:-1}
# OFFLINE=1 (12-19): agent sandboxes without network and with git history cut back to the base commit (--offline,
# scripts/swe/swe_box.STRIP_FUTURE_GIT); grading stays online. Default 0 = the setting of every run before 12-19.
OFFLINE=${OFFLINE:-0}
NEED_GIB=${NEED_GIB:-110}
S=/jfs/liuhanzuo/cot-research/swe/serve; AL=/jfs/liuhanzuo/cot-research/antiloop
RUN=thk-$TAG-$ARM; R=$AL/rollouts/$RUN; L=$AL/logs/thk-$TAG; PFDONE=$AL/rollouts/thk-$TAG-PREFETCH_DONE.json
DPO=/jfs/liuhanzuo/cot-research/antiloop/dpo/r1/lora,/jfs/liuhanzuo/cot-research/antiloop/dpo/r2/lora
PY=/jfs/liuhanzuo/venvs/swebench/bin/python
SSH=(ssh -n -o ConnectTimeout=10 -F /home/.ssh/hbcot_eval_config hbcot-eval)
mkdir -p "$R" "$L"; LOG=$L/run-$ARM.log
log(){ echo "$(date -u +%FT%H:%M:%S) $*" | tee -a "$LOG"; }
case $ARM in none) LORA=();; dpo) LORA=(--lora "$DPO");; *) log "FATAL: ARM must be none or dpo"; exit 1;; esac
N=$(python3 -c "import json;print(len(json.load(open('$TASKS'))))")

NAMES=(); PIDS=(); i=0
for g in $GPUS; do
  free=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i "$g" | awk -F', ' '{print int(($1-$2)/1024)}')
  [ "$free" -ge "$NEED_GIB" ] || { log "GPU $g has $free GiB free (< $NEED_GIB); skipped"; continue; }
  n=$RUN-g$g; p=$(( PORT_BASE + i )); i=$(( i + 1 ))
  mkdir -p "$S/$n"; rm -f "$S/$n/READY.json" "$S/$n/STOP"
  CUDA_VISIBLE_DEVICES=$g setsid bash /home/high-bandwith-cot/scripts/jobs/swe_server.sh "$n" ar --port "$p" "${LORA[@]}" \
    --seed 0 --thinking --max-new-tokens 32768 --max-context 262144 --temperature 1.0 --top-p 0.95 --top-k 20 \
    --session-budget-gib "$BUDGET" --max-batch "$ROWS" --prefill-chunk 4096 > "$L/server-$n.out" 2>&1 < /dev/null &
  NAMES+=("$n"); PIDS+=($!)
  log "server $n on GPU $g ($free GiB free), port $p, rows $ROWS, budget $BUDGET GiB, arm $ARM"
done
[ ${#NAMES[@]} -gt 0 ] || { log "FATAL: no card had $NEED_GIB GiB free"; exit 1; }
stop_servers(){ for n in "${NAMES[@]}"; do touch "$S/$n/STOP"; done; sleep 30
                for p in "${PIDS[@]}"; do kill -- -"$p" 2>/dev/null; done; log "servers stopped: ${NAMES[*]}"; }
for t in $(seq 1 120); do
  ok=0; for n in "${NAMES[@]}"; do [ -f "$S/$n/READY.json" ] && ok=$(( ok + 1 )); done
  [ "$ok" -ge 1 ] && break
  alive=0; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ "$alive" = 1 ] || { log "FATAL: every server died before READY (see $L/server-*.out)"; exit 1; }
  sleep 15
done
[ "$ok" -ge 1 ] || { log "FATAL: no server ready after 30 min"; stop_servers; exit 1; }
log "first server ready ($ok/${#NAMES[@]}); the others join when their READY.json appears"

if [ "$PREFETCH" = 1 ]; then
  rm -f "$PFDONE"
  "${SSH[@]}" "cd /home/high-bandwith-cot/scripts/antiloop || exit 1; setsid nohup $PY -u prefetch_gym.py --tasks $TASKS \
     --run-dir $R --ahead $(( N + 10 )) --done-file $PFDONE >> $L/prefetch.log 2>&1 < /dev/null &" && log "prefetcher launched on hbcot-eval"
fi
SV=$(IFS=,; echo "${NAMES[*]}")
"${SSH[@]}" "cd /home/high-bandwith-cot/scripts/antiloop || exit 1; setsid nohup $PY -u run_gym_agent.py --servers $SV --tasks $TASKS \
   --output $RUN --concurrency $ROWS --max-calls $MAX_CALLS --task-hours $TASK_HOURS --request-timeout 7200 --session-prefix thk-$ARM: \
   --thinking-history keep $([ "$KEEP_IMAGES" = 1 ] && echo --keep-images) --prefetch-done $PFDONE $([ "$OFFLINE" = 1 ] && echo --offline) >> $L/agent-$ARM.log 2>&1 < /dev/null &" \
  || log "WARN ssh returned non-zero (check pgrep -af 'output $RUN ' on hbcot-eval)"
log "agent launched on hbcot-eval: $RUN, $N tasks, servers $SV, offline=$OFFLINE"

t0=$(date +%s); it=0; sleep 120
while :; do
  it=$(( it + 1 ))
  c=$(find "$R" -maxdepth 2 -name RESULT.json 2>/dev/null | wc -l)
  if ! "${SSH[@]}" "pgrep -f -- '--output [t]${RUN#t} ' > /dev/null"; then log "agent exited: $c results (see $L/agent-$ARM.log)"; break; fi
  alive=0; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ "$alive" = 1 ] || { log "FATAL: all servers died with $c results; agent left running (it waits for a server)"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt $(( HOURS * 3600 )) ] && { log "deadline $HOURS h: $c results; stopping (rerun resumes)";
      "${SSH[@]}" "pkill -f -- '--output [t]${RUN#t} '"; break; }
  [ $(( it % 15 )) -eq 0 ] && log "progress: $c/$N results"
  sleep 120
done
stop_servers
