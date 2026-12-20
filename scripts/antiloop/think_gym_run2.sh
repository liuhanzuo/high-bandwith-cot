#!/usr/bin/env bash
# think_gym_run.sh generalised to any serving mode (2026-12-18; a copy, because the P1 drivers are still executing the
# original and bash reads a running script from disk). Thinking-mode rollouts on SWE-Gym: servers on dev-box cards
# (one per card in GPUS), the agent (run_gym_agent.py, thinking keep, no loop nudge/stop) on hbcot-eval.
#   BASE=none|dpo    backbone: original Qwen3.8-27B, or with the DPO r1+r2 LoRAs merged (--lora)
#   MODE / SRV_EXTRA block_server mode and extra args (default ar); e.g. MODE=hybrid SRV_EXTRA="--k 2 --block-lora
#                    --keep-blocks --reader-weights R --mtp-weights M --return-tokens"
#   STUDENT          {"version", "lora", ...} json copied into each server dir and served with --lora-watch; after READY
#                    a server whose server.log shows no lora_swap is stopped (the Verified-500 adapter bug)
#   ARM              label: results antiloop/rollouts/thk-<TAG>-<ARM>, servers swe/serve/thk-<TAG>-<ARM>-g<card>
#   PFDONE_TAG       whose prefetch marker to wait on (default TAG); images must already be there (this script never
#                    starts a prefetcher: run it on a task list another arm prefetched with --keep-images)
# Usage (dev box): ARM=none-h2th1 BASE=none MODE=hybrid SRV_EXTRA=".." STUDENT=..json GPUS="5" TAG=p1
#                  TASKS=/jfs/.../tasks/x.json PORT_BASE=8785 [ROWS=6] [BUDGET=16] [HOURS=22] [OFFLINE=1] bash think_gym_run2.sh
set -uo pipefail
ARM=${ARM:?label}; BASE=${BASE:?none|dpo}; GPUS=${GPUS:?cards}; TAG=${TAG:?tag}; TASKS=${TASKS:?task list}
PORT_BASE=${PORT_BASE:?port}; MODE=${MODE:-ar}; SRV_EXTRA=${SRV_EXTRA:-}; STUDENT=${STUDENT:-}
ROWS=${ROWS:-6}; BUDGET=${BUDGET:-16}; MAX_CALLS=${MAX_CALLS:-500}; TASK_HOURS=${TASK_HOURS:-20}; HOURS=${HOURS:-22}; NEED_GIB=${NEED_GIB:-110}
# OFFLINE=1 (12-19): agent sandboxes without network and with git history cut back to the base commit (--offline,
# scripts/swe/swe_box.STRIP_FUTURE_GIT); grading stays online. Default 0 = the setting of every run before 12-19.
OFFLINE=${OFFLINE:-0}
S=/jfs/liuhanzuo/cot-research/swe/serve; AL=/jfs/liuhanzuo/cot-research/antiloop
RUN=thk-$TAG-$ARM; R=$AL/rollouts/$RUN; L=$AL/logs/thk-$TAG; PFDONE=$AL/rollouts/thk-${PFDONE_TAG:-$TAG}-PREFETCH_DONE.json
DPO=/jfs/liuhanzuo/cot-research/antiloop/dpo/r1/lora,/jfs/liuhanzuo/cot-research/antiloop/dpo/r2/lora
PY=/jfs/liuhanzuo/venvs/swebench/bin/python
SSH=(ssh -n -o ConnectTimeout=10 -F /home/.ssh/hbcot_eval_config hbcot-eval)
mkdir -p "$R" "$L"; LOG=$L/run-$ARM.log
log(){ echo "$(date -u +%FT%H:%M:%S) $*" | tee -a "$LOG"; }
case $BASE in none) LORA=();; dpo) LORA=(--lora "$DPO");; *) log "FATAL: BASE must be none or dpo"; exit 1;; esac
N=$(python3 -c "import json;print(len(json.load(open('$TASKS'))))")

NAMES=(); PIDS=(); i=0
for g in $GPUS; do
  free=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i "$g" | awk -F', ' '{print int(($1-$2)/1024)}')
  [ "$free" -ge "$NEED_GIB" ] || { log "GPU $g has $free GiB free (< $NEED_GIB); skipped"; continue; }
  n=$RUN-g$g; p=$(( PORT_BASE + i )); i=$(( i + 1 ))
  mkdir -p "$S/$n"; rm -f "$S/$n/READY.json" "$S/$n/STOP"
  WATCH=()
  if [ -n "$STUDENT" ]; then
    cp "$STUDENT" "$S/$n/STUDENT.json" && [ -s "$S/$n/STUDENT.json" ] || { log "FATAL: cannot write $S/$n/STUDENT.json"; exit 1; }
    WATCH=(--lora-watch "$S/$n/STUDENT.json")
  fi
  CUDA_VISIBLE_DEVICES=$g setsid bash /home/high-bandwith-cot/scripts/jobs/swe_server.sh "$n" "$MODE" --port "$p" "${LORA[@]}" \
    --seed 0 --thinking --max-new-tokens 32768 --max-context 262144 --temperature 1.0 --top-p 0.95 --top-k 20 \
    --session-budget-gib "$BUDGET" --max-batch "$ROWS" --prefill-chunk 4096 "${WATCH[@]}" $SRV_EXTRA \
    > "$L/server-$n.out" 2>&1 < /dev/null &
  NAMES+=("$n"); PIDS+=($!)
  log "server $n on GPU $g ($free GiB free), port $p, base $BASE, mode $MODE ${SRV_EXTRA:+($SRV_EXTRA) }${STUDENT:+student $STUDENT }rows $ROWS, budget $BUDGET GiB"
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
if [ -n "$STUDENT" ]; then
  for n in "${NAMES[@]}"; do
    [ -f "$S/$n/READY.json" ] || continue
    sw=$(grep -m1 '"lora_swap"' "$S/$n/server.log")
    [ -n "$sw" ] || { log "FATAL: adapter not applied on $n (no lora_swap in server.log)"; stop_servers; exit 1; }
    log "student adapter applied on $n: $sw"
  done
fi
log "first server ready ($ok/${#NAMES[@]})"

SV=$(IFS=,; echo "${NAMES[*]}")
"${SSH[@]}" "cd /home/high-bandwith-cot/scripts/antiloop || exit 1; setsid nohup $PY -u run_gym_agent.py --servers $SV --tasks $TASKS \
   --output $RUN --concurrency $ROWS --max-calls $MAX_CALLS --task-hours $TASK_HOURS --request-timeout 7200 --session-prefix thk-$ARM: \
   --thinking-history keep --keep-images --prefetch-done $PFDONE $([ "$OFFLINE" = 1 ] && echo --offline) >> $L/agent-$ARM.log 2>&1 < /dev/null &" \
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
