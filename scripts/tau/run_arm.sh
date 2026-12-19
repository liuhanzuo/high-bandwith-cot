#!/usr/bin/env bash
# One tau2-bench arm against the block_server that serves it (2026-12-13).
# Usage: run_arm.sh ARM DOMAIN TASK_IDS OUT [extra tau2 run args]
#   ARM: k2 | ar  (agent side; the user simulator always runs on the AR server)
#   TASK_IDS: space-separated, e.g. "0 1 2" or "all"
# Starts the shim on $SHIM_PORT if it is not up, then runs tau2 with one session namespace per invocation.
set -uo pipefail
ARM=${1:?ARM}; DOM=${2:?DOMAIN}; IDS=${3:?TASK_IDS}; OUT=${4:?OUT}; shift 4
S=/jfs/liuhanzuo/cot-research/swe/serve
PORT=${SHIM_PORT:-9100}
K2=$(python3 -c "import json;print(json.load(open('$S/tau-k2/READY.json'))['url'])")
AR=$(python3 -c "import json;print(json.load(open('$S/tau-ar/READY.json'))['url'])")
if ! curl -s --max-time 2 http://127.0.0.1:$PORT/ >/dev/null; then
  setsid nohup python3 /home/high-bandwith-cot/scripts/tau/shim.py --port $PORT \
    --upstream k2=$K2 --upstream ar=$AR > /tmp/tau_shim_$PORT.log 2>&1 < /dev/null &
  for i in $(seq 1 40); do curl -s --max-time 1 http://127.0.0.1:$PORT/ >/dev/null && break; sleep 0.5; done
fi
[ "$IDS" = all ] && IDS="$(/jfs/liuhanzuo/venvs/agent-eval/bin/python - "$DOM" <<'PY'
import json, sys
t = json.load(open(f'/jfs/liuhanzuo/datasets/tau2-bench/data/tau2/domains/{sys.argv[1]}/tasks.json'))
print(' '.join(str(x['id']) for x in t))
PY
)"
R=/jfs/liuhanzuo/cot-research/tau/results/$OUT; mkdir -p $R
# Communicate-info scoring. The semantic judge is tau2's default; it needs an OpenAI-compatible key, which
# this box only has through a gateway that serves codex-auto-review. Without the key file, fall back to
# tau2's own substring matcher. The key rides in the environment so it never lands in results.json.
JUDGE_KEY_FILE=${JUDGE_KEY_FILE:-/jfs/liuhanzuo/cot-research/tau/judge_key}
JUDGE_MODEL=${JUDGE_MODEL:-openai/codex-auto-review}
JUDGE_BASE=${JUDGE_BASE:-https://xiaogoutoken.com/v1}
judge=()
if [ -f "$JUDGE_KEY_FILE" ]; then
  export OPENAI_API_KEY=$(cat "$JUDGE_KEY_FILE")
  CS=${SCORER:-semantic}
else
  CS=${SCORER:-substring}
fi
[ "$CS" = semantic ] && judge=(--communicate-judge "{\"model\":\"$JUDGE_MODEL\",\"model_args\":{\"api_base\":\"$JUDGE_BASE\",\"reasoning_effort\":\"low\"}}")
# User simulator. Default is our own AR server, so the simulator stays constant across arms; USER_LLM=openai/gpt-5.5
# sends it to the OpenAI-compatible gateway instead (tau2 routes gpt-5* through the Responses bridge).
USER=${USER_LLM:-openai/ar}
case "$USER" in
  openai/gpt-5*) user_args="{\"api_base\":\"${USER_BASE:-https://xiaogoutoken.com/v1}\",\"api_key\":\"$OPENAI_API_KEY\"}" ;;
  *)             user_args="{\"api_base\":\"http://127.0.0.1:$PORT/t/$OUT-u/v1\",\"api_key\":\"x\"}" ;;
esac
cd /jfs/liuhanzuo/src/tau2-bench
export TAU2_DATA_DIR=/jfs/liuhanzuo/datasets/tau2-bench/data
exec /jfs/liuhanzuo/venvs/agent-eval/bin/tau2 run --domain "$DOM" --task-ids $IDS \
  --agent llm_agent --agent-llm "openai/$ARM" \
  --agent-llm-args "{\"api_base\":\"http://127.0.0.1:$PORT/t/$OUT-a/v1\",\"api_key\":\"x\"}" \
  --user user_simulator --user-llm "$USER" \
  --user-llm-args "$user_args" \
  --max-concurrency "${CONC:-1}" --communicate-scorer "$CS" "${judge[@]}" --save-to "$R" "$@"
