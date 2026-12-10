#!/usr/bin/env bash
# Fan the base model across four ports and four runner processes.
#
# One server serialises every completion (the model is not thread-safe), so four
# processes is the only way to use the idle CPU around one model call. Each runner owns
# an equal slice of the task file, so all tasks are covered on every rollout.
#
#   tools/agentic/base_fanout.sh [servers] [runs]
set -euo pipefail
TRAIN="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$TRAIN"
SERVERS="${1:-4}"
RUNS="${2:-4}"
BASE_PORT="${LO_BASE_PORT:-8124}"
CONFIG=/tmp/opencode/lo-config-base/opencode.json
LOGDIR=/tmp/opencode/lo-logs
mkdir -p "$LOGDIR"

pids=()
for i in $(seq 0 $((SERVERS - 1))); do
  port=$((BASE_PORT + i))
  if curl -sf -m 2 "http://127.0.0.1:${port}/v1/models" >/dev/null; then
    echo "port ${port} already serving"
    continue
  fi
  (
    setsid env DORMOUSE_KDA_FLA=0 PYTHONPATH="$TRAIN/src" \
      .venv/bin/python tools/serve_openai.py \
      --config configs/archive/sft2.toml --checkpoint runs/sft2/ckpt.pt \
      --port "$port" --max-tokens 64 \
      >"$LOGDIR/server-${port}.log" 2>&1 < /dev/null &
  )
  pids+=("$port")
done

for port in "${pids[@]}"; do
  for _ in $(seq 1 90); do
    curl -sf -m 2 "http://127.0.0.1:${port}/v1/models" >/dev/null && break
    sleep 1
  done
  curl -sf -m 2 "http://127.0.0.1:${port}/v1/models" >/dev/null || {
    echo "server ${port} failed"; tail -5 "$LOGDIR/server-${port}.log"; exit 1;
  }
  echo "server ${port} ready"
done

total=$(wc -l < data-agentic/tasks/tasks.jsonl)
per=$(( (total + SERVERS - 1) / SERVERS ))
for i in $(seq 0 $((SERVERS - 1))); do
  port=$((BASE_PORT + i))
  offset=$((i * per))
  label="base$((i + 1))"
  LO_BASE_URL="http://127.0.0.1:${port}/v1" \
    python3 tools/agentic/run.py --label "$label" --model dormouse/local \
    --config "$CONFIG" --agent runner --runs "$RUNS" --workers 1 \
    --offset "$offset" --limit "$per" --timeout 90 --resume \
    >"/tmp/opencode/${label}.log" 2>&1 &
  echo $! >"/tmp/opencode/${label}.pid"
  echo "runner ${label} offset ${offset} port ${port}"
done
wait || true
: > data-agentic/trajectories/base.jsonl
for i in $(seq 1 "$SERVERS"); do
  [ -f "data-agentic/trajectories/base${i}.jsonl" ] && \
    cat "data-agentic/trajectories/base${i}.jsonl" >> data-agentic/trajectories/base.jsonl
done
wc -l data-agentic/trajectories/base.jsonl
