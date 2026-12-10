#!/usr/bin/env bash
# Launch a fully isolated OpenCode instance against the dormouse checkpoint.
#
# The user runs `opencode` themselves. This script never touches their config, data
# directory, service or default port: OPENCODE_CONFIG points at /tmp/opencode, every XDG
# directory is redirected, `--standalone` starts a private server, and the API port is
# 8124 (8123 is occupied by an unrelated process on this host).
#
#   tools/local_lo.sh serve              # start the OpenAI-compatible dormouse server
#   tools/local_lo.sh run "fix the test" # one isolated headless run
#   tools/local_lo.sh status             # prove which processes and dirs are ours
#
# For the distillation provider (a stronger local model) set
#   LO_CONFIG=/tmp/opencode/lo-config/opencode.json LO_MODEL=local/bonsai
set -euo pipefail

TRAIN="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${LO_PORT:-8124}"
BASE="http://127.0.0.1:${PORT}/v1"
CONFIG_DIR="${LO_CONFIG_DIR:-/tmp/opencode/lo-config-dormouse}"
CONFIG="${LO_CONFIG:-${CONFIG_DIR}/opencode.json}"
MODEL="${LO_MODEL:-dormouse/local}"
PIDFILE="/tmp/opencode/lo-server-${PORT}.pid"
LOGDIR="/tmp/opencode/lo-logs"
mkdir -p "$CONFIG_DIR" "$LOGDIR" \
  /tmp/opencode/lo-data /tmp/opencode/lo-xdg /tmp/opencode/lo-cache /tmp/opencode/lo-state

if [ ! -f "$CONFIG" ]; then
  cat >"$CONFIG" <<JSON
{
  "\$schema": "https://opencode.ai/config.json",
  "model": "dormouse/local",
  "providers": {
    "dormouse": {
      "name": "Dormouse local checkpoint",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "${BASE}",
        "apiKey": "empty"
      },
      "models": {
        "local": {
          "modelID": "dormouse",
          "name": "Dormouse SFT",
          "capabilities": {"tools": true, "input": ["text"], "output": ["text"]},
          "limit": {"context": 16384, "output": 64}
        }
      }
    }
  },
  "agents": {
    "runner": {
      "description": "Minimal terminal task runner",
      "mode": "primary",
      "system": "You are a terminal agent working in one directory. Use the shell tool to inspect and change files. Reply with one tool call at a time, in exactly this form and nothing else: <tool_call>{\"name\":\"shell\",\"arguments\":{\"command\":\"ls\"}}</tool_call>. Never put a tool call in a markdown fence. After a tool result, call another tool or reply with exactly DONE when the task is complete.",
      "steps": 3,
      "permissions": [
        { "action": "*", "resource": "*", "effect": "deny" },
        { "action": "shell", "resource": "*", "effect": "allow" }
      ]
    }
  }
}
JSON
fi

isolate() {
  export OPENCODE_CONFIG="$CONFIG"
  export XDG_DATA_HOME=/tmp/opencode/lo-data
  export XDG_CONFIG_HOME=/tmp/opencode/lo-xdg
  export XDG_CACHE_HOME=/tmp/opencode/lo-cache
  export XDG_STATE_HOME=/tmp/opencode/lo-state
  export OPENCODE_DISABLE_FREE_MODELS=1
  export OPENAI_BASE_URL="$BASE"
  export OPENAI_API_KEY=empty
}

start_server() {
  if curl -sf -m 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
    echo "server already on ${PORT}"
    return
  fi
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "server pid $(cat "$PIDFILE") alive but not answering; refusing to start a second"
    exit 1
  fi
  (
    cd "$TRAIN"
    setsid env DORMOUSE_KDA_FLA=0 PYTHONPATH="$TRAIN/src" \
      .venv/bin/python tools/serve_openai.py \
      --config "${LO_TRAIN_CONFIG:-configs/sft2.toml}" \
      --checkpoint "${LO_CKPT:-runs/sft2/ckpt.pt}" \
      --port "$PORT" --max-tokens "${LO_MAX_TOKENS:-64}" \
      >"$LOGDIR/server-${PORT}.log" 2>&1 < /dev/null &
    echo $! >"$PIDFILE"
  )
  for _ in $(seq 1 60); do
    if curl -sf -m 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
      echo "server ready on ${PORT} (pid $(cat "$PIDFILE"))"
      return
    fi
    sleep 1
  done
  echo "server failed to start; see $LOGDIR/server-${PORT}.log"
  tail -20 "$LOGDIR/server-${PORT}.log" || true
  exit 1
}

case "${1:-help}" in
  serve)
    start_server
    ;;
  run)
    shift
    start_server
    isolate
    exec opencode --standalone run --format json --auto --model "$MODEL" "$@"
    ;;
  status)
    echo "config=$CONFIG model=$MODEL port=$PORT"
    echo "data=$XDG_DATA_HOME"
    ps aux | grep -E "[o]pencode (serve|run)|[o]pencode --standalone" || true
    curl -sf -m 2 "${BASE}/models" >/dev/null && echo "dormouse server: up" || echo "dormouse server: down"
    ;;
  *)
    sed -n '2,20p' "$0"
    ;;
esac
