#!/usr/bin/env bash
# Chat probe every 4000 steps on the continuation run, on CPU, so it never touches the card.
#
# The checkpoint is replaced by rename, so a read here sees a whole file; `ckpt.step` is
# written after it, and both are checked. Probe at 4000, 8000, ... until the run exits.
set -u
cd "$(dirname "$0")/.." || exit 1
run=${RUN:-runs/cont_v1}
last=0
while [ -f "$run/ckpt.step" ]; do
  step=$(cat "$run/ckpt.step" 2>/dev/null || echo 0)
  if [ "$step" -ge $((last + 4000)) ] && [ $((step % 4000)) -eq 0 ]; then
    .venv/bin/python tools/cont_probe.py --ckpt "$run/ckpt.pt" \
      --config configs/cont_v1.toml --out "$run/chat_probe.jsonl" \
      >> /tmp/opencode/cont_probe.log 2>&1
    last=$step
  fi
  sleep 60
done
