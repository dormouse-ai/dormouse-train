#!/usr/bin/env bash
# One demo: base chat eval, the format SFT, its chat eval, then a 20-prompt acceptance.
# The card belongs to the pretrain job; this refuses to start while that PID is alive.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:../core/src:../dormouse-kernels/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
OUT=runs/sft_chat
BASE=../train-frozen/runs/cont_v2/ckpt.pt

#: `--dry-run` prints the commands this script would run and exits before any CUDA
#: work, so the 01:50 path can be rehearsed while the pretrain still owns the card.
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi

if [ "$DRY_RUN" = 1 ]; then
  cat <<EOF
dry-run in $(pwd); no plan, no eval, no training, no CUDA work:
  $PY -m dormouse_train.cli plan --config configs/sft_chat.toml
  $PY tools/chat_eval.py --config configs/sft_chat.toml --checkpoint $BASE --label base --n 20 --out $OUT/base
  $PY -m dormouse_train.cli train --config configs/sft_chat.toml
  $PY tools/chat_eval.py --config configs/sft_chat.toml --checkpoint $OUT/ckpt.pt --label sft --n 30 --out $OUT/eval
  $PY tools/chat_eval.py --config configs/sft_chat.toml --checkpoint $OUT/ckpt.pt --label accept --n 20 --out $OUT/accept
the real run refuses first while PID 1905152 lives (exit 1)
EOF
  exit 0
fi

if kill -0 1905152 2>/dev/null; then
  echo "refusing: PID 1905152 still holds the card" >&2
  exit 1
fi

head=$(git rev-parse HEAD)
if [ -n "$(git status --porcelain)" ]; then dirty=true; else dirty=false; fi

$PY -m dormouse_train.cli plan --config configs/sft_chat.toml

# The correction head is zero at step 0, so the base must score like the base model.
$PY tools/chat_eval.py --config configs/sft_chat.toml --checkpoint "$BASE" \
  --label base --n 20 --out "$OUT/base"

$PY -m dormouse_train.cli train --config configs/sft_chat.toml

# Adapter eval: the trained format head over the checkpoint the run just wrote.
$PY tools/chat_eval.py --config configs/sft_chat.toml --checkpoint "$OUT/ckpt.pt" \
  --label sft --n 30 --out "$OUT/eval"

# Acceptance: 20 held-out prompts, the thresholds below, one JSON.
$PY tools/chat_eval.py --config configs/sft_chat.toml --checkpoint "$OUT/ckpt.pt" \
  --label accept --n 20 --out "$OUT/accept"

$PY - "$head" "$dirty" <<'EOF'
import json
import sys
from pathlib import Path

head, dirty = sys.argv[1], sys.argv[2] == "true"
out = Path("runs/sft_chat")
accept = json.loads((out / "accept" / "chat_eval.json").read_text())
summary = accept["chat"]
thresholds = {
    "stop_rate_min": 0.8,
    "short_rate_max": 0.25,
    "any_repeat_rate_max": 0.25,
    "duplicate_completion_rate_max": 0.1,
    "median_tokens_max": 180,
}
checks = {
    "stop_rate": summary["stop_rate"] >= thresholds["stop_rate_min"],
    "short_rate": summary["short_rate"] <= thresholds["short_rate_max"],
    "any_repeat_rate": summary["any_repeat_rate"] <= thresholds["any_repeat_rate_max"],
    "duplicate_completion_rate": (
        summary["duplicate_completion_rate"] <= thresholds["duplicate_completion_rate_max"]
    ),
}
#: A median over no rows is an absence, and an absence cannot pass a length gate.
median_tokens = summary["median_tokens"]
checks["median_tokens"] = (
    median_tokens is not None and median_tokens <= thresholds["median_tokens_max"]
)
events = []
journal = out / "run.jsonl"
if journal.exists():
    for line in journal.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("kind") in ("gate", "gate_base", "stop", "end"):
            events.append(record)
payload = {
    "git": {"head": head, "dirty": dirty},
    "thresholds": thresholds,
    "acceptance": {"chat": summary, "checks": checks, "passed": all(checks.values())},
    "rows": accept["chat_rows"],
    "gate_events": events,
}
(out / "demo_report.json").write_text(json.dumps(payload, indent=1))
print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=1))
raise SystemExit(0 if payload["acceptance"]["passed"] else 1)
EOF
