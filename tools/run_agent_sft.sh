#!/usr/bin/env bash
# One prepared demo: base agent eval, the agent SFT on cont_v2, the 3-task eval, one JSON.
#
# The point of this run: `sft_agent_clean` was trained on a 32,768-vocab base with no
# `<|end|>` row, so it could never stop (measured: all `stop=False`). cont_v2 is vocab
# 32,773 with `<|end|>` = 32770 trained, and `data-agentic-special` is the same agent
# corpus re-encoded with the special tokenizer so the stop id is actually in the stream.
#
# The card belongs to the pretrain job; this refuses to start while that PID is alive.
# `--dry-run` prints the commands and exits 0 without touching CUDA.
#
#   bash tools/run_agent_sft.sh --dry-run
#   AGENT_CONFIG=configs/sft_agent_v2_lastblock.toml bash tools/run_agent_sft.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:../core/src:../dormouse-kernels/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
CONFIG="${AGENT_CONFIG:-configs/sft_agent_v2.toml}"
BASE=../train-frozen/runs/cont_v2/ckpt.pt

case "$CONFIG" in
  *lastblock*) OUT=runs/sft_agent_v2_lastblock ;;
  *full*) OUT=runs/sft_agent_v2_full ;;
  *) OUT=runs/sft_agent_v2 ;;
esac
DEMO=$OUT/demo

DRY_RUN=0
DEVICE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --device)
      DEVICE="${2:?--device needs a value}"
      shift
      ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

# The card is the fast path and the default; --device cpu is the demo path while the
# pretrain job holds it. Resolved from the installed torch, not from a hardcoded flag:
# the old literal `--device cpu` made a CPU-only script out of a CUDA machine.
if [ -z "$DEVICE" ]; then
  if $PY -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)'; then
    DEVICE=cuda
  else
    DEVICE=cpu
  fi
fi

# Two config fields are CUDA-only, and a CPU run does not fail cleanly on either: the
# bf16 master is refused at build, and nvfp4 aborts at the first `counters.check()`
# with `MissingReport: lowbit`. Refuse here, by name, instead of editing the config.
if [ "$DEVICE" = cpu ]; then
  if ! $PY - "$CONFIG" <<'PY'
import sys
import tomllib

with open(sys.argv[1], "rb") as handle:
    config = tomllib.load(handle)
lowbit = config.get("model", {}).get("lowbit_mode", "off")
shadow = config.get("train", {}).get("shadow_dtype", "fp32")
bad = []
if lowbit != "off":
    bad.append(f"model.lowbit_mode={lowbit!r} (the lowbit counters never report on CPU)")
if shadow == "bf16":
    bad.append(f"train.shadow_dtype={shadow!r} (the trainer needs CUDA for a bf16 master)")
if bad:
    print("refusing a CPU run: " + "; ".join(bad), file=sys.stderr)
    print("run with --device cuda, or set both fields for CPU: lowbit_mode='off', shadow_dtype='fp32'", file=sys.stderr)
    sys.exit(3)
PY
  then
    exit 3
  fi
fi

if [ "$DRY_RUN" = 1 ]; then
  cat <<EOF
dry-run in $(pwd); device=$DEVICE; no plan, no eval, no training, no CUDA work:
  $PY -m dormouse_train.cli preflight --config $CONFIG --yes --allow-dirty
  $PY tools/agentic/evaluate.py --config $CONFIG --checkpoint $BASE --label base --split heldout --limit 3 --max-steps 4 --max-new 192 --device $DEVICE --out $DEMO/base
  $PY -m dormouse_train.cli train --config $CONFIG --device $DEVICE
  $PY tools/agentic/evaluate.py --config $CONFIG --checkpoint $OUT/ckpt.pt --label sft --split heldout --limit 3 --max-steps 4 --max-new 192 --device $DEVICE --out $DEMO/sft
  summarise -> $DEMO/demo_report.json
the real run refuses first while PID 1905152 lives, for a cuda run only (exit 1)
EOF
  exit 0
fi

if [ "$DEVICE" = cuda ] && kill -0 1905152 2>/dev/null; then
  echo "refusing: PID 1905152 still holds the card" >&2
  exit 1
fi

head=$(git rev-parse HEAD)
if [ -n "$(git status --porcelain)" ]; then dirty=true; else dirty=false; fi

$PY -m dormouse_train.cli preflight --config "$CONFIG" --yes --allow-dirty

# The correction head is zero (or absent) at step 0, so the base must score like the base.
$PY tools/agentic/evaluate.py --config "$CONFIG" --checkpoint "$BASE" \
  --label base --split heldout --limit 3 --max-steps 4 --max-new 192 --device "$DEVICE" \
  --out "$DEMO/base"

$PY -m dormouse_train.cli train --config "$CONFIG" --device "$DEVICE"

# The three-task agent eval: resolved, valid calls, and how each episode stopped.
$PY tools/agentic/evaluate.py --config "$CONFIG" --checkpoint "$OUT/ckpt.pt" \
  --label sft --split heldout --limit 3 --max-steps 4 --max-new 192 --device "$DEVICE" \
  --out "$DEMO/sft"

$PY - "$DEMO" "$CONFIG" "$BASE" "$OUT" "$head" "$dirty" <<'EOF'
import json
import sys
from pathlib import Path

demo, config, base, run, head, dirty = sys.argv[1:7]
demo = Path(demo)
dirty = dirty == "true"


def rows(label: str) -> list[dict]:
    path = demo / label / f"{label}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def commands(label: str, task: str) -> list[dict]:
    path = demo / label / "transcripts" / label / task / "s000.json"
    if not path.exists():
        return []
    calls = json.loads(path.read_text())["calls"]
    return [{"tool": call["tool"], "arguments": call["arguments"]} for call in calls]


def summary(label: str) -> dict:
    rs = rows(label)
    return {
        "episodes": len(rs),
        "resolved": sum(int(r["resolved"]) for r in rs),
        "valid_calls": sum(int(r["valid_tool_calls"]) for r in rs),
        "stopped": sum(int(r["stopped"]) for r in rs),
        "stopped_by": sorted({str(r["stopped_by"]) for r in rs}),
    }


payload = {
    "git": {"head": head, "dirty": dirty},
    "config": config,
    "base_checkpoint": base,
    "trained_checkpoint": f"{run}/ckpt.pt",
    "commands_issued": [
        f"{config}: plan",
        f"agentic/evaluate.py base --limit 3 --max-steps 4 --device cpu",
        f"dormouse_train.cli train --device cpu",
        f"agentic/evaluate.py sft --limit 3 --max-steps 4 --device cpu",
    ],
    "tasks": [],
    "summary": {"base": summary("base"), "sft": summary("sft")},
}
for label in ("base", "sft"):
    for row in rows(label):
        payload["tasks"].append(
            {
                "label": label,
                "task": row["task"],
                "family": row["family"],
                "resolved": row["resolved"],
                "valid_calls": row["valid_tool_calls"],
                "stopped": row["stopped"],
                "stopped_by": row["stopped_by"],
                "commands": commands(label, row["task"]),
            }
        )
report = demo / "demo_report.json"
report.write_text(json.dumps(payload, indent=1))
print(json.dumps({k: v for k, v in payload.items() if k != "tasks"}, indent=1))
EOF
