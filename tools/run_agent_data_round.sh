#!/usr/bin/env bash
# One data round, end to end: batch generation -> corpus render -> train -> eval -> probe.
#
#   bash tools/run_agent_data_round.sh --until 08:00                    # the round
#   bash tools/run_agent_data_round.sh --until 08:00 --dry-run          # print the chain
#   SKIP_BATCH=1 bash tools/run_agent_data_round.sh --until 08:00       # reuse batch.jsonl
#
# What it does, in order, and why the order:
#   1. tasks.py --validate + oracle.py  the task file is rebuilt from source, so a prompt
#      fix reaches the jsonl the batch and the renderer read; 0 checkers pass untouched
#      and 288/288 pass with the intended result.
#   2. generate_batch.sh --until        more trajectories; every task covered, resumable,
#      hard stop at the wall clock, never while the pretrain PID lives.
#   3. merge + sft.py                   one corpus: the old bonsai/bonsai-night resolved
#      rows plus this batch. Rows for a task whose prompt changed (rename) are dropped
#      from the old labels: their events were produced under the old prompt.
#   4. probe base -> eval base -> train -> probe sft -> eval sft
#      The probe's baseline is taken before training, so a run that dies in training still
#      leaves the "before" number.
#
# The card is exclusive to this round; a CPU run needs lowbit_mode="off" and
# shadow_dtype="fp32" and is not configured here.
set -uo pipefail
TRAIN="$(cd "$(dirname "$0")/.." && pwd)"
cd "$TRAIN" || exit 1
export PYTHONPATH=src:../core/src:../dormouse-kernels/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python

UNTIL=08:00
TARGET=4000
EPOCHS=2
LABEL=batch
DEVICE=""
SKIP_BATCH="${SKIP_BATCH:-0}"
DRY_RUN=0
GUARD_PID=1905152
SPECIAL=data-agentic-special
CONFIG=configs/sft_agent_v2_round.toml
OUT=runs/sft_agent_v2_round
DEMO=$OUT/demo
BASE=../train-frozen/runs/cont_v2/ckpt.pt

while [ $# -gt 0 ]; do
  case "$1" in
    --until) UNTIL="${2:?}"; shift 2 ;;
    --target) TARGET="${2:?}"; shift 2 ;;
    --epochs) EPOCHS="${2:?}"; shift 2 ;;
    --label) LABEL="${2:?}"; shift 2 ;;
    --device) DEVICE="${2:?}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

say() { printf '%s %s\n' "$(date -Is)" "$*"; }

if [ -z "$DEVICE" ]; then
  if [ "$DRY_RUN" = 1 ]; then
    DEVICE=auto
  elif $PY -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)'; then
    DEVICE=cuda
  else
    DEVICE=cpu
  fi
fi
if [ "$DEVICE" = cpu ]; then
  echo "refusing a CPU round: $CONFIG has lowbit_mode=nvfp4 and shadow_dtype=bf16" >&2
  exit 3
fi

if [ "$DRY_RUN" = 1 ]; then
  cat <<EOF
dry run; device=$DEVICE, nothing is started:
  1. $PY tools/agentic/tasks.py --validate && $PY tools/agentic/oracle.py
  2. bash tools/agentic/generate_batch.sh --until $UNTIL --target $TARGET --label $LABEL
  3. merge $SPECIAL/trajectories/$LABEL.jsonl + old labels (rename rows dropped)
  4. $PY tools/agentic/sft.py --label round --out $SPECIAL --tokenizer tokenizer32k_special.json
  5. derive $CONFIG (out=$OUT, tokens=$EPOCHS x bin tokens)
  6. $PY tools/agentic/probe_turn2.py --config $CONFIG --checkpoint $BASE --label probe-base --out $DEMO --device $DEVICE
  7. $PY tools/agentic/evaluate.py --config $CONFIG --checkpoint $BASE --label round-base --split heldout --limit 3 --max-steps 4 --max-new 192 --out $DEMO --device $DEVICE
  8. $PY -m dormouse_train.cli train --config $CONFIG --device $DEVICE --steps <$EPOCHS epochs>
  9. $PY tools/agentic/probe_turn2.py --config $CONFIG --checkpoint $OUT/ckpt.pt --label probe-sft --out $DEMO --device $DEVICE
 10. $PY tools/agentic/evaluate.py --config $CONFIG --checkpoint $OUT/ckpt.pt --label round-sft --split heldout --limit 3 --max-steps 4 --max-new 192 --out $DEMO --device $DEVICE
 11. $DEMO/ROUND.md + $DEMO/round.json
EOF
  if [ "$SKIP_BATCH" = 1 ]; then
    echo "SKIP_BATCH=1: step 2 runs only as a summary of the existing $LABEL.jsonl"
    .venv/bin/python tools/agentic/report_batch.py --label "$LABEL" --data data-agentic --status reused
  else
    bash tools/agentic/generate_batch.sh --until "$UNTIL" --target "$TARGET" --label "$LABEL" --dry-run
  fi
  exit 0
fi

if kill -0 "$GUARD_PID" 2>/dev/null; then
  echo "refusing: PID $GUARD_PID still holds the card ($(tr '\0' ' ' <"/proc/$GUARD_PID/cmdline" 2>/dev/null))" >&2
  exit 1
fi

# 1. The task file, rebuilt and proven before anything spends the card.
$PY tools/agentic/tasks.py --validate || exit 1
$PY tools/agentic/oracle.py || exit 1

# 2. More trajectories.
if [ "$SKIP_BATCH" = 0 ]; then
  bash tools/agentic/generate_batch.sh --until "$UNTIL" --target "$TARGET" --label "$LABEL" || exit 1
else
  say "SKIP_BATCH=1: reusing data-agentic/trajectories/$LABEL.jsonl"
fi

# 3. One corpus: old labels minus tasks whose prompt changed, plus this batch.
$PY - "$LABEL" <<'PY' || exit 1
import json, sys
from pathlib import Path

label = sys.argv[1]
runs = Path("data-agentic/trajectories")
#: The rename prompt now names check.py, so an old rename event stream was produced under
#: a prompt that no longer exists; training the new prompt on the old behaviour is wrong.
changed = ("rename-",)
out = Path("data-agentic-special/trajectories/round.jsonl")
seen = set()
kept = dropped = 0
with out.open("w") as sink:
    for name in ("bonsai.jsonl", "bonsai-night.jsonl", label + ".jsonl"):
        path = runs / name
        if not path.exists():
            continue
        for line in path.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            task = str(record.get("task"))
            if name != label + ".jsonl" and task.startswith(changed):
                dropped += 1
                continue
            key = (task, record.get("rollout"))
            if key in seen:
                continue
            seen.add(key)
            sink.write(line + "\n")
            kept += 1
print(f"{out}: {kept} records ({dropped} stale-prompt rows dropped)")
PY

# 4. Render the bin the trainer reads.
$PY tools/agentic/sft.py --label round --out "$SPECIAL" --tokenizer tokenizer32k_special.json || exit 1

# 5. A config for this corpus size, in a new run directory so the last round stays readable.
read -r tokens steps <<<"$($PY - "$CONFIG" "$EPOCHS" "$SPECIAL/train.bin.json" "$OUT" <<'PY'
import json, re, sys
import tomllib

config, epochs, meta_path, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
meta = json.loads(open(meta_path).read())
cfg = tomllib.load(open(config, "rb"))
source = open("configs/sft_agent_v2.toml").read()
tokens = epochs * int(meta["tokens"])
text = source.replace('out = "runs/sft_agent_v2"', f'out = "{out}"')
text = re.sub(r"(?m)^tokens = \d+$", f"tokens = {tokens}", text, count=1)
open(config, "w").write(text)
per_step = int(cfg["train"]["batch"]) * int(cfg["model"]["seq_len"])
print(tokens, -(-tokens // per_step))
PY
)" || exit 1
say "corpus $SPECIAL/train.bin: $tokens tokens, $EPOCHS epochs = $steps steps at $CONFIG"

# 6. The baseline probe, before training can fail.
mkdir -p "$DEMO"
$PY tools/agentic/probe_turn2.py --config "$CONFIG" --checkpoint "$BASE" \
  --label probe-base --out "$DEMO" --device "$DEVICE" || exit 1
$PY tools/agentic/evaluate.py --config "$CONFIG" --checkpoint "$BASE" \
  --label round-base --split heldout --limit 3 --max-steps 4 --max-new 192 \
  --out "$DEMO" --device "$DEVICE" || exit 1

# 7. Train, then measure the same two things on the trained checkpoint.
$PY -m dormouse_train.cli plan --config "$CONFIG" || exit 1
$PY -m dormouse_train.cli train --config "$CONFIG" --device "$DEVICE" --steps "$steps" || exit 1
$PY tools/agentic/probe_turn2.py --config "$CONFIG" --checkpoint "$OUT/ckpt.pt" \
  --label probe-sft --out "$DEMO" --device "$DEVICE" || exit 1
$PY tools/agentic/evaluate.py --config "$CONFIG" --checkpoint "$OUT/ckpt.pt" \
  --label round-sft --split heldout --limit 3 --max-steps 4 --max-new 192 \
  --out "$DEMO" --device "$DEVICE" || exit 1

# 8. The round report: probe verdict first, because that is the acceptance criterion.
$PY - "$DEMO" "$OUT" "$SPECIAL" "$CONFIG" "$LABEL" <<'PY'
import json, subprocess, sys
from pathlib import Path

demo, run, special, config, label = (Path(sys.argv[1]), Path(sys.argv[2]),
                                     Path(sys.argv[3]), sys.argv[4], sys.argv[5])

def load(name, default=None):
    path = demo / name
    return json.loads(path.read_text()) if path.exists() else default

def episodes(tag):
    path = demo / f"{tag}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] \
        if path.exists() else []
    return {"episodes": len(rows),
            "resolved": sum(int(r.get("resolved", False)) for r in rows),
            "valid_calls": sum(int(r.get("valid_tool_calls", 0)) > 0 for r in rows),
            "stopped": sum(int(r.get("stopped", False)) for r in rows)}

probe_base = load("probe-base.probe.json", {})
probe_sft = load("probe-sft.probe.json", {})
bin_meta = json.loads((special / "train.bin.json").read_text())
batch = json.loads((Path("data-agentic/trajectories") / f"{label}.summary.json").read_text()) \
    if (Path("data-agentic/trajectories") / f"{label}.summary.json").exists() else {}
head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                      text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "status", "--porcelain"],
                            capture_output=True, text=True).stdout.strip())
payload = {
    "git": {"head": head, "dirty": dirty},
    "config": config,
    "corpus": {k: bin_meta.get(k) for k in
               ("label", "tokens", "supervised_tokens", "supervised_fraction", "documents",
                "heldout_tokens", "heldout_documents", "skipped")},
    "batch": {k: batch.get(k) for k in ("status", "trajectories", "resolved", "resolved_rate",
                                       "tasks_covered", "samples_per_task")},
    "probe": {"base": {k: probe_base.get(k) for k in ("task", "closed_tool_call", "parsed_call", "reply")},
              "sft": {k: probe_sft.get(k) for k in ("task", "closed_tool_call", "parsed_call", "reply")}},
    "eval": {"base": episodes("round-base"), "sft": episodes("round-sft")},
}
(demo / "round.json").write_text(json.dumps(payload, indent=1))
verdict = "CLOSES" if probe_sft.get("closed_tool_call") else "DOES NOT CLOSE"
lines = [
    f"# Data round ({head}{' dirty' if dirty else ''})",
    "",
    f"## Turn-2 probe: {verdict}",
    "",
    f"- task: {probe_sft.get('task')}",
    f"- base `closed_tool_call`: {probe_base.get('closed_tool_call')}",
    f"- sft  `closed_tool_call`: {probe_sft.get('closed_tool_call')}",
    f"- sft  parsed call: {json.dumps(probe_sft.get('parsed_call'))}",
    f"- sft  reply: {json.dumps(probe_sft.get('reply'))[:400]}",
    "",
    "## Corpus",
    "",
    f"- tokens: {bin_meta.get('tokens')}, supervised: {bin_meta.get('supervised_tokens')}"
    f" ({bin_meta.get('supervised_fraction')})",
    f"- documents: {bin_meta.get('documents')}, heldout documents: {bin_meta.get('heldout_documents')}",
    f"- batch: {batch.get('trajectories')} trajectories, {batch.get('resolved')} resolved,"
    f" {batch.get('tasks_covered')} tasks covered",
    "",
    "## 3-task heldout eval",
    "",
    "| checkpoint | episodes | resolved | valid call | stopped |",
    "|---|---:|---:|---:|---:|",
]
for tag, stats in (("base", episodes("round-base")), ("sft", episodes("round-sft"))):
    lines.append(f"| {tag} | {stats['episodes']} | {stats['resolved']} |"
                 f" {stats['valid_calls']} | {stats['stopped']} |")
(demo / "ROUND.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY

say "round done; report at $DEMO/ROUND.md"
