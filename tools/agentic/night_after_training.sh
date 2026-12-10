#!/usr/bin/env bash
# Detached night run: wait for the user's dense2 training to release the GPU, then
# generate agentic trajectories until 06:00 and build the SFT bin.
#
# The user's OpenCode is never touched: every rollout uses `opencode --standalone`
# with its own XDG_DATA_HOME under /tmp/opencode, and the teacher is our llama-server
# on 8092. The training process is only observed, never signalled.
set -uo pipefail

TRAIN=/home/sehaxe/dormouse2/train
LOG=/tmp/opencode/lo-logs/night.log
TRAIN_PID="${TRAIN_PID:-485983}"
DATA="$TRAIN/data-agentic"
mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1
echo "=== night start $(date -Is) ==="

deadline=$(date -d '06:00' +%s)
if [ "$deadline" -le "$(date +%s)" ]; then
  deadline=$(date -d 'tomorrow 06:00' +%s)
fi
echo "deadline $(date -d "@$deadline" -Is)"

cmdline() { tr '\0' ' ' <"/proc/$1/cmdline" 2>/dev/null || true; }

# 1. Wait for dense2 to exit. At most it gets until 20 minutes before the deadline.
while kill -0 "$TRAIN_PID" 2>/dev/null; do
  case "$(cmdline "$TRAIN_PID")" in
    *dense2*) ;;
    *) echo "pid $TRAIN_PID no longer dense2; assuming released"; break ;;
  esac
  if [ "$(date +%s)" -ge $((deadline - 1200)) ]; then
    echo "training still running 20 min before deadline; no window"
    break
  fi
  sleep 20
done

free_vram() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '
}

# 2. Wait for the GPU allocator to actually release memory.
for _ in $(seq 1 40); do
  free=$(free_vram)
  echo "free vram ${free:-?} MiB"
  [ "${free:-0}" -ge 7000 ] && break
  sleep 15
done
if [ "${free:-0}" -lt 7000 ]; then
  echo "no GPU window: ${free:-?} MiB free"
  exit 0
fi

# 3. Only our server may occupy 8092.
if pgrep -af 'llama-server.*--port 8092' >/dev/null; then
  pkill -f 'llama-server.*--port 8092'
  sleep 3
fi

# 4. Start the full-GPU teacher with four slots (the pilot ran one slot, which caps
# throughput at ~160 trajectories/hour regardless of client workers).
cd /home/sehaxe/llm/bonsai || exit 1
LD_LIBRARY_PATH="$PWD/bin" setsid nohup bin/llama-server \
  -m models/Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf \
  -ngl 99 -fa on -c 32768 -np 4 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --jinja \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.1 \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  --host 127.0.0.1 --port 8092 >>"$LOG" 2>&1 </dev/null &
for _ in $(seq 1 120); do
  curl -sf -m 2 http://127.0.0.1:8092/v1/models >/dev/null && break
  sleep 2
done
if ! curl -sf -m 2 http://127.0.0.1:8092/v1/models >/dev/null; then
  echo "teacher failed to start"
  exit 1
fi
echo "teacher ready $(date -Is)"

# 5. Keep the previous pilot bin as evidence, then generate until the deadline.
mkdir -p "$DATA/prev-163k"
cp -f "$DATA/train.bin" "$DATA/train.bin.json" "$DATA/heldout.bin" "$DATA/heldout.bin.json" "$DATA/prev-163k/" 2>/dev/null || true

seconds=$((deadline - $(date +%s) - 150))
if [ "$seconds" -lt 240 ]; then
  echo "only ${seconds}s left; skipping generation"
else
  cd "$TRAIN" || exit 1
  echo "generating for ${seconds}s"
  timeout --signal=INT --kill-after=60 "$seconds" .venv/bin/python tools/agentic/run.py \
    --label bonsai-night --model local/bonsai --runs 16 --workers 4 \
    --timeout 240 --resume
  echo "generation stopped $(date -Is)"
fi

pkill -f 'llama-server.*--port 8092' 2>/dev/null || true
sleep 2

# 6. Build the bin from resolved train trajectories only, merging the pilot 442.
cd "$TRAIN" || exit 1
label=bonsai-night
old="$DATA/trajectories/bonsai.jsonl"
new="$DATA/trajectories/bonsai-night.jsonl"
if [ -f "$old" ] && [ -f "$new" ]; then
  cat "$old" "$new" >"$DATA/trajectories/bonsai-all.jsonl"
  label=bonsai-all
elif [ -f "$old" ]; then
  label=bonsai
fi
.venv/bin/python tools/agentic/sft.py --label "$label" --out "$DATA" || true

# 7. Write the night report the morning reader can check.
.venv/bin/python - "$DATA" <<'PY'
import json, sys
from collections import defaultdict
from pathlib import Path

data = Path(sys.argv[1])
rows = []
index = data / "trajectories" / "bonsai-night.jsonl"
if index.exists():
    for line in index.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
groups = defaultdict(lambda: [0, 0, 0])
for row in rows:
    family = row.get("family", "?")
    groups[family][0] += 1
    groups[family][1] += int(bool(row.get("resolved")))
    groups[family][2] += int(bool(row.get("valid_tool_call")))
lines = ["# Night agentic run", "", f"trajectories: {len(rows)}", ""]
lines.append("| family | rollouts | resolved | rate | valid call |")
lines.append("|---|---:|---:|---:|---:|")
for family, (total, resolved, valid) in sorted(groups.items()):
    lines.append(f"| {family} | {total} | {resolved} | {resolved / total:.1%} | {valid / total:.1%} |")
dropped = [family for family, (total, resolved, _) in groups.items() if total >= 5 and resolved / total < 0.20]
lines.append("")
lines.append("families under 20% (no new family added; only resolved trajectories are supervised): "
             + (", ".join(sorted(dropped)) or "none"))
meta_path = data / "train.bin.json"
if meta_path.exists():
    meta = json.loads(meta_path.read_text())
    lines += [
        "",
        "## SFT bin",
        "",
        f"- tokens: {meta.get('tokens')}",
        f"- supervised tokens: {meta.get('supervised_tokens')} ({meta.get('supervised_fraction', 0):.2%})",
        f"- documents: {meta.get('documents')}",
        f"- heldout tokens: {meta.get('heldout_tokens')} from {meta.get('heldout_documents')} documents",
        f"- skipped: {meta.get('skipped')}",
        f"- distillation: {meta.get('distillation')} teacher: {meta.get('teacher')}",
    ]
(data / "NIGHT.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY

echo "=== night done $(date -Is) ==="
