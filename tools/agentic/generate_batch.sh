#!/usr/bin/env bash
# Resumable Bonsai trajectory batch: one trajectory per (task, rollout) pair, every task
# covered, hard stop at a wall-clock time.
#
#   bash tools/agentic/generate_batch.sh --until 08:00 --target 4000
#   bash tools/agentic/generate_batch.sh --until 08:00 --dry-run   # prints the plan only
#
# Coverage. `run.py --resume` skips the (task, rollout) pairs already written to the
# label's jsonl and `--runs` caps the rollout index, so a killed batch loses only the
# rollouts in flight: each record is appended and flushed as its checker returns. run.py
# submits rollout-major, so pass 1 is one sample of all 288 tasks before any task gets a
# second. `--runs` is set from `--target` (target/288 + 1), which bounds the overshoot to
# one pass instead of letting a stale run index generate forever.
#
# Hard stop. The batch ends by `--until` (the next occurrence of that wall-clock time),
# leaving 120 s to stop the teacher and write the summary. Generation gets SIGINT, then
# SIGKILL 60 s later; flushed records survive, in-flight ones are re-run next time.
#
# Disk. `--clean` deletes each rollout's workspace and OpenCode data home after its
# checker runs. Measured: one data home is 14.4 MB (549 homes = 7.9 GB), so 4,000
# trajectories kept would be 57 GB in tmpfs; cleaning holds the peak at 4 workers x
# ~17 MB (~68 MB) and leaves ~18 MB of events for the whole batch under
# data-agentic/trajectories/<label>/. Nothing durable is written to /tmp.
#
# The card belongs to the pretrain. Generation never starts, and never continues across a
# pass, while PID `--guard-pid` (default 1905152) lives.
set -uo pipefail
TRAIN="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$TRAIN" || exit 1

UNTIL=""
TARGET=4000
LABEL=batch
WORKERS=4
TIMEOUT=240
GUARD_PID=1905152
DRY_RUN=0
DATA="$TRAIN/data-agentic"
LOGDIR="${LOGDIR:-/home/sehaxe/lo-logs}"
TEACHER_DIR="${TEACHER_DIR:-/home/sehaxe/llm/bonsai}"
TEACHER_MODEL="${TEACHER_MODEL:-models/Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf}"
TEACHER_PORT="${TEACHER_PORT:-8092}"

usage() {
  sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-2}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --until) UNTIL="${2:?--until needs HH:MM}"; shift 2 ;;
    --target) TARGET="${2:?--target needs a count}"; shift 2 ;;
    --label) LABEL="${2:?--label needs a name}"; shift 2 ;;
    --workers) WORKERS="${2:?--workers needs a count}"; shift 2 ;;
    --timeout) TIMEOUT="${2:?--timeout needs seconds}"; shift 2 ;;
    --guard-pid) GUARD_PID="${2:?--guard-pid needs a pid}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown argument: $1" >&2; usage 2 ;;
  esac
done
[ -n "$UNTIL" ] || usage 2

mkdir -p "$LOGDIR"
LOG="$LOGDIR/$LABEL.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== batch start $(date -Is) label=$LABEL until=$UNTIL target=$TARGET ==="

# One batch at a time: a second copy would submit the same (task, rollout) pairs and spend
# the card twice.
exec 9>"$LOGDIR/$LABEL.lock"
if ! flock -n 9; then
  echo "refusing: another $LABEL batch holds $LOGDIR/$LABEL.lock" >&2
  exit 1
fi

if ! deadline=$(date -d "$UNTIL" +%s 2>/dev/null); then
  echo "cannot read --until $UNTIL" >&2
  exit 2
fi
if [ "$deadline" -le "$(date +%s)" ]; then
  deadline=$(date -d "tomorrow $UNTIL" +%s)
fi
echo "deadline $(date -d "@$deadline" -Is) ($(( (deadline - $(date +%s)) / 60 )) min)"

tasks_total=$(wc -l <"$DATA/tasks/tasks.jsonl")
jsonl="$DATA/trajectories/$LABEL.jsonl"
count_rows() { [ -f "$jsonl" ] && wc -l <"$jsonl" || echo 0; }
have=$(count_rows)
#: rollout indices offered to run.py: enough for the target, one extra pass of slack.
cap=$(( (TARGET + tasks_total - 1) / tasks_total + 1 ))
[ "$cap" -lt 2 ] && cap=2
samples=$(( TARGET / tasks_total ))

cmdline() { tr '\0' ' ' <"/proc/$1/cmdline" 2>/dev/null || true; }

if [ "$DRY_RUN" = 1 ]; then
  echo "--- dry run: nothing is started ---"
  echo "have $have trajectories in $jsonl; target $TARGET; --runs $cap; $WORKERS workers"
  .venv/bin/python - "$DATA/tasks/tasks.jsonl" "$samples" "$cap" <<'PY'
import json, sys
from collections import Counter
tasks = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
samples, cap = int(sys.argv[2]), int(sys.argv[3])
families = Counter(task["family"] for task in tasks)
name = sys.argv[1].rsplit("/", 2)[-2]
print(f"{len(tasks)} tasks, {samples} complete samples/task = {samples * len(tasks)}"
      f" (run.py index cap {cap} = {cap * len(tasks)})")
print("| family | tasks | samples | resolved at the measured rate |")
print("|---|---:|---:|---:|")
rates = {"create": .88, "csv": .46, "fix_test": .78, "json": .98, "regex": .82,
         "sort": .74, "shell": .30, "rename": .01}
for family, count in families.most_common():
    print(f"| {family} | {count} | {count * samples} | "
          f"{count * samples * rates.get(family, 0):.0f} |")
PY
  echo "teacher: curl -sf http://127.0.0.1:$TEACHER_PORT/v1/models || start in $TEACHER_DIR"
  echo "guard: kill -0 $GUARD_PID  -> $(kill -0 "$GUARD_PID" 2>/dev/null && echo alive || echo gone)"
  echo "generate: .venv/bin/python tools/agentic/run.py --label $LABEL --model local/bonsai \\"
  echo "  --agent runner --runs $cap --workers $WORKERS --timeout $TIMEOUT --clean --resume"
  exit 0
fi

# 1. Wait for the pretrain to release the card, without eating the whole window.
if kill -0 "$GUARD_PID" 2>/dev/null; then
  echo "pid $GUARD_PID alive: $(cmdline "$GUARD_PID")"
  while kill -0 "$GUARD_PID" 2>/dev/null; do
    if [ "$(date +%s)" -ge $((deadline - 1200)) ]; then
      echo "pid $GUARD_PID still holds the card 20 min before the deadline; no window"
      .venv/bin/python tools/agentic/report_batch.py --label "$LABEL" --data "$DATA" \
        --status no_window --target "$TARGET" --deadline "$deadline" || true
      exit 0
    fi
    sleep 20
  done
  echo "pid $GUARD_PID gone at $(date -Is)"
fi

free_vram() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '
}
for _ in $(seq 1 40); do
  free=$(free_vram)
  [ "${free:-0}" -ge 7000 ] && break
  echo "free vram ${free:-?} MiB, waiting"
  sleep 15
done
if [ "${free:-0}" -lt 7000 ]; then
  echo "no GPU window: ${free:-?} MiB free"
  .venv/bin/python tools/agentic/report_batch.py --label "$LABEL" --data "$DATA" \
    --status no_vram --target "$TARGET" --deadline "$deadline" || true
  exit 0
fi

# 2. The teacher: reuse one already serving on 8092, otherwise start our own.
started_teacher=0
if ! curl -sf -m 2 "http://127.0.0.1:$TEACHER_PORT/v1/models" >/dev/null; then
  if pgrep -af "llama-server.*--port $TEACHER_PORT" >/dev/null; then
    pkill -f "llama-server.*--port $TEACHER_PORT"
    sleep 3
  fi
  echo "starting teacher on $TEACHER_PORT"
  cd "$TEACHER_DIR" || exit 1
  LD_LIBRARY_PATH="$PWD/bin" setsid nohup bin/llama-server \
    -m "$TEACHER_MODEL" \
    -ngl 99 -fa on -c 32768 -np 4 \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --jinja \
    --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.1 \
    --cache-type-k q4_0 --cache-type-v q4_0 \
    --host 127.0.0.1 --port "$TEACHER_PORT" >>"$LOG" 2>&1 </dev/null &
  started_teacher=1
  cd "$TRAIN" || exit 1
  for _ in $(seq 1 120); do
    curl -sf -m 2 "http://127.0.0.1:$TEACHER_PORT/v1/models" >/dev/null && break
    sleep 2
  done
  if ! curl -sf -m 2 "http://127.0.0.1:$TEACHER_PORT/v1/models" >/dev/null; then
    echo "teacher failed to start"
    tail -5 "$LOG"
    exit 1
  fi
fi
echo "teacher ready at $(date -Is)"

# 3. Generate pass after pass until the target or the clock. A pass is bounded by
#    run.py's own resume state, so a restart continues instead of repeating.
stuck=0
passes=0
while :; do
  if kill -0 "$GUARD_PID" 2>/dev/null; then
    echo "pid $GUARD_PID is back; stopping rather than sharing the card"
    break
  fi
  have=$(count_rows)
  [ "$have" -ge "$TARGET" ] && break
  left=$(( $(date -d "@$deadline" +%s) - $(date +%s) ))
  if [ "$left" -le 180 ]; then
    echo "only ${left}s left; stopping"
    break
  fi
  passes=$((passes + 1))
  echo "--- pass $passes at $(date -Is): $have/$TARGET, ${left}s left"
  timeout --signal=INT --kill-after=60 $((left - 120)) \
    .venv/bin/python tools/agentic/run.py --label "$LABEL" --model local/bonsai \
      --agent runner --runs "$cap" --workers "$WORKERS" --timeout "$TIMEOUT" \
      --clean --resume
  after=$(count_rows)
  echo "--- pass $passes done: $have -> $after ($(date -Is))"
  if [ "$after" -le "$have" ]; then
    stuck=$((stuck + 1))
    if [ "$stuck" -ge 3 ]; then
      echo "three passes added nothing; stopping"
      break
    fi
    sleep 30
  else
    stuck=0
  fi
done

# 4. Stop only the teacher we started, then write the summary the round reads.
if [ "$started_teacher" = 1 ]; then
  pkill -f "llama-server.*--port $TEACHER_PORT" 2>/dev/null || true
  sleep 2
fi
.venv/bin/python tools/agentic/report_batch.py --label "$LABEL" --data "$DATA" \
  --status done --target "$TARGET" --deadline "$deadline" --passes "$passes"
echo "=== batch done $(date -Is) ==="
