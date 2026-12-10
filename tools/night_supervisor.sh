#!/usr/bin/env bash
# Night 2026-12-10: one chain, unattended, resumable, with a hard 11:00 wall.
#
# Why this order:
#   01-wait    the pretrain owns the card until it exits and ckpt.step stops changing.
#              Exit 2 if the PID dies without a checkpoint: nothing downstream is valid.
#   02-capture the demo needs the final checkpoint on CPU, and the screenshot must be
#              taken before training occupies the card. It is the slide-6 still.
#   03-sft     agent SFT v2 on the card (~125 steps), then the 3-task eval and the
#              turn-2 probe. The probe baseline is the "before" number.
#   04-batch   generation on the card until 07:45. Six hours, resumable by label.
#              Deliberately NOT gated on 03-sft: the batch consumes Bonsai, not the
#              SFT checkpoint, and losing six hours of the only lever because a
#              one-minute SFT failed is bad management.
#   05-round   rebuild the corpus from the batch, retrain, eval 3 tasks, probe again.
#              Probe before (03) vs after (05) is the question: does 3.8x the data
#              close a </tool_call> after a tool result?
#   06-report  rewrite ROUND.md; it is already rewritten after every stage, so a crash
#              at 05 leaves 02-04 readable.
#
# Dependency graph (a failed stage only stops stages that list it):
#
#   01-wait ──> 02-capture
#      │
#      ├────> 03-sft
#      ├────> 04-batch ──> 05-round
#      │
#      └────> (06-report has no deps and always runs last)
#
# 04 lists 03 even though the batch samples Bonsai, not the SFT checkpoint: a failed
# SFT/eval means the card or the tooling is unhealthy, and spending six hours on that
# evidence is worse than skipping the batch. 05 depends on 04 because its corpus is the
# 04 output. 02 and 03 are technically independent (CPU vs card) but the spec puts the
# capture before the card is taken, so this supervisor runs everything serially.
#
# Card guard: the claim is the same flock file gpulock uses (~/.dormouse-gpu-holder).
# A busy claim is waited on, never deleted or forced. All writing goes under
# /home/sehaxe/night-2026-12-10/; nothing here writes to /tmp.
#
#   bash tools/night_supervisor.sh --dry-run          # print the plan, exit 0
#   bash tools/night_supervisor.sh                    # the real night
#   bash tools/night_supervisor.sh --stub --fail 3    # control-flow proof, no work
#   bash tools/night_supervisor.sh --stub --deadline now
#
# Exit: 0 done or cleanly stopped at the deadline; 1 a stage FAILED; 2 the pretrain
#       died without a checkpoint.
set -uo pipefail

TRAIN=$(cd "$(dirname "$0")/.." && pwd)
cd "$TRAIN" || { echo "cannot cd to $TRAIN" >&2; exit 1; }

ROOT=/home/sehaxe/night-2026-12-10
DEADLINE_SPEC=11:00
PRETRAIN_PID=1905152
CKPT=../train-frozen/runs/cont_v2/ckpt.pt
STEP=../train-frozen/runs/cont_v2/ckpt.step
STABLE_SECONDS=60
CAPTURE=/home/sehaxe/dormouse2/wt/demo-fix/demo-tui/capture.sh
BATCH_PREF=07:45
TARGET=3870
CLAIM=${DORMOUSE_GPU_CLAIM:-$HOME/.dormouse-gpu-holder}
SFT_CONFIG=configs/sft_agent_v2.toml
SFT_RUN=runs/sft_agent_v2
DRY=0
STUB=0
FAIL_STAGE=""
PY=.venv/bin/python

STAGES=(01-wait 02-capture 03-sft 04-batch 05-round 06-report)
declare -A TITLE=(
  [01-wait]="wait for the pretrain to release the checkpoint and the card"
  [02-capture]="capture the demo on CPU, before training takes the card"
  [03-sft]="agent SFT v2, 3-task eval, turn-2 probe (before)"
  [04-batch]="generation batch until 07:45, target 3870, resumable"
  [05-round]="rebuild corpus, retrain, eval, turn-2 probe (after)"
  [06-report]="final ROUND.md"
)
# Unquoted expansion on purpose: an empty dependency list must expand to nothing.
declare -A DEPS=(
  [01-wait]=""
  [02-capture]="01-wait"
  [03-sft]="01-wait"
  [04-batch]="01-wait"
  [05-round]="04-batch"
  [06-report]=""
)
declare -A NEEDS_CARD=([03-sft]=1 [04-batch]=1 [05-round]=1)

usage() {
  sed -n '2,50p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-2}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --stub) STUB=1; shift ;;
    --fail) FAIL_STAGE="${2:?--fail needs a stage number or id}"; shift 2 ;;
    --deadline) DEADLINE_SPEC="${2:?--deadline needs HH:MM or now}"; shift 2 ;;
    --root) ROOT="${2:?--root needs a directory}"; shift 2 ;;
    --pretrain-pid) PRETRAIN_PID="${2:?--pretrain-pid needs a pid}"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "unknown argument: $1" >&2; usage 2 ;;
  esac
done

now=$(date +%s)
if [ "$DEADLINE_SPEC" = now ]; then
  DEADLINE=$now
elif [[ "$DEADLINE_SPEC" =~ ^[0-9]{1,2}:[0-9]{2}$ ]]; then
  DEADLINE=$(date -d "$DEADLINE_SPEC" +%s 2>/dev/null) || { echo "bad --deadline $DEADLINE_SPEC" >&2; exit 2; }
  if [ "$DEADLINE" -le "$now" ]; then
    DEADLINE=$(date -d "tomorrow $DEADLINE_SPEC" +%s)
  fi
else
  echo "bad --deadline $DEADLINE_SPEC (HH:MM or now)" >&2
  exit 2
fi

# The batch may not outlive the wall guard: stop it 15 minutes early.
PREF_EPOCH=$(date -d "$BATCH_PREF" +%s)
if [ "$PREF_EPOCH" -le "$now" ]; then PREF_EPOCH=$((PREF_EPOCH + 86400)); fi
BATCH_END=$((DEADLINE - 900))
BATCH_CUT=0
if [ "$BATCH_END" -gt "$PREF_EPOCH" ]; then
  BATCH_END=$PREF_EPOCH
else
  BATCH_CUT=1
fi
BATCH_UNTIL=$(date -d "@$BATCH_END" +%H:%M)

# One source of truth for what each stage would run; --dry-run and --stub print it.
stage_command() {
  case "$1" in
    01-wait) echo "poll pid $PRETRAIN_PID; wait for $STEP to change and stay unchanged ${STABLE_SECONDS}s" ;;
    02-capture) echo "OUT=$ROOT/capture PRETRAIN_PID=$PRETRAIN_PID bash $CAPTURE" ;;
    03-sft) echo "$PY -m dormouse_train.cli preflight --config $SFT_CONFIG --yes --allow-dirty && bash tools/run_agent_sft.sh && $PY tools/agentic/probe_turn2.py --config $SFT_CONFIG --checkpoint $SFT_RUN/ckpt.pt --label probe-sft --out $SFT_RUN/demo --device cuda" ;;
    04-batch) echo "LOGDIR=$ROOT/logs/04-batch bash tools/agentic/generate_batch.sh --until $BATCH_UNTIL --target $TARGET --label batch" ;;
    05-round) echo "SKIP_BATCH=1 bash tools/run_agent_data_round.sh --label batch --until $BATCH_UNTIL" ;;
    06-report) echo "write $ROOT/ROUND.md" ;;
  esac
}

print_plan() {
  echo "night supervisor plan (nothing is started)"
  echo "  workdir:  $TRAIN"
  echo "  root:     $ROOT"
  echo "  deadline: $(date -d "@$DEADLINE" -Is)"
  echo "  checkpoint: $CKPT (step sidecar $STEP)"
  echo "  pretrain pid: $PRETRAIN_PID"
  echo "  card claim: $CLAIM"
  if [ "$BATCH_CUT" = 1 ]; then
    echo "  batch end: $(date -d "@$BATCH_END" -Is) (cut short; preference $BATCH_PREF)"
  else
    echo "  batch end: $(date -d "@$BATCH_END" -Is)"
  fi
  echo
  local id
  for id in "${STAGES[@]}"; do
    echo "$id  ${TITLE[$id]}"
    echo "    deps: ${DEPS[$id]:-none}"
    echo "    run:  $(stage_command "$id")"
    case "$id" in
      01-wait) echo "    on pid gone with no $CKPT: exit 2" ;;
      04-batch) echo "    --clean is unconditional in generate_batch (run.py --clean --resume)" ;;
    esac
    echo
  done
  echo "dependency graph: 02<-01  03<-01  04<-01  05<-04  06<-none"
  echo "02 (CPU) and 03 (card) are independent, but the capture runs first by design."
}

if [ "$DRY" = 1 ]; then
  print_plan
  exit 0
fi

mkdir -p "$ROOT/logs" "$ROOT/stages" || exit 1
SUPLOG="$ROOT/supervisor.log"
say() {
  local line
  line="$(date -Is) $*"
  printf '%s\n' "$line" | tee -a "$SUPLOG"
}

state_of() {
  local id=$1
  if [ -f "$ROOT/stages/$id.done" ]; then echo "done"
  elif [ -f "$ROOT/stages/$id.failed" ]; then echo "failed"
  elif [ -f "$ROOT/stages/$id.stopped" ]; then echo "stopped"
  elif [ -f "$ROOT/stages/$id.skipped" ]; then echo "skipped"
  else echo pending
  fi
}

mark_done() {
  printf '%s %s\n' "$2" "$3" >"$ROOT/stages/$1.done"
  rm -f "$ROOT/stages/$1.failed" "$ROOT/stages/$1.stopped" "$ROOT/stages/$1.skipped"
}

mark_failed() {
  printf '%s %s\n%s\n' "$2" "$3" "$4" >"$ROOT/stages/$1.failed"
  rm -f "$ROOT/stages/$1.done" "$ROOT/stages/$1.stopped" "$ROOT/stages/$1.skipped"
}

mark_stopped() {
  printf '%s %s\n%s\n' "$2" "$3" "$4" >"$ROOT/stages/$1.stopped"
  rm -f "$ROOT/stages/$1.done" "$ROOT/stages/$1.skipped"
}

mark_skipped() {
  printf '%s\n' "$2" >"$ROOT/stages/$1.skipped"
  rm -f "$ROOT/stages/$1.done" "$ROOT/stages/$1.failed" "$ROOT/stages/$1.stopped"
}

# ---- card guard ---------------------------------------------------------------
# Same file and same kernel lock as src/dormouse_train/train/gpulock.py. Probe only:
# take LOCK_EX|LOCK_NB, drop it immediately, never truncate, never unlink.
card_probe() {
  python3 - "$CLAIM" <<'PY'
import fcntl
import os
import sys

path = sys.argv[1]
try:
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
except OSError as exc:
    print(f"cannot open {path}: {exc}")
    sys.exit(2)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    print(os.pread(fd, 4096, 0).decode("utf-8", "replace").strip() or "held (mid-write)")
    os.close(fd)
    sys.exit(1)
fcntl.flock(fd, fcntl.LOCK_UN)
os.close(fd)
sys.exit(0)
PY
}

# 0 free, 3 the deadline arrived while waiting. Never forces a holder.
wait_for_card() {
  local last_report=0 owner
  while :; do
    if owner=$(card_probe); then
      say "card claim $CLAIM is free"
      return 0
    fi
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
      say "deadline reached while the card was held by: $owner"
      return 3
    fi
    if [ $(( $(date +%s) - last_report )) -ge 60 ]; then
      last_report=$(date +%s)
      say "card held by: $owner; waiting (never forcing)"
    fi
    sleep 15
  done
}

# ---- stage bodies -------------------------------------------------------------
stage_wait() {
  local last_sig="" last_change started last_report value mtime sig age
  started=$(date +%s)
  last_change=$started
  last_report=$started
  while :; do
    now=$(date +%s)
    if [ "$now" -ge "$DEADLINE" ]; then
      say "deadline reached while waiting for the pretrain"
      return 3
    fi
    if [ -f "$STEP" ]; then
      value=$(cat "$STEP" 2>/dev/null || true)
      mtime=$(stat -c %Y "$STEP" 2>/dev/null || echo 0)
      sig="$value:$mtime"
      if [ "$sig" != "$last_sig" ]; then
        last_sig=$sig
        last_change=$now
        say "checkpoint changed: step=${value:-?} sidecar=$STEP"
      fi
      age=$((now - last_change))
      if [ "$age" -ge "$STABLE_SECONDS" ]; then
        if kill -0 "$PRETRAIN_PID" 2>/dev/null; then
          if [ $((now - last_report)) -ge 60 ]; then
            last_report=$now
            say "sidecar unchanged ${age}s but PID $PRETRAIN_PID is alive; waiting"
          fi
        else
          say "checkpoint settled: step=${value:-?} unchanged ${age}s; PID $PRETRAIN_PID gone"
          printf 'step %s settled after %ss\n' "${value:-?}" "$age" >"$ROOT/stages/01-wait.result"
          return 0
        fi
      fi
    elif ! kill -0 "$PRETRAIN_PID" 2>/dev/null; then
      if [ -f "$CKPT" ]; then
        say "PID $PRETRAIN_PID is gone and $CKPT exists, but $STEP never appeared"
      else
        say "PID $PRETRAIN_PID is gone WITHOUT a checkpoint: $CKPT and $STEP are missing"
      fi
      return 2
    fi
    if [ $((now - last_report)) -ge 60 ]; then
      last_report=$now
      local alive=no
      kill -0 "$PRETRAIN_PID" 2>/dev/null && alive=yes
      say "waiting: step=${value:-missing} pid=$PRETRAIN_PID alive=$alive age=$((now - started))s"
    fi
    sleep 5
  done
}

stage_capture() {
  OUT="$ROOT/capture" PRETRAIN_PID="$PRETRAIN_PID" bash "$CAPTURE"
}

stage_sft() {
  "$PY" -m dormouse_train.cli preflight --config "$SFT_CONFIG" --yes --allow-dirty || return $?
  bash tools/run_agent_sft.sh || return $?
  "$PY" tools/agentic/probe_turn2.py --config "$SFT_CONFIG" \
    --checkpoint "$SFT_RUN/ckpt.pt" --label probe-sft \
    --out "$SFT_RUN/demo" --device cuda
}

stage_batch() {
  # generate_batch always passes --clean to run.py; the flag is not a CLI option.
  LOGDIR="$ROOT/logs/04-batch" bash tools/agentic/generate_batch.sh \
    --until "$BATCH_UNTIL" --target "$TARGET" --label batch
}

stage_round() {
  SKIP_BATCH=1 bash tools/run_agent_data_round.sh \
    --label batch --until "$BATCH_UNTIL"
}

stage_body() {
  case "$1" in
    01-wait) stage_wait ;;
    02-capture) stage_capture ;;
    03-sft) stage_sft ;;
    04-batch) stage_batch ;;
    05-round) stage_round ;;
    06-report) return 0 ;;
    *) echo "unknown stage $1" >&2; return 9 ;;
  esac
}

# ---- numbers for ROUND.md -----------------------------------------------------
collect_summary() {
  local id=$1
  {
    case "$id" in
      01-wait)
        cat "$ROOT/stages/01-wait.result" 2>/dev/null || echo "no checkpoint yet"
        ;;
      02-capture) summary_numbers capture ;;
      03-sft) summary_numbers sft ;;
      04-batch) summary_numbers batch ;;
      05-round) summary_numbers round ;;
      06-report) echo "report: $ROOT/ROUND.md" ;;
    esac
  } >"$ROOT/stages/$id.summary" 2>/dev/null || true
}

summary_numbers() {
  python3 - "$1" "$ROOT" <<'PY'
import json
import sys
from pathlib import Path

mode, root = sys.argv[1], Path(sys.argv[2])


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


lines = []
if mode == "capture":
    payload = load(root / "capture" / "summary.json")
    if payload:
        tasks = payload.get("tasks", [])
        lines.append(f"captured {len(tasks)} tasks; server reports step "
                     f"{payload.get('checkpoint', {}).get('reported_by_server')}")
        lines.append("resolved: " + ", ".join(f"{t.get('id')}={t.get('resolved')}" for t in tasks))
elif mode == "sft":
    probe = load("runs/sft_agent_v2/demo/probe-sft.probe.json")
    if probe:
        lines.append(f"turn-2 probe: closed_tool_call={probe.get('closed_tool_call')} "
                     f"parsed={bool(probe.get('parsed_call'))}")
    report = load("runs/sft_agent_v2/demo/demo_report.json")
    if report:
        stats = report.get("summary", {}).get("sft", {})
        lines.append(f"3-task eval: resolved={stats.get('resolved')}/{stats.get('episodes')} "
                     f"stopped={stats.get('stopped')} "
                     f"by={','.join(stats.get('stopped_by') or [])}")
elif mode == "batch":
    batch = load("data-agentic/trajectories/batch.summary.json")
    if batch:
        lines.append(f"status={batch.get('status')} "
                     f"trajectories={batch.get('trajectories')}/{batch.get('target')} "
                     f"resolved={batch.get('resolved')} "
                     f"tasks_covered={batch.get('tasks_covered')}/{batch.get('tasks_total')}")
    path = Path("data-agentic/trajectories/batch.jsonl")
    lines.append(f"jsonl rows={sum(1 for _ in path.open()) if path.exists() else 0}")
elif mode == "round":
    round_ = load("runs/sft_agent_v2_round/demo/round.json")
    if round_:
        base = round_.get("probe", {}).get("base", {})
        sft = round_.get("probe", {}).get("sft", {})
        lines.append(f"turn-2 probe base closed={base.get('closed_tool_call')} -> "
                     f"sft closed={sft.get('closed_tool_call')} "
                     f"parsed={bool(sft.get('parsed_call'))}")
        eb = round_.get("eval", {}).get("base", {})
        es = round_.get("eval", {}).get("sft", {})
        lines.append(f"eval base resolved={eb.get('resolved')}/{eb.get('episodes')}; "
                     f"sft resolved={es.get('resolved')}/{es.get('episodes')}")
        corpus = round_.get("corpus", {})
        lines.append(f"corpus tokens={corpus.get('tokens')} "
                     f"documents={corpus.get('documents')}")
print("\n".join(lines) if lines else "no numbers yet")
PY
}

# Rewritten after every stage, atomically, so a crash never leaves a half report.
write_round() {
  local tmp="$ROOT/ROUND.md.tmp" id state t0 t1 reason
  {
    echo "# Night 2026-12-10 - unattended chain"
    echo
    echo "- updated: $(date -Is)"
    echo "- deadline: $(date -d "@$DEADLINE" -Is)"
    echo "- pretrain: pid $PRETRAIN_PID, checkpoint $CKPT"
    echo "- batch window: $(date -d "@$BATCH_END" -Is)"
    if [ "$BATCH_CUT" = 1 ]; then
      echo "- **batch cut short**: ends $(date -d "@$BATCH_END" -Is) (deadline minus 15 min),"
      echo "  not the preferred $BATCH_PREF"
    fi
    echo
    echo "| stage | state | started | ended | log |"
    echo "|---|---|---|---|---|"
    for id in "${STAGES[@]}"; do
      state=$(state_of "$id")
      [ -f "$ROOT/stages/$id.done" ] && read -r t0 t1 <"$ROOT/stages/$id.done"
      [ -f "$ROOT/stages/$id.failed" ] && read -r t0 t1 < <(head -1 "$ROOT/stages/$id.failed")
      [ -f "$ROOT/stages/$id.stopped" ] && read -r t0 t1 < <(head -1 "$ROOT/stages/$id.stopped")
      echo "| $id | $state | $([ -n "${t0:-}" ] && date -d "@$t0" -Is || echo -) | $([ -n "${t1:-}" ] && date -d "@$t1" -Is || echo -) | logs/$id.log |"
      t0=""; t1=""
    done
    for id in "${STAGES[@]}"; do
      [ -f "$ROOT/stages/$id.failed" ] || continue
      reason=$(tail -n +2 "$ROOT/stages/$id.failed")
      echo
      echo "## FAILED $id"
      echo
      echo "$reason"
    done
    for id in "${STAGES[@]}"; do
      [ -f "$ROOT/stages/$id.skipped" ] || continue
      echo
      echo "## skipped $id"
      echo
      cat "$ROOT/stages/$id.skipped"
    done
    for id in "${STAGES[@]}"; do
      [ -s "$ROOT/stages/$id.summary" ] || continue
      echo
      echo "## $id - ${TITLE[$id]}"
      echo
      cat "$ROOT/stages/$id.summary"
    done
  } >"$tmp" && mv "$tmp" "$ROOT/ROUND.md"
}

# ---- run ----------------------------------------------------------------------
declare -A STATUS=()
NO_CKPT=0

say "supervisor start: deadline $(date -d "@$DEADLINE" -Is), batch until $BATCH_UNTIL"

for id in "${STAGES[@]}"; do
  current=$(state_of "$id")
  if [ "$current" = "done" ]; then
    say "stage $id: skip, already done ($ROOT/stages/$id.done)"
    STATUS[$id]="done"
    collect_summary "$id"
    continue
  fi

  now=$(date +%s)
  if [ "$now" -ge "$DEADLINE" ]; then
    say "stage $id: not run, deadline $(date -d "@$DEADLINE" -Is) reached"
    STATUS[$id]=stopped
    mark_stopped "$id" "$now" "$now" "deadline reached before this stage"
    write_round
    break
  fi

  dep_bad=""
  for dep in ${DEPS[$id]}; do
    if [ "${STATUS[$dep]:-pending}" != "done" ]; then
      dep_bad="$dep (${STATUS[$dep]:-pending})"
      break
    fi
  done
  if [ -n "$dep_bad" ]; then
    say "stage $id: SKIPPED, dependency $dep_bad"
    mark_skipped "$id" "dependency $dep_bad did not complete"
    STATUS[$id]=skipped
    write_round
    continue
  fi

  # A batch that would only get a few minutes is not worth the teacher start-up.
  if [ "$id" = 04-batch ] && [ "$BATCH_END" -le $(( $(date +%s) + 120 )) ]; then
    say "stage $id: SKIPPED, no generation window before the deadline"
    mark_skipped "$id" "no generation window: batch end $(date -d "@$BATCH_END" -Is) is not in the future"
    STATUS[$id]=skipped
    write_round
    continue
  fi

  if [ -n "${NEEDS_CARD[$id]:-}" ] && [ "$STUB" = 0 ]; then
    if ! wait_for_card; then
      now=$(date +%s)
      say "stage $id: stopped, deadline reached while waiting for the card"
      mark_stopped "$id" "$now" "$now" "deadline reached while the card was held"
      STATUS[$id]=stopped
      write_round
      break
    fi
  fi

  log="$ROOT/logs/$id.log"
  t0=$(date +%s)
  say "stage $id: START - ${TITLE[$id]}"
  printf '\n=== %s start %s ===\n' "$id" "$(date -Is)" >>"$log"
  if [ "$STUB" = 1 ]; then
    printf 'stub: %s\n' "$(stage_command "$id")" >>"$log"
    if [ "$FAIL_STAGE" = "${id%%-*}" ] || [ "$FAIL_STAGE" = "$id" ] || [ "$FAIL_STAGE" = "$((10#${id%%-*}))" ]; then
      printf 'stub: forced failure\n' >>"$log"
      rc=1
    else
      rc=0
    fi
  else
    stage_body "$id" >>"$log" 2>&1
    rc=$?
  fi
  t1=$(date +%s)

  if [ "$rc" -eq 0 ]; then
    mark_done "$id" "$t0" "$t1"
    STATUS[$id]="done"
    collect_summary "$id"
    say "stage $id: DONE in $((t1 - t0))s"
  elif [ "$id" = 01-wait ] && [ "$rc" -eq 3 ]; then
    mark_stopped "$id" "$t0" "$t1" "deadline reached while waiting for the pretrain"
    STATUS[$id]=stopped
    write_round
    break
  else
    reason="exit $rc; tail: $(tail -3 "$log" | tr '\n' ' ')"
    if [ "$id" = 01-wait ] && [ "$rc" -eq 2 ]; then
      reason="pretrain PID $PRETRAIN_PID died without a checkpoint ($CKPT / $STEP)"
      NO_CKPT=1
    fi
    mark_failed "$id" "$t0" "$t1" "$reason"
    STATUS[$id]=failed
    collect_summary "$id"
    say "stage $id: FAILED - $reason"
    write_round
    [ "$NO_CKPT" = 1 ] && exit 2
  fi
  write_round
done

# Stage 06 is the final report; it has no dependencies and runs even after failures.
for id in "${STAGES[@]}"; do
  if [ -z "${STATUS[$id]:-}" ] && [ "$(date +%s)" -ge "$DEADLINE" ]; then
    now=$(date +%s)
    mark_stopped "$id" "$now" "$now" "deadline reached before this stage"
    STATUS[$id]=stopped
  fi
done

if [ "${STATUS[06-report]:-}" != "done" ]; then
  now=$(date +%s)
  if [ "$now" -ge "$DEADLINE" ]; then
    mark_stopped 06-report "$now" "$now" "deadline reached before the final report"
  else
    mark_done 06-report "$now" "$now"
    collect_summary 06-report
    say "stage 06-report: DONE - $ROOT/ROUND.md"
  fi
  write_round
fi

if [ "$NO_CKPT" = 1 ]; then
  say "stopping: no checkpoint, stages 02-05 cannot run"
  exit 2
fi
for id in "${STAGES[@]}"; do
  if [ "${STATUS[$id]:-}" = failed ]; then
    say "stopping with failures; see $ROOT/ROUND.md"
    exit 1
  fi
done
say "chain finished; see $ROOT/ROUND.md"
exit 0
