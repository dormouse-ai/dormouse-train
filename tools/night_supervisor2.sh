#!/usr/bin/env bash
# Night 2026-12-12: unattended GPU/CPU queue, resumable, hard stop 09:00 +03.
#
# Queue (exact commands from research/MOE-VS-DELTA.md sec.4 and
# research/THREE-BLOCK.md sec.5):
#   01-moe-a          MoE control arm, 800 steps            (timeout 1800s)
#   02-moe-b          widened dense arm, 800 steps          (timeout 1800s)
#   03-moe-c          dense + DeltaExperts arm, 800 steps   (timeout 1800s)
#   04-threeblock-a   12-layer arm, 800 steps, cuda         (timeout 1800s)
#   05-threeblock-b   3-block looped arm, 800 steps, cuda,
#                     DORMOUSE_LOOP_CHECKPOINT=1            (timeout 1800s)
#   06+               any tools/night_stages/*.sh files present, lexical
#                     order, each with its own timeout (default 1800s).
#                     The directory is re-scanned after the built-ins, so a
#                     stage dropped in mid-night by another agent still runs.
#
# Rules baked in (night-2026-12-10 lessons):
#   - Never preempt. Before each built-in stage: wait until the gpulock
#     claim (~/.dormouse-gpu-holder) is free AND nvidia-smi reports
#     >= 8192 MiB free, polling every 60s. Killing is never an option;
#     `timeout` only ever kills this supervisor's own child.
#   - One stage failing never stops the chain. rc/wall/peak are recorded,
#     the failure marker is written, and the next stage runs.
#   - Hard stop at the deadline: no new stage starts, a running stage is
#     bounded by min(stage timeout, seconds to deadline), and REPORT.md
#     is (re)written after every stage so a crash never loses it.
#   - Resume-safe: a stage with a .done marker is skipped on restart.
#   - Dynamic stages do not wait for the GPU (timeout and deadline only);
#     built-ins do. Set NIGHT_DYNAMIC_NEEDS_GPU=1 to gate them too.
#
# Everything lands under /home/sehaxe/night-2026-12-12/ (supervisor.log,
# logs/<stage>.log, markers/<stage>.done|.failed|.stopped, REPORT.md).
#
#   bash tools/night_supervisor2.sh --dry-run            # plan, exit 0
#   bash tools/night_supervisor2.sh                      # the real night
#   bash tools/night_supervisor2.sh --stub --fail 01-moe-a --root /tmp/x
#
# Env overrides: NIGHT_ROOT, NIGHT_DEADLINE (ISO or epoch, default
# 2026-12-12T09:00:00+03:00), NIGHT_STAGE_TIMEOUT (1800), NIGHT_FREE_MIB
# (8192), NIGHT_POLL_SECONDS (60), NIGHT_STAGES_DIR (tools/night_stages),
# NIGHT_DYNAMIC_TIMEOUT (1800), NIGHT_DYNAMIC_NEEDS_GPU (0).
#
# Exit: 0 chain finished (failures recorded in REPORT.md), 1 a stage
# failed, 2 bad arguments/config. Stopping at the deadline is exit 0.
set -uo pipefail

TRAIN=$(cd "$(dirname "$0")/.." && pwd)
cd "$TRAIN" || { echo "cannot cd to $TRAIN" >&2; exit 2; }

ROOT=${NIGHT_ROOT:-/home/sehaxe/night-2026-12-12}
DEADLINE_SPEC=${NIGHT_DEADLINE:-2026-12-12T09:00:00+03:00}
STAGE_TIMEOUT=${NIGHT_STAGE_TIMEOUT:-1800}
DYN_TIMEOUT=${NIGHT_DYNAMIC_TIMEOUT:-1800}
FREE_MIB=${NIGHT_FREE_MIB:-8192}
POLL=${NIGHT_POLL_SECONDS:-60}
STAGES_DIR=${NIGHT_STAGES_DIR:-$TRAIN/tools/night_stages}
DYN_NEEDS_GPU=${NIGHT_DYNAMIC_NEEDS_GPU:-0}
CLAIM=${DORMOUSE_GPU_CLAIM:-$HOME/.dormouse-gpu-holder}
DRY=0
STUB=0
FAIL_LIST=""

usage() {
  sed -n '2,43p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-2}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --stub) STUB=1; shift ;;
    --fail) FAIL_LIST="$FAIL_LIST ${2:?--fail needs a stage id}"; shift 2 ;;
    --root) ROOT="${2:?--root needs a directory}"; shift 2 ;;
    --deadline) DEADLINE_SPEC="${2:?--deadline needs ISO, epoch or now}"; shift 2 ;;
    --stages-dir) STAGES_DIR="${2:?--stages-dir needs a directory}"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "unknown argument: $1" >&2; usage 2 ;;
  esac
done

case "$DEADLINE_SPEC" in
  now) DEADLINE=$(date +%s) ;;
  *[!0-9]*) DEADLINE=$(date -d "$DEADLINE_SPEC" +%s 2>/dev/null) || { echo "bad --deadline $DEADLINE_SPEC" >&2; exit 2; } ;;
  *) DEADLINE=$DEADLINE_SPEC ;;
esac

# ---- stage table -------------------------------------------------------------
BUILTIN_IDS=(01-moe-a 02-moe-b 03-moe-c 04-threeblock-a 05-threeblock-b)

stage_command() {
  case "$1" in
    01-moe-a) echo "uv run --no-sync python -m dormouse_train.cli train --config runs/moe_vs_delta/a.toml --steps 800" ;;
    02-moe-b) echo "uv run --no-sync python -m dormouse_train.cli train --config runs/moe_vs_delta/b.toml --steps 800" ;;
    03-moe-c) echo "uv run --no-sync python -m dormouse_train.cli train --config runs/moe_vs_delta/c.toml --steps 800" ;;
    04-threeblock-a) echo ".venv/bin/python -m dormouse_train.cli train --config configs/three_block_a.toml --steps 800 --device cuda" ;;
    05-threeblock-b) echo "DORMOUSE_LOOP_CHECKPOINT=1 .venv/bin/python -m dormouse_train.cli train --config configs/three_block_b.toml --steps 800 --device cuda" ;;
    *) echo "unknown built-in stage $1" >&2; return 9 ;;
  esac
}

stage_journal() {
  case "$1" in
    01-moe-a) echo "runs/moe_vs_delta/a/run.jsonl" ;;
    02-moe-b) echo "runs/moe_vs_delta/b/run.jsonl" ;;
    03-moe-c) echo "runs/moe_vs_delta/c/run.jsonl" ;;
    04-threeblock-a) echo "runs/threeblock_a/run.jsonl" ;;
    05-threeblock-b) echo "runs/threeblock_b/run.jsonl" ;;
    *) echo "" ;;
  esac
}

stage_title() {
  case "$1" in
    01-moe-a) echo "MoE control arm (191M skeleton, shared + 1 routed SwiGLU), 800 steps" ;;
    02-moe-b) echo "widened dense arm (single SwiGLU 6144), 800 steps" ;;
    03-moe-c) echo "dense + DeltaExperts (E=256 r=216) arm, 800 steps" ;;
    04-threeblock-a) echo "12 distinct layers (train138m verbatim), 800 steps cuda" ;;
    05-threeblock-b) echo "3 wide shared blocks looped depth 2..8, 800 steps cuda" ;;
    *) echo "night_stages dynamic stage" ;;
  esac
}

declare -A DYN_CMD=()
declare -A SEEN_FILE=()
STAGE_IDS=("${BUILTIN_IDS[@]}")

discover_dynamic() {
  local f base name num id
  [ -d "$STAGES_DIR" ] || return 0
  num=$((${#STAGE_IDS[@]} + 1))
  for f in "$STAGES_DIR"/*.sh; do
    [ -e "$f" ] || continue
    [ -n "${SEEN_FILE[$f]:-}" ] && continue
    SEEN_FILE[$f]=1
    base=${f##*/}
    name=${base%.sh}
    name=$(printf '%s' "$name" | tr -cd 'a-zA-Z0-9_-' | sed 's/^[0-9][0-9]*-//')
    [ -n "$name" ] || name=stage
    id=$(printf '%02d-%s' "$num" "$name")
    num=$((num + 1))
    STAGE_IDS+=("$id")
    DYN_CMD[$id]=$f
  done
}
discover_dynamic

stage_needs_gpu() {
  if [ -n "${DYN_CMD[$1]:-}" ]; then
    [ "$DYN_NEEDS_GPU" = 1 ]
  else
    return 0
  fi
}

stage_timeout() {
  if [ -n "${DYN_CMD[$1]:-}" ]; then echo "$DYN_TIMEOUT"; else echo "$STAGE_TIMEOUT"; fi
}

print_plan() {
  local id j
  echo "night supervisor2 plan (nothing is started)"
  echo "  workdir:      $TRAIN"
  echo "  root:         $ROOT"
  echo "  deadline:     $(date -d "@$DEADLINE" -Is) (spec: $DEADLINE_SPEC)"
  echo "  stages dir:   $STAGES_DIR"
  echo "  gpu wait:     claim $CLAIM free AND >= $FREE_MIB MiB free, poll ${POLL}s"
  echo "  timeouts:     built-in ${STAGE_TIMEOUT}s, dynamic ${DYN_TIMEOUT}s"
  echo
  for id in "${STAGE_IDS[@]}"; do
    echo "$id  $(stage_title "$id")"
    if [ -n "${DYN_CMD[$id]:-}" ]; then
      echo "    run:  bash ${DYN_CMD[$id]}  (timeout ${DYN_TIMEOUT}s)"
    else
      echo "    run:  $(stage_command "$id")  (timeout ${STAGE_TIMEOUT}s)"
    fi
    j=$(stage_journal "$id")
    [ -n "$j" ] && echo "    journal: $j"
    echo
  done
  echo "failure policy: record rc/wall/peak, write .failed marker, CONTINUE"
  echo "resume: stages with a .done marker are skipped"
}

if [ "$DRY" = 1 ]; then
  print_plan
  exit 0
fi

# ---- logging / state ----------------------------------------------------------
mkdir -p "$ROOT/logs" "$ROOT/markers" || exit 2
printf '%s\n' "$$" >"$ROOT/supervisor.pid"
SUPLOG="$ROOT/supervisor.log"

say() {
  local line
  line="$(date -Is) $*"
  printf '%s\n' "$line" | tee -a "$SUPLOG"
}

state_of() {
  if [ -f "$ROOT/markers/$1.done" ]; then echo "done"
  elif [ -f "$ROOT/markers/$1.failed" ]; then echo "failed"
  elif [ -f "$ROOT/markers/$1.stopped" ]; then echo "stopped"
  else echo pending
  fi
}

mark() { # mark <stage> <kind> <t0> <t1> <rc> <wall> [reason]
  local id=$1 kind=$2 t0=$3 t1=$4 rc=$5 wall=$6 reason=${7:-} other
  for other in "done" "failed" "stopped"; do
    [ "$other" = "$kind" ] || rm -f "$ROOT/markers/$id.$other"
  done
  {
    echo "started $(date -d "@$t0" -Is)"
    echo "ended $(date -d "@$t1" -Is)"
    echo "rc=$rc wall=${wall}s log=logs/$id.log"
    [ -n "$reason" ] && echo "reason: $reason"
  } >"$ROOT/markers/$id.$kind"
}

journal_summary() { # journal_summary <path> <label> -> one line, never fails
  python3 - "$1" "$2" <<'PY'
import json
import sys

path, label = sys.argv[1], sys.argv[2]
try:
    rows = [json.loads(line) for line in open(path) if line.strip()]
except (OSError, ValueError):
    print(f"- {label}: no journal at {path} (stage never reached eval, or not run yet)")
    sys.exit(0)
evals = [r for r in rows if r.get("kind") == "eval" and r.get("bpb") is not None]
if not evals:
    print(f"- {label}: journal {path} has no eval rows yet")
    sys.exit(0)
last = max(evals, key=lambda r: r.get("step", -1))
peak = max((r.get("peak_gib") or 0) for r in evals)
done_step = int(last.get("step", 0)) + 1
note = "BPB@800" if done_step >= 800 else f"partial, last eval at step {done_step}"
print(f"- {label}: {note} bpb={last['bpb']:.4f} (journal step {last['step']}) "
      f"peak_gib={peak:.3f} eval_rows={len(evals)}")
PY
}

journal_peak() {
  local j
  j=$(stage_journal "$1")
  [ -n "$j" ] && [ -f "$j" ] || { echo "-"; return 0; }
  python3 - "$j" <<'PY' 2>/dev/null || echo "-"
import json
import sys

try:
    rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
except (OSError, ValueError):
    print("-")
    sys.exit(0)
peaks = [r["peak_gib"] for r in rows if r.get("kind") == "eval" and r.get("peak_gib")]
print(f"{max(peaks):.3f}" if peaks else "-")
PY
}

write_report() {
  local tmp="$ROOT/REPORT.md.tmp" id st f started ended rcwall
  {
    echo "# Night 2026-12-12 - supervisor2 report"
    echo
    echo "- updated: $(date -Is)"
    echo "- deadline: $(date -d "@$DEADLINE" -Is) (hard stop; no new stage starts after it)"
    echo "- supervisor: pid $$, log $SUPLOG, root $ROOT"
    echo "- gpu wait before built-in stages: claim $CLAIM free AND >= $FREE_MIB MiB free (poll ${POLL}s); never preempts"
    echo
    echo "| stage | state | started | ended | rc/wall | peak_gib (journal) |"
    echo "|---|---|---|---|---|---|"
    for id in "${STAGE_IDS[@]}"; do
      st=$(state_of "$id")
      started="-"; ended="-"; rcwall="-"
      for f in "$ROOT/markers/$id.done" "$ROOT/markers/$id.failed" "$ROOT/markers/$id.stopped"; do
        [ -f "$f" ] || continue
        started=$(sed -n 's/^started //p' "$f")
        ended=$(sed -n 's/^ended //p' "$f")
        rcwall=$(sed -n 's/^rc=//p' "$f")
      done
      [ -n "$started" ] || started="-"
      [ -n "$ended" ] || ended="-"
      [ -n "$rcwall" ] || rcwall="-"
      echo "| $id | $st | $started | $ended | $rcwall | $(journal_peak "$id") |"
    done
    echo
    for id in "${STAGE_IDS[@]}"; do
      [ "$(state_of "$id")" = failed ] || continue
      f="$ROOT/markers/$id.failed"
      [ -f "$f" ] && sed -n 's/^reason: /FAILURE /p' "$f" | sed "s|^FAILURE |$id: |"
    done
    echo
    echo "## Key outputs"
    echo
    journal_summary "runs/moe_vs_delta/a/run.jsonl" "01-moe-a (MoE control)"
    journal_summary "runs/moe_vs_delta/b/run.jsonl" "02-moe-b (widened dense)"
    journal_summary "runs/moe_vs_delta/c/run.jsonl" "03-moe-c (dense+Delta)"
    journal_summary "runs/threeblock_a/run.jsonl" "04-threeblock-a (12 layers)"
    journal_summary "runs/threeblock_b/run.jsonl" "05-threeblock-b (3-block looped)"
    for id in "${STAGE_IDS[@]}"; do
      [ -n "${DYN_CMD[$id]:-}" ] || continue
      echo "- $id ($(basename "${DYN_CMD[$id]}")): state=$(state_of "$id"); log tail:"
      tail -3 "$ROOT/logs/$id.log" 2>/dev/null | sed 's/^/    /' || echo "    (no log yet)"
    done
    echo
    echo "## Failure policy"
    echo
    echo "A failed or timed-out stage is recorded above and the chain continues;"
    echo "only the deadline stops the night early."
  } >"$tmp" && mv "$tmp" "$ROOT/REPORT.md"
}

# ---- card guard -----------------------------------------------------------------
# Same probe as tools/night_supervisor.sh: LOCK_EX|LOCK_NB, drop immediately.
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

gpu_free_mib() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '
  else
    echo ""
  fi
}

# Returns 0 when the card is usable, 3 when the deadline arrived while waiting.
wait_for_gpu() {
  local id=$1 free owner rc now
  while :; do
    now=$(date +%s)
    if [ "$now" -ge "$DEADLINE" ]; then
      say "stage $id: deadline $(date -d "@$DEADLINE" -Is) reached while waiting for the GPU; not starting"
      return 3
    fi
    owner=$(card_probe 2>&1); rc=$?
    free=$(gpu_free_mib)
    if [ "$rc" -eq 0 ] && { [ -z "$free" ] || [ "$free" -ge "$FREE_MIB" ]; }; then
      say "stage $id: GPU usable (free=${free:-unknown}MiB, claim free); starting"
      return 0
    fi
    say "stage $id: waiting for GPU: free=${free:-?}MiB (need >=${FREE_MIB}MiB), claim_rc=$rc ${owner:+holder=$owner}"
    sleep "$POLL"
  done
}

# ---- stage runner ---------------------------------------------------------------
declare -A STATUS=()

run_stage() {
  local id=$1 log t0 t1 wall rc eff to cmd reason peak now
  log="$ROOT/logs/$id.log"

  if [ "$(state_of "$id")" = "done" ]; then
    say "stage $id: skip, already done (resume)"
    STATUS[$id]="done"
    return 0
  fi

  now=$(date +%s)
  if [ "$now" -ge "$DEADLINE" ]; then
    mark "$id" stopped "$now" "$now" - 0 "deadline reached before this stage"
    STATUS[$id]=stopped
    say "stage $id: STOPPED at deadline, not started"
    write_report
    return 3
  fi

  if [ "$STUB" = 0 ] && stage_needs_gpu "$id"; then
    if ! wait_for_gpu "$id"; then
      now=$(date +%s)
      mark "$id" stopped "$now" "$now" - 0 "deadline reached while waiting for the GPU"
      STATUS[$id]=stopped
      write_report
      return 3
    fi
  elif [ "$STUB" = 0 ]; then
    say "stage $id: no GPU wait (dynamic stage), running with timeout only"
  fi

  if [ -n "${DYN_CMD[$id]:-}" ]; then
    cmd="bash ${DYN_CMD[$id]}"
  else
    cmd=$(stage_command "$id")
  fi
  to=$(stage_timeout "$id")
  eff=$to
  remain=$((DEADLINE - $(date +%s)))
  [ "$remain" -lt "$eff" ] && eff=$remain
  [ "$eff" -lt 1 ] && eff=1

  t0=$(date +%s)
  say "stage $id: START - $(stage_title "$id") [timeout ${eff}s of ${to}s]"
  printf '\n=== %s start %s ===\ncommand: %s\n' "$id" "$(date -Is)" "$cmd" >>"$log"
  if [ "$STUB" = 1 ]; then
    printf 'stub: %s\n' "$cmd" >>"$log"
    case " $FAIL_LIST " in
      *" $id "*|*" ${id%%-*} "*) printf 'stub: forced failure (requested via --fail)\n' >>"$log"; rc=1 ;;
      *) rc=0 ;;
    esac
  elif [ -n "${DYN_CMD[$id]:-}" ]; then
    timeout -k 30 "$eff" bash "${DYN_CMD[$id]}" >>"$log" 2>&1
    rc=$?
  else
    timeout -k 30 "$eff" bash -c "$cmd" >>"$log" 2>&1
    rc=$?
  fi
  t1=$(date +%s)
  wall=$((t1 - t0))
  peak=$(journal_peak "$id")

  if [ "$rc" -eq 0 ]; then
    mark "$id" "done" "$t0" "$t1" "$rc" "$wall"
    STATUS[$id]="done"
    say "stage $id: DONE rc=0 wall=${wall}s peak_gib=$peak log=$log"
  else
    if [ "$rc" -eq 124 ]; then
      reason="timeout after ${eff}s (stage timeout ${to}s or deadline); tail: $(tail -2 "$log" 2>/dev/null | tr '\n' ' ')"
    else
      reason="exit $rc; tail: $(tail -2 "$log" 2>/dev/null | tr '\n' ' ')"
    fi
    mark "$id" failed "$t0" "$t1" "$rc" "$wall" "$reason"
    STATUS[$id]=failed
    say "stage $id: FAILED rc=$rc wall=${wall}s peak_gib=$peak - $reason (chain CONTINUES)"
  fi
  write_report
  return "$rc"
}

# ---- main ------------------------------------------------------------------------
say "supervisor2 start: pid $$, deadline $(date -d "@$DEADLINE" -Is), root $ROOT"
for cfg in runs/moe_vs_delta/a.toml runs/moe_vs_delta/b.toml runs/moe_vs_delta/c.toml configs/three_block_a.toml configs/three_block_b.toml; do
  if [ -f "$cfg" ]; then say "preflight ok: $cfg"; else say "preflight MISSING: $cfg (its stage will fail fast and be recorded)"; fi
done
command -v nvidia-smi >/dev/null 2>&1 && say "preflight ok: nvidia-smi present" || say "preflight WARN: nvidia-smi absent, GPU wait uses claim only"
say "preflight: claim file $CLAIM; stages dir $STAGES_DIR (dynamic: ${#DYN_CMD[@]} present at start)"

write_report
ANY_FAILED=0
STOPPED=0
for id in "${STAGE_IDS[@]}"; do
  if [ "$STOPPED" = 1 ]; then
    now=$(date +%s)
    [ "$(state_of "$id")" = pending ] && mark "$id" stopped "$now" "$now" - 0 "deadline reached; earlier stage stopped at the wall"
    STATUS[$id]=stopped
    continue
  fi
  discover_dynamic
  run_stage "$id"
  rrc=$?
  [ "${STATUS[$id]:-}" = failed ] && ANY_FAILED=1
  [ "$rrc" -eq 3 ] && STOPPED=1
done

# A stage dropped into night_stages after startup still gets its turn.
NEW_IDS=()
for id in "${STAGE_IDS[@]}"; do
  [ -z "${STATUS[$id]:-}" ] && NEW_IDS+=("$id")
done
for id in "${NEW_IDS[@]:-}"; do
  [ -n "$id" ] || continue
  if [ "$STOPPED" = 1 ]; then
    now=$(date +%s)
    mark "$id" stopped "$now" "$now" - 0 "deadline reached; stage appeared after the wall"
    STATUS[$id]=stopped
    continue
  fi
  run_stage "$id"
  rrc=$?
  [ "${STATUS[$id]:-}" = failed ] && ANY_FAILED=1
  [ "$rrc" -eq 3 ] && STOPPED=1
done

write_report
if [ "$ANY_FAILED" = 1 ]; then
  say "chain finished with failures recorded; see $ROOT/REPORT.md"
  exit 1
fi
say "chain finished clean; see $ROOT/REPORT.md"
exit 0
