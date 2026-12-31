#!/usr/bin/env bash
# GPU window for the 650M step after the live pretrain releases the card.
# Run from wt-v3 (or anywhere; it cd's to the wt-v3 root):
#   bash research/speed/run_speed_window.sh
# Outputs land under runs/speed_window_<timestamp>/ (runs/ is gitignored; /tmp is full):
#   01_profile_dense/summary.json + top_ops.txt   sections, modules, top-30 ops, graph replay
#   02_fp4_micro.jsonl                            fp4 vs bf16 scaled_mm + pack/quantise micro
#   03_fp4_steps_cache0.jsonl                     off/dw/dx/both, 50 steps, DORMOUSE_STEP_CODE_CACHE=0
#   04_step_code_cache_ab.jsonl                   cache 0 vs 1, off/dw, 50 steps
#   05_moe_650m_summary.json, 05_moe_latent_summary.json
#                                                 MoE 50 steps: step_s, peak_gib, dropped, load ratio
#   06_moe_sweep_<variant>.json + 06_moe_sweep.json
#                                                 overflow/capacity/stacked, caps 192/256/320, 20 steps
#
# Safety: refuses if the live 650M pretrain process is still running or GPU free < 12 GiB.
# Never touches /home/sehaxe/dormouse2/train/runs/pretrain_v3_650m or edits train/data sources.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"
CFG650="${CFG650:-/home/sehaxe/dormouse2/train/configs/pretrain_v3_650m.toml}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${DORMOUSE_SPEED_OUT:-$ROOT/runs/speed_window_${STAMP}}"
MOE_SWEEP_STEPS="${MOE_SWEEP_STEPS:-20}"

if command -v pgrep >/dev/null 2>&1 && pgrep -f "dormouse_train.cli train.*pretrain_v3_650m" >/dev/null; then
  echo "refusing: the live 650M pretrain is still running; wait for the GPU to free" >&2
  exit 1
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  free_mb="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ' || true)"
  if [ -n "$free_mb" ] && [ "$free_mb" -lt 12000 ]; then
    echo "refusing: only ${free_mb} MiB free; 650M + graph/code cache needs ~12+ GiB" >&2
    exit 1
  fi
fi
mkdir -p "$OUT"/{configs,logs,runs}

failures=()
run_logged() {
  local label="$1" log="$2"
  shift 2
  echo "=== ${label} ==="
  if "$@" 2>&1 | tee "$log"; then
    echo "=== ${label}: ok ==="
  else
    echo "=== ${label}: FAILED ===" >&2
    failures+=("$label")
  fi
}

# Rewrite out = "..." and optional key = value overrides into a temp config.
make_variant() {
  local base="$1" name="$2"; shift 2
  "$PY" - "$ROOT/$base" "$OUT/configs/$name.toml" "$OUT/runs/$name" "$@" <<'PY'
import sys
from pathlib import Path

base, dst, out_dir, *overrides = sys.argv[1:]
vals = {}
for item in overrides:
    key, _, value = item.partition("=")
    vals[key.strip()] = value.strip()
lines = Path(base).read_text(encoding="utf-8").splitlines()
out: list[str] = []
for line in lines:
    stripped = line.strip()
    if stripped.startswith("out =") or stripped.startswith("out="):
        out.append(f'out = "{out_dir}"')
        continue
    key = stripped.split("=", 1)[0].strip() if "=" in stripped and not stripped.startswith("#") else ""
    if key in vals:
        out.append(f"{key} = {vals.pop(key)}")
    else:
        out.append(line)
for key, value in vals.items():
    out.append(f"{key} = {value}")
Path(dst).parent.mkdir(parents=True, exist_ok=True)
Path(dst).write_text("\n".join(out) + "\n", encoding="utf-8")
PY
}

# Collapse a Trainer run's run.jsonl + liveness.json into one small JSON.
summarize_run() {
  local name="$1" run_dir="$2" target="$3"
  "$PY" - "$name" "$run_dir" "$target" <<'PY'
import json
import statistics
import sys
from pathlib import Path

name, run_dir, target = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
records = []
journal = run_dir / "run.jsonl"
if journal.exists():
    for line in journal.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except ValueError:
                pass
steps = [r for r in records if r.get("kind") == "step" and r.get("step_s") is not None]
secs = [float(r["step_s"]) for r in steps]
tok_s = [float(r["tokens"]) / float(r["step_s"]) for r in steps if r.get("tokens")]
evals = [r for r in records if r.get("kind") == "eval"]
ends = [r for r in records if r.get("kind") == "end"]
last_eval = evals[-1] if evals else {}
last_end = ends[-1] if ends else {}
live_path = run_dir / "liveness.json"
liveness = json.loads(live_path.read_text(encoding="utf-8")) if live_path.exists() else {}
summary = {
    "run": name,
    "steps": len(secs),
    "step_ms_median": round(statistics.median(secs) * 1000, 3) if secs else None,
    "step_ms_mean": round(statistics.mean(secs) * 1000, 3) if secs else None,
    "tok_s_median": round(statistics.median(tok_s), 1) if tok_s else None,
    "loss_last": last_eval.get("loss", liveness.get("loss")),
    "peak_gib": last_end.get("peak_gib", last_eval.get("peak_gib")),
    "dropped_before_audit": liveness.get("dropped_before_audit"),
    "dropped_total": liveness.get("dropped_total"),
    "train_load_max_ratio_max": liveness.get("train_load_max_ratio_max"),
    "train_dead_zero_max": liveness.get("train_dead_zero_max"),
    "load_max_ratio_max": liveness.get("load_max_ratio_max"),
    "bias_sat_frac_max": liveness.get("bias_sat_frac_max"),
    "lowbit_calls": last_eval.get("lowbit_calls"),
    "lowbit_quantise": last_eval.get("lowbit_quantise"),
    "eval_counters": last_eval.get("counters"),
    "liveness": liveness,
}
target.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
keys = (
    "run", "steps", "step_ms_median", "tok_s_median", "loss_last", "peak_gib",
    "dropped_before_audit", "train_load_max_ratio_max", "bias_sat_frac_max",
)
print(json.dumps({k: summary[k] for k in keys}, sort_keys=True))
PY
}

echo "speed window output: $OUT"

# (1) Dense 650M profile: eager sections + top-30 profiler ops + captured GraphStep replay.
run_logged "1/6 profile dense 650M" "$OUT/logs/01_profile_dense.log" \
  "$PY" research/speed/profile_650m.py --config "$CFG650" --steps 5 --device cuda --graph --out "$OUT/01_profile_dense"
# Optional cache-off section profile (uncomment to see weight rebuilds in top ops):
# DORMOUSE_STEP_CODE_CACHE=0 "$PY" research/speed/profile_650m.py --config "$CFG650" --steps 5 --device cuda --out "$OUT/01_profile_dense_cache0"

# (2) fp4 vs bf16 micro GEMM + pack/quantise timings.
run_logged "2/6 fp4 bwd micro" "$OUT/logs/02_fp4_micro.log" \
  "$PY" research/bench_fp4_bwd.py micro --ms 8192,1024,64 \
  --shapes 1280x5120,5120x1280,1280x1280,1280x2560 --warmup 5 --reps 20 \
  --out "$OUT/02_fp4_micro.jsonl"

# (3) 50 steps per backward arm, code cache off. dx/both fall back to eager under cuda_graph
# (graph_fallback=lowbit_backward_refused); off/dw stay captured.
run_logged "3/6 fp4 backward arms" "$OUT/logs/03_fp4_steps_cache0.log" \
  "$PY" research/bench_fp4_bwd.py steps --config "$CFG650" --steps 50 \
  --arms off,dw,dx,both --step-code-cache 0 --out "$OUT/03_fp4_steps_cache0.jsonl"
# Optional fair eager arm comparison (all four eager; ~3 extra min):
# "$PY" research/bench_fp4_bwd.py steps --config "$CFG650" --steps 50 --arms off,dw,dx,both \
#   --step-code-cache 0 --graph-mode eager --out "$OUT/03b_fp4_steps_eager.jsonl"

# (4) Step-code-cache A/B on off and dw, 50 steps each.
run_logged "4/6 step-code-cache A/B" "$OUT/logs/04_step_code_cache_ab.log" \
  "$PY" research/bench_fp4_bwd.py steps --config "$CFG650" --steps 50 \
  --arms off,dw --step-code-cache 0,1 --out "$OUT/04_step_code_cache_ab.jsonl"

# (5) 650M MoE stacked capacity=256 (full-width Fe160) and latent (E64 ell192 Fe1024),
# 50 steps each, no checkpoints written (sgtop1_run_audit skips save), then liveness audit.
make_variant research/speed/650m_moe.toml 650m_moe
make_variant research/speed/650m_moe_latent.toml 650m_moe_latent
run_logged "5/6 MoE 650M E64 Fe160 cap256" "$OUT/logs/05_moe_650m.log" \
  "$PY" research/sgtop1_run_audit.py --config "$OUT/configs/650m_moe.toml" --steps 50 --device cuda
if [ -f "$OUT/runs/650m_moe/run.jsonl" ]; then
  summarize_run 650m_moe "$OUT/runs/650m_moe" "$OUT/05_moe_650m_summary.json" | tee "$OUT/logs/05_moe_650m_summary.log"
fi
run_logged "5/6 MoE 650M latent E64 ell192 Fe1024" "$OUT/logs/05_moe_latent.log" \
  "$PY" research/sgtop1_run_audit.py --config "$OUT/configs/650m_moe_latent.toml" --steps 50 --device cuda
if [ -f "$OUT/runs/650m_moe_latent/run.jsonl" ]; then
  summarize_run 650m_moe_latent "$OUT/runs/650m_moe_latent" "$OUT/05_moe_latent_summary.json" | tee "$OUT/logs/05_moe_latent_summary.log"
fi

# (6) MoE dispatch/capacity sweep: capacity 192/256/320, stacked 256, overflow 256/192.
for spec in \
  "cap192|capacity|192" \
  "cap256|capacity|256" \
  "cap320|capacity|320" \
  "stacked256|stacked|256" \
  "overflow256|overflow|256" \
  "overflow192|overflow|192"; do
  IFS='|' read -r name dispatch cap <<<"$spec"
  variant="moe_${name}"
  make_variant research/speed/650m_moe.toml "$variant" \
    "moe_dispatch=\"${dispatch}\"" "moe_capacity=${cap}"
  run_logged "6/6 MoE sweep ${variant} (${MOE_SWEEP_STEPS} steps)" "$OUT/logs/06_${variant}.log" \
    "$PY" research/sgtop1_run_audit.py --config "$OUT/configs/${variant}.toml" \
    --steps "$MOE_SWEEP_STEPS" --device cuda
  if [ -f "$OUT/runs/${variant}/run.jsonl" ]; then
    summarize_run "$variant" "$OUT/runs/${variant}" "$OUT/06_${variant}.json" \
      | tee "$OUT/logs/06_${variant}_summary.log"
  fi
done

"$PY" - "$OUT" "${failures[@]:-}" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
failed = [item for item in sys.argv[2:] if item]
sweep = {}
for path in sorted(out.glob("06_moe_*.json")):
    if path.name == "06_moe_sweep.json":
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    sweep[data.get("run", path.stem)] = {
        key: data.get(key)
        for key in (
            "steps", "step_ms_median", "tok_s_median", "loss_last", "peak_gib",
            "dropped_before_audit", "train_load_max_ratio_max", "train_dead_zero_max",
            "bias_sat_frac_max",
        )
    }
(out / "06_moe_sweep.json").write_text(json.dumps(sweep, indent=2, sort_keys=True), encoding="utf-8")
manifest = {
    "out": str(out),
    "failed": failed,
    "files": sorted(str(p.relative_to(out)) for p in out.rglob("*.json")) +
             sorted(str(p.relative_to(out)) for p in out.rglob("*.jsonl")),
    "moe_sweep": sweep,
}
(out / "window_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
print(json.dumps({"out": str(out), "failed": failed, "moe_sweep": sweep}, indent=2, sort_keys=True))
PY

if [ "${#failures[@]}" -gt 0 ]; then
  echo "completed with failures: ${failures[*]}" >&2
  exit 1
fi
echo "window complete: $OUT"
