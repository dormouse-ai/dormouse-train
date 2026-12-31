#!/usr/bin/env bash
# Part 2 of the 650M speed window: re-run the stages that failed on December 24:
#   1/6 profile  - CUDA events queried before sync (fixed in profile_650m.py)
#   5/6 MoE 650M + latent  - false 220 MB budget refusal (3-D stacked experts priced at 16 bits;
#                            fixed in model/bits.py)
#   6/6 MoE sweep           - same budget fix
# Uses the window directory written by run_speed_window.sh (DORMOUSE_SPEED_OUT).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"
CFG650="${CFG650:-/home/sehaxe/dormouse2/train/configs/pretrain_v3_650m.toml}"
OUT="${DORMOUSE_SPEED_OUT:-$ROOT/runs/speed_window_20261224_222428}"
MOE_SWEEP_STEPS="${MOE_SWEEP_STEPS:-20}"

if command -v pgrep >/dev/null 2>&1 && pgrep -f "dormouse_train.cli train.*pretrain_v3_650m" >/dev/null; then
  echo "refusing: the live 650M pretrain is still running" >&2
  exit 1
fi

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

echo "speed window part 2 output: $OUT"

run_logged "1/6 profile dense 650M" "$OUT/logs/01_profile_dense.log" \
  "$PY" research/speed/profile_650m.py --config "$CFG650" --steps 5 --device cuda --graph \
  --out "$OUT/01_profile_dense"

run_logged "5/6 MoE 650M E64 Fe160 cap256 (50 steps)" "$OUT/logs/05_moe_650m.log" \
  "$PY" research/sgtop1_run_audit.py --config "$OUT/configs/650m_moe.toml" --steps 50 --device cuda

run_logged "5/6 MoE 650M latent E64 ell192 cap256 (50 steps)" "$OUT/logs/05_moe_latent.log" \
  "$PY" research/sgtop1_run_audit.py --config "$OUT/configs/650m_moe_latent.toml" --steps 50 --device cuda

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
done

"$PY" - "$OUT" "${failures[@]:-}" <<'PY'
import json
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1])
failed = [item for item in sys.argv[2:] if item]


def summarize(name: str) -> dict:
    run_dir = out / "runs" / name
    journal = run_dir / "run.jsonl"
    recs = []
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    recs.append(json.loads(line))
                except ValueError:
                    pass
    steps = [r for r in recs if r.get("kind") == "step" and r.get("step_s") is not None]
    secs = [float(r["step_s"]) for r in steps]
    tok_s = [float(r["tokens"]) / float(r["step_s"]) for r in steps if r.get("tokens")]
    ends = [r for r in recs if r.get("kind") == "end"]
    evals = [r for r in recs if r.get("kind") == "eval"]
    live_path = run_dir / "liveness.json"
    live = json.loads(live_path.read_text(encoding="utf-8")) if live_path.exists() else {}
    return {
        "run": name,
        "steps": len(secs),
        "step_ms_median": round(statistics.median(secs) * 1000, 2) if secs else None,
        "tok_s_median": round(statistics.median(tok_s), 1) if tok_s else None,
        "loss_last": evals[-1].get("loss") if evals else None,
        "peak_gib": ends[-1].get("peak_gib") if ends else None,
        "dropped_before_audit": live.get("dropped_before_audit"),
        "load_max_ratio_max": live.get("load_max_ratio_max"),
        "train_dead_zero_max": live.get("train_dead_zero_max"),
        "bias_sat_frac_max": live.get("bias_sat_frac_max"),
    }


summary = {}
for name in ("650m_moe", "650m_moe_latent"):
    summary[name] = summarize(name)
    (out / f"05_{'moe' if name == '650m_moe' else 'latent'}_summary.json").write_text(
        json.dumps(summary[name], indent=2, sort_keys=True), encoding="utf-8"
    )
sweep = {}
for variant in ("moe_cap192", "moe_cap256", "moe_cap320", "moe_stacked256", "moe_overflow256", "moe_overflow192"):
    data = summarize(variant)
    sweep[variant] = data
    (out / f"06_{variant}.json").write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
(out / "06_moe_sweep.json").write_text(json.dumps(sweep, indent=2, sort_keys=True), encoding="utf-8")
(out / "part2_manifest.json").write_text(
    json.dumps({"failed": failed, "summary": summary, "moe_sweep": sweep}, indent=2, sort_keys=True),
    encoding="utf-8",
)
print(json.dumps({"failed": failed, "summary": summary, "moe_sweep": sweep}, indent=2, sort_keys=True))
PY

if [ "${#failures[@]}" -gt 0 ]; then
  echo "part 2 completed with failures: ${failures[*]}" >&2
  exit 1
fi
echo "part 2 complete: $OUT"
