"""Extract the learning curve, counters, resume continuity and failure checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def last_counters(events: list[dict[str, Any]], step: int) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for event in events:
        if (
            event.get("kind") == "counters"
            and isinstance(event.get("step"), int)
            and event["step"] <= step
        ):
            best = event
    return best


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("runs/e2e/run.jsonl"))
    parser.add_argument("--prekill", type=Path, default=Path("runs/e2e/prekill.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("runs/e2e/report.json"))
    args = parser.parse_args()

    events = load(args.run)
    steps = [e for e in events if e.get("kind") == "step"]
    evals = [e for e in events if e.get("kind") == "eval"]
    starts = [e for e in events if e.get("kind") == "start"]
    clamps = [e for e in events if e.get("kind") == "alpha_clamped"]
    counters = [e for e in events if e.get("kind") == "counters"]
    scale = [e for e in events if e.get("kind") == "scale_grad"]

    curve = []
    for target in range(1000, (steps[-1]["step"] + 1 if steps else 0) + 1, 1000):
        near = [e for e in evals if abs(e["step"] + 1 - target) <= 50]
        if near:
            chosen = min(near, key=lambda e: abs(e["step"] + 1 - target))
            curve.append(
                {
                    "step": target,
                    "eval_step": chosen["step"] + 1,
                    "loss": chosen["loss"],
                    "bpb": chosen["bpb"],
                }
            )

    #: Divergence: every eval against the minimum BPB of the previous 200 steps.
    worst = None
    for event in evals:
        window = [e["bpb"] for e in evals if event["step"] - 200 < e["step"] <= event["step"]]
        if not window:
            continue
        rise = event["bpb"] - min(window)
        if worst is None or rise > worst["rise"]:
            worst = {"step": event["step"] + 1, "bpb": event["bpb"], "rise": rise}

    clip_bound = sum(1 for e in steps if e["grad_norm"] > 1.0)
    param_scaled = [
        e.get("param_clip_scaled") for e in evals if e.get("param_clip_scaled") is not None
    ]
    param_worst = [
        e.get("param_clip_worst") for e in evals if e.get("param_clip_worst") is not None
    ]
    scale_max: dict[str, dict[str, float]] = {}
    for event in scale:
        factor = max(1.0, float(event["grad_norm"]) / 1.0)
        for name, value in event["scales"].items():
            entry = scale_max.setdefault(name, {"post": 0.0, "pre": 0.0})
            entry["post"] = max(entry["post"], value["max"])
            entry["pre"] = max(entry["pre"], value["max"] * factor)

    nan_guard = 0
    if counters:
        nan_guard = counters[-1].get("counts", {}).get("nan_guard", 0)

    continuity = None
    if args.prekill.exists():
        before = load(args.prekill)
        before_steps = {e["step"]: e for e in before if e.get("kind") == "step"}
        after_steps = {e["step"]: e for e in steps}
        shared = sorted(set(before_steps) & set(after_steps))
        shared = [s for s in shared if s >= 5000]
        if shared:
            diffs = [abs(before_steps[s]["loss"] - after_steps[s]["loss"]) for s in shared]
            continuity = {
                "shared_steps": [shared[0], shared[-1]],
                "count": len(shared),
                "max_abs_loss_diff": max(diffs),
                "mean_abs_loss_diff": sum(diffs) / len(diffs),
            }

    payload = {
        "steps": steps[-1]["step"] + 1 if steps else 0,
        "curve": curve,
        "worst_divergence": worst,
        "clip_bound_steps": clip_bound,
        "clip_share": clip_bound / len(steps) if steps else 0.0,
        "grad_norm_median": sorted(e["grad_norm"] for e in steps)[len(steps) // 2]
        if steps
        else None,
        "grad_norm_max": max((e["grad_norm"] for e in steps), default=None),
        "param_clip_scaled_max": max(param_scaled, default=None),
        "param_clip_worst_min": min(param_worst, default=None),
        "nan_guard": nan_guard,
        "scale_grad": scale_max,
        "alpha_clamped_events": len(clamps),
        "counters_1000": last_counters(events, 1000),
        "counters_final": counters[-1] if counters else None,
        "starts": [
            {
                k: s.get(k)
                for k in (
                    "start_step",
                    "tokens",
                    "corpus",
                    "lowbit_mode",
                    "activation_store",
                    "param_clip",
                    "weight_average",
                )
            }
            for s in starts
        ],
        "continuity": continuity,
    }
    args.out.write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
