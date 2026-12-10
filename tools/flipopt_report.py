"""Summarise the FlipOpt arms from their journals.

The journal is the evidence: BPB at every eval, flips and reversals at every step,
and the scale vector at every eval. Tokens-to-BPB is interpolated between evals, so
a 100-step eval cadence does not quantise the result to 409,600 tokens.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path("/home/sehaxe/dormouse2/train/runs/flipopt")


def records(path: Path) -> list[dict[str, object]]:
    """Read one journal, one JSON object per line."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def tokens_per_step(start: dict[str, object]) -> int:
    """Tokens one optimizer step reads, from the run's own start event."""
    return int(start["batch"]) * int(start["seq_len"]) * int(start["pack_docs"])


def tokens_to(evals: list[dict[str, object]], target: float, per_step: int) -> float | None:
    """Tokens at which BPB first reaches `target`, interpolated between evals."""
    previous: dict[str, object] | None = None
    for record in evals:
        value = float(record["bpb"])
        step = int(record["step"]) + 1
        if value <= target:
            if previous is None or float(previous["bpb"]) <= target:
                return step * per_step
            before = float(previous["bpb"])
            fraction = (before - target) / max(before - value, 1e-12)
            start = int(previous["step"]) + 1
            tokens = (start + fraction * (step - start)) * per_step
            return tokens
        previous = record
    return None


def binned(records_: list[dict[str, object]], key: str, width: int = 100) -> list[float]:
    """Mean of `key` over each `width`-step bin, in step order."""
    bins: dict[int, list[float]] = {}
    for record in records_:
        if record.get("kind") != "step" or record.get(key) is None:
            continue
        bins.setdefault(int(record["step"]) // width, []).append(float(record[key]))
    return [statistics.fmean(values) for _, values in sorted(bins.items())]


def reversal_bins(records_: list[dict[str, object]], width: int = 100) -> list[float]:
    """Reversals divided by flips in each bin; zero flips gives zero."""
    flips: dict[int, float] = {}
    reversals: dict[int, float] = {}
    for record in records_:
        if record.get("kind") != "step" or record.get("flip_flips") is None:
            continue
        bucket = int(record["step"]) // width
        flips[bucket] = flips.get(bucket, 0.0) + float(record["flip_flips"])
        reversals[bucket] = reversals.get(bucket, 0.0) + float(record["flip_reversals"])
    return [
        reversals.get(bucket, 0.0) / flips[bucket] if flips.get(bucket) else 0.0
        for bucket in sorted(flips)
    ]


def scale_summary(values: list[float] | None) -> dict[str, float] | None:
    """Min, median and max of one eval's scale vector."""
    if not values:
        return None
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "p50": ordered[len(ordered) // 2],
        "max": ordered[-1],
    }


def arm(name: str) -> dict[str, object]:
    """One arm's headline numbers and time series."""
    rows = records(ROOT / name / "run.jsonl")
    start = next(row for row in rows if row.get("kind") == "start")
    evals = [row for row in rows if row.get("kind") == "eval"]
    steps = [row for row in rows if row.get("kind") == "step"]
    per_step = tokens_per_step(start)
    scales = [scale_summary(row.get("flip_scale")) for row in evals]
    return {
        "name": name,
        "steps": len(steps),
        "tokens": len(steps) * per_step,
        "bpb": [float(row["bpb"]) for row in evals],
        "eval_steps": [int(row["step"]) + 1 for row in evals],
        "final_bpb": float(evals[-1]["bpb"]),
        "best_bpb": min(float(row["bpb"]) for row in evals),
        "tok_s": statistics.fmean(float(row["tok_s"]) for row in steps[10:] or steps),
        "flip_rate": binned(steps, "flip_flips"),
        "reversal_rate": reversal_bins(steps),
        "ever_frac": evals[-1].get("flip_ever_frac"),
        "total_flips": evals[-1].get("flip_total"),
        "scale_first": scales[0],
        "scale_last": scales[-1],
        "scale_series": scales,
        "per_step": per_step,
    }


def main() -> int:
    """Print the table and write the JSON summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default="adamw,tau05,tau10,tau20,budget")
    parser.add_argument("--target", type=float, default=None)
    parser.add_argument("--json", type=Path, default=ROOT / "summary.json")
    args = parser.parse_args()
    names = [name.strip() for name in args.arms.split(",") if name.strip()]
    results = [arm(name) for name in names]
    target = args.target
    if target is None:
        target = next(result["final_bpb"] for result in results if result["name"] == "adamw")
    for result in results:
        result["tokens_to_target"] = tokens_to(
            [
                {"step": step - 1, "bpb": bpb}
                for step, bpb in zip(result["eval_steps"], result["bpb"], strict=True)
            ],
            target,
            int(result["per_step"]),
        )
    print(f"target BPB {target:.6f}")
    print("| arm | steps | final BPB | best BPB | tokens to target | tok/s | ever flip | flips |")
    print("|---|---|---|---|---|---|---|---|")
    for result in results:
        reached = result["tokens_to_target"]
        reached_text = f"{reached / 1e6:.2f}M" if reached is not None else "not reached"
        ever = result["ever_frac"]
        ever_text = f"{float(ever):.3%}" if ever is not None else "-"
        print(
            f"| {result['name']} | {result['steps']} | {result['final_bpb']:.4f} | "
            f"{result['best_bpb']:.4f} | {reached_text} | {result['tok_s']:.0f} | "
            f"{ever_text} | {result['total_flips'] or 0} |"
        )
    print("\nflip rate per 100 steps (mean flips/step):")
    for result in results:
        if result["flip_rate"]:
            print(f"  {result['name']}: {[round(value, 1) for value in result['flip_rate']]}")
    print("\nreversal fraction per 100 steps:")
    for result in results:
        if result["reversal_rate"]:
            print(f"  {result['name']}: {[round(value, 3) for value in result['reversal_rate']]}")
    print("\nscale min/p50/max at first and last eval:")
    for result in results:
        if result["scale_first"]:
            print(f"  {result['name']}: {result['scale_first']} -> {result['scale_last']}")
    args.json.write_text(json.dumps({"target": target, "arms": results}, indent=2))
    print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
