"""The decisive Muon gate: 3 seeds x {AdamW, Muon@rate} at a fixed step budget.

Each run is the same model, data windows, schedule and batch; only the optimizer (and
the Muon matrix rate) changes. The number is held-out BPB after `--steps` optimizer
steps, read from the run journal, not from a training loss. The gate passes when the
best Muon rate is no more than 0.01 BPB worse than AdamW.

The same script measures the cost of one optimizer step: `step_s`, `tok_s` and peak
allocated VRAM from the run's own journal. Checkpoints are deleted after the BPB is
read, so a 9-run sweep does not leave 10 GiB behind.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import shutil
from pathlib import Path
from typing import Any

import torch

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.train.trainer import Trainer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "train_100m_gqa.toml"

#: The gate's ceiling: Muon may be at most this many BPB worse than AdamW.
MAX_DELTA = 0.01

#: The two matrix rates the manager asked to compare. 2.5e-4 is the config's AdamW
#: rate; 0.02 is the Muon reference's rate for a 275M recipe.
DEFAULT_RATES = (2.5e-4, 0.02)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the config, the budget and the device."""
    parser = argparse.ArgumentParser(prog="bpb-gate")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seeds", default="7,8,9")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="read a run whose journal already holds the full budget instead of retraining",
    )
    parser.add_argument(
        "--muon-lr",
        type=float,
        action="append",
        default=None,
        help="matrix rate to test; repeatable (default: 2.5e-4 and 0.02)",
    )
    return parser.parse_args(argv)


def journal(out: Path) -> list[dict[str, Any]]:
    """Read one run's JSONL journal."""
    return [json.loads(line) for line in (out / "run.jsonl").read_text().splitlines()]


def _run_rate(step_rows: list[dict]) -> float:
    """Total tokens over total in-step time: the rate the wall clock delivers."""
    tokens = sum(int(row.get("tokens", 0)) for row in step_rows)
    seconds = sum(float(row.get("step_s", 0.0)) for row in step_rows)
    return tokens / seconds if seconds > 0 else 0.0


def completed(out: Path, steps: int) -> dict[str, float] | None:
    """Return a finished run's metrics, or None when the journal is short or unclosed."""
    path = out / "run.jsonl"
    if not path.exists():
        return None
    rows = journal(out)
    evals = [row for row in rows if row["kind"] == "eval"]
    step_rows = [row for row in rows if row["kind"] == "step"]
    if len(step_rows) != steps or not evals or evals[-1]["step"] != steps - 1:
        return None
    return {
        "bpb": float(evals[-1]["bpb"]),
        #: The run rate, not one row: a single step's speed swings by twenty percent and
        #: quoting an extreme is how a schedule gets built on a number that never existed.
        "step_s": float(step_rows[-1]["step_s"]),
        "tok_s": _run_rate(step_rows),
        "vram_gib": 0.0,
        "reused": 1.0,
    }


def run_one(config: Config, *, steps: int, device: str, reuse: bool = False) -> dict[str, float]:
    """Train `steps` steps, then return the last eval BPB and the step's cost."""
    out = config.train.out
    if reuse:
        previous = completed(out, steps)
        if previous is not None:
            return previous
    shutil.rmtree(out, ignore_errors=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    Trainer(config, steps=steps, device=device).run()
    rows = journal(out)
    evals = [row for row in rows if row["kind"] == "eval"]
    steps_rows = [row for row in rows if row["kind"] == "step"]
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    result = {
        "bpb": float(evals[-1]["bpb"]),
        "step_s": float(steps_rows[-1]["step_s"]),
        "tok_s": _run_rate(steps_rows),
        "vram_gib": float(peak),
        "reused": 0.0,
    }
    (out / "ckpt.pt").unlink(missing_ok=True)
    return result


def variant_config(base: Config, *, tag: str, seed: int, steps: int, rate: float | None) -> Config:
    """One run's config: same file, one seed, one optimizer, no checkpoint pile."""
    train = dataclasses.replace(
        base.train,
        seed=seed,
        out=ROOT / "runs" / "bpb_gate" / tag / f"s{seed}",
        eval_every=steps,
        ckpt_every=steps,
        optimizer="adamw" if rate is None else "muon",
        lr_muon=base.train.lr_muon if rate is None else rate,
    )
    return Config(model=base.model, data=base.data, train=train)


def mean(values: list[float]) -> float:
    """Mean of the finite seeds, or NaN when every seed diverged."""
    finite = [value for value in values if math.isfinite(value)]
    return sum(finite) / len(finite) if finite else float("nan")


def diverged(values: list[float]) -> bool:
    """A variant with one non-finite seed is a failed variant, not a mean."""
    return not all(math.isfinite(value) for value in values)


def seed_counts(values: list[float]) -> tuple[int, int]:
    """Finite seeds and seeds measured: the pair behind every mean."""
    return sum(1 for value in values if math.isfinite(value)), len(values)


def compare(results: dict[str, list[float]]) -> dict[str, float]:
    """Muon minus AdamW; a diverged seed on either arm refuses the comparison.

    Two finite AdamW seeds against three finite Muon seeds is not a paired delta, and a
    divergent run is a failed arm, not a number to average the survivors around.
    """
    adamw_diverged = diverged(results["adamw"])
    return {
        tag: (
            float("inf")
            if adamw_diverged or diverged(values)
            else mean(values) - mean(results["adamw"])
        )
        for tag, values in results.items()
        if tag != "adamw"
    }


def main(argv: list[str] | None = None) -> int:
    """Run the sweep, print the table, and return the gate's exit code."""
    args = parse_args(argv)
    rates = tuple(args.muon_lr) if args.muon_lr else DEFAULT_RATES
    seeds = [int(seed) for seed in args.seeds.split(",")]
    base = load_config(args.config)
    if args.batch is not None:
        base = Config(
            model=base.model,
            data=base.data,
            train=dataclasses.replace(base.train, batch=args.batch),
        )
    variants: list[tuple[str, float | None]] = [("adamw", None)]
    variants.extend((f"muon_{rate:.2e}".replace(".", "p"), rate) for rate in rates)

    results: dict[str, list[float]] = {tag: [] for tag, _ in variants}
    print(f"steps={args.steps} batch={base.train.batch} device={args.device}")
    for tag, rate in variants:
        for seed in seeds:
            config = variant_config(base, tag=tag, seed=seed, steps=args.steps, rate=rate)
            try:
                measured = run_one(config, steps=args.steps, device=args.device, reuse=args.reuse)
            except Exception as error:  # one divergent run must not hide the table
                print(f"{tag:16s} seed={seed} FAILED: {type(error).__name__}: {error}")
                results[tag].append(float("nan"))
                continue
            results[tag].append(measured["bpb"])
            memory = "reused" if measured["reused"] else f"{measured['vram_gib']:.2f}GiB"
            print(
                f"{tag:16s} seed={seed} bpb={measured['bpb']:.4f} "
                f"step_s={measured['step_s']:.3f} tok_s={measured['tok_s']:.0f} "
                f"vram={memory}"
            )

    print()
    means = {tag: mean(values) for tag, values in results.items()}
    failed = {tag: diverged(values) for tag, values in results.items()}
    counts = {tag: seed_counts(values) for tag, values in results.items()}
    for tag, values in results.items():
        finite, total = counts[tag]
        print(
            f"{tag:16s} mean_bpb={means[tag]:.4f} n={finite}/{total} "
            f"diverged={failed[tag]} seeds={[round(v, 4) for v in values]}"
        )
    if args.steps < 200:
        print("perf-only run: the 0.01 BPB gate is not applied below 200 steps")
        return 0
    deltas = compare(results)
    for tag, delta in deltas.items():
        shown = "diverged" if math.isinf(delta) else f"{delta:+.4f}"
        print(f"{tag:16s} delta_bpb={shown}")
    viable = [tag for tag, delta in deltas.items() if math.isfinite(delta)]
    if not viable:
        reason = "AdamW has a diverged seed" if failed["adamw"] else "every Muon rate diverged"
        print(f"gate: {reason} -> FAIL")
        return 1
    best = min(viable, key=lambda tag: deltas[tag])
    passed = deltas[best] <= MAX_DELTA
    print(
        f"gate: best={best} delta={deltas[best]:+.4f} max={MAX_DELTA:+.4f} "
        f"-> {'PASS' if passed else 'FAIL'}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
