"""Loop-gate exposure A/B: one arm per `loop_bias_end`, everything else fixed.

    PYTHONPATH=src:../core/src:../dormouse-kernels/src \\
        ../app/.venv-cuda/bin/python tools/loop_bias_ab.py --steps 2000

The gate's write probability is `sigmoid(W h + b + exposure)`, and the trainer
moves `exposure` linearly from `loop_bias_start` to `loop_bias_end`. This sweep
changes only the end of that ramp: `-2.2` is the control (sigmoid 0.10, the second
pass almost closed), `0.1/0.5/0.8` open it further. The model, data windows,
optimizer, schedule and seed are shared per arm.

The gate number is measured, not read from the config: `heldout_gate` hooks the
gate projections during the final held-out evaluation and averages the clamped
write fraction over every token. That is the share of the second pass the
residual actually receives.

The metric is held-out BPB at the end of the run. A candidate is only a default
when it beats the control by at least `BETTER` BPB. One seed screens; rerun the
control and the winner with `--seeds 7,17,27` before believing it.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import shutil
import statistics
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    from dormouse_train.config import Config

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "archive" / "train_100m_v2_kda_gqa.toml"
DEFAULT_OUT = ROOT / "runs" / "loop_bias_ab"

#: A candidate must beat the control by this much BPB to replace the default.
BETTER = 0.01

#: Control first: `-2.2` is the shipped gate end; the rest open the second pass.
DEFAULT_BIASES = "-2.2,0.1,0.5,0.8"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the config, budget, arms, seeds and output directory."""
    parser = argparse.ArgumentParser(prog="loop-bias-ab")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seeds", default="7")
    parser.add_argument("--biases", default=DEFAULT_BIASES, help="loop_bias_end per arm")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args(argv)


def parse_biases(raw: str) -> list[float]:
    """`"-2.2,0.1"` → `[-2.2, 0.1]`, keeping the order the table should use."""
    return [float(part) for part in raw.split(",") if part.strip()]


def variant_config(base: Config, *, bias: float, seed: int, steps: int, out: Path) -> Config:
    """One arm's config: same file, one seed, one gate end, no checkpoint pile."""
    train = dataclasses.replace(
        base.train,
        seed=seed,
        out=out / f"bias{bias:+.2f}" / f"s{seed}",
        eval_every=max(1, steps),
        ckpt_every=max(1, steps),
    )
    return dataclasses.replace(
        base,
        model=dataclasses.replace(base.model, loop_bias_end=bias),
        train=train,
    )


def journal(out: Path) -> list[dict[str, Any]]:
    """Read one run's JSONL journal."""
    return [json.loads(line) for line in (out / "run.jsonl").read_text().splitlines()]


def heldout_gate(
    model: Any,
    tokens: Any,
    *,
    batches: int,
    batch: int,
    seq_len: int,
    seed: int,
    device: torch.device,
) -> tuple[float, float]:
    """Mean held-out loss and mean gate write fraction over `batches` windows."""
    import torch

    from dormouse_train.model.loops import GATE_CEIL, GATE_FLOOR

    gates = model.loop_gates
    if gates is None:
        return float("nan"), float("nan")
    scores: list[torch.Tensor] = []

    def hook(_module: Any, _inputs: Any, output: torch.Tensor) -> None:
        score = torch.sigmoid(output.detach().float() + gates.exposure)
        scores.append(score.clamp(GATE_FLOOR, GATE_CEIL).reshape(-1))

    handles = [gate.register_forward_hook(hook) for gate in gates.gates]
    model.eval()
    total = 0.0
    seen = 0
    try:
        with torch.no_grad():
            for index in range(batches):
                x, y = tokens.batch(index, batch, seq_len, seed)
                x, y = x.to(device), y.to(device)
                total += float(model.loss(x, y)) * x.numel()
                seen += x.numel()
    finally:
        for handle in handles:
            handle.remove()
        model.train()
    write = torch.cat(scores).mean().item() if scores else float("nan")
    return total / seen, write


def run_one(config: Config, *, steps: int, eval_batches: int, device: str) -> dict[str, Any]:
    """Train one arm, then read its endpoint from the checkpoint it just wrote."""
    import torch

    from dormouse_train.data.bin import TokenBin
    from dormouse_train.eval.bpb import bpb
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.checkpoint import FILENAME, load
    from dormouse_train.train.trainer import Trainer

    out = config.train.out
    shutil.rmtree(out, ignore_errors=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    Trainer(config, steps=steps, device=device).run()

    rows = journal(out)
    step_rows = [row for row in rows if row["kind"] == "step"]
    state = load(out / FILENAME)
    model = DormouseModel(config.model).to(device)
    model.load_state_dict(state.model)
    del state
    tokens = TokenBin(config.data.heldout, config.data.dtype)
    loss, gate = heldout_gate(
        model,
        tokens,
        batches=eval_batches,
        batch=config.train.batch,
        seq_len=config.model.seq_len,
        seed=config.train.seed,
        device=torch.device(device),
    )
    exposure = float(model.loop_gates.exposure) if model.loop_gates is not None else float("nan")
    value = bpb(loss, config.train.bytes_per_token)
    del model
    (out / FILENAME).unlink(missing_ok=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "bias": config.model.loop_bias_end,
        "seed": config.train.seed,
        "bpb": value,
        "loss": loss,
        "gate": gate,
        "exposure": exposure,
        "step_s": statistics.fmean(float(row["step_s"]) for row in step_rows),
        "tok_s": statistics.fmean(float(row["tok_s"]) for row in step_rows),
        "vram_gib": (
            torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        ),
    }


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation; zero spread for a single seed."""
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return float("nan"), float("nan")
    return statistics.fmean(finite), statistics.stdev(finite) if len(finite) > 1 else 0.0


def main(argv: list[str] | None = None) -> int:
    """Run every arm and seed, print the table, and name the default candidate."""
    args = parse_args(argv)
    from dormouse_train.config import Config
    from dormouse_train.config_load import load_config

    biases = parse_biases(args.biases)
    seeds = [int(seed) for seed in args.seeds.split(",")]
    base = load_config(args.config)
    base = Config(
        model=dataclasses.replace(base.model, loop_passes=max(2, base.model.loop_passes)),
        data=base.data,
        train=dataclasses.replace(base.train, batch=args.batch, optimizer="adamw"),
    )
    eval_batches = args.eval_batches or base.train.eval_batches
    summary: dict[str, Any] = {
        "config": {
            "steps": args.steps,
            "batch": args.batch,
            "seq_len": base.model.seq_len,
            "seeds": seeds,
            "biases": biases,
            "eval_batches": eval_batches,
            "config": str(args.config),
            "bytes_per_token": base.train.bytes_per_token,
        },
        "runs": [],
    }
    summary_path = args.out / "summary.json"
    print(
        f"steps={args.steps} batch={args.batch} seq_len={base.model.seq_len} "
        f"eval_batches={eval_batches} device={args.device} seeds={seeds} biases={biases}",
        flush=True,
    )
    for bias in biases:
        for seed in seeds:
            config = variant_config(base, bias=bias, seed=seed, steps=args.steps, out=args.out)
            try:
                measured = run_one(
                    config, steps=args.steps, eval_batches=eval_batches, device=args.device
                )
            except Exception as error:  # one diverged arm must not hide the table
                print(f"bias={bias:+.2f} s{seed:<3d} FAILED: {type(error).__name__}: {error}")
                measured = {
                    "bias": bias,
                    "seed": seed,
                    "bpb": float("nan"),
                    "gate": float("nan"),
                    "tok_s": float("nan"),
                }
            summary["runs"].append(measured)
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(summary, indent=1))
            print(
                f"bias={bias:+.2f} s{seed:<3d} bpb={measured['bpb']:.4f} "
                f"gate={measured['gate']:.3f} tok_s={measured['tok_s']:.0f} "
                f"vram={measured.get('vram_gib', float('nan')):.2f}GiB",
                flush=True,
            )

    print()
    print(f"{'bias':>6}{'bpb':>10}{'std':>8}{'gate':>8}{'tok/s':>9}")
    stats: dict[float, tuple[float, float]] = {}
    for bias in biases:
        runs = [run for run in summary["runs"] if run["bias"] == bias]
        stats[bias] = mean_std([run["bpb"] for run in runs])
        gates = mean_std([run["gate"] for run in runs])[0]
        tokens = mean_std([run["tok_s"] for run in runs])[0]
        print(
            f"{bias:>+6.2f}{stats[bias][0]:>10.4f}{stats[bias][1]:>8.4f}{gates:>8.3f}{tokens:>9.0f}"
        )
    summary["means"] = {f"{bias:+.2f}": stats[bias][0] for bias in biases}
    summary_path.write_text(json.dumps(summary, indent=1))

    control = biases[0]
    candidates = [bias for bias in biases[1:] if math.isfinite(stats[bias][0])]
    winner = min(candidates, key=lambda bias: stats[bias][0]) if candidates else control
    delta = stats[control][0] - stats[winner][0]
    passed = math.isfinite(delta) and delta >= BETTER
    summary["verdict"] = {
        "control": control,
        "winner": winner,
        "delta_bpb": delta,
        "better": BETTER,
        "recommend": passed,
    }
    summary_path.write_text(json.dumps(summary, indent=1))
    print(f"\nbest candidate bias={winner:+.2f}, control {control:+.2f}")
    print(
        f"dBPB(control - candidate)={delta:+.4f}, gate {BETTER:.2f} -> "
        f"{'RECOMMEND' if passed else 'KEEP CONTROL'}"
    )
    if passed and len(seeds) < 3:
        print("screen only: rerun the control and the winner with --seeds 7,17,27")
    return 0 if all(math.isfinite(stats[bias][0]) for bias in biases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
