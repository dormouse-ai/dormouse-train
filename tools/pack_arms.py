"""One arm of the packing measurement: train it, then count its kernel launches.

`train.pack_docs = k` reads `k * seq_len` tokens per batch row; this tool runs the arm
through the real `Trainer` (journal, held-out BPB, checkpoint) and then profiles a few
steps of the same model to report the one number a step-time argument is not allowed to
estimate: the CUDA kernel launches per step, counted from the profiler's own trace.

    python tools/pack_arms.py --config configs/archive/packed_p2.toml --steps 2000 \\
        --out runs/packed/p2 --profile-steps 3

The summary is written to `<out>/summary.json`; `runs/packed/report.md` collects them.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import torch

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import build_optimizer
from dormouse_train.train.checkpoint import load
from dormouse_train.train.graph import GraphStep
from dormouse_train.train.step import train_step
from dormouse_train.train.trainer import Trainer


def parse() -> argparse.Namespace:
    """Read the arm's knobs."""
    parser = argparse.ArgumentParser(prog="pack_arms")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pack", type=int, default=None, help="override train.pack_docs")
    parser.add_argument("--batch", type=int, default=None, help="override train.batch")
    parser.add_argument("--profile-steps", type=int, default=3)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue this arm from its ckpt.pt after an out-of-memory restart",
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _override(config: Config, args: argparse.Namespace) -> Config:
    """Apply the arm's pack, batch and output directory to the loaded config."""
    train = config.train
    if args.pack is not None:
        train = dataclasses.replace(train, pack_docs=args.pack)
    if args.batch is not None:
        train = dataclasses.replace(train, batch=args.batch)
    train = dataclasses.replace(train, out=args.out)
    return dataclasses.replace(config, train=train)


def _journal(out: Path) -> dict[str, object]:
    """The run's last eval, its mean step time and its token count, from the journal."""
    events = [json.loads(line) for line in (out / "run.jsonl").read_text().splitlines()]
    steps = [event for event in events if event.get("kind") == "step"]
    evals = [event for event in events if event.get("kind") == "eval"]
    if not steps or not evals:
        raise SystemExit(f"{out}/run.jsonl holds no steps or no eval")
    return {
        "bpb": evals[-1]["bpb"],
        "tokens": sum(event["tokens"] for event in steps),
        "tok_s": steps[-1]["tok_s"],
        "step_ms": 1e3 * sum(event["step_s"] for event in steps) / len(steps),
        "steps": len(steps),
    }


def _profile(
    config: Config, checkpoint: Path, *, steps: int, device: torch.device
) -> dict[str, float]:
    """Kernel launches per step on the trained weights, read from a chrome trace."""
    torch.manual_seed(config.train.seed)
    model = DormouseModel(config.model, grad_checkpoint=config.train.grad_checkpoint).to(device)
    model.load_state_dict(load(checkpoint).model)
    model.train()
    tokens = TokenBin(config.data.train, config.data.dtype)
    span = config.model.seq_len * config.train.pack_docs
    batch = config.train.batch
    graph = None
    optimizer: torch.optim.Optimizer
    if config.train.cuda_graph:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=torch.tensor(config.train.lr, device=device), capturable=True
        )
        graph = GraphStep(
            model,
            optimizer,
            batch=batch,
            seq_len=span,
            clip=config.train.grad_clip,
            device=device,
        )
    else:
        optimizer = build_optimizer(model, config)

    def one(step: int) -> None:
        x, y = tokens.batch(step, batch, span, config.train.seed)
        if graph is not None:
            graph.step(x, y, lr=config.train.lr)
        else:
            train_step(model, optimizer, x.to(device), y.to(device), clip=config.train.grad_clip)

    for step in range(2):
        one(step)
    torch.cuda.synchronize(device)
    trace = Path("/tmp/pack_arm_trace.json")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for step in range(2, 2 + steps):
            one(step)
        torch.cuda.synchronize(device)
    prof.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())["traceEvents"]
    kernels = sum(1 for event in events if event.get("cat") == "kernel")
    began = time.perf_counter()
    for step in range(2 + steps, 2 + 2 * steps):
        one(step)
    torch.cuda.synchronize(device)
    steady_ms = (time.perf_counter() - began) / steps * 1e3
    trace.unlink()
    return {
        "kernels_per_step": kernels / steps,
        "profile_step_ms": steady_ms,
    }


def main() -> int:
    """Run the arm, write its summary, and print one line."""
    args = parse()
    config = _override(load_config(args.config), args)
    out = args.out
    if (out / "run.jsonl").exists() and not args.resume:
        raise SystemExit(f"{out} already holds a journal; pick a fresh directory")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.cuda.reset_peak_memory_stats(device)
    began = time.perf_counter()
    Trainer(config, device=device, steps=args.steps, resume=args.resume).run()
    wall = time.perf_counter() - began
    summary: dict[str, object] = {
        "arm": out.name,
        "pack_docs": config.train.pack_docs,
        "batch": config.train.batch,
        "seq_len": config.model.seq_len,
        "window": config.model.seq_len * config.train.pack_docs,
        "tokens_per_step": config.train.batch * config.model.seq_len * config.train.pack_docs,
        "cuda_graph": config.train.cuda_graph,
        "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "wall_s": wall,
    }
    summary.update(_journal(out))
    summary.update(
        _profile(
            config,
            out / "ckpt.pt",
            steps=args.profile_steps,
            device=device,
        )
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"{out.name}: pack={summary['pack_docs']} batch={summary['batch']} "
        f"window={summary['window']} BPB={summary['bpb']:.4f} "
        f"{summary['tok_s']:.0f} tok/s {summary['step_ms']:.0f} ms/step "
        f"{summary['peak_gib']:.2f} GiB {summary['kernels_per_step']:.0f} kernels/step"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
