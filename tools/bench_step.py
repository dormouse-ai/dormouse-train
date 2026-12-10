"""Timed steps in four execution modes: tokens per second, BPB and peak memory.

    python tools/bench_step.py --config configs/archive/train_100m_v2_kda_gqa.toml \\
        --batch 1 --seq-len 8192 --loop-passes 2 --steps 20

Each mode builds the model from the same seed and reads the same windows, so the
held-out BPB after the run is the parity check: a graph that skipped the optimizer,
replayed stale weights or froze the learning rate would land somewhere else. The
learning-rate schedule is the trainer's, evaluated at the same step of the same
horizon in every mode.

Two untimed steps come first so `torch.compile`'s first trace and the graph's
warmup and capture cost land in `setup_s` instead of in the step time. Both are
part of the measured run's weight trajectory, so all four modes still take the
same number of optimizer steps.

Exit 1 when the BPB spread across modes exceeds 0.01: the modes must be one
mathematical run, and a spread that large is a different run wearing the same
config.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import time
from pathlib import Path

import torch

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_loss
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import BETAS, WEIGHT_DECAY, build_optimizer
from dormouse_train.train.graph import GraphStep
from dormouse_train.train.schedule import lr_at
from dormouse_train.train.step import StepResult, train_step

MODES = ("eager", "compile", "graph", "compile+graph")

#: BPB is `loss / ln2 / bytes_per_token`; 0.01 is already a different run.
PARITY = 0.01


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the benchmark's knobs."""
    parser = argparse.ArgumentParser(prog="bench_step")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=None, help="override train.batch")
    parser.add_argument("--seq-len", type=int, default=None, help="override model.seq_len")
    parser.add_argument("--loop-passes", type=int, default=None, help="override model.loop_passes")
    parser.add_argument("--steps", type=int, default=20, help="timed steps per mode")
    parser.add_argument("--warmup", type=int, default=2, help="untimed steps per mode")
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def run_mode(
    mode: str, config: Config, *, steps: int, warmup: int, device: torch.device
) -> dict[str, float]:
    """Run one mode; return tokens/s, step time, BPB, peak GiB and setup seconds."""
    batch = config.train.batch
    seq_len = config.model.seq_len
    graph_mode = mode.startswith("graph")
    if graph_mode and config.train.optimizer != "adamw":
        raise SystemExit(f"{mode} needs optimizer=adamw, got {config.train.optimizer!r}")
    began = time.perf_counter()
    torch.manual_seed(config.train.seed)
    model = DormouseModel(config.model, grad_checkpoint=config.train.grad_checkpoint).to(device)
    if graph_mode:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=torch.tensor(config.train.lr, device=device),
            betas=BETAS,
            weight_decay=WEIGHT_DECAY,
            capturable=True,
        )
    else:
        optimizer = build_optimizer(model, config)
    if mode.endswith("compile"):
        model.loss = torch.compile(model.loss, dynamic=False)  # type: ignore[method-assign]
    graph = None
    if graph_mode:
        graph = GraphStep(
            model,
            optimizer,
            batch=batch,
            seq_len=seq_len,
            clip=config.train.grad_clip,
            device=device,
        )
    tokens = TokenBin(config.data.train, config.data.dtype)
    total = warmup + steps

    def one(step: int) -> StepResult:
        model.set_loop_progress(step / total)
        fraction = lr_at(
            step,
            total,
            1.0,
            schedule=config.train.schedule,
            warmup=config.train.warmup,
        )
        lr = config.train.lr * fraction
        x, y = tokens.batch(step, batch, seq_len, config.train.seed)
        if graph is not None:
            return graph.step(x, y, lr=lr)
        for group in optimizer.param_groups:
            group["lr"] = group.get("peak_lr", config.train.lr) * fraction
        return train_step(
            model,
            optimizer,
            x.to(device),
            y.to(device),
            clip=config.train.grad_clip,
        )

    for step in range(warmup):
        one(step)
    torch.cuda.synchronize(device)
    setup_s = time.perf_counter() - began

    torch.cuda.synchronize(device)
    began = time.perf_counter()
    for step in range(warmup, total):
        one(step)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - began

    loss = heldout_loss(
        model,
        TokenBin(config.data.heldout, config.data.dtype),
        batches=config.train.eval_batches,
        batch=batch,
        seq_len=seq_len,
        seed=config.train.seed,
        device=device,
    )
    numbers = {
        "step_ms": elapsed / steps * 1e3,
        "tok_s": steps * batch * seq_len / elapsed,
        "bpb": bpb(loss, config.train.bytes_per_token),
        "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "setup_s": setup_s,
    }
    return numbers


def main(argv: list[str] | None = None) -> int:
    """Run every mode, print one table, and fail when the modes disagree on BPB."""
    args = parse(argv)
    config = load_config(args.config)
    if args.batch is not None:
        config = dataclasses.replace(
            config, train=dataclasses.replace(config.train, batch=args.batch)
        )
    if args.seq_len is not None:
        config = dataclasses.replace(
            config, model=dataclasses.replace(config.model, seq_len=args.seq_len)
        )
    if args.loop_passes is not None:
        config = dataclasses.replace(
            config, model=dataclasses.replace(config.model, loop_passes=args.loop_passes)
        )
    if args.eval_batches is not None:
        config = dataclasses.replace(
            config, train=dataclasses.replace(config.train, eval_batches=args.eval_batches)
        )
    device = torch.device(args.device)
    print(
        f"model={config.model.layers}L d={config.model.d_model} "
        f"batch={config.train.batch} seq={config.model.seq_len} "
        f"loops={config.model.loop_passes} "
        f"grad_checkpoint={config.train.grad_checkpoint} "
        f"steps={args.steps} warmup={args.warmup} device={device}"
    )
    print(f"{'mode':<14}{'tok/s':>9}{'ms/step':>9}{'BPB':>8}{'peak GiB':>10}{'setup s':>9}")
    results: dict[str, float] = {}
    for mode in MODES:
        torch.cuda.reset_peak_memory_stats(device)
        numbers = run_mode(mode, config, steps=args.steps, warmup=args.warmup, device=device)
        results[mode] = numbers["bpb"]
        print(
            f"{mode:<14}{numbers['tok_s']:>9.0f}{numbers['step_ms']:>9.1f}"
            f"{numbers['bpb']:>8.4f}{numbers['peak_gib']:>10.2f}{numbers['setup_s']:>9.1f}"
        )
        gc.collect()
        torch.cuda.empty_cache()
    spread = max(results.values()) - min(results.values())
    best = max(results.values())
    print(f"best BPB {best:.4f}, spread {spread:.5f} (limit {PARITY})")
    if spread > PARITY:
        print(f"FAIL: the modes are not one run; BPB spread {spread:.5f} > {PARITY}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
