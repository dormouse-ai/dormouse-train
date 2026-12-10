"""Count the launches a training step issues, and what they cost.

The step is one `train_step`/`GraphStep.step`; the question is whether wall time is
dispatched kernel-by-kernel from python (eager) or replayed as one graph, and how
many device kernels either arm still issues.

    python tools/fuse_probe.py --config configs/archive/fuse_small.toml --mode eager

Prints one json line (and `--out` a file): ms/step, tokens/s, achieved TFLOP/s
(the honest "fraction of the card" with other tenants on it), kernel launches per
step, ATen calls per step, launches per block application, and the top self-time
kernels. `launches_per_block` divides by `layers x loop_passes`, the number of
block applications between the embedding and the head.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import BETAS, WEIGHT_DECAY, build_optimizer
from dormouse_train.train.graph import GraphStep
from dormouse_train.train.step import train_step

#: Dense bf16 peak of the card this was measured on (RTX 5070 Ti, sm_120).
PEAK_TFLOPS = 88.0


def flops_per_step(config, tokens: int) -> float:
    """Analytic fwd+bwd FLOPs: 2 MACs, x3 for the backward, both loop passes."""
    m = config.model
    qkv = (m.n_heads + 2 * m.n_kv_heads) * m.head_dim * m.d_model
    o = m.n_heads * m.head_dim * m.d_model
    ffn = 3 * m.d_model * m.d_ffn
    per_layer = qkv + o + ffn
    passes = m.layers * m.loop_passes
    fwd = 2.0 * per_layer * passes * tokens
    return 3.0 * fwd


def count_events(prof) -> tuple[int, int, list[tuple[str, int, float]]]:
    """Return (kernel launches, aten calls, top kernels by self device time).

    Also usable as the device-time budget: summing `us` over the returned rows gives
    the work the step asks the card for, independent of what else is queued on it.
    """
    launches = 0
    aten = 0
    rows: list[tuple[str, int, float]] = []
    for evt in prof.key_averages():
        dev_us = getattr(evt, "self_device_time_total", 0.0) or 0.0
        if dev_us > 0.0 and not evt.key.startswith("Memcpy") and "Memcpy" not in evt.key:
            launches += int(evt.count)
            rows.append((evt.key, int(evt.count), dev_us))
        elif getattr(evt, "self_cpu_time_total", 0.0) > 0.0 and dev_us == 0.0:
            aten += int(evt.count)
    rows.sort(key=lambda r: -r[2])
    return launches, aten, rows[:14]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", default="eager", choices=("eager", "graph"))
    parser.add_argument(
        "--fused",
        default="auto",
        choices=("auto", "on", "off"),
        help="the fused-kernel switch: off is the eager reference arm",
    )
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--tag", default="")
    parser.add_argument("--no-profile", action="store_true", help="timing only")
    args = parser.parse_args()

    from dormouse_train.model import fused as fused_switch

    if args.fused != "auto":
        fused_switch.set_fused(args.fused == "on")

    config = load_config(args.config)
    batch = args.batch or config.train.batch
    seq = args.seq_len or config.model.seq_len
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    model = DormouseModel(config.model, grad_checkpoint=False).to(args.device)
    lr = torch.tensor(config.train.lr, device=args.device)
    if args.mode == "graph":
        #: The capture path needs AdamW's step counter and rate on the device.
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=BETAS,
            weight_decay=WEIGHT_DECAY,
            capturable=True,
        )
    else:
        optimizer = build_optimizer(model, config)
    x = torch.randint(0, config.model.vocab, (batch, seq), device=args.device)
    y = torch.randint(0, config.model.vocab, (batch, seq), device=args.device)
    clip = float(config.train.grad_clip)

    graph = None
    if args.mode == "graph":
        graph = GraphStep(
            model,
            optimizer,
            batch=batch,
            seq_len=seq,
            clip=clip,
            device=torch.device(args.device),
            counters=None,
        )
        graph.host_x.copy_(x.cpu())
        graph.host_y.copy_(y.cpu())
        step = lambda: graph.step(x, y, lr=lr)  # noqa: E731
    else:
        step = lambda: train_step(model, optimizer, x, y, clip=clip)  # noqa: E731

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(args.steps):
        step()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / args.steps

    if args.no_profile:
        tflops = flops_per_step(config, batch * seq) / elapsed / 1e12
        result = {
            "tag": args.tag,
            "config": str(args.config),
            "mode": args.mode,
            "fused": args.fused,
            "batch": batch,
            "seq": seq,
            "tokens": batch * seq,
            "ms_per_step": round(elapsed * 1e3, 3),
            "tokens_per_s": round(batch * seq / elapsed, 1),
            "tflops": round(tflops, 2),
            "pct_of_peak": round(100.0 * tflops / PEAK_TFLOPS, 2),
            "gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        }
        line = json.dumps(result)
        print(line)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("a") as fh:
                fh.write(line + "\n")
        return

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU],
        record_shapes=False,
    ) as prof:
        step()
        torch.cuda.synchronize()
    launches, aten, rows = count_events(prof)
    gpu_us = sum(
        (getattr(e, "self_device_time_total", 0.0) or 0.0)
        for e in prof.key_averages()
        if not e.key.startswith("Memcpy") and "Memcpy" not in e.key
    )
    block_apps = config.model.layers * config.model.loop_passes
    tflops = flops_per_step(config, batch * seq) / elapsed / 1e12
    result = {
        "tag": args.tag,
        "config": str(args.config),
        "mode": args.mode,
        "batch": batch,
        "seq": seq,
        "tokens": batch * seq,
        "ms_per_step": round(elapsed * 1e3, 3),
        "tokens_per_s": round(batch * seq / elapsed, 1),
        "tflops": round(tflops, 2),
        "pct_of_peak": round(100.0 * tflops / PEAK_TFLOPS, 2),
        "launches": launches,
        "aten_calls": aten,
        "gpu_ms": round(gpu_us / 1e3, 3),
        "gpu_tokens_per_s": round(batch * seq * 1e6 / gpu_us, 1),
        "block_apps": block_apps,
        "launches_per_block": round(launches / block_apps, 2),
        "gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "top": [{"name": n, "count": c, "us": round(u, 1)} for n, c, u in rows],
    }
    line = json.dumps(result)
    print(line)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a") as fh:
            fh.write(line + "\n")


if __name__ == "__main__":
    main()
