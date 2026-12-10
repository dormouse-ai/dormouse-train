"""Three arms of one production step: eager, fixed-shape eager, captured.

    python tools/graph_arms.py --config configs/archive/graph_arms.toml --steps 500

G0 is the step as it was: a `torch.isfinite(...).all()` per parameter, so one device
sync per parameter before the clip. G1 is the same path with those checks stacked
into one device reduction. G2 records G1's step as a CUDA graph and replays it.

Every arm builds the model from the same seed and reads the same batches, generated
from the step index, so the losses are comparable token for token. The measured
window excludes model construction and, for G2, capture.

`launches` is the profiler's count of events with device time inside the step's own
call, so work a caller does around the step (the spectral bound, the journal) is not
counted here. `util` is nvidia-smi's mean over the timed window; on a shared card it
is not this process's number, so `tflops` and `mfu` are the load-bearing columns.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import ADAMW_BETAS, WEIGHT_DECAY
from dormouse_train.train.graph import GraphStep
from dormouse_train.train.step import train_step

#: Dense bf16 peak of the card (RTX 5070 Ti, sm_120), the project's number.
PEAK_TFLOPS = 88.0


def sync(device: torch.device) -> None:
    """Block until the step is done; a no-op on CPU."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def flops_per_step(config, tokens: int) -> float:
    """Analytic fwd+bwd FLOPs: 2 MACs, x3 for the backward, every loop pass."""
    m = config.model
    qkv = (m.n_heads + 2 * m.n_kv_heads) * m.head_dim * m.d_model
    o = m.n_heads * m.head_dim * m.d_model
    ffn = 3 * m.d_model * m.d_ffn
    fwd = 2.0 * (qkv + o + ffn) * m.layers * m.loop_passes * tokens
    return 3.0 * fwd


def count_events(prof) -> tuple[int, int]:
    """(device kernels, operator launches) per profiled step.

    Kineto reports an operator and its kernel as two entries with device time, so a
    naive sum counts every `aten::mul` twice. Operator keys start with `aten::`; the
    kernel keys are the mangled C++ names and `Memset`. The graph arm dispatches no
    operators, which is the number this bench exists to show.
    """
    kernels = 0
    for evt in prof.key_averages():
        dev_us = getattr(evt, "self_device_time_total", 0.0) or 0.0
        if dev_us > 0.0 and not evt.key.startswith("aten::") and "Memcpy" not in evt.key:
            kernels += int(evt.count)
    return kernels, 0


class Dispatch(TorchDispatchMode):
    """Every ATen call the step makes, device or view, which the profiler folds away."""

    def __init__(self) -> None:
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        self.n += 1
        return func(*args, **(kwargs or {}))


class SMI(threading.Thread):
    """Mean/max GPU utilisation over the timed window, sampled from nvidia-smi."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.samples: list[int] = []
        self.running = True

    def run(self) -> None:
        while self.running:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
            ).stdout.strip()
            if out:
                self.samples.append(int(out.splitlines()[0]))
            time.sleep(0.2)

    def stop(self) -> dict[str, float]:
        self.running = False
        self.join(timeout=2.0)
        if not self.samples:
            return {"util_mean": 0.0, "util_max": 0.0}
        return {
            "util_mean": round(sum(self.samples) / len(self.samples), 1),
            "util_max": max(self.samples),
        }


def batches(config, steps: int, batch: int, seq: int, device: torch.device):
    """The same tokens for every arm: generated from (seed, step)."""
    for step in range(steps):
        gen = torch.Generator(device=device).manual_seed(config.train.seed * 100_003 + step)
        yield (
            torch.randint(0, config.model.vocab, (batch, seq), device=device, generator=gen),
            torch.randint(0, config.model.vocab, (batch, seq), device=device, generator=gen),
        )


def arm(
    name: str,
    config,
    *,
    steps: int,
    batch: int,
    seq: int,
    device: torch.device,
    legacy: bool,
    graph: bool,
) -> dict[str, object]:
    torch.manual_seed(config.train.seed)
    model = DormouseModel(config.model, grad_checkpoint=config.train.grad_checkpoint).to(device)
    optimizer: torch.optim.Optimizer
    #: The captured step needs a tensor rate and `capturable=True`; `g1c` is the
    #: eager control with that same optimizer, so the graph's own error is isolated
    #: from the optimizer's scalar-arithmetic drift.
    capturable = graph or name == "g1c"
    rate: float | torch.Tensor = (
        torch.tensor(config.train.lr, device=device) if capturable else config.train.lr
    )
    if graph:
        #: CUPTI has to be live before capture to correlate a replay's nodes with their
        #: kernels; a profiler session that starts after the capture sees one opaque
        #: graph launch. One trivial kernel is enough to load it.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]):
            torch.zeros(1, device=device).add_(1.0)
        sync(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=rate,
            betas=ADAMW_BETAS,
            weight_decay=WEIGHT_DECAY,
            capturable=True,
        )
        runner = GraphStep(
            model,
            optimizer,
            batch=batch,
            seq_len=seq,
            clip=config.train.grad_clip,
            device=device,
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=rate,
            betas=ADAMW_BETAS,
            weight_decay=WEIGHT_DECAY,
            capturable=capturable,
        )
        runner = None

    def one(x: torch.Tensor, y: torch.Tensor) -> float:
        if runner is not None:
            return runner.step(x, y, lr=config.train.lr).loss
        return train_step(
            model,
            optimizer,
            x,
            y,
            clip=config.train.grad_clip,
            sync_checks=legacy,
        ).loss

    data = list(batches(config, steps + 6, batch, seq, device))
    for x, y in data[:3]:
        one(x, y)
    sync(device)
    data = data[3:]

    smi = SMI() if device.type == "cuda" else None
    if smi is not None:
        smi.start()
    began = time.perf_counter()
    last = float("nan")
    for x, y in data[:steps]:
        last = one(x, y)
    sync(device)
    elapsed = time.perf_counter() - began
    smi_stats = smi.stop() if smi is not None else {"util_mean": 0.0, "util_max": 0}

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]
    ) as prof:
        dispatch = Dispatch()
        with dispatch:
            for x, y in data[steps : steps + 3]:
                one(x, y)
        sync(device)
    launches, _ = count_events(prof)
    kernels = round(launches / 3)
    aten = round(dispatch.n / 3)
    top = [
        (evt.key, int(evt.count))
        for evt in prof.key_averages()
        if (getattr(evt, "self_device_time_total", 0.0) or 0.0) > 0.0
        and not evt.key.startswith("aten::")
    ]
    top.sort(key=lambda pair: -pair[1])

    tokens = batch * seq
    tps = tokens * steps / elapsed
    flops = flops_per_step(config, tokens) * steps / elapsed
    out = {
        "arm": name,
        "loss": round(last, 6),
        "steps": steps,
        "tokens_per_step": tokens,
        "tok_s": round(tps, 1),
        "s_per_step": round(elapsed / steps, 5),
        "tflops": round(flops / 1e12, 2),
        "mfu": round(flops / 1e12 / PEAK_TFLOPS * 100.0, 2),
        "launches_per_step": aten,
        "kernels_per_step": kernels,
        "aten_per_step": aten,
        "top_kernels": top[:8],
        **smi_stats,
    }
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--arms", default="g0,g1,g2")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(args.device)
    batch = args.batch or config.train.batch
    seq = args.seq_len or config.model.seq_len
    painted = args.arms.split(",")
    results = []
    for name in painted:
        result = arm(
            name,
            config,
            steps=args.steps,
            batch=batch,
            seq=seq,
            device=device,
            legacy=name == "g0",
            graph=name == "g2",
        )
        print(json.dumps(result), flush=True)
        results.append(result)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
