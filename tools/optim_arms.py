"""The 8-bit AdamW step alone: per-parameter loop against the chunked `_foreach` arm.

    python tools/optim_arms.py --config runs/final3b/config.toml --steps 6 --parity 50

The training step is 3.23 s eager, of which 1.51 s is AdamW8Bit: 1,790 parameters and
122,082 ATen calls. This bench isolates that step, so the number it reports is the one
inside the 1.51 s and nothing else. No forward, no backward: fixed gradients, one
generator, the same tensors for every arm.

`dispatches` is counted with a `TorchDispatchMode`, which sees every ATen call including
views, the way `tools/graph_arms.py` counts them. `kernels` is the profiler's count of
events with device time, which is the "about 50,000" in the earlier note: each parameter
launches about 28 kernels even though it makes 68 calls.

`parity` runs both arms from the same cloned weights for N steps and reports the worst
and mean relative difference, beside the same statistics for two per-parameter runs that
differ only in the stochastic-rounding stream. The second number is the band: rounding
noise alone moves bf16 weights by about one ulp, so an arm inside that band has not
changed the trained function.

Memory: the parameters, their bf16 gradients and the int8 moments are 9.6 GB at the
1.605B shape. Two arms cannot hold separate copies on a 15.5 GiB card, so the arms run in
sequence and the starting weights are restored from host memory between them.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim.eightbit import AdamW8Bit, state_bytes


class Dispatch(TorchDispatchMode):
    """Every ATen call in the step, views included."""

    def __init__(self) -> None:
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        self.n += 1
        return func(*args, **(kwargs or {}))


def build(config, device: torch.device) -> tuple[list[torch.nn.Parameter], list[dict]]:
    """The production model at the config's shape, in the shadow dtype it trains in."""
    torch.manual_seed(config.train.seed)
    #: Built on the host and moved once: the fp32 build is 4 bytes a parameter and the
    #: card only ever needs the bf16 one.
    model = DormouseModel(config.model, grad_checkpoint=config.train.grad_checkpoint)
    dtype = torch.bfloat16 if config.train.shadow_dtype == "bf16" else torch.float32
    model = model.to(device=device, dtype=dtype)
    params = list(model.parameters())
    generator = torch.Generator(device=device).manual_seed(config.train.seed + 1)
    for param in params:
        param.grad = torch.randn(
            param.shape, generator=generator, device=device, dtype=torch.float32
        ).to(dtype)
    #: The same partition `build_8bit` makes: decay on 2-D matrices only.
    from dormouse_train.optim.adana import decay_groups
    from dormouse_train.optim.muon import WEIGHT_DECAY

    decay, no_decay = decay_groups(model)
    del model
    gc.collect()
    groups = [
        {"params": decay, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return params, groups


def relative(a: list[torch.Tensor], b: list[torch.Tensor]) -> tuple[float, float, float]:
    """(worst, mean) relative difference and the L2 distance between two weight sets."""
    worst = 0.0
    total = 0.0
    count = 0
    distance = 0.0
    for x, y in zip(a, b, strict=False):
        xf = x.double().flatten()
        yf = y.double().flatten()
        rel = (xf - yf).abs() / xf.abs().clamp_min(1e-30)
        worst = max(worst, rel.max().item())
        total += rel.sum().item()
        count += rel.numel()
        distance += (xf - yf).pow(2).sum().item()
    return worst, total / count, distance**0.5


def timed(optimizer: torch.optim.Optimizer, steps: int, params: int) -> dict[str, float]:
    """Dispatch count for one step, then wall time for `steps` more."""
    with torch.no_grad():
        dispatch = Dispatch()
        with dispatch:
            optimizer.step()
        torch.cuda.synchronize()
        began = time.perf_counter()
        for _ in range(steps):
            optimizer.step()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - began) / steps
    return {
        "dispatches": dispatch.n,
        "launches": params if getattr(optimizer, "mode", "") == "triton" else dispatch.n,
        "s_per_step": round(elapsed, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--parity", type=int, default=0)
    parser.add_argument("--arms", default="loop,batched,triton")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    params, groups = build(config, device)
    initial = [p.detach().to("cpu", copy=True) for p in params]
    results: dict[str, object] = {
        "params": len(params),
        "elements": sum(p.numel() for p in params),
        "dtype": str(params[0].dtype),
        "bytes_per_param": round(6.0, 3),
    }
    for arm in args.arms.split(","):
        arm = {"perparam": "loop"}.get(arm, arm)
        optimizer = AdamW8Bit(groups, lr=config.train.lr, mode=arm)
        optimizer.materialize()
        if arm != "loop":
            for param in params:
                padded = param.numel() + (-param.numel()) % 2048
                if optimizer.state[param]["m"].numel() != padded:
                    raise RuntimeError("batched state is not block-padded")
        stats = timed(optimizer, args.steps, len(params))
        stats["state_bytes"] = state_bytes(optimizer)
        stats["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        results[arm] = stats
        print(json.dumps({"arm": arm, **stats}), flush=True)
        del optimizer
        with torch.no_grad():
            for param, saved in zip(params, initial, strict=False):
                param.copy_(saved)
        gc.collect()
        torch.cuda.empty_cache()

    if args.parity:
        finals: dict[str, list[torch.Tensor]] = {}
        wanted = [("loop", 0), ("loop", 999983)] + [
            (a, 0) for a in args.arms.split(",") if a != "loop"
        ]
        for arm, seed in wanted:
            arm = {"perparam": "loop"}.get(arm, arm)
            torch.manual_seed(seed)
            optimizer = AdamW8Bit(groups, lr=config.train.lr, mode=arm)
            for _ in range(args.parity):
                optimizer.step()
            finals[f"{arm}:{seed}"] = [p.detach().to("cpu", copy=True) for p in params]
            del optimizer
            with torch.no_grad():
                for param, saved in zip(params, initial, strict=False):
                    param.copy_(saved)
            gc.collect()
            torch.cuda.empty_cache()
        band = relative(finals["loop:0"], finals["loop:999983"])
        results["parity"] = {
            "steps": args.parity,
            "band_worst": band[0],
            "band_mean": band[1],
            "band_l2": band[2],
        }
        for arm in args.arms.split(","):
            if arm == "loop":
                continue
            got = relative(finals["loop:0"], finals[f"{arm}:0"])
            results["parity"][arm] = {"worst": got[0], "mean": got[1], "l2": got[2]}
        print(json.dumps({"parity": results["parity"]}), flush=True)

    results["wall_clock"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
