"""Kernel launches per block application, counted at the dispatcher.

An ATen op is a kernel launch unless it is a view (returns a tensor aliasing an input)
or an allocation (`empty*`, `zeros*`, `full*`, `new_*`: a `cudaMalloc`, not a launch).
That rule is the whole counter, and it holds on CPU and on CUDA alike, so the count is
taken on the CPU where the card is free for the training runs that own it.

The count is per *call*, so it does not depend on the window: a 2048-token step and a
320-token step dispatch the same list of ops. What changes is the token-dependent
part, which is why the eager step's time is flat in sequence length.

    python tools/fuse_launch_count.py --config configs/archive/train_100m_tsct.toml
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.step import train_step

#: Ops that reserve storage and launch nothing.
ALLOC = frozenset(
    {
        "aten::empty",
        "aten::empty_strided",
        "aten::empty_like",
        "aten::empty_permuted",
        "aten::new_empty",
        "aten::new_empty_strided",
        "aten::zeros",
        "aten::ones",
        "aten::full",
        "aten::zeros_like",
        "aten::ones_like",
        "aten::full_like",
        "aten::new_zeros",
        "aten::new_ones",
        "aten::new_full",
        "aten::arange",
        "aten::scalar_tensor",
    }
)


def _aliases(out: Any, args: tuple[Any, ...]) -> bool:
    """Whether every returned tensor shares storage with an input (a view, no kernel)."""
    gens = [a for a in args if isinstance(a, torch.Tensor)]
    gens += [
        v for a in args if isinstance(a, (list, tuple)) for v in a if isinstance(v, torch.Tensor)
    ]
    if not gens:
        return False
    keys = {t.untyped_storage().data_ptr() for t in gens if t.numel()}
    outs = out if isinstance(out, (list, tuple)) else [out]
    return all(isinstance(t, torch.Tensor) and t.untyped_storage().data_ptr() in keys for t in outs)


class Count(TorchDispatchMode):
    """Count dispatches, and the subset that becomes a device kernel."""

    def __init__(self) -> None:
        self.ops: dict[str, int] = {}
        self.launches = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        out = func(*args, **(kwargs or {}))
        name = str(func)
        self.ops[name] = self.ops.get(name, 0) + 1
        if name not in ALLOC and not _aliases(out, args):
            self.launches += 1
        return out


def one_step(model: DormouseModel, vocab: int, seq: int) -> tuple[int, dict[str, int]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, vocab, (1, seq))
    y = torch.randint(0, vocab, (1, seq))
    counter = Count()
    with counter:
        train_step(model, optimizer, x, y, clip=1.0)
    return counter.launches, counter.ops


def _side(name: str, config: Any, seq: int, layers: int, fused: str | None) -> tuple[int, dict]:
    from dormouse_train.model import fused as switch

    if fused is not None:
        switch.set_fused(fused == "on")
    model = dataclasses.replace(config.model, layers=layers, loop_passes=1)
    torch.manual_seed(0)
    net = DormouseModel(model, grad_checkpoint=False)
    launches, ops = one_step(net, model.vocab, seq)
    del net
    return launches, ops


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seq", type=int, default=64)
    parser.add_argument("--fused", default=None, choices=("on", "off"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    pattern = len(config.model.attn_pattern)
    lo, hi = pattern, 2 * pattern
    result: dict[str, Any] = {
        "config": str(args.config),
        "fused": args.fused,
        "seq": args.seq,
        "arms": {},
    }
    runs: dict[int, tuple[int, dict]] = {}
    for layers in (lo, hi):
        runs[layers] = _side("x", config, args.seq, layers, args.fused)
        result["arms"][layers] = {"launches": runs[layers][0]}
    delta = {
        k: runs[hi][1].get(k, 0) - runs[lo][1].get(k, 0)
        for k in set(runs[lo][1]) | set(runs[hi][1])
    }
    delta = {k: v // pattern for k, v in delta.items() if v // pattern}
    result["per_block_pass"] = {
        "launches": (runs[hi][0] - runs[lo][0]) // pattern,
        "ops": dict(sorted(delta.items(), key=lambda kv: -kv[1])),
    }
    line = json.dumps(result, indent=1)
    print(line)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(line + "\n")


if __name__ == "__main__":
    main()
