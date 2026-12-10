"""Who issues the step's kernels: attributed at the dispatcher, by call site.

The step is flat in sequence length, so the launches that own its time are the ones
that do not scale with tokens: the weight-side ternary re-code, the norms, and the
optimizer. This measures that split directly. It patches the five call sites with
markers and counts every dispatch that happens underneath one of them, so the answer
is a budget, not a guess.

Device-independent: the same ATen calls run on the CPU and the card (the CPU only
adds decompositions for `linalg_solve_triangular`, which is reported separately).

    python tools/fuse_attrib.py --config configs/archive/fuse_small.toml --seq 64
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.step import train_step

MARKERS: list[str] = []
COUNTS: dict[str, int] = {}


@contextmanager
def marked(name: str) -> Iterator[None]:
    """Attribute every dispatch inside this block to `name`."""
    MARKERS.append(name)
    try:
        yield
    finally:
        MARKERS.pop()


class Attrib(TorchDispatchMode):
    """Count dispatches, crediting the innermost marker."""

    def __init__(self) -> None:
        self.total = 0
        self.by: dict[str, int] = {}
        self.ops: dict[str, int] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        out = func(*args, **(kwargs or {}))
        self.total += 1
        key = MARKERS[-1] if MARKERS else "other"
        self.by[key] = self.by.get(key, 0) + 1
        self.ops[str(func)] = self.ops.get(str(func), 0) + 1
        return out


def install(model: DormouseModel) -> dict[str, int]:
    """Wrap the five call sites; return a dict of per-site call counts."""
    from dormouse_train.model import block as block_mod
    from dormouse_train.model import fused as fused_mod
    from dormouse_train.model import quant

    calls: dict[str, int] = {}

    def wrap(obj: Any, attr: str, name: str) -> None:
        original = getattr(obj, attr)

        def inner(*args: Any, **kwargs: Any) -> Any:
            calls[name] = calls.get(name, 0) + 1
            with marked(name):
                return original(*args, **kwargs)

        setattr(obj, attr, inner)

    wrap(block_mod.RMSNorm, "forward", "rmsnorm")
    wrap(quant, "ternary_codes", "recode")
    wrap(fused_mod, "residual_norm", "residual_norm")
    wrap(fused_mod, "glu", "glu")
    wrap(torch.optim.AdamW, "step", "optimizer")
    return calls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seq", type=int, default=64)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    torch.manual_seed(0)
    model = DormouseModel(config.model, grad_checkpoint=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    calls = install(model)
    x = torch.randint(0, config.model.vocab, (1, args.seq))
    y = torch.randint(0, config.model.vocab, (1, args.seq))
    train_step(model, optimizer, x, y, clip=1.0)  #: fill every cache once
    attrib = Attrib()
    with attrib:
        train_step(model, optimizer, x, y, clip=1.0)
    result = {
        "config": str(args.config),
        "seq": args.seq,
        "layers": config.model.layers,
        "loop_passes": config.model.loop_passes,
        "block_apps": config.model.layers * config.model.loop_passes,
        "dispatches": attrib.total,
        "by_site": dict(sorted(attrib.by.items(), key=lambda kv: -kv[1])),
        "calls": dict(sorted(calls.items(), key=lambda kv: -kv[1])),
        "top_ops": dict(sorted(attrib.ops.items(), key=lambda kv: -kv[1])[:18]),
    }
    result["dispatches_per_block"] = round(attrib.by.get("other", 0) / result["block_apps"], 1)
    line = json.dumps(result, indent=1)
    print(line)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(line + "\n")


if __name__ == "__main__":
    main()
