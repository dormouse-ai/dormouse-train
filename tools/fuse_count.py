"""What a step dispatches: ATen ops per block application, counted by difference.

Kernel launches are the ATen ops that have a device kernel, so the dispatcher's own
count is the launch inventory. It is taken on the CPU because the card is shared: the
numbers are identical for every op except `dormouse_kernels.fused`, which falls back
to its torch chain here (that path is a handful of ops, and it is the one the fusion
is meant to delete).

`--layers 1` and `--layers 2` on the same config differ by exactly one block pass, so
the delta is per block-pass with no attribution guesswork.

    python tools/fuse_count.py --config configs/archive/train_100m_tsct.toml --layers 1
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.step import train_step


def op_counts(model: DormouseModel, vocab: int, seq: int) -> dict[str, int]:
    """Return {aten op: count} for one forward+backward+step, on the CPU."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, vocab, (1, seq))
    y = torch.randint(0, vocab, (1, seq))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        train_step(model, optimizer, x, y, clip=1.0)
    counts: dict[str, int] = {}
    for evt in prof.key_averages():
        if evt.key in ("cudaDeviceSynchronize",):
            continue
        counts[evt.key] = counts.get(evt.key, 0) + int(evt.count)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seq", type=int, default=64)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    base = load_config(args.config)
    pattern = len(base.model.attn_pattern)
    lo, hi = pattern, 2 * pattern
    result: dict[str, object] = {
        "config": str(args.config),
        "seq": args.seq,
        "layers": {},
    }
    runs: dict[int, dict[str, int]] = {}
    for layers in (lo, hi):
        model = dataclasses.replace(base.model, layers=layers, loop_passes=1)
        torch.manual_seed(0)
        net = DormouseModel(model, grad_checkpoint=False)
        runs[layers] = op_counts(net, model.vocab, args.seq)
        result["layers"][layers] = {
            "total": sum(runs[layers].values()),
            "ops": dict(sorted(runs[layers].items(), key=lambda kv: -kv[1])),
        }
        del net
    delta = {}
    for op in set(runs[lo]) | set(runs[hi]):
        d = (runs[hi].get(op, 0) - runs[lo].get(op, 0)) // pattern
        if d:
            delta[op] = d
    result["per_block_pass"] = {
        "total": sum(delta.values()),
        "ops": dict(sorted(delta.items(), key=lambda kv: -kv[1])),
    }
    line = json.dumps(result, indent=1)
    print(line)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(line + "\n")


if __name__ == "__main__":
    main()
