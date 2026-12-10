"""Where the ternary step's time goes: kernels, launches, and the dequant share.

The ternary forward rebuilds a full matrix from its shadow on every call, so the question
is whether that rebuild or the surrounding launch overhead owns the step. This runs a few
steps under `torch.profiler` and prints the top kernels by self time and the top
allocation sites, which is enough to tell the two apart.

    python tools/profile_step.py --config configs/archive/train_100m_tsct.toml --steps 6
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.step import train_step


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = load_config(args.config)
    torch.manual_seed(0)
    model = DormouseModel(
        config.model, grad_checkpoint=bool(getattr(config.train, "grad_checkpoint", True))
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    seq, batch = config.model.seq_len, 1
    x = torch.randint(0, config.model.vocab, (batch, seq), device=args.device)
    y = torch.randint(0, config.model.vocab, (batch, seq), device=args.device)

    for _ in range(2):
        train_step(model, optimizer, x, y, clip=1.0)

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU],
        record_shapes=False,
    ) as prof:
        for _ in range(args.steps):
            train_step(model, optimizer, x, y, clip=1.0)
        torch.cuda.synchronize()

    table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=18)
    print(table)
    print("\n--- by CPU time (launch overhead lives here) ---")
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=12))


if __name__ == "__main__":
    main()
