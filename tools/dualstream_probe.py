"""Timed train_step probes for the dual-stream A/B, with and without recompute."""

from __future__ import annotations

import dataclasses
import os
import sys
import time

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import build_optimizer
from dormouse_train.train.step import train_step


def probe(path: str, steps: int = 5) -> None:
    config = load_config(path)
    ckpt = os.environ.get("DORMOUSE_LOOP_CHECKPOINT", "") != "none"
    config = dataclasses.replace(
        config, train=dataclasses.replace(config.train, grad_checkpoint=ckpt)
    )
    device = torch.device("cuda")
    torch.manual_seed(config.train.seed)
    model = DormouseModel(config.model, grad_checkpoint=ckpt).to(device)
    optimizer = build_optimizer(model, config, steps)
    tokens = TokenBin(config.data.train, config.data.dtype)
    for step in range(steps):
        x, y = tokens.batch(step, config.train.batch, config.model.seq_len, config.train.seed)
        began = time.perf_counter()
        train_step(model, optimizer, x.to(device), y.to(device), clip=1.0)
        torch.cuda.synchronize()
        if step:
            elapsed = time.perf_counter() - began
            token_rate = config.train.batch * config.model.seq_len / elapsed
            print(
                f"{path.split('/')[-1]:22s} ckpt={ckpt!s:5s} "
                f"step_s={elapsed:.3f} "
                f"tok_s={token_rate:.0f} "
                f"peak_GiB={torch.cuda.max_memory_allocated() / 2**30:.2f}",
                flush=True,
            )
    torch.cuda.reset_peak_memory_stats()
    del model, optimizer
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for config_path in sys.argv[1:]:
        probe(config_path)
