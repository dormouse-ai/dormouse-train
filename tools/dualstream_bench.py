"""Time each arm in a fresh process-sized slot, alternating rounds to share contention.

Building one model at a time keeps the peak inside a card that other jobs share.
The same held-out-free training windows are read every round for both arms.
"""

from __future__ import annotations

import statistics
import sys
import time

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import build_optimizer
from dormouse_train.train.step import train_step

ROUNDS = 3
STEPS = 3
WARMUP = 2


def main(paths: list[str]) -> None:
    times: dict[str, list[float]] = {path: [] for path in paths}
    peaks: dict[str, float] = {}
    for _ in range(ROUNDS):
        for path in paths:
            config = load_config(path)
            batch, seq = config.train.batch, config.model.seq_len
            torch.manual_seed(config.train.seed)
            model = DormouseModel(config.model, grad_checkpoint=True).to("cuda")
            model.set_loop_progress(0.0)
            optimizer = build_optimizer(model, config, WARMUP + STEPS)
            tokens = TokenBin(config.data.train, config.data.dtype)
            torch.cuda.reset_peak_memory_stats()
            for step in range(WARMUP + STEPS):
                x, y = tokens.batch(step, batch, seq, config.train.seed)
                if step == WARMUP:
                    torch.cuda.synchronize()
                began = time.perf_counter()
                train_step(model, optimizer, x.to("cuda"), y.to("cuda"), clip=1.0)
                if step >= WARMUP:
                    torch.cuda.synchronize()
                    times[path].append(time.perf_counter() - began)
            peaks[path] = max(peaks.get(path, 0.0), torch.cuda.max_memory_allocated() / 2**30)
            del model, optimizer
            torch.cuda.empty_cache()
    for path in paths:
        median = statistics.median(times[path])
        config = load_config(path)
        token_rate = config.train.batch * config.model.seq_len / median
        print(
            f"{path.split('/')[-1]:24s} tok_s={token_rate:8.0f} "
            f"step_s={median:6.3f} peak_GiB={peaks[path]:5.2f} "
            f"rounds={[round(t, 3) for t in times[path]]}",
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
