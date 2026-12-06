"""Decode throughput, one process, both weight reads, several batch sizes.

Packed codes are a one-row lever: at `m > 1` a module keeps the dense cached read, so the
batched rows here are the shipped GEMM path and only the batch-1 rows differ between the
two arms. Interleaving the arms in one process is what makes the comparison honest on a
shared card whose clock moves between runs.

    PYTHONPATH=src:../core/src:../dormouse-kernels/src ../app/.venv-cuda/bin/python \
        tools/decode_ab.py
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.model import packed
from dormouse_train.model.decode import DecodeSession
from dormouse_train.model.model import DormouseModel

TOKENS = 64


def timed(session: DecodeSession, tokens: int) -> float:
    """Milliseconds per step, best of repeats, read off CUDA events."""
    for _ in range(3):
        session.step()
    torch.cuda.synchronize()
    best = float("inf")
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        start.record()
        for _ in range(tokens):
            session.step()
        end.record()
        torch.cuda.synchronize()
        best = min(best, start.elapsed_time(end) / tokens)
    return best


def run(model: DormouseModel, batch: int, tokens: int, label: str) -> float:
    gen = torch.Generator(device="cuda").manual_seed(0)
    ids = torch.randint(0, model.config.vocab, (batch, 1024), device="cuda", generator=gen)
    session = DecodeSession(model, batch=batch)
    session.capture()
    session.prefill(ids)
    ms = timed(session, tokens)
    print(
        f"{label:7s} batch {batch:2d}: {ms:7.3f} ms/step  per-seq {1000 / ms:7.1f} tok/s  "
        f"aggregate {batch * 1000 / ms:8.1f} tok/s"
    )
    return ms


def main() -> None:
    config = replace(load_config(Path("configs/chat_v3.toml")).model, loop_agree_stop=1.0)
    model = DormouseModel(config).to("cuda")
    model.load_state_dict(
        torch.load("runs/chat_v3/ckpt.pt", map_location="cuda", weights_only=False)["model"]
    )
    model.eval()
    for _ in range(2):
        packed.set_packed(True)
        run(model, 1, TOKENS, "packed")
        packed.set_packed(False)
        run(model, 1, TOKENS, "dense")
    packed.set_packed(True)
    for batch in (4, 16):
        run(model, batch, 32, "packed")


if __name__ == "__main__":
    main()
