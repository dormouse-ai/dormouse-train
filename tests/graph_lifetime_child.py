"""Child process for test_graph_lifetime: two captures, then replay g1,g2,g1 x20.

Run standalone (``python tests/graph_lifetime_child.py``) or by the test. Exits 0
only if every replay survives; a stale graph pointer kills the process instead.
"""

from __future__ import annotations

import dataclasses

import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import ADAMW_BETAS
from dormouse_train.train.graph import GraphStep

#: Replays of the two graphs, in the order that crashed before the buffer pin.
CYCLES = 20
#: Further replays of one graph on fresh batches, the trainer's steady state.
SOAK = 200


def _random_batch(
    generator: torch.Generator, config: ModelConfig, device: torch.device
) -> torch.Tensor:
    return torch.randint(
        0, config.vocab, (BATCH, config.seq_len), generator=generator, device=device
    )


BATCH = 2
LR = 1e-3


def main() -> int:
    if not torch.cuda.is_available():
        print("SKIP no CUDA")
        return 0
    torch.set_num_threads(2)
    torch.manual_seed(7)
    #: The smallest stack that reproduced: one KDA block (it rebinds the alpha
    #: flags inside the captured forward), one GQA block, checkpointed.
    config = dataclasses.replace(
        ModelConfig(
            layers=2,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            d_ffn=256,
            vocab=512,
            seq_len=16,
        ),
        attn_pattern=("kda", "gqa"),
        c_lat=32,
        kda_chunk=16,
        loop_passes=1,
    )
    device = torch.device("cuda")
    model = DormouseModel(config, grad_checkpoint=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=torch.tensor(LR, device=device),
        betas=ADAMW_BETAS,
        weight_decay=0.1,
        capturable=True,
    )
    x = torch.randint(0, config.vocab, (BATCH, config.seq_len), device=device)
    y = (x + 1) % config.vocab

    g1 = GraphStep(model, optimizer, batch=BATCH, seq_len=config.seq_len, clip=1.0, device=device)
    #: One replay before the second capture: the trainer replays g1 many times
    #: before any second GraphStep exists, so the pool layout is the real one.
    g1.step(x, y, lr=LR)
    torch.cuda.synchronize()
    g2 = GraphStep(model, optimizer, batch=BATCH, seq_len=config.seq_len, clip=1.0, device=device)
    for _ in range(CYCLES):
        g1.step(x, y, lr=LR)
        g2.step(x, y, lr=LR)
        g1.step(x, y, lr=LR)
        torch.cuda.synchronize()
    #: The production shape of a GraphStep: a long replay stream on moving batches.
    generator = torch.Generator(device=device).manual_seed(3)
    for _ in range(SOAK):
        g1.step(
            _random_batch(generator, config, device),
            _random_batch(generator, config, device),
            lr=LR,
        )
    torch.cuda.synchronize()
    print("SURVIVED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
