"""Capture and replay of the armed fp4 dx/dw backward on large low-bit modules.

`test_graph.py` captures a miniature model whose weights sit below the 1.5M-element
fp4-backward threshold, so its backward stays dense. This pins the `dx` and `both`
arms on a large low-bit module under `GraphStep`: capture once, replay several
different batches, and require finite results and fp4 backward counters.
"""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch
from dormouse_core.counters import Counters

from dormouse_train.config import ModelConfig
from dormouse_train.model import lowbit_mm
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import ADAMW_BETAS
from dormouse_train.train.graph import GraphStep

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graph capture needs CUDA"
)

DEVICE = torch.device("cuda")
BATCH = 1
LR = 1e-3

#: MLP projections are 4096 x 512 = 2,097,152 elements, above the 1.5M threshold.
CONFIG = ModelConfig(
    layers=1,
    d_model=512,
    n_heads=8,
    n_kv_heads=2,
    head_dim=64,
    d_ffn=4096,
    vocab=256,
    seq_len=64,
    attn_pattern=("gqa",),
    weight_qat="ternary_native",
    lowbit_mode="fp4",
    lowbit_backward="both",
    activation_store="bf16",
    loop_passes=1,
)


def _batch(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, CONFIG.vocab, (BATCH, CONFIG.seq_len), generator=generator)
    return ids.to(DEVICE), ((ids + 1) % CONFIG.vocab).to(DEVICE)


@needs_cuda
@pytest.mark.gpu
@pytest.mark.parametrize("backward", ["dx", "both"])
def test_captured_step_replays_armed_fp4_backward_on_large_modules(
    monkeypatch: pytest.MonkeyPatch, backward: str
) -> None:
    previous_min = lowbit_mm._BWD_MIN_ELEMS
    previous_mode, previous_backward = lowbit_mm.mode(), lowbit_mm.backward_mode()
    monkeypatch.setenv("DORMOUSE_FP4_MIN_BWD", "1500000")
    try:
        config = dataclasses.replace(CONFIG, lowbit_backward=backward)
        torch.manual_seed(11)
        model = DormouseModel(config).to(DEVICE).to(torch.bfloat16)
        gate = model.blocks[0].mlp.gate
        assert gate.weight.numel() >= 1_500_000
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=torch.tensor(LR, device=DEVICE),
            betas=ADAMW_BETAS,
            weight_decay=0.1,
            capturable=True,
        )
        counters = Counters()
        graph = GraphStep(
            model,
            optimizer,
            batch=BATCH,
            seq_len=config.seq_len,
            clip=1.0,
            device=DEVICE,
            counters=counters,
        )
        assert graph.lowbit_per_replay.get("bwd_dx_fp4", 0) > 0
        if backward == "both":
            assert graph.lowbit_per_replay.get("bwd_dw_fp4", 0) > 0
        else:
            assert graph.lowbit_per_replay.get("bwd_dw_fp4", 0) == 0
        for seed in (31, 32, 33):
            result = graph.step(*_batch(seed), lr=LR)
            assert math.isfinite(float(result.loss))
            assert math.isfinite(float(result.grad_norm))
        snapshot = counters.snapshot()
        assert snapshot.get("graph_replay", 0) == 3
        assert snapshot.get("lowbit_bwd_dx_fp4", 0) > 0
        if backward == "both":
            assert snapshot.get("lowbit_bwd_dw_fp4", 0) > 0
        else:
            assert snapshot.get("lowbit_bwd_dw_fp4", 0) == 0
        for name, param in model.named_parameters():
            assert torch.isfinite(param).all(), name
    finally:
        lowbit_mm.set_min_bwd_elems(previous_min)
        lowbit_mm.set_mode(previous_mode)
        lowbit_mm.set_backward(previous_backward)
        lowbit_mm.set_stats(False)
