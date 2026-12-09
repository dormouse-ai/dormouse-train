"""Fixed-capacity MoE dispatch computes the eager gather's function.

A captured CUDA graph cannot hold `nonzero`'s data-dependent shape: the replay would
read the routing indices the capture saw. The capacity path sorts the assignments and
reads a fixed number of rows per expert, so every launch has the same shape. This test
pins the two paths to the same loss and gradients on one batch, and pins the drop
accounting to zero at the default slack.
"""

from __future__ import annotations

import dataclasses

import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel

CONFIG = ModelConfig(
    layers=2,
    d_model=64,
    n_heads=2,
    n_kv_heads=1,
    head_dim=32,
    d_ffn=128,
    vocab=256,
    seq_len=32,
    attn_pattern=(),
    embed_rank=16,
    weight_qat="none",
    lowbit_mode="off",
    activation_store="bf16",
    loop_passes=1,
    moe_experts=4,
    moe_topk=1,
    moe_shared=1,
)


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randint(
        0, CONFIG.vocab, (2, CONFIG.seq_len), generator=torch.Generator().manual_seed(3)
    )
    return x, (x + 1) % CONFIG.vocab


def _step(config: ModelConfig) -> tuple[float, dict[str, torch.Tensor], int]:
    torch.manual_seed(11)
    model = DormouseModel(config)
    x, y = _batch()
    loss = model.loss(x, y)
    loss.backward()
    grads = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    dropped = sum(int(block.mlp.dropped) for block in model.blocks)
    return float(loss.detach()), grads, dropped


def test_capacity_dispatch_matches_the_eager_gather() -> None:
    """One batch, same weights: loss and every gradient agree."""
    eager_loss, eager_grads, _ = _step(CONFIG)
    capacity = dataclasses.replace(CONFIG, moe_dispatch="capacity", moe_capacity=256)
    capacity_loss, capacity_grads, dropped = _step(capacity)

    assert dropped == 0, "the parity batch overflowed the fixed capacity"
    assert abs(eager_loss - capacity_loss) < 1e-4, (
        f"capacity loss {capacity_loss:.7f} against eager {eager_loss:.7f}"
    )
    assert set(eager_grads) == set(capacity_grads)
    worst = max(
        float((value - capacity_grads[name]).abs().max()) for name, value in eager_grads.items()
    )
    assert worst < 1e-5, f"a gradient diverged by {worst:.2e}"


def test_capacity_dispatch_counts_what_it_drops() -> None:
    """A capacity of one slot per expert proves the overflow is counted, not hidden."""
    tight = dataclasses.replace(CONFIG, moe_dispatch="capacity", moe_capacity=1)
    _, _, dropped = _step(tight)
    #: Two rows of 32 tokens over four experts: at least 60 assignments do not fit.
    assert dropped >= 60


def test_top_two_capacity_matches_the_eager_gather() -> None:
    """The second expert of a top-2 route arrives through its own slot, not a sum."""
    top2 = dataclasses.replace(CONFIG, moe_topk=2)
    eager_loss, eager_grads, _ = _step(top2)
    capacity = dataclasses.replace(top2, moe_dispatch="capacity", moe_capacity=256)
    capacity_loss, capacity_grads, dropped = _step(capacity)

    assert dropped == 0
    assert abs(eager_loss - capacity_loss) < 1e-4
    worst = max(
        float((value - capacity_grads[name]).abs().max()) for name, value in eager_grads.items()
    )
    assert worst < 1e-5
