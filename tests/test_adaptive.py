"""Loop arms and shared-kernel checks that stayed in the engine after the sandbox move.

The routed-stack checks (MoD, MoR) now live in sandbox/tests; what remains here is the
loop's own machinery and the block's cached-attention interface.
"""

from __future__ import annotations

import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model import DormouseModel
from dormouse_train.model.block import Block

SMALL = dict(
    layers=4,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=512,
    seq_len=16,
)


def config(**overrides: object) -> ModelConfig:
    """The small stack with one mechanism switched on."""
    return ModelConfig(**{**SMALL, **overrides})  # type: ignore[arg-type]


def test_forward_with_kv_matches_the_dense_block_on_the_same_state() -> None:
    """Same K/V in, same queries in: the cached path must be the dense attention."""
    torch.manual_seed(8)
    model = DormouseModel(config(layers=2))
    model.eval()
    block: Block = model.blocks[0]  # type: ignore[assignment]
    x = torch.randn(2, 16, SMALL["d_model"])
    positions = torch.arange(16).expand(2, 16)
    with torch.no_grad():
        kv = block.project_kv(x)
        cached = block.forward_with_kv(x, kv, positions)
        dense = block(x)
    assert torch.allclose(cached, dense, atol=1e-6), (cached - dense).abs().max()


def test_forward_with_kv_restores_the_original_positions() -> None:
    """A compacted query subset attends as if it sat at its original indices."""
    torch.manual_seed(9)
    model = DormouseModel(config(layers=2))
    model.eval()
    block: Block = model.blocks[0]  # type: ignore[assignment]
    x = torch.randn(2, 16, SMALL["d_model"])
    picked = torch.tensor([0, 2, 5, 9])
    positions = picked.expand(2, -1)
    with torch.no_grad():
        kv = block.project_kv(x)
        cached = block.forward_with_kv(x[:, picked], kv, positions)
        dense = block(x)[:, picked]
    assert torch.allclose(cached, dense, atol=1e-6), (cached - dense).abs().max()
