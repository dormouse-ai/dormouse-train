"""The Γ window is an arithmetic tile, not part of the model: any divisor is one function.

The shipped config sets `kda_gamma = 64` so the eager core runs one carry per 64
tokens instead of two 32-token carries. That is only safe if the chunked recurrence
is tile-invariant, forward and backward, which this file pins in float64 against
the default tile.
"""

from __future__ import annotations

import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.model import KDA

HEADS, KV_HEADS, HEAD_DIM = 4, 2, 8
D_MODEL = 32


def layer(gamma: int) -> KDA:
    return KDA(
        D_MODEL,
        HEADS,
        HEAD_DIM,
        n_kv_heads=KV_HEADS,
        c_lat=8,
        chunk=16,
        gamma=gamma,
        device=torch.device("cpu"),
    ).double()


def test_a_larger_gamma_is_the_same_map() -> None:
    """One 16-token tile equals two 8-token tiles, output and input gradient."""
    torch.manual_seed(0)
    wide = layer(0)
    narrow = layer(8)
    narrow.load_state_dict(wide.state_dict())
    x = torch.randn(2, 16, D_MODEL, dtype=torch.float64, requires_grad=True)
    other = x.detach().clone().requires_grad_(True)
    wide(x).sum().backward()
    narrow(other).sum().backward()
    assert torch.allclose(wide(x.detach()), narrow(other.detach()), atol=1e-10, rtol=1e-10)
    assert x.grad is not None and other.grad is not None
    assert torch.allclose(x.grad, other.grad, atol=1e-10, rtol=1e-10)


def test_a_gamma_that_does_not_tile_the_chunk_is_refused() -> None:
    with pytest.raises(LoudError):
        layer(6)
