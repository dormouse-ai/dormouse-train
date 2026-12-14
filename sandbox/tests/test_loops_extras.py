"""Loop arms beyond the plain pass: pass attention, dual streams, distillation."""

from __future__ import annotations

import torch
from dormouse_sandbox.loops_extras import PassAttention, StreamExchange


def test_pass_attention_is_the_identity_at_init() -> None:
    """Zero read map: the arm must add exactly nothing, or it is a different function."""
    torch.manual_seed(0)
    layer = PassAttention(16)
    hidden = torch.randn(2, 5, 16)
    history = [torch.randn_like(hidden), torch.randn_like(hidden)]
    assert torch.equal(layer(hidden, history), torch.zeros_like(hidden))


def test_pass_attention_reads_the_history_once_live() -> None:
    torch.manual_seed(0)
    layer = PassAttention(16)
    with torch.no_grad():
        layer.out.weight.normal_()
    hidden = torch.randn(2, 5, 16)
    history = [torch.randn_like(hidden)]
    assert not torch.allclose(layer(hidden, history), torch.zeros(2, 5, 16))


def test_stream_exchange_is_the_identity_and_the_mean_at_init() -> None:
    """Zero output gate: the exchange adds nothing and the combine is the stream mean."""
    torch.manual_seed(0)
    mix = StreamExchange(16, 2)
    streams = torch.randn(2, 3, 4, 16)
    assert torch.equal(mix(streams), streams)
    assert torch.allclose(mix.combine(streams), streams.mean(dim=0))


def test_the_exchange_breaks_the_symmetry_between_streams() -> None:
    """The offset is what makes two identical streams stop being one function twice."""
    torch.manual_seed(0)
    mix = StreamExchange(16, 2)
    with torch.no_grad():
        mix.out.weight.normal_()
