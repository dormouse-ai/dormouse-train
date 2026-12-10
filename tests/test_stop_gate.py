"""The stop gate must be exactly the identity when its vector is zero.

That is the whole contract: the gate is additive information on top of the tied row, and
at `w = 0` the stop logit must be recovered bit-for-bit (`sigma(z+c)/sigma(c)`, not
`sigma(z+c)`, which starts at 0.5 and silently rescales the mechanism).
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from tools.stop_mechanism import StopGate, gated_token_loss


def test_gate_is_exactly_one_when_w_is_zero() -> None:
    gate = StopGate(8)
    hb = torch.randn(5, 8, generator=torch.Generator().manual_seed(0))
    assert torch.equal(gate.w, torch.zeros(8))
    for c in (0.0, 2.5, -3.0):
        with torch.no_grad():
            gate.c.fill_(c)
        out = gate(hb)
        assert torch.equal(out, torch.ones_like(out)), f"c={c}: {out}"


def test_the_zero_gate_is_exactly_the_ungated_loss() -> None:
    logits = torch.randn(3, 8)
    targets = torch.tensor([1, 5, 3])
    got = gated_token_loss(logits, torch.ones(3), targets, end=5)
    want = F.cross_entropy(logits, targets, reduction="none")
    assert torch.equal(got, want)


def test_only_the_stop_column_is_multiplied() -> None:
    logits = torch.randn(2, 6, dtype=torch.float64)
    gates = torch.tensor([0.25, 0.9], dtype=torch.float64)
    targets = torch.tensor([5, 3])
    got = gated_token_loss(logits, gates, targets, end=5)
    changed = logits.clone()
    changed[:, 5] = logits[:, 5] * gates
    want = F.cross_entropy(changed, targets, reduction="none")
    assert torch.allclose(got, want)


def test_a_nonzero_w_moves_the_gate_and_carries_a_gradient() -> None:
    gate = StopGate(4)
    hb = torch.randn(3, 4, generator=torch.Generator().manual_seed(1))
    assert torch.equal(gate(hb), torch.ones(3))
    (gate(hb) * torch.tensor([1.0, 2.0, 3.0])).sum().backward()
    assert gate.w.grad is not None
    assert torch.count_nonzero(gate.w.grad) > 0
