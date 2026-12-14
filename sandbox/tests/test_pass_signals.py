"""The three per-pass signals: exact step-0 parity, a live gradient, eval extension.

A mechanism that changes the model at initialisation is not measuring depth: it is
measuring a different function. Every arm here is zero-initialised, so each must be
the exact identity at step 0.
"""

from __future__ import annotations

import pytest
import torch
from dormouse_sandbox.passsignals import PassSignals

D_MODEL = 64
PASSES = 3


def signal(mode: str) -> PassSignals:
    return PassSignals(D_MODEL, PASSES, mode)


@pytest.mark.parametrize("mode", ["embed", "film", "adapter"])
def test_each_arm_is_the_exact_identity_at_step_zero(mode: str) -> None:
    """Zero-initialised signal: apply and read must return the state bit for bit."""
    torch.manual_seed(0)
    arm = signal(mode)
    hidden = torch.randn(2, 16, D_MODEL)
    for pass_index in range(PASSES):
        indexed = arm.add_index(hidden, pass_index)
        assert torch.equal(indexed, hidden), (indexed - hidden).abs().max()
        read = arm.after(hidden, pass_index)
        assert torch.equal(read, hidden), (read - hidden).abs().max()


def test_the_adapter_does_not_consume_the_global_seed() -> None:
    """A private draw for `down` is what keeps the block weights identical across arms."""
    torch.manual_seed(3)
    want = torch.randn(8)
    torch.manual_seed(3)
    signal("adapter")
    got = torch.randn(8)
    assert torch.equal(got, want)


@pytest.mark.parametrize(
    ("mode", "parameter"),
    [("embed", "index"), ("film", "gamma"), ("adapter", "up")],
)
def test_the_signal_receives_a_gradient(mode: str, parameter: str) -> None:
    """A zero signal that never moves is an inert arm; the first call must train it."""
    torch.manual_seed(1)
    arm = signal(mode)
    hidden = torch.randn(2, 16, D_MODEL)
    out = arm.add_index(hidden, 0) + arm.after(hidden, 0)
    out.square().sum().backward()
    value = getattr(arm, parameter)
    assert value.grad is not None
    assert torch.isfinite(value.grad).all()
    assert float(value.grad.abs().sum()) > 0.0


def test_extend_repeats_the_last_trained_signal() -> None:
    """A 16-pass curve from an 8-pass run has no trained slots; the last one repeats."""
    arm = signal("embed")
    with torch.no_grad():
        arm.index[2].fill_(0.5)
    arm.extend(5)
    assert arm.passes == 5
    assert torch.equal(arm.index[3], arm.index[2])
    assert torch.equal(arm.index[4], arm.index[2])


@pytest.mark.parametrize(("mode", "parameter"), [("embed", "index"), ("film", "gamma")])
def test_the_signal_reaches_the_named_pass_and_no_earlier_one(mode: str, parameter: str) -> None:
    """Pass 2 reads slot 2: if the index were off by one the wrong pass would move."""
    arm = signal(mode)
    hidden = torch.randn(2, 16, D_MODEL)
    read = arm.add_index if mode == "embed" else arm.after
    with torch.no_grad():
        before0, before2 = read(hidden, 0), read(hidden, 2)
        getattr(arm, parameter)[2].fill_(0.5)
        after0, after2 = read(hidden, 0), read(hidden, 2)
    assert torch.equal(before0, after0), "an earlier pass moved"
    assert not torch.allclose(before2, after2), "slot 2 did not reach pass 2"
