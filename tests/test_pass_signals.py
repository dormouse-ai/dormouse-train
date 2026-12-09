"""The three per-pass signals: exact step-0 parity, a live gradient, eval extension.

A mechanism that changes the model at initialisation is not measuring depth: it is
measuring a different function. Every arm here is zero-initialised, and this test pins
that to bit-identical logits against the no-signal model built from the same seed.
"""

from __future__ import annotations

import pytest
import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model import DormouseModel

SMALL = dict(
    layers=4,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=256,
    vocab=512,
    seq_len=32,
)


def config(mode: str) -> ModelConfig:
    """Three passes over the whole stack, per-pass loss on, one signal arm."""
    return ModelConfig(
        **SMALL,  # type: ignore[arg-type]
        loop_passes=3,
        loop_form="residual",
        loop_loss_weight=0.5,
        loop_pass_signal=mode,
    )


@pytest.mark.parametrize("mode", ["embed", "film", "adapter"])
def test_each_arm_is_bit_identical_to_the_control_at_step_zero(mode: str) -> None:
    """Same seed, same weights, zero signal: the logits must match exactly."""
    torch.manual_seed(0)
    control = DormouseModel(config("off"))
    torch.manual_seed(0)
    arm = DormouseModel(config(mode))
    x = torch.randint(0, SMALL["vocab"], (2, 16))
    control.eval()
    arm.eval()
    with torch.no_grad():
        want = control(x)
        got = arm(x)
    assert torch.equal(got, want), (got - want).abs().max()


def test_the_adapter_does_not_consume_the_global_seed() -> None:
    """A private draw for `down` is what keeps the block weights identical across arms."""
    torch.manual_seed(3)
    control = DormouseModel(config("off")).state_dict()
    torch.manual_seed(3)
    arm = DormouseModel(config("adapter")).state_dict()
    shared = [name for name in control if not name.startswith("pass_signals")]
    assert shared
    for name in shared:
        assert torch.equal(control[name], arm[name]), name


@pytest.mark.parametrize(
    ("mode", "parameter"),
    [
        ("embed", "index"),
        ("film", "gamma"),
        ("film", "beta"),
        ("adapter", "up"),
    ],
)
def test_the_signal_receives_a_gradient(mode: str, parameter: str) -> None:
    """A zero signal that never moves is an inert arm; the first pass must train it."""
    torch.manual_seed(1)
    model = DormouseModel(config(mode))
    x = torch.randint(0, SMALL["vocab"], (2, 16))
    y = torch.randint(0, SMALL["vocab"], (2, 16))
    model.loss(x, y).backward()
    assert model.pass_signals is not None
    value = getattr(model.pass_signals, parameter)
    assert value.grad is not None
    assert torch.isfinite(value.grad).all()
    assert float(value.grad.abs().sum()) > 0.0


def test_extend_repeats_the_last_trained_signal() -> None:
    """A 16-pass curve from an 8-pass run has no trained slots; the last one repeats."""
    model = DormouseModel(config("embed"))
    assert model.pass_signals is not None
    with torch.no_grad():
        model.pass_signals.index[2].fill_(0.5)
    model.pass_signals.extend(5)
    assert model.pass_signals.passes == 5
    assert torch.equal(model.pass_signals.index[3], model.pass_signals.index[2])
    assert torch.equal(model.pass_signals.index[4], model.pass_signals.index[2])


@pytest.mark.parametrize(
    ("mode", "parameter"),
    [("embed", "index"), ("film", "gamma"), ("adapter", "up")],
)
def test_the_signal_reaches_the_named_pass_and_no_earlier_one(
    mode: str, parameter: str
) -> None:
    """Pass 2 reads slot 2: if the index were off by one the wrong pass would move."""
    torch.manual_seed(5)
    model = DormouseModel(config(mode))
    assert model.pass_signals is not None
    x = torch.randint(0, SMALL["vocab"], (2, 16))

    def states() -> list[torch.Tensor]:
        captured: list[torch.Tensor] = []
        with torch.no_grad():
            model._hidden(x, on_pass=lambda _index, h, _extra=None: captured.append(h.clone()))
        return captured

    before = states()
    with torch.no_grad():
        getattr(model.pass_signals, parameter)[2].fill_(0.5)
    after = states()
    assert torch.equal(before[0], after[0]), "an earlier pass moved"
    assert not torch.allclose(before[1], after[1]), "slot 2 did not reach pass 2"
