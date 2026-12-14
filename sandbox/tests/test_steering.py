"""Activation steering: calibration direction, hook, counter, detach, and guards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from dormouse_sandbox.steering import HallucinationSteering

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel

MODEL = ModelConfig(
    layers=2,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=256,
    seq_len=16,
)


def calibration() -> tuple[torch.Tensor, torch.Tensor]:
    """Two labelled tables whose mean difference is the x axis."""
    honest = torch.tensor([[1.0] + [0.0] * 31, [3.0] + [0.0] * 31])
    hallucinated = torch.zeros(2, 32)
    return honest, hallucinated


def model_and_input() -> tuple[DormouseModel, torch.Tensor]:
    """A seeded tiny model and one token batch."""
    torch.manual_seed(3)
    model = DormouseModel(MODEL)
    x = torch.randint(0, MODEL.vocab, (2, MODEL.seq_len))
    return model, x


def test_the_direction_is_the_normalised_mean_difference() -> None:
    honest, hallucinated = calibration()
    steering = HallucinationSteering.from_calibration(honest, hallucinated)
    want = torch.zeros(32)
    want[0] = 1.0
    assert torch.allclose(steering.direction, want)
    assert float(steering.direction.norm()) == pytest.approx(1.0)
    assert steering.strength == 1.0


def test_the_strength_is_carried_through_calibration() -> None:
    honest, hallucinated = calibration()
    steering = HallucinationSteering.from_calibration(honest, hallucinated, strength=0.25)
    assert steering.strength == 0.25


def test_the_honest_side_can_be_the_negative_direction() -> None:
    honest = torch.zeros(2, 32)
    hallucinated = torch.tensor([[0.0, 2.0] + [0.0] * 30, [0.0, 4.0] + [0.0] * 30])
    steering = HallucinationSteering.from_calibration(honest, hallucinated)
    assert steering.direction[1] < 0.0


def test_calibration_shapes_must_match() -> None:
    with pytest.raises(LoudError, match="do not match"):
        HallucinationSteering.from_calibration(torch.zeros(2, 32), torch.zeros(3, 32))
    with pytest.raises(LoudError, match="do not match"):
        HallucinationSteering.from_calibration(torch.zeros(32), torch.zeros(32))


def test_calibration_needs_at_least_one_item() -> None:
    with pytest.raises(LoudError, match="zero items"):
        HallucinationSteering.from_calibration(torch.zeros(0, 32), torch.zeros(0, 32))


def test_identical_calibration_means_have_no_direction() -> None:
    with pytest.raises(LoudError, match="no direction"):
        HallucinationSteering.from_calibration(torch.ones(2, 32), torch.ones(2, 32))


def test_a_non_finite_direction_is_refused() -> None:
    bad = torch.zeros(32)
    bad[0] = float("nan")
    with pytest.raises(LoudError, match="non-finite"):
        HallucinationSteering(bad)


def test_a_direction_must_be_a_vector() -> None:
    with pytest.raises(LoudError, match="not a vector"):
        HallucinationSteering(torch.zeros(2, 32))
    with pytest.raises(LoudError, match="not a vector"):
        HallucinationSteering(torch.zeros(0))


def test_a_negative_strength_is_refused() -> None:
    with pytest.raises(ValueError, match="strength must be >= 0"):
        HallucinationSteering(torch.ones(32), strength=-0.5)


def test_from_npz_loads_the_two_labelled_tables(tmp_path: Path) -> None:
    honest, hallucinated = calibration()
    path = tmp_path / "calibration.npz"
    np.savez(path, honest=honest.numpy(), hallucinated=hallucinated.numpy())
    steering = HallucinationSteering.from_npz(path, strength=0.5)
    assert steering.direction.shape == (32,)
    assert steering.strength == 0.5


def test_from_npz_refuses_a_missing_file_or_key(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        HallucinationSteering.from_npz(tmp_path / "absent.npz")
    path = tmp_path / "partial.npz"
    np.savez(path, honest=np.zeros((1, 32)))
    with pytest.raises(ValueError, match=r"\['hallucinated'\]"):
        HallucinationSteering.from_npz(path)


def test_the_hook_moves_the_output_and_counts_every_forward() -> None:
    honest, hallucinated = calibration()
    counters = Counters()
    counters.enable("hallucination_steering", counter=HallucinationSteering.COUNTER)
    steering = HallucinationSteering.from_calibration(honest, hallucinated, counters=counters)
    model, x = model_and_input()
    with torch.no_grad():
        before = model(x).clone()
    steering.attach(model)
    with torch.no_grad():
        after = model(x)
    assert not torch.equal(before, after)
    assert counters.counts[HallucinationSteering.COUNTER] == 1
    counters.check()


def test_detach_restores_the_unsteered_output() -> None:
    honest, hallucinated = calibration()
    steering = HallucinationSteering.from_calibration(honest, hallucinated)
    model, x = model_and_input()
    with torch.no_grad():
        before = model(x).clone()
    steering.attach(model)
    steering.detach()
    with torch.no_grad():
        after = model(x)
    assert torch.equal(before, after)
    steering.detach()


def test_a_positive_layer_index_selects_that_block() -> None:
    honest, hallucinated = calibration()
    counters = Counters()
    steering = HallucinationSteering.from_calibration(honest, hallucinated, counters=counters)
    model, x = model_and_input()
    steering.attach(model, layer=0)
    model(x)
    assert counters.counts[HallucinationSteering.COUNTER] == 1


def test_attaching_twice_is_refused() -> None:
    honest, hallucinated = calibration()
    steering = HallucinationSteering.from_calibration(honest, hallucinated)
    model, _ = model_and_input()
    steering.attach(model)
    with pytest.raises(LoudError, match="already attached"):
        steering.attach(model)


def test_a_width_mismatch_is_refused_at_attach() -> None:
    narrow = torch.zeros(2, 16)
    steering = HallucinationSteering.from_calibration(narrow + 1.0, narrow)
    model, _ = model_and_input()
    with pytest.raises(LoudError, match="model d_model is 32"):
        steering.attach(model)


def test_a_layer_outside_the_stack_is_refused() -> None:
    honest, hallucinated = calibration()
    steering = HallucinationSteering.from_calibration(honest, hallucinated)
    model, _ = model_and_input()
    with pytest.raises(LoudError, match="selects no block"):
        steering.attach(model, layer=2)
    with pytest.raises(LoudError, match="selects no block"):
        steering.attach(model, layer=-3)


def test_from_npz_refuses_object_arrays(tmp_path: Path) -> None:
    """Moved from test_security_fixlist: the npz loader must never unpickle."""
    numeric = tmp_path / "ok.npz"
    np.savez(numeric, honest=np.zeros((2, 4)), hallucinated=np.ones((2, 4)))
    steering = HallucinationSteering.from_npz(numeric)
    assert steering.direction.shape == (4,)
    objecty = tmp_path / "obj.npz"
    np.savez(
        objecty,
        honest=np.array([object()], dtype=object),
        hallucinated=np.zeros((1, 4)),
    )
    with pytest.raises(ValueError):
        HallucinationSteering.from_npz(objecty)


def test_the_hook_changes_the_loss() -> None:
    """Moved from test_trainer: the engine no longer wires the hook, the loss must see it."""
    honest, hallucinated = calibration()
    steering = HallucinationSteering.from_calibration(honest, hallucinated, strength=0.5)
    model, x = model_and_input()
    y = (x + 1) % MODEL.vocab
    with torch.no_grad():
        before = float(model.loss(x, y))
    steering.attach(model)
    with torch.no_grad():
        after = float(model.loss(x, y))
    assert after != pytest.approx(before, abs=1e-7)
