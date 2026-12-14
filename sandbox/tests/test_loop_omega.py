"""The pure loop's over-relaxation: a learned scalar per extra pass, and it moves."""

from __future__ import annotations

import pytest
import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel

# The loop arm this file measures is frozen in dormouse_sandbox/loops_full.py:
# running it needs the pre-variant model wiring the engine no longer ships.
pytestmark = pytest.mark.skip(reason="loop arm frozen in sandbox/loops_full.py")


def _config(**overrides: object) -> ModelConfig:
    base = dict(
        vocab=64,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        layers=2,
        seq_len=64,
        loop_passes=3,
        loop_no_skip=True,
        loop_form="pure",
        loop_pure_norm=False,
        loop_spectral=0.0,
    )
    base.update(overrides)
    return ModelConfig(**base)


def test_omega_is_one_parameter_per_extra_pass_and_learns() -> None:
    """Three passes have two extra traversals, so two scalars; both must get a gradient."""
    model = DormouseModel(_config(loop_omega=2.0))
    assert model.loop_omega is not None
    assert model.loop_omega.shape == (2,)
    assert torch.allclose(model.loop_omega, torch.full((2,), 2.0))

    x = torch.randint(0, 64, (2, 64))
    model.loss(x, x.clone()).backward()

    assert model.loop_omega.grad is not None
    assert bool(model.loop_omega.grad.abs().sum() > 0.0)


def test_omega_off_builds_no_parameter() -> None:
    """A plain pure loop must keep the old state dict, bit for bit."""
    model = DormouseModel(_config(loop_omega=0.0))
    assert model.loop_omega is None


def test_omega_and_pure_norm_are_refused_together() -> None:
    """Normalising the relaxed state would hide whether the map moved."""
    import dataclasses
    from pathlib import Path

    from dormouse_train.config_load import load_config
    from dormouse_train.config_validate import validate

    config = load_config(
        Path(__file__).resolve().parents[1] / "configs" / "archive" / "baseline.toml"
    )
    refused = dataclasses.replace(
        config,
        model=dataclasses.replace(
            config.model, loop_form="pure", loop_pure_norm=True, loop_omega=2.0
        ),
    )
    with pytest.raises(ValueError, match="loop_pure_norm"):
        validate(refused)
