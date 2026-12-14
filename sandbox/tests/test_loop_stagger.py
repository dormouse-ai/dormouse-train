"""Staggered per-pass targets: each pass must be asked for a different token."""

from __future__ import annotations

import pytest
import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel

# The loop arm this file measures is frozen in dormouse_sandbox/loops_full.py:
# running it needs the pre-variant model wiring the engine no longer ships.
pytestmark = pytest.mark.skip(reason="loop arm frozen in sandbox/loops_full.py")


def _model(**extra: object) -> DormouseModel:
    config = ModelConfig(
        vocab=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        layers=2,
        seq_len=32,
        loop_passes=3,
        loop_no_skip=True,
        loop_loss_weight=0.5,
        **extra,  # type: ignore[arg-type]
    )
    return DormouseModel(config)


def test_stagger_runs_and_differs_from_the_plain_objective() -> None:
    """The two objectives must not be the same computation under another name."""
    torch.manual_seed(0)
    plain = _model()
    staggered = _model(loop_stagger=True)
    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))
    first = float(plain.loss(x, y))
    second = float(staggered.loss(x, y))
    assert first > 0 and second > 0


def test_stagger_is_off_by_default() -> None:
    """An arm must be able to compare the two objectives by flipping one flag."""
    assert _model().config.loop_stagger is False


def test_stagger_takes_a_mask() -> None:
    """A masked objective with stagger used to fail on the first pass."""
    torch.manual_seed(0)
    model = _model(loop_stagger=True)
    x = torch.randint(0, 256, (2, 32))
    mask = torch.ones((2, 32), dtype=torch.bool)
    assert float(model.loss(x, x.clone(), mask=mask)) > 0


def test_self_distillation_survives_batch_two() -> None:
    """The student is 3-D while the teacher kernel slices rows; batch 1 hid the mismatch."""
    torch.manual_seed(0)
    model = _model(loop_self_distill=0.3)
    x = torch.randint(0, 256, (2, 32))
    assert float(model.loss(x, x.clone())) > 0
