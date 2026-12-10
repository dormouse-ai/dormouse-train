"""The base-forgetting gate trips on the losses it was built from.

Measured on the 138M base: fine-tuning moved held-out loss 2.385 -> 3.569 (a 1.5x jump)
and 3.569 -> 22.547. Each rise above the 2% band, each 1.5x jump and each 1% move of the
tied table's norm must stop the run and leave the number in a real journal.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from dormouse_core.errors import LoudError
from dormouse_core.journal import Journal

from dormouse_train.train.gate import BaseGate


class _Table(torch.nn.Module):
    """The one name `table_norm` reads: `embed.a` is the tied table's norm."""

    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        self.embed = torch.nn.Module()
        self.embed.a = torch.nn.Parameter(torch.ones(4, 2) * scale)


class _ScriptedGate(BaseGate):
    """A gate whose measurement is a fixed sequence instead of the held-out split."""

    def __init__(self, *args: object, losses: list[float], **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._losses = list(losses)

    def measure(self) -> float:
        return self._losses.pop(0)


def _gate(
    tmp_path: Path, losses: list[float], model: _Table | None = None
) -> tuple[_ScriptedGate, Journal]:
    journal = Journal.open(tmp_path / "run.jsonl")
    gate = _ScriptedGate(
        model if model is not None else _Table(),
        None,
        batches=1,
        batch=1,
        seq_len=8,
        seed=0,
        losses=losses,
    )
    return gate, journal


@pytest.mark.parametrize(("base", "next_loss"), [(2.385, 3.569), (3.569, 22.547)])
def test_a_rise_above_the_two_percent_band_trips(
    tmp_path: Path, base: float, next_loss: float
) -> None:
    gate, journal = _gate(tmp_path, [base, next_loss])
    gate.start(journal, step=0)
    with pytest.raises(LoudError, match="above"):
        gate.check(25, journal)
    assert journal.last("gate_base")["loss"] == round(base, 6)
    assert journal.last("gate")["ok"] is False


def test_a_single_measurement_jump_trips(tmp_path: Path) -> None:
    #: 2.0 -> 1.0 is inside the band; 1.0 -> 2.0 is a 2x jump but still under 2.04.
    gate, journal = _gate(tmp_path, [2.0, 1.0, 2.0])
    gate.start(journal, step=0)
    gate.check(25, journal)
    with pytest.raises(LoudError, match="jumped"):
        gate.check(50, journal)


def test_a_table_norm_move_trips(tmp_path: Path) -> None:
    model = _Table()
    gate, journal = _gate(tmp_path, [2.0, 2.0], model)
    gate.start(journal, step=0)
    model.embed.a.data.mul_(1.02)
    with pytest.raises(LoudError, match="norm moved"):
        gate.check(25, journal)
    assert journal.last("gate")["table_change"] > 0.01
