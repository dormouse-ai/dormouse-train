"""The weight average and the per-parameter cap on the torch loop."""

from __future__ import annotations

import torch


def test_a_non_float_buffer_does_not_break_the_average() -> None:
    """An int64 cursor in the state must be copied, not looked up among the floats."""
    from dormouse_train.train.ema import WeightAverage

    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    model.register_buffer("written", torch.zeros(3, dtype=torch.int64))
    average = WeightAverage(model, decay=0.9, start=0.0)
    assert average.update(model, progress=1.0) is True
    model.written.fill_(7)
    assert average.update(model, progress=1.0) is True
    assert torch.equal(average.average["written"], torch.full((3,), 7, dtype=torch.int64))
