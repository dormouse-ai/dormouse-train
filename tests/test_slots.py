"""The slot memory must be a buffer, not a parameter, and a miss must be a no-op."""

from __future__ import annotations

import copy

import torch
from dormouse_core.counters import Counters

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel


def _config(**extra: object) -> ModelConfig:
    values = dict(
        vocab=512,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        layers=2,
        seq_len=32,
        slot_bits=8,
        slot_dim=64,
        slot_key_dim=16,
    )
    values.update(extra)
    return ModelConfig(**values)  # type: ignore[arg-type]


def test_empty_slots_are_the_model_without_slots() -> None:
    """The zero read map must leave every logit bit-identical at init."""
    off = _config(slot_bits=0)
    on = _config()
    torch.manual_seed(0)
    plain = DormouseModel(off)
    torch.manual_seed(0)
    slotted = DormouseModel(on)
    x = torch.randint(0, 512, (2, 32))
    with torch.no_grad():
        assert torch.equal(plain(x), slotted(x))


def test_write_touches_no_parameter_and_no_optimizer() -> None:
    """The write path is a buffer assignment; a changed parameter would be training."""
    torch.manual_seed(1)
    model = DormouseModel(_config())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    before_opt = copy.deepcopy(optimizer.state_dict())
    counters = Counters()
    x = torch.randint(0, 512, (2, 32))
    report = model.slots.write(x, model.embed, counters=counters)  # type: ignore[union-attr]
    assert report.written > 0
    assert counters.counts["slot_written"] == report.written
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name]), name
    assert optimizer.state_dict() == before_opt
    assert all(parameter.grad is None for parameter in model.parameters())


def test_read_fires_and_hits_after_a_write() -> None:
    """A written context must be found by the same query and counted."""
    torch.manual_seed(2)
    model = DormouseModel(_config())
    x = torch.randint(0, 512, (2, 32))
    model.slots.write(x, model.embed)  # type: ignore[union-attr]
    counters = Counters()
    with torch.no_grad():
        model(x, counters=counters)
    assert counters.counts["slot_read"] == 2 * 32
    assert counters.counts["slot_hit"] > 0


def test_storage_is_ternary() -> None:
    """Every stored code is in {-1, 0, +1}; the scale carries the magnitude."""
    torch.manual_seed(3)
    model = DormouseModel(_config())
    x = torch.randint(0, 512, (2, 32))
    model.slots.write(x, model.embed)  # type: ignore[union-attr]
    used = model.slots.keys != 0  # type: ignore[union-attr]
    codes = model.slots.codes[used]  # type: ignore[union-attr]
    assert codes.numel() > 0
    assert set(torch.unique(codes).tolist()) <= {-1, 0, 1}
