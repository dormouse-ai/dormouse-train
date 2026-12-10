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


def test_a_written_slot_moves_the_output_when_the_read_map_is_live() -> None:
    """A read that fires is not an effect: the stored value must reach the logits.

    `out.weight` starts at zero, so every existing slot test would pass if the read
    were deleted. This arms the read map and compares an empty table with a written one.
    """
    torch.manual_seed(5)
    model = DormouseModel(_config())
    model.eval()
    slots = model.slots
    assert slots is not None
    with torch.no_grad():
        slots.out.weight.copy_(torch.eye(slots.d_slot, slots.d_model))
    x = torch.randint(2, 512, (2, 32))
    with torch.no_grad():
        before = model(x).clone()
    slots.write(x, model.embed)
    with torch.no_grad():
        after = model(x)
    assert not torch.allclose(before, after), "the written slot never reached the output"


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


def test_two_level_key_names_the_exact_row() -> None:
    """Entity 0 / attribute 0 is a real key, and only the marker reads it."""
    torch.manual_seed(4)
    model = DormouseModel(
        _config(
            slot_scheme="two_level",
            slot_n_attr=4,
            slot_attr_base=32,
            slot_marker=511,
        )
    )
    slots = model.slots
    assert slots is not None
    entity = torch.tensor([0, 10])
    attribute = torch.tensor([0, 3])
    values = model.embed(torch.tensor([100, 200])).detach()
    report = slots.write_keys(entity, attribute, values, token_ids=torch.tensor([100, 200]))
    assert report.unique == 2
    x = torch.tensor([[0, 32, 511, 7], [10, 35, 511, 8]])
    value, hit, token = slots.lookup(x, model.embed)
    #: The header names the row for the whole document; only `read` gates on the
    #: marker. Every position resolves to the same fact.
    assert hit.all()
    assert token[:, 2].tolist() == [100, 200]
    index = 10 * 4 + 3
    assert torch.equal(value[1, 2], slots.codes[index].float() * slots.scales[index].float())
    assert torch.equal(value[0, 2], slots.codes[0].float() * slots.scales[0].float())
    #: A different attribute of the same entity is a different row; the same key
    #: overwrites instead of probing.
    assert not torch.equal(slots.keys[0], slots.keys[10 * 4 + 3])
    slots.write_keys(entity[:1], attribute[:1], values[:1], token_ids=torch.tensor([101]))
    assert slots.tokens[0] == 101
    counters = Counters()
    model.eval()
    with torch.no_grad():
        model(x, counters=counters)
    assert counters.counts["slot_read"] == 2
    assert counters.counts["slot_hit"] == 2
