"""The slot memory must be a buffer, not a parameter, and a miss must be a no-op."""

from __future__ import annotations

import copy

import torch
from dormouse_core.counters import Counters
from dormouse_sandbox.slots import SlotMemory
from torch import nn


def _slots(**extra: object) -> SlotMemory:
    values = dict(vocab=512, d_model=64, slot_bits=8, d_slot=64, key_dim=16)
    values.update(extra)
    return SlotMemory(**values)  # type: ignore[arg-type]


def _embed() -> nn.Embedding:
    torch.manual_seed(0)
    return nn.Embedding(512, 64)


def test_empty_slots_are_the_identity() -> None:
    """The zero read map must leave the hidden state bit-identical at init."""
    torch.manual_seed(0)
    slots = _slots()
    hidden = torch.randn(2, 32, 64)
    x = torch.randint(0, 512, (2, 32))
    counters = Counters()
    with torch.no_grad():
        out = slots(hidden, x, _embed(), counters)
    assert torch.equal(out, hidden)
    assert counters.counts["slot_read"] == 2 * 32


def test_write_touches_no_parameter_and_no_optimizer() -> None:
    """The write path is a buffer assignment; a changed parameter would be training."""
    torch.manual_seed(1)
    slots = _slots()
    optimizer = torch.optim.AdamW(slots.parameters(), lr=1e-3)
    before = {name: value.clone() for name, value in slots.state_dict().items()}
    before_opt = copy.deepcopy(optimizer.state_dict())
    counters = Counters()
    x = torch.randint(0, 512, (2, 32))
    report = slots.write(x, _embed(), counters=counters)
    assert report.written > 0
    assert counters.counts["slot_written"] == report.written
    for name, value in slots.state_dict().items():
        assert torch.equal(value, before[name]), name
    assert optimizer.state_dict() == before_opt
    assert all(parameter.grad is None for parameter in slots.parameters())


def test_read_fires_and_hits_after_a_write() -> None:
    """A written context must be found by the same query and counted."""
    torch.manual_seed(2)
    slots = _slots()
    embed = _embed()
    x = torch.randint(0, 512, (2, 32))
    slots.write(x, embed)
    counters = Counters()
    with torch.no_grad():
        slots(torch.randn(2, 32, 64), x, embed, counters)
    assert counters.counts["slot_read"] == 2 * 32
    assert counters.counts["slot_hit"] > 0


def test_a_written_slot_moves_the_output_when_the_read_map_is_live() -> None:
    """A read that fires is not an effect: the stored value must reach the output.

    `out.weight` starts at zero, so every other slot test would pass if the read
    were deleted. This arms the read map and compares an empty table with a written one.
    """
    torch.manual_seed(5)
    slots = _slots()
    embed = _embed()
    with torch.no_grad():
        slots.out.weight.copy_(torch.eye(slots.d_slot, slots.d_model))
    x = torch.randint(2, 512, (2, 32))
    hidden = torch.randn(2, 32, 64)
    with torch.no_grad():
        before = slots(hidden, x, embed).clone()
    slots.write(x, embed)
    with torch.no_grad():
        after = slots(hidden, x, embed)
    assert not torch.allclose(before, after), "the written slot never reached the output"


def test_storage_is_ternary() -> None:
    """Every stored code is in {-1, 0, +1}; the scale carries the magnitude."""
    torch.manual_seed(3)
    slots = _slots()
    x = torch.randint(0, 512, (2, 32))
    slots.write(x, _embed())
    used = slots.keys != 0
    codes = slots.codes[used]
    assert codes.numel() > 0
    assert set(torch.unique(codes).tolist()) <= {-1, 0, 1}


def test_two_level_key_names_the_exact_row() -> None:
    """Entity 0 / attribute 0 is a real key, and only the marker reads it."""
    torch.manual_seed(4)
    slots = _slots(scheme="two_level", n_attr=4, attr_base=32, marker=511)
    embed = _embed()
    entity = torch.tensor([0, 10])
    attribute = torch.tensor([0, 3])
    values = embed(torch.tensor([100, 200])).detach()
    report = slots.write_keys(entity, attribute, values, token_ids=torch.tensor([100, 200]))
    assert report.unique == 2
    x = torch.tensor([[0, 32, 511, 7], [10, 35, 511, 8]])
    value, hit, token = slots.lookup(x, embed)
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
    with torch.no_grad():
        slots(torch.randn(2, 4, 64), x, embed, counters)
    assert counters.counts["slot_read"] == 2
    assert counters.counts["slot_hit"] == 2


def test_the_slot_threshold_uses_the_fp16_scale_it_stores() -> None:
    """The stored scale is fp16; a code decided at the fp32 threshold is a mismatch."""
    slots = _slots(
        scheme="two_level",
        n_attr=4,
        attr_base=4,
        marker=7,
        vocab=8,
        d_model=16,
        slot_bits=4,
        d_slot=4,
        key_dim=8,
    )
    mean = torch.tensor(0.1)
    low = 0.5 * float(mean.half().float())
    high = 0.5 * float(mean)
    probe = (low + high) / 2.0
    values = torch.tensor([[probe, 0.1, 0.1, 0.2 - probe]])
    slots.write_keys(torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long), values)
    #: The probe is above the fp16 threshold and below the fp32 one.
    assert slots.codes[0, 0] != 0
    assert float(slots.scales[0]) == float(mean.half())
