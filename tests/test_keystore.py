"""The key store: packed size, quantisation, a selected cell, and a live gradient.

The store is only useful if its arithmetic is the shipped arithmetic: the budget must
be the packed bytes rather than `tensor.nbytes`, the codes must fit the declared width,
a query must select the marked cell, and the encoder must receive a gradient. Each of
those was a way a memory could look trained while storing nothing.
"""

from __future__ import annotations

import torch
from dormouse_core.counters import Counters

from dormouse_train.model.keystore import KeyStore


def test_the_budget_is_packed_bytes_not_fp32() -> None:
    """64 dims at 4 bits for 256k tokens is 8.9 MB of keys, 17.8 MB with values."""
    store = KeyStore(768, key_dim=64, value_dim=64, bits=4)
    budget = store.budget(262144)
    assert budget["key_mb"] == 262144 * (64 * 4 + 16) / 8 / 1e6
    assert budget["value_mb"] == 262144 * (64 * 4 + 16) / 8 / 1e6
    assert 17.7 < budget["total_mb"] < 17.9
    assert 0.033 < budget["read_gflop"] < 0.034


def test_two_bits_is_half_of_four() -> None:
    """The width sweep is only meaningful if the bytes actually move with `bits`."""
    two = KeyStore(768, bits=2).budget(262144)["total_mb"]
    four = KeyStore(768, bits=4).budget(262144)["total_mb"]
    eight = KeyStore(768, bits=8).budget(262144)["total_mb"]
    assert two < four < eight
    assert 9.3 < two < 9.6
    assert 34.0 < eight < 36.0


def test_codes_fit_the_declared_width() -> None:
    """A 2-bit store whose codes need a byte has not compressed anything."""
    for bits in (2, 4, 8):
        store = KeyStore(32, key_dim=8, bits=bits)
        codes = store.key_codes(torch.randn(2, 100, 32))
        assert codes.shape == (2, 100, 8)
        assert int(codes.min()) >= 0
        assert int(codes.max()) <= 2**bits - 1


def test_read_selects_the_marked_cell() -> None:
    """A top-1 query must return the value of the cell whose key it matches."""
    torch.manual_seed(0)
    store = KeyStore(16, key_dim=8, value_dim=8, bits=8, top_k=1, query_margin=0)
    with torch.no_grad():
        eye = torch.eye(8)
        store.key_proj.weight.zero_()
        store.key_proj.weight[:, :8] = eye
        store.query_proj.weight.zero_()
        store.query_proj.weight[:, :8] = eye
        store.value_proj.weight.zero_()
        store.value_proj.weight[:, :8] = eye
        store.out_proj.weight.zero_()
        store.out_proj.weight[:8, :8] = eye
        store.gate.weight.zero_()
        store.gate.bias.fill_(10.0)
    hidden = torch.zeros(1, 32, 16)
    for i in range(7):
        hidden[0, i, i] = 0.1
    hidden[0, 7, 7] = 1.0
    hidden[0, 8:, 0] = 0.1
    store.write(hidden)
    out = store.read(hidden[:, 7:8])
    expected = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    assert torch.allclose(out[0, 0, :8], expected, atol=0.02)


def test_the_encoder_receives_a_gradient() -> None:
    """A store written under `no_grad` would freeze its keys and only train the query."""
    store = KeyStore(32, key_dim=8, value_dim=8, bits=4)
    hidden = torch.randn(1, 16, 32, requires_grad=True)
    store.write(hidden)
    store.read(hidden[:, -1:]).sum().backward()
    assert store.key_proj.weight.grad is not None
    assert float(store.key_proj.weight.grad.abs().sum()) > 0
    assert store.value_proj.weight.grad is not None
    assert float(store.value_proj.weight.grad.abs().sum()) > 0


def test_read_all_is_causal() -> None:
    """Changing a later token must not change an earlier token's read."""
    torch.manual_seed(1)
    store = KeyStore(32, key_dim=8, value_dim=8, bits=8, top_k=4)
    hidden = torch.randn(1, 16, 32)
    hidden[0, 0] = 0.0
    store.write(hidden)
    before = store.read_all(hidden)
    changed = hidden.clone()
    changed[0, -1] += 5.0
    after = store.read_all(changed)
    assert torch.allclose(before[0, :-1], after[0, :-1])
    assert not torch.allclose(before[0, -1], after[0, -1])


def test_write_and_read_report_through_counters() -> None:
    """A store that never reports a read is indistinguishable from one that is off."""
    store = KeyStore(32, key_dim=8, value_dim=8, bits=4)
    counters = Counters()
    store.write(torch.randn(1, 16, 32), counters)
    store.read(torch.randn(1, 1, 32), counters=counters)
    assert counters.counts["keystore_write"] == 16
    assert counters.counts["keystore_read"] == 1


def test_a_state_dict_round_trip_restores_the_cells_and_the_read() -> None:
    """The store's contents are state; a reload that drops them reads an empty window.

    This is the slot-memory defect again: a non-persistent buffer vanishes on reload and
    the model still runs, silently reading zeros. The cells, their scales and the append
    count must come back, and the same query must return the same value.
    """
    torch.manual_seed(3)
    store = KeyStore(32, key_dim=8, value_dim=8, bits=4)
    store.prepare(2, 12)
    store.reset(2, torch.device("cpu"), torch.float32, tokens=12)
    hidden = torch.randn(2, 12, 32)
    store.write(hidden)
    before = store.read(hidden[:, -1:]).clone()

    restored = KeyStore(32, key_dim=8, value_dim=8, bits=4)
    missing = restored.load_state_dict(store.state_dict())
    assert missing.missing_keys == []
    assert restored.tokens == 12
    after = restored.read(hidden[:, -1:]).clone()
    assert torch.equal(before, after)
    assert torch.equal(restored.cells_key, store.cells_key)


def test_a_prepared_forward_reuses_every_state_address() -> None:
    """A captured replay holds the addresses `prepare` allocated; a rebind orphans them."""
    torch.manual_seed(4)
    store = KeyStore(32, key_dim=8, value_dim=8, bits=4)
    store.prepare(2, 12)
    names = ("cells_key", "cells_value", "key_scale", "value_scale", "gate_stat", "last_read")
    pointers = {name: getattr(store, name).data_ptr() for name in names}
    builds = store.builds
    hidden = torch.randn(2, 12, 32)
    for _ in range(2):
        store.reset(2, torch.device("cpu"), torch.float32, tokens=12)
        store.write(hidden)
        store.read_all(hidden)
        store.gate_stats()
    assert store.builds == builds
    for name, pointer in pointers.items():
        assert getattr(store, name).data_ptr() == pointer, name
