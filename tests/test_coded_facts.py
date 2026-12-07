"""The coded-fact store: exact reads, packed arithmetic, dedup, and the counters.

The store is only useful if its arithmetic is the shipped arithmetic. These tests pin
the things that made the row store look trained while storing nothing: a budget that is
packed bytes rather than `nbytes`, a value table that is lossless rather than an
approximation without a decoder, a read that finds the marked key, a missing key that
raises instead of guessing, and a counter for every read and write.
"""

from __future__ import annotations

import pytest
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError, MissingReport

from dormouse_train.model.coded_facts import CodedFacts, EntityTable, ValueTable


def test_the_entity_table_round_trips_a_ternary_row() -> None:
    """A row of +1/-1 has scale 1, so its ternary read is exact."""
    table = EntityTable(4, 8)
    vectors = torch.tensor(
        [
            [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0],
        ]
    )
    table.write(torch.arange(4), vectors)
    assert torch.equal(table.read(torch.arange(4)), vectors)


def test_the_entity_table_budget_is_four_codes_a_byte() -> None:
    """768 dims at 2 bits is 192 bytes plus the fp32 scale, not 768 fp32 values."""
    table = EntityTable(1_000, 768)
    assert table.budget() == 1_000 * (768 * 2 // 8 + 4)
    assert table.budget() < 1_000 * 768 * 4


def test_the_entity_table_refuses_a_width_the_packer_cannot_fold() -> None:
    """`pack_ternary` stores four codes a byte; a width of 10 cannot be packed."""
    with pytest.raises(LoudError, match="divisible by 4"):
        EntityTable(4, 10)
    with pytest.raises(LoudError, match="bits=4"):
        EntityTable(4, 8, bits=4)


def test_an_empty_table_and_store_report_zero_not_a_guess() -> None:
    """Before the first write the budget is zero, and empty reads are empty, not missing."""
    table = EntityTable(4, 8)
    assert table.read(torch.zeros(0, dtype=torch.int64)).shape == (0, 8)
    store = CodedFacts(4, 2, 4, dim=8, max_tokens=1, value_bits=8)
    assert store.budget()["facts"] == 0
    assert store.budget()["bytes_per_fact"] == 0.0
    assert store.write(torch.zeros((0, 3), dtype=torch.int64)) == 0
    tokens, lengths = store.read(torch.zeros((0, 2), dtype=torch.int64))
    assert tokens.shape == (0, 1) and lengths.shape == (0,)
    values = ValueTable(4, 2, bits=8)
    empty = values.intern(torch.zeros((0, 2), dtype=torch.int64))
    assert empty.shape == (0,)
    tokens, lengths = values.fetch(empty)
    assert tokens.shape == (0, 2) and lengths.shape == (0,)


def test_the_value_table_packs_token_ids_losslessly_at_several_widths() -> None:
    """A token id is an integer; the read must be the write, not an approximation."""
    for bits in (8, 13, 15, 16):
        table = ValueTable(8, 5, bits=bits)
        tokens = torch.tensor(
            [
                [1, 2, 3, 4, 5],
                [0, 0, 0, 0, 0],
                [(1 << bits) - 1, 0, 7, 0, 9],
            ]
        )
        lengths = torch.tensor([5, 1, 5])
        pointer = table.intern(tokens, lengths)
        read, read_lengths = table.fetch(pointer)
        assert torch.equal(read, tokens)
        assert torch.equal(read_lengths, lengths)


def test_the_value_table_deduplicates_an_identical_sequence() -> None:
    """Gomel and Minsk share 'a city in Belarus'; the second intern must reuse the row."""
    table = ValueTable(4, 3, bits=8)
    tokens = torch.tensor([[1, 2, 3], [4, 5, 6], [1, 2, 3]])
    pointer = table.intern(tokens, torch.tensor([3, 2, 3]))
    assert pointer.tolist() == [0, 1, 0]
    assert table.rows_used == 2
    read, lengths = table.fetch(pointer)
    assert torch.equal(read, tokens)
    assert torch.equal(lengths, torch.tensor([3, 2, 3]))


def test_the_value_table_refuses_a_full_table_instead_of_wrapping() -> None:
    """A pointer that wraps would return another fact's value; a full table is loud."""
    table = ValueTable(1, 1, bits=8)
    table.intern(torch.tensor([[1]]))
    with pytest.raises(LoudError, match="full"):
        table.intern(torch.tensor([[2]]))


def test_the_value_table_refuses_a_token_wider_than_its_bits() -> None:
    """15 bits cannot hold token 32768; the refusal must name the escape."""
    table = ValueTable(2, 1, bits=15)
    with pytest.raises(LoudError, match="value_bits"):
        table.intern(torch.tensor([[1 << 15]]))


def test_write_then_read_is_exact() -> None:
    """Every written key returns its own value, across a block scan of ten facts."""
    store = CodedFacts(200, 20, 500, dim=8, max_tokens=3, value_bits=10)
    values = torch.randint(0, 1 << 10, (500, 3))
    pointer = store.intern(values, torch.tensor([3] * 500))
    keys = torch.randperm(200 * 20)[:2_000]
    chosen = torch.randint(0, 500, (2_000,))
    facts = torch.stack((keys // 20, keys % 20, pointer[chosen]), dim=1)
    assert store.write(facts) == 2_000
    tokens, lengths = store.read(facts[:, :2])
    assert torch.equal(tokens, values[chosen])
    assert torch.equal(lengths, torch.full((2_000,), 3))


def test_a_read_returns_the_value_the_fact_pointed_at() -> None:
    """The pointer is the value's identity; two facts may share one value row."""
    store = CodedFacts(10, 4, 8, dim=8, max_tokens=2, value_bits=8)
    values = torch.tensor([[1, 2], [3, 4], [5, 6]])
    pointer = store.intern(values, torch.tensor([2, 2, 1]))
    facts = torch.tensor(
        [[0, 0, int(pointer[0])], [1, 1, int(pointer[1])], [0, 2, int(pointer[0])]]
    )
    store.write(facts)
    tokens, lengths = store.read(facts[:, :2])
    assert torch.equal(tokens, values[[0, 1, 0]])
    assert torch.equal(lengths, torch.tensor([2, 2, 2]))


def test_a_duplicate_key_is_last_write_wins() -> None:
    """Two writes to one key keep the later value, in one batch or across calls."""
    store = CodedFacts(4, 2, 4, dim=8, max_tokens=1, value_bits=8)
    values = torch.tensor([[10], [20], [30]])
    pointer = store.intern(values)
    store.write(torch.tensor([[1, 1, int(pointer[0])], [1, 1, int(pointer[1])]]))
    tokens, _ = store.read(torch.tensor([[1, 1]]))
    assert int(tokens[0, 0]) == 20
    store.write(torch.tensor([[1, 1, int(pointer[2])]]))
    tokens, _ = store.read(torch.tensor([[1, 1]]))
    assert int(tokens[0, 0]) == 30
    assert store.budget()["facts"] == 1


def test_a_second_write_merges_the_first() -> None:
    """A bulk load in two calls must keep both sets of keys."""
    store = CodedFacts(4, 2, 4, dim=8, max_tokens=1, value_bits=8)
    pointer = store.intern(torch.tensor([[7], [8]]))
    store.write(torch.tensor([[0, 0, int(pointer[0])]]))
    store.write(torch.tensor([[3, 1, int(pointer[1])]]))
    tokens, _ = store.read(torch.tensor([[0, 0], [3, 1]]))
    assert tokens[:, 0].tolist() == [7, 8]
    assert store.budget()["facts"] == 2


def test_a_missing_key_raises_instead_of_returning_a_neighbour() -> None:
    """Exact means exact: an unwritten key must not silently read another block entry."""
    store = CodedFacts(4, 2, 4, dim=8, max_tokens=1, value_bits=8)
    pointer = store.intern(torch.tensor([[7]]))
    store.write(torch.tensor([[0, 0, int(pointer[0])]]))
    with pytest.raises(LoudError, match="never written"):
        store.read(torch.tensor([[0, 1]]))
    with pytest.raises(LoudError, match="never written"):
        store.read(torch.tensor([[3, 0]]))


def test_the_budget_is_packed_bytes_and_under_eight() -> None:
    """The acceptance bound is on the fact record, and the arithmetic must add up."""
    store = CodedFacts(100, 20, 50, dim=8, max_tokens=2, value_bits=8)
    pointer = store.intern(torch.rand(50, 2).mul(100).long())
    keys = torch.randperm(100 * 20)[:400]
    store.write(torch.stack((keys // 20, keys % 20, pointer[torch.randint(0, 50, (400,))]), 1))
    budget = store.budget()
    assert budget["facts"] == 400
    assert budget["fact_bytes"] == 400 * int(budget["entry_bytes"]) + 101 * 4
    assert budget["bytes_per_fact"] <= 8.0
    assert budget["table_bytes"] > 0


def test_the_value_pointer_survives_its_full_width() -> None:
    """The last pointer at 13 bits must not bleed into the relation field."""
    store = CodedFacts(1, 1, 1 << 13, dim=8, max_tokens=1, value_bits=13)
    pointer = store.intern(torch.arange(1 << 13).unsqueeze(1))
    assert int(pointer[-1]) == (1 << 13) - 1
    store.write(torch.tensor([[0, 0, int(pointer[-1])]]))
    tokens, _ = store.read(torch.tensor([[0, 0]]))
    assert int(tokens[0, 0]) == (1 << 13) - 1


def test_out_of_range_indices_are_loud() -> None:
    """A silent wrap would turn one entity's fact into another's; refuse instead."""
    store = CodedFacts(4, 2, 4, dim=8, max_tokens=1, value_bits=8)
    pointer = store.intern(torch.tensor([[7]]))
    with pytest.raises(LoudError, match="entity outside"):
        store.write(torch.tensor([[4, 0, int(pointer[0])]]))
    with pytest.raises(LoudError, match="relation outside"):
        store.write(torch.tensor([[0, 2, int(pointer[0])]]))
    with pytest.raises(LoudError, match="value pointer outside"):
        store.write(torch.tensor([[0, 0, 4]]))
    store.write(torch.tensor([[0, 0, int(pointer[0])]]))
    with pytest.raises(LoudError, match="entity outside"):
        store.read(torch.tensor([[4, 0]]))
    with pytest.raises(LoudError, match="relation outside"):
        store.read(torch.tensor([[0, 2]]))


def test_every_read_and_write_reports_through_counters() -> None:
    """A store that never reports a read is indistinguishable from one that is off."""
    store = CodedFacts(4, 2, 4, dim=8, max_tokens=1, value_bits=8)
    pointer = store.intern(torch.tensor([[7]]))
    counters = Counters()
    store.enable(counters)
    store.write(torch.tensor([[0, 0, int(pointer[0])]]), counters)
    store.read(torch.tensor([[0, 0]]), counters)
    counters.check()
    assert counters.counts["coded_facts_write"] == 1
    assert counters.counts["coded_facts_read"] == 1


def test_a_write_without_a_read_raises_missing_report() -> None:
    """The enabled read counter at zero is the defect class the counters exist for."""
    store = CodedFacts(4, 2, 4, dim=8, max_tokens=1, value_bits=8)
    pointer = store.intern(torch.tensor([[7]]))
    counters = Counters()
    store.enable(counters)
    store.write(torch.tensor([[0, 0, int(pointer[0])]]), counters)
    with pytest.raises(MissingReport, match="coded_facts_read"):
        counters.check()


def test_the_capacity_is_the_entity_relation_product() -> None:
    """The key space is the hard ceiling; the measurement must not hide it."""
    store = CodedFacts(2_000, 20, 100, dim=8, max_tokens=1, value_bits=8)
    assert store.capacity == 40_000
