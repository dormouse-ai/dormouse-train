"""The lag-one scratchpad mechanism, tested outside the engine stack.

The engine used to run these through `DormouseModel` and `DecodeSession`; the
scratchpad now lives in the sandbox, so the harness supplies the attributes
`apply_scratchpad` reads and the invariants are checked at the mechanism boundary.
The decode-side refusals (incremental decode and the prefix cache cannot carry
scratchpad state) moved out with the feature: there is no scratchpad state in the
engine to carry.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from dormouse_core.counters import Counters
from dormouse_sandbox.scratchpad import Scratchpad, apply_scratchpad


def harness(cells: int = 2) -> SimpleNamespace:
    """The scratch attributes `apply_scratchpad` reads, on a plain object."""
    return SimpleNamespace(scratch=Scratchpad(cells), scratch_state=None)


def test_the_ring_holds_pass_t_and_t_minus_one() -> None:
    """Two cells are the minimum: writing pass t must not evict pass t-1."""
    pad = Scratchpad(2)
    state = pad.init()
    first = torch.randn(4, 8)
    pad.write(state, 0, first)
    assert pad.read(state, 0) is first
    assert pad.read(state, -1) is None
    assert pad.read(state, 1) is None
    second = torch.randn(4, 8)
    pad.write(state, 1, second)
    assert pad.read(state, 0) is first
    assert pad.read(state, 1) is second
    assert state.written == [0, 1]


def test_scratchpad_off_is_the_plain_loop() -> None:
    """With no scratchpad the state must be handed back untouched."""
    h = torch.randn(2, 16, 8)
    off = SimpleNamespace(scratch=None)
    assert apply_scratchpad(off, h, None, 0) is h


def test_the_first_pass_writes_and_reads_nothing_back() -> None:
    """Pass 0 has no previous entry, so its output is exactly its input."""
    model = harness()
    h = torch.randn(2, 16, 8)
    counters = Counters()
    out = apply_scratchpad(model, h, counters, 0)
    assert out is h
    assert counters.counts["scratch_write"] == 1
    assert "scratch_read" not in counters.counts


def test_the_second_pass_adds_the_first_pass_entry() -> None:
    """Pass t is handed the output of pass t-1 plus the output of pass t-2."""
    model = harness(3)
    counters = Counters()
    first = torch.randn(2, 16, 8)
    apply_scratchpad(model, first, counters, 0)
    second = torch.randn(2, 16, 8)
    out = apply_scratchpad(model, second, counters, 1)
    assert torch.equal(out, second + first)
    assert counters.counts["scratch_write"] == 2
    assert counters.counts["scratch_read"] == 1
