"""The tape mechanism, tested outside the engine stack.

The engine used to run these checks through `DormouseModel`; the tape now lives in
the sandbox, so the harness below supplies exactly the attributes `apply_tape` reads
and each invariant is checked at the mechanism boundary. The assertions are the
originals: the bank must change the output, must remember between passes, and must
report through its counters.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from dormouse_core.counters import Counters
from dormouse_sandbox.tape import Tape, apply_tape


def harness(cells: int = 16, mode: str = "add", grad_checkpoint: bool = False) -> SimpleNamespace:
    """The tape attributes `apply_tape` reads, on a plain object."""
    return SimpleNamespace(
        tape=Tape(cells, 32),
        tape_state=None,
        tape_alpha=None,
        tape_read_mode=mode,
        grad_checkpoint=grad_checkpoint,
    )


def test_the_tape_runs_and_counts() -> None:
    """Tape cells must change the computation and report through a counter."""
    model = harness()
    h = torch.randn(2, 64, 32)
    counters = Counters()
    apply_tape(model, h, counters, 0)
    assert counters.counts.get("tape_write", 0) > 0
    assert counters.counts.get("tape_read", 0) > 0


def test_tape_off_is_the_plain_loop() -> None:
    """With no tape the state must be handed back untouched, so an arm can be toggled."""
    h = torch.randn(2, 64, 32)
    off = SimpleNamespace(tape=None)
    assert apply_tape(off, h, None, 0) is h


def test_tape_cells_change_the_output_of_the_same_weights() -> None:
    """A write counter is not an effect: the bank must enter the forward."""
    torch.manual_seed(5)
    model = harness()
    h = torch.randn(2, 32, 32)
    out = apply_tape(model, h, None, 0)
    assert not torch.allclose(out, h), (
        "the tape bank was built and written but never reached the output"
    )


def test_the_tape_remembers_between_passes() -> None:
    """An empty tape between passes would make the cells a projection, not memory."""
    model = harness()
    h = torch.randn(2, 32, 32)
    apply_tape(model, h, None, 0)
    assert model.tape_state is not None
    first = model.tape_state.cells.clone()
    apply_tape(model, h, None, 1)
    assert model.tape_state is not None
    assert not torch.equal(model.tape_state.cells, first)
    assert float(model.tape_state.cells.abs().max()) > 0.0
