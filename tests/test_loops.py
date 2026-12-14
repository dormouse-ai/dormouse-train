"""The middle-layer loop: parity with explicit passes, the gate, adaptive exit.

The loop is a wiring claim, not a new block: with the gate wide open the second pass
must equal running the window twice by hand, and with the gate on the floor the model
must choose how many passes an inference step needs. A gate that never receives a
gradient, or a counter that reports zero while the loop ran, is the failure class
`dormouse_core.counters` exists for.
"""

from __future__ import annotations

import pytest
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError

from dormouse_train.config import ModelConfig
from dormouse_train.model import DormouseModel

#: Four layers keep the middle window (fractions .25/.75) at blocks 1..2.
SMALL = dict(
    layers=4,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=256,
    vocab=512,
    seq_len=32,
)


def looped(**overrides: object) -> ModelConfig:
    """A model config with the loop slots set on top of the small stack."""
    fields = {**SMALL, **overrides}
    return ModelConfig(**fields)  # type: ignore[arg-type]


def explicit_passes(model: DormouseModel, x: torch.Tensor) -> torch.Tensor:
    """Run the middle window one extra time by hand, without the loop code."""
    h = model.embed(x)
    for block in model.blocks[: model.loop_end]:
        h = block(h)
    for block in model.blocks[model.loop_start : model.loop_end]:
        h = block(h)
    for block in model.blocks[model.loop_end :]:
        h = block(h)
    return model.head(model.norm(h))


def test_the_window_comes_from_the_depth_fractions() -> None:
    """4 layers x [.25, .75) is blocks 1 and 2, the same numbers a 64-layer stack scales to."""
    model = DormouseModel(looped(loop_passes=2))
    assert (model.loop_start, model.loop_end) == (1, 3)
    assert len(list(model.blocks[model.loop_start : model.loop_end])) == 2


def test_a_wide_open_gate_is_a_second_explicit_pass() -> None:
    """Gate = 1 makes `h + beta (out - h)` the window's second application."""
    torch.manual_seed(0)
    model = DormouseModel(looped(loop_passes=2))
    model.eval()
    assert model.loop_gates is not None
    model.loop_gates.set_exposure(50.0)
    x = torch.randint(0, SMALL["vocab"], (2, 16))
    with torch.no_grad():
        want = explicit_passes(model, x)
        got = model(x)
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()


def test_the_gate_never_closes_below_its_floor() -> None:
    """A fully closed gate still writes GATE_FLOOR, so the loop has a gradient path."""
    torch.manual_seed(1)
    model = DormouseModel(looped(loop_passes=2))
    assert model.loop_gates is not None
    model.loop_gates.set_exposure(-500.0)
    h = torch.randn(2, 8, SMALL["d_model"])
    with torch.no_grad():
        beta = model.loop_gates(h, 0)
    assert float(beta.min()) >= 0.05


def test_the_gate_receives_a_gradient() -> None:
    """A gate that gets no gradient is a loop that trains as a fixed repeat."""
    torch.manual_seed(2)
    model = DormouseModel(looped(loop_passes=2))
    assert model.loop_gates is not None
    x = torch.randint(0, SMALL["vocab"], (2, 16))
    y = torch.randint(0, SMALL["vocab"], (2, 16))
    model.loss(x, y).backward()
    grad = model.loop_gates.gates[0].weight.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert float(grad.abs().sum()) > 0.0


def test_the_counters_prove_the_extra_pass_and_its_backward() -> None:
    torch.manual_seed(3)
    model = DormouseModel(looped(loop_passes=3))
    x = torch.randint(0, SMALL["vocab"], (2, 16))
    y = torch.randint(0, SMALL["vocab"], (2, 16))
    counters = Counters()
    model.loss(x, y, counters=counters).backward()
    assert counters.counts["loop_fwd"] == 2
    assert counters.counts["loop_bwd"] == 2


def test_the_exposure_bias_moves_the_gate_monotonically() -> None:
    """The curriculum opens the gate as `set_loop_progress` advances."""
    torch.manual_seed(7)
    model = DormouseModel(looped(loop_passes=2))
    assert model.loop_gates is not None
    h = torch.randn(2, 8, SMALL["d_model"])
    model.set_loop_progress(0.0)
    with torch.no_grad():
        start = float(model.loop_gates.score(h, 0).mean())
    model.set_loop_progress(1.0)
    with torch.no_grad():
        end = float(model.loop_gates.score(h, 0).mean())
    assert start < end


def test_loop_passes_one_holds_no_loop_parameters() -> None:
    model = DormouseModel(looped(loop_passes=1))
    assert model.loop_gates is None
    assert not any(name.startswith("loop_gates") for name in model.state_dict())


def test_an_empty_window_is_refused() -> None:
    with pytest.raises(LoudError, match="loop window"):
        DormouseModel(looped(loop_passes=2, loop_start_frac=0.75, loop_end_frac=0.25))


def test_scan_carries_state_across_slices() -> None:
    """A scan must read its own slice per pass and move the carry forward."""
    import torch
    from dormouse_core.counters import Counters

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
        vocab=257,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        layers=2,
        seq_len=64,
        kda_chunk=16,
        loop_passes=4,
        loop_scan=True,
    )
    model = DormouseModel(config)
    x = torch.randint(0, 256, (2, 64))
    counters = Counters()
    hidden = model._hidden(x, counters)
    assert hidden.shape == (2, 64, 64)
    assert counters.counts.get("loop_scan", 0) == 4


def test_eval_reads_the_window_in_slices_too() -> None:
    """Eval must run the scan, not a full first pass followed by one."""
    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
        vocab=257,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        layers=2,
        seq_len=64,
        kda_chunk=16,
        loop_passes=4,
        loop_scan=True,
    )
    torch.manual_seed(13)
    model = DormouseModel(config)
    x = torch.randint(0, 256, (2, 64))
    model.train()
    with torch.no_grad():
        trained = model._hidden(x)
    model.eval()
    with torch.no_grad():
        evaluated = model._hidden(x)
    assert torch.allclose(trained, evaluated, atol=1e-5)


def test_the_scan_still_runs_the_tail() -> None:
    """The scan must end where the loop ends: experts, then the final norm the head reads.

    Skipping the traversal above the window also skipped this tail once, and the head
    then read a stream at RMS 0.19 instead of 1 inside a normalised model.
    """
    config = ModelConfig(
        vocab=257,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        layers=2,
        seq_len=64,
        kda_chunk=16,
        loop_passes=4,
        loop_scan=True,
    )
    #: Seeded: unseeded this flaked 5/30 seeds (see atol below), because the
    #: pre-norm stream scale varies with init. Seed 7's worst deviation is
    #: 9.9e-5 measured.
    torch.manual_seed(7)
    model = DormouseModel(config)
    model.train()
    x = torch.randint(0, 256, (2, 64))
    hidden = model._hidden(x)
    per_row = hidden.pow(2).mean(-1)
    #: The final RMSNorm (eps=1e-6, block.py:31) leaves per-row mean-square
    #: v/(v+eps), not exactly 1: deviation eps/(v+eps). Measured over 30 seeds
    #: on this config: worst 1.2e-4 (pre-norm v~0.0085). atol=5e-4 is 4x that
    #: worst case, while a skipped tail leaves per_row=v~0.01, i.e. ~0.99 from
    #: 1, so the tail signal still separates by ~2000x. The old atol=1e-4 sat
    #: inside the eps deviation and flaked on seed alone.
    assert torch.allclose(per_row, torch.ones_like(per_row), atol=5e-4)
