"""The middle-layer loop: parity with explicit passes, the gate, adaptive exit.

The loop is a wiring claim, not a new block: with the gate wide open the second pass
must equal running the window twice by hand, and with the gate on the floor the model
must choose how many passes an inference step needs. A gate that never receives a
gradient, or a counter that reports zero while the loop ran, is the failure class
`dormouse_core.counters` exists for.
"""

from __future__ import annotations

import math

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


def test_adaptive_exit_stops_when_the_gate_is_low() -> None:
    """With gate < threshold the first extra pass is the last one at inference."""
    torch.manual_seed(4)
    model = DormouseModel(looped(loop_passes=4, adaptive_loop=True, adaptive_threshold=0.5))
    assert model.loop_gates is not None
    model.loop_gates.set_exposure(-50.0)
    counters = Counters()
    with torch.no_grad():
        model(torch.randint(0, SMALL["vocab"], (2, 16)), counters)
    assert counters.counts["loop_fwd"] == 1


def test_adaptive_exit_runs_every_pass_when_the_gate_is_open() -> None:
    torch.manual_seed(5)
    model = DormouseModel(looped(loop_passes=4, adaptive_loop=True, adaptive_threshold=0.5))
    assert model.loop_gates is not None
    model.loop_gates.set_exposure(50.0)
    counters = Counters()
    with torch.no_grad():
        model(torch.randint(0, SMALL["vocab"], (2, 16)), counters)
    assert counters.counts["loop_fwd"] == 3


def test_training_ignores_the_adaptive_threshold() -> None:
    """Soft gates during the step: every trained pass must see the batch."""
    torch.manual_seed(6)
    model = DormouseModel(looped(loop_passes=4, adaptive_loop=True, adaptive_threshold=0.99))
    assert model.loop_gates is not None
    model.loop_gates.set_exposure(-50.0)
    counters = Counters()
    x = torch.randint(0, SMALL["vocab"], (2, 16))
    y = torch.randint(0, SMALL["vocab"], (2, 16))
    model.loss(x, y, counters=counters).backward()
    assert counters.counts["loop_fwd"] == 3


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


def test_per_pass_losses_are_measured_when_asked() -> None:
    torch.manual_seed(8)
    model = DormouseModel(looped(loop_passes=3, loop_log_pass_loss=True))
    x = torch.randint(0, SMALL["vocab"], (2, 16))
    y = torch.randint(0, SMALL["vocab"], (2, 16))
    with torch.no_grad():
        model.loss(x, y, chunk=7)
    assert len(model.last_pass_losses) == 2
    assert all(math.isfinite(value) for value in model.last_pass_losses)


def test_dual_streams_split_the_pass_budget() -> None:
    """Twelve passes over two streams is six sequential passes, and six is what runs."""
    torch.manual_seed(9)
    model = DormouseModel(looped(loop_passes=12, loop_streams=2))
    assert model.pass_budget == 6
    assert model.loop_gates is not None and len(model.loop_gates.gates) == 5
    counters = Counters()
    with torch.no_grad():
        model(torch.randint(0, SMALL["vocab"], (1, 16)), counters)
    assert counters.counts["loop_fwd"] == 6


def test_the_exchange_runs_once_halfway() -> None:
    """Six passes have exactly one exchange, after the third; two passes have none."""
    model = DormouseModel(looped(loop_passes=12, loop_streams=2))
    assert model.stream_exchange is not None
    calls: list[int] = []
    handle = model.stream_exchange.register_forward_hook(lambda *_: calls.append(1))
    x = torch.randint(0, SMALL["vocab"], (1, 16))
    with torch.no_grad():
        model(x)
    assert len(calls) == 1
    model.loop_passes = 2
    with torch.no_grad():
        model(x)
    assert calls == [1]
    handle.remove()


def test_the_second_stream_reaches_the_logits() -> None:
    """The offset breaks the identical start; without it both streams are one function."""
    torch.manual_seed(10)
    model = DormouseModel(looped(loop_passes=4, loop_streams=2))
    assert model.stream_exchange is not None
    x = torch.randint(0, SMALL["vocab"], (1, 16))
    with torch.no_grad():
        before = model(x)
        model.stream_exchange.offset[1].add_(0.1)
        after = model(x)
    assert not torch.allclose(before, after)


def test_the_exchange_receives_a_gradient() -> None:
    torch.manual_seed(11)
    model = DormouseModel(looped(loop_passes=4, loop_streams=2))
    assert model.stream_exchange is not None
    x = torch.randint(0, SMALL["vocab"], (1, 16))
    y = torch.randint(0, SMALL["vocab"], (1, 16))
    model.loss(x, y).backward()
    grad = model.stream_exchange.out.weight.grad
    assert grad is not None
    assert float(grad.abs().sum()) > 0.0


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


def test_a_scan_scores_each_pass_on_its_own_slice() -> None:
    """Pass `p`'s logged loss must move when only slice `p`'s target moves.

    The old per-pass path scored one slice's hidden state against the whole window, which
    raised on the shape; the fast path happened to hide it for one document. This checks
    the contract directly: the same forward, two targets, and only the touched slice's
    loss changes.
    """
    import torch
    from dormouse_core.counters import Counters

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    seq = 16
    passes = 4
    config = ModelConfig(
        vocab=257,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        layers=2,
        seq_len=seq,
        kda_chunk=4,
        loop_passes=passes,
        loop_scan=True,
        loop_log_pass_loss=True,
    )
    torch.manual_seed(11)
    model = DormouseModel(config)
    docs = 4
    x = torch.randint(0, 256, (2, seq * docs))
    y = torch.randint(0, 256, (2, seq * docs))
    y_other = y.clone()
    width = seq // passes
    for document in range(2 * docs):
        row = torch.randint(0, 256, (width,))
        offset = (document % docs) * seq
        y_other[document // docs, offset + width : offset + 2 * width] = row
    counters = Counters()
    with torch.no_grad():
        model.loss(x, y, counters=counters)
        first = list(model.last_pass_losses)
        model.loss(x, y_other, counters=counters)
        second = list(model.last_pass_losses)
    assert len(first) == passes, first
    assert first[0] == pytest.approx(second[0]), "pass 0 read a target it never sees"
    assert first[1] != pytest.approx(second[1]), "pass 1 ignored its own slice's target"
    assert first[2] == pytest.approx(second[2])
    assert first[3] == pytest.approx(second[3])


def test_the_packed_window_slices_targets_per_document() -> None:
    """A packed window's pass targets come from the same span of every document."""
    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    seq = 16
    config = ModelConfig(
        vocab=257,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        layers=2,
        seq_len=seq,
        kda_chunk=4,
        loop_passes=4,
        loop_scan=True,
        loop_loss_weight=0.5,
    )
    torch.manual_seed(12)
    model = DormouseModel(config)
    docs = 4
    x = torch.randint(0, 256, (2, seq * docs))
    y = torch.randint(0, 256, (2, seq * docs))
    rows = 2 * docs * (seq // 4)
    target, mask = model._pass_targets(y, None, (4, 8), rows)
    expected = y.reshape(2 * docs, seq)[:, 4:8].reshape(-1)
    assert target.shape == (rows,)
    assert mask is None
    assert torch.equal(target, expected)
    value = model.loss(x, y)
    assert torch.isfinite(value)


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
        delta_experts=4,
        delta_rank=8,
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
    assert len(model._aux) == 1, "the delta experts' balance term is missing"
