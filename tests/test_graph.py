"""The captured step and the compile flag: same mathematics, same trajectory.

A graph that replays stale weights, a frozen learning rate or a skipped optimizer
step all look like training from the outside. These tests pin the three:

* `GraphStep` and `train_step` must produce the same loss, the same gradient norm
  and the same weights from the same initial state, on the hybrid KDA+GQA stack
  with the loop's second pass;
* the captured step must read the learning rate tensor, so a replayed step at
  twice the rate moves the weights twice as far;
* capture must refuse what it cannot do (no CUDA, a float learning rate, SFT,
  a non-AdamW optimizer) and the trainer must refuse a CPU device instead of
  falling back silently.

The refusals and the state helpers run on CPU. The capture tests need the card.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import ADAMW_BETAS
from dormouse_train.optim.eightbit import AdamW8Bit
from dormouse_train.train.graph import (
    FLOOR,
    GraphStep,
    _rate,
    _refuse,
    _restore_in_place,
    _to_host,
)
from dormouse_train.train.step import train_step
from dormouse_train.train.trainer import Trainer

#: The capture tests need a card; the refusals and the state helpers do not.
needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graph capture needs CUDA"
)

DEVICE = torch.device("cuda")
SMALL = ModelConfig(
    layers=2,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=256,
    vocab=512,
    seq_len=16,
)
#: The shipped architecture in miniature: KDA and GQA slots, two loop passes.
HYBRID = dataclasses.replace(
    SMALL,
    attn_pattern=("kda", "gqa"),
    c_lat=32,
    kda_chunk=16,
    loop_passes=2,
)
#: The same stack at the KDA chunk FLA needs; seq_len must tile it.
FLA_HYBRID = dataclasses.replace(HYBRID, seq_len=64, kda_chunk=64)
BATCH = 2
LR = 1e-3
#: The sleep arm splits the window and carries KDA state; the captured step is not it.
SLEEP = dataclasses.replace(SMALL, attn_pattern=("kda", "kda"), kda_chunk=8, sleep_chunks=2)
#: The 8-bit body-only arm: capacity routing and ternary weights, fp32 so the
#: optimizer's update (and its state layout) is exact and the test measures the
#: capture wiring rather than a bf16 grid.
EIGHT = dataclasses.replace(
    SMALL,
    attn_pattern=("kda", "gqa"),
    c_lat=32,
    kda_chunk=16,
    embed_rank=16,
    weight_qat="ternary_native",
    moe_experts=2,
    moe_topk=1,
    moe_shared=1,
    moe_dispatch="capacity",
)


def _pair(seed: int, config: ModelConfig = SMALL) -> tuple[DormouseModel, torch.optim.Optimizer]:
    """Two models built from one seed, with the optimizer the graph path requires."""
    torch.manual_seed(seed)
    model = DormouseModel(config, grad_checkpoint=True).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=torch.tensor(LR, device=DEVICE),
        betas=ADAMW_BETAS,
        weight_decay=0.1,
        capturable=True,
    )
    return model, optimizer


def _batch(seed: int, config: ModelConfig = SMALL) -> tuple[torch.Tensor, torch.Tensor]:
    """A deterministic `[BATCH, seq_len]` pair in the model's vocabulary."""
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, config.vocab, (BATCH, config.seq_len), generator=generator)
    return ids, (ids + 1) % config.vocab


def _poison_gradients(model: DormouseModel) -> None:
    """Patch `model.loss`: value unchanged (finite), one parameter's gradient is inf.

    The added term is `sqrt(s - s.detach())` for a parameter sum `s`: exactly zero
    in the forward, but its derivative at zero is infinite, so backward writes an
    infinite gradient for that parameter while the loss stays finite. The patch
    must be in place before capture: a replay runs the recorded kernels, so
    removing the patch afterwards would not un-poison a replay.
    """
    first = next(model.parameters())
    original = model.loss

    def patched(*args: object, **kwargs: object) -> torch.Tensor:
        return original(*args, **kwargs) + torch.sqrt(first.sum() - first.sum().detach())

    model.loss = patched  # type: ignore[method-assign]


def test_a_zero_learning_rate_becomes_the_floor() -> None:
    """The warmup's first step asks for 0; AdamW's captured form divides by the rate."""
    assert _rate(0.0) == FLOOR > 0.0
    assert _rate(2.5e-4) == 2.5e-4
    assert _rate(-1.0) == FLOOR


def test_the_state_helpers_round_trip_nested_tensors() -> None:
    """The capture's snapshot must come back into the same objects, not new ones."""
    live = {"w": torch.ones(2), "nest": [{"m": torch.zeros(3)}]}
    saved = _to_host(live)
    assert saved["w"].device.type == "cpu"
    live["w"].add_(5.0)
    live["nest"][0]["m"].add_(7.0)
    _restore_in_place(live, saved)
    assert torch.equal(live["w"], torch.ones(2))
    assert torch.equal(live["nest"][0]["m"], torch.zeros(3))


def _parity(config: ModelConfig, steps: int) -> None:
    """Same loss, same clip norm and same weights for `steps` from one seed."""
    eager_model, eager_optimizer = _pair(11, config)
    graph_model, graph_optimizer = _pair(11, config)
    graph = GraphStep(
        graph_model,
        graph_optimizer,
        batch=BATCH,
        seq_len=config.seq_len,
        clip=1.0,
        device=DEVICE,
    )
    x, y = _batch(12, config)

    for _ in range(steps):
        want = train_step(eager_model, eager_optimizer, x.to(DEVICE), y.to(DEVICE), clip=1.0)
        got = graph.step(x, y, lr=LR)
        assert got.tokens == want.tokens
        assert float(got.loss) == pytest.approx(float(want.loss), abs=1e-6)
        assert float(got.grad_norm) == pytest.approx(float(want.grad_norm), abs=1e-6)

    for (name, eager), (other, simulated) in zip(
        eager_model.named_parameters(), graph_model.named_parameters(), strict=True
    ):
        assert other == name
        torch.testing.assert_close(simulated, eager, atol=1e-6, rtol=1e-5)


@needs_cuda
@pytest.mark.gpu
def test_a_captured_replay_rebuilds_the_four_bit_pack_for_each_batch() -> None:
    """A version counter is frozen inside a graph; the pack must be a kernel, not a cache.

    The four-bit activation pack is cached on `id(x)` and `x._version`. During capture
    the Python runs once, so the cache decides then; across a replay nothing runs. That
    is only safe when the quantiser kernel was recorded in the graph. Three different
    batches would be identical losses if the capture had frozen one batch's codes, and
    the weight-scale table would stay a capture-time snapshot if its fill kernel were
    missing.
    """
    from dormouse_train.model import lowbit_mm

    lowbit_mm.set_mode("fp4")
    try:
        config = dataclasses.replace(HYBRID, weight_qat="ternary_native")
        eager_model, eager_optimizer = _pair(21, config)
        graph_model, graph_optimizer = _pair(21, config)
        graph = GraphStep(
            graph_model,
            graph_optimizer,
            batch=BATCH,
            seq_len=config.seq_len,
            clip=1.0,
            device=DEVICE,
        )
        losses = []
        #: Without this the whole test could pass on the dense read under an fp4 name.
        assert graph.lowbit_per_replay.get("fp4", 0) > 0
        for seed in (31, 32, 33):
            x, y = _batch(seed, config)
            want = train_step(eager_model, eager_optimizer, x.to(DEVICE), y.to(DEVICE), clip=1.0)
            got = graph.step(x, y, lr=LR)
            assert float(got.loss) == pytest.approx(float(want.loss), abs=1e-5), (
                f"replay on batch {seed} did not recompute its pack"
            )
            losses.append(float(got.loss))
        assert len(set(round(value, 6) for value in losses)) == 3

        #: Zero every learned scale after capture. A `scale_b` table rebuilt inside the
        #: graph reads the new value; a table frozen at capture does not move.
        before = float(graph.step(*_batch(34, config), lr=LR).loss)
        with torch.no_grad():
            for name, parameter in graph_model.named_parameters():
                if name.endswith(("scale", "scale_u", "scale_v")):
                    parameter.zero_()
        after = float(graph.step(*_batch(34, config), lr=LR).loss)
        assert abs(after - before) > 1e-2, "the fp4 weight scale is frozen in the graph"
    finally:
        lowbit_mm.set_mode("off")
        lowbit_mm.set_stats(False)


@needs_cuda
@pytest.mark.gpu
def test_the_captured_step_matches_the_eager_step() -> None:
    """The dense GQA baseline, three steps."""
    _parity(SMALL, 3)


@needs_cuda
@pytest.mark.gpu
def test_the_captured_step_matches_eager_on_kda_gqa_with_two_loop_passes() -> None:
    """The final architecture: KDA+GQA slots and the loop's extra pass in the graph."""
    _parity(HYBRID, 2)


@needs_cuda
@pytest.mark.gpu
def test_a_finite_loss_with_a_non_finite_gradient_counts_as_a_bad_graph_step() -> None:
    """Finite loss + infinite gradient: the graph counts the step bad, as eager does.

    Eager's `bad_steps` is loss-OR-any-gradient non-finite; the captured body used
    to count the loss only, so a finite-loss/infinite-gradient step was scrubbed
    to zero by the mask but never reported. The poisoned graph step must report
    `bad_steps`/boundary delta 1, move the weights exactly as the poisoned eager
    twin does (decay on zero gradients), and the unpoisoned control must report 0.
    """
    x, y = _batch(12, SMALL)
    graph_model, graph_optimizer = _pair(11, SMALL)
    _poison_gradients(graph_model)
    graph = GraphStep(
        graph_model,
        graph_optimizer,
        batch=BATCH,
        seq_len=SMALL.seq_len,
        clip=1.0,
        device=DEVICE,
    )
    eager_model, eager_optimizer = _pair(11, SMALL)
    _poison_gradients(eager_model)
    before = [p.detach().clone() for p in graph_model.parameters()]

    got = graph.step(x, y, lr=LR)
    want = train_step(eager_model, eager_optimizer, x.to(DEVICE), y.to(DEVICE), clip=1.0)
    assert math.isfinite(float(got.loss))
    assert float(got.loss) == pytest.approx(float(want.loss), abs=1e-6)
    assert int(want.bad_steps) == 1
    assert int(got.bad_steps) == 1
    loss_at_boundary, _norm_at_boundary, nan_delta = graph.boundary_values()
    assert math.isfinite(loss_at_boundary)
    assert nan_delta == 1
    assert graph.boundary_values()[2] == 0  # the delta is reported once, not per read
    for parameter, prior, eager in zip(
        graph_model.parameters(), before, eager_model.parameters(), strict=True
    ):
        torch.testing.assert_close(parameter, eager.detach(), atol=1e-6, rtol=1e-5)
        #: Zero gradients and zero moments: AdamW only decays, `p *= (1 - lr * wd)`.
        torch.testing.assert_close(parameter, prior * (1.0 - LR * 0.1), rtol=1e-5, atol=1e-8)

    control_model, control_optimizer = _pair(11, SMALL)
    control = GraphStep(
        control_model,
        control_optimizer,
        batch=BATCH,
        seq_len=SMALL.seq_len,
        clip=1.0,
        device=DEVICE,
    )
    clean = control.step(x, y, lr=LR)
    assert math.isfinite(float(clean.loss))
    assert float(clean.loss) == pytest.approx(float(got.loss), abs=1e-6)
    assert int(clean.bad_steps) == 0
    assert control.boundary_values()[2] == 0


@needs_cuda
@pytest.mark.gpu
def test_the_body_only_graph_steps_eagerly_and_reports_both_counters() -> None:
    """The 8-bit arm: fwd+bwd captured, `optimizer.step()` outside, both counters fire.

    `AdamW8Bit` rebinds its state tensors and its stochastic rounding draws from the
    global generator, so the step cannot be inside the graph. The replay must still
    hand the eager step exactly the gradients the captured backward wrote: three
    steps of loss, gradient norm and weights match the eager step from one seed.
    """
    eager_model, eager_optimizer = _eightbit_pair(11)
    graph_model, graph_optimizer = _eightbit_pair(11)
    counters = Counters()
    graph = GraphStep(
        graph_model,
        graph_optimizer,
        batch=BATCH,
        seq_len=EIGHT.seq_len,
        clip=1.0,
        device=DEVICE,
        counters=counters,
        body_only=True,
    )
    x, y = _batch(12, EIGHT)
    for _ in range(3):
        want = train_step(eager_model, eager_optimizer, x.to(DEVICE), y.to(DEVICE), clip=1.0)
        got = graph.step(x, y, lr=LR)
        assert got.tokens == want.tokens
        assert float(got.loss) == pytest.approx(float(want.loss), abs=1e-6)
        assert float(got.grad_norm) == pytest.approx(float(want.grad_norm), abs=1e-6)

    for name, eager in eager_model.named_parameters():
        simulated = dict(graph_model.named_parameters())[name]
        torch.testing.assert_close(simulated, eager, atol=1e-6, rtol=1e-5)
    assert counters.snapshot().get("graph_replay", 0) == 3
    assert counters.snapshot().get("eightbit_steps", 0) >= 3


def _eightbit_pair(seed: int) -> tuple[DormouseModel, AdamW8Bit]:
    """Two models from one seed with the optimizer the body-only graph needs."""
    torch.manual_seed(seed)
    model = DormouseModel(EIGHT, grad_checkpoint=True).to(DEVICE)
    return model, AdamW8Bit(model.parameters(), lr=LR)


@needs_cuda
@pytest.mark.gpu
def test_the_captured_step_matches_eager_with_the_fla_kda_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FLA's chunk kernel is only installed in some environments; when it is, capture.

    `fla` is not a dependency of this repo's default venv, so the test skips there
    instead of pretending the backend was measured.
    """
    pytest.importorskip("fla")
    monkeypatch.setenv("DORMOUSE_KDA_FLA", "1")
    _parity(FLA_HYBRID, 1)


@needs_cuda
@pytest.mark.gpu
def test_the_captured_step_reads_the_learning_rate_tensor() -> None:
    """Twice the rate moves the weights twice as far: the value is not frozen."""
    base_model, base_optimizer = _pair(13)
    twice_model, twice_optimizer = _pair(13)
    base = GraphStep(
        base_model, base_optimizer, batch=BATCH, seq_len=SMALL.seq_len, clip=10.0, device=DEVICE
    )
    twice = GraphStep(
        twice_model, twice_optimizer, batch=BATCH, seq_len=SMALL.seq_len, clip=10.0, device=DEVICE
    )
    x, y = _batch(14)
    before_base = [param.detach().clone() for param in base_model.parameters()]
    before_twice = [param.detach().clone() for param in twice_model.parameters()]

    base.step(x, y, lr=LR)
    twice.step(x, y, lr=2.0 * LR)

    moved_base = sum(
        (now.detach() - start).abs().sum().item()
        for start, now in zip(before_base, base_model.parameters(), strict=True)
    )
    moved_twice = sum(
        (now.detach() - start).abs().sum().item()
        for start, now in zip(before_twice, twice_model.parameters(), strict=True)
    )
    assert moved_base > 0.0
    assert moved_twice / moved_base == pytest.approx(2.0, rel=1e-2)


@needs_cuda
@pytest.mark.gpu
def test_a_zero_learning_rate_step_is_a_no_op_not_a_nan() -> None:
    """The warmup schedule's first step is lr=0; capturable AdamW divides by it."""
    graph_model, graph_optimizer = _pair(17)
    eager_model, _ = _pair(17)
    eager_optimizer = torch.optim.AdamW(
        eager_model.parameters(), lr=0.0, betas=ADAMW_BETAS, weight_decay=0.1
    )
    graph = GraphStep(
        graph_model,
        graph_optimizer,
        batch=BATCH,
        seq_len=SMALL.seq_len,
        clip=1.0,
        device=DEVICE,
    )
    before = [param.detach().clone() for param in graph_model.parameters()]
    x, y = _batch(18)

    result = graph.step(x, y, lr=0.0)
    train_step(eager_model, eager_optimizer, x.to(DEVICE), y.to(DEVICE), clip=1.0)

    assert math.isfinite(float(result.loss))
    for start, (name, now), (_, other) in zip(
        before, graph_model.named_parameters(), eager_model.named_parameters(), strict=True
    ):
        assert torch.isfinite(now).all(), name
        torch.testing.assert_close(now, start, atol=0.0, rtol=0.0)
        torch.testing.assert_close(now, other, atol=0.0, rtol=0.0)


def test_capture_refuses_the_sleep_arm() -> None:
    """`sleep_chunks>1` re-enters the stack per chunk; capture records one schedule."""
    torch.manual_seed(19)
    model = DormouseModel(SLEEP)
    with pytest.raises(LoudError, match=r"sleep_chunks=2"):
        _refuse(model)


def test_capture_refuses_the_token_gather_cascade() -> None:
    """A gathered hard-token subsequence is a shape chosen on the device."""
    torch.manual_seed(20)
    config = dataclasses.replace(HYBRID, loop_passes=3, loop_depth_cascade=1)
    model = DormouseModel(config)
    with pytest.raises(LoudError, match="loop_depth_cascade"):
        _refuse(model)


def test_capture_refuses_the_window_cascade() -> None:
    """The window cascade reads the mean entropy and branches on it on the host."""
    torch.manual_seed(21)
    config = dataclasses.replace(HYBRID, loop_passes=3, cascade_entropy_threshold=0.5)
    model = DormouseModel(config)
    with pytest.raises(LoudError, match="cascade_entropy_threshold"):
        _refuse(model)


def test_capture_refuses_a_device_without_cuda() -> None:
    torch.manual_seed(15)
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=torch.tensor(LR), betas=ADAMW_BETAS, capturable=True
    )
    with pytest.raises(LoudError, match="needs a CUDA device"):
        GraphStep(
            model,
            optimizer,
            batch=BATCH,
            seq_len=SMALL.seq_len,
            clip=1.0,
            device=torch.device("cpu"),
        )


def test_capture_refuses_a_float_learning_rate() -> None:
    """A float is baked into the captured arguments; the schedule would freeze."""
    torch.manual_seed(16)
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, capturable=True)
    with pytest.raises(LoudError, match="tensor learning rate"):
        GraphStep(
            model,
            optimizer,
            batch=BATCH,
            seq_len=SMALL.seq_len,
            clip=1.0,
            device=torch.device("cpu"),
        )


def _tiny_config(tmp_path: Path, config: ModelConfig = SMALL, **overrides: object) -> Config:
    """A one-step config over tokens written next to the run."""
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.bin"
    (np.arange(4096, dtype=np.uint16) % config.vocab).tofile(train)
    heldout = data / "heldout.bin"
    (np.arange(1024, dtype=np.uint16) % config.vocab).tofile(heldout)
    settings = dict(
        tokens=4 * BATCH * config.seq_len,
        batch=BATCH,
        lr=LR,
        warmup=0.0,
        schedule="constant",
        seed=7,
        out=tmp_path / "run",
        eval_batches=1,
        eval_every=99,
        ckpt_every=99,
        grad_clip=1.0,
        bytes_per_token=4.0,
        grad_checkpoint=True,
        #: The refusals and the eager trajectory are CPU tests; the GPU tests turn
        #: the graph on explicitly. The default is on for production, not for this helper.
        cuda_graph=False,
        pack_docs=1,
    )
    settings.update(overrides)
    return Config(
        model=config,
        data=DataConfig(
            train=train, heldout=heldout, tokenizer=data / "tokenizer.json", dtype="uint16"
        ),
        train=TrainConfig(**settings),  # type: ignore[arg-type]
    )


def test_the_trainer_refuses_a_cpu_capture(tmp_path: Path) -> None:
    config = _tiny_config(tmp_path)
    config = dataclasses.replace(config, train=dataclasses.replace(config.train, cuda_graph=True))
    with pytest.raises(LoudError, match="needs a CUDA device"):
        Trainer(config, steps=1, device="cpu").run()


def test_the_trainer_refuses_sft_with_a_graph(tmp_path: Path) -> None:
    config = _tiny_config(tmp_path)
    config = dataclasses.replace(config, train=dataclasses.replace(config.train, cuda_graph=True))
    config = dataclasses.replace(config, data=dataclasses.replace(config.data, kind="sft"))
    with pytest.raises(LoudError, match=r"data\.kind=sft"):
        Trainer(config, steps=1, device="cpu").run()


def test_the_trainer_refuses_a_non_adamw_graph(tmp_path: Path) -> None:
    config = _tiny_config(tmp_path)
    config = dataclasses.replace(config, train=dataclasses.replace(config.train, cuda_graph=True))
    config = dataclasses.replace(config, train=dataclasses.replace(config.train, optimizer="muon"))
    with pytest.raises(LoudError, match="needs optimizer=adamw"):
        Trainer(config, steps=1, device="cpu").run()


def test_the_compile_flag_wraps_the_loss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The flag reaches the model: `torch.compile` is called on the loss once."""
    calls: list[dict[str, object]] = []

    def spy(function: object, **kwargs: object) -> object:
        calls.append(kwargs)
        return function

    monkeypatch.setattr(torch, "compile", spy)
    config = _tiny_config(tmp_path)
    config = dataclasses.replace(
        config, train=dataclasses.replace(config.train, torch_compile=True)
    )
    Trainer(config, steps=1, device="cpu").run()
    assert calls == [{"dynamic": False}]


def _records(config: Config) -> list[dict[str, object]]:
    """Read the journal of one run, one record per line."""
    path = config.train.out / "run.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _losses(config: Config) -> list[float]:
    """The loss of every `step` event, in order."""
    return [float(r["loss"]) for r in _records(config) if r["kind"] == "step"]


@needs_cuda
@pytest.mark.gpu
def test_a_graph_step_reports_gradient_checkpointing_and_the_loop(tmp_path: Path) -> None:
    """`grad_checkpoint` and `loop_passes=2` are on, so every replay must report them.

    Without the reports the trainer raises `MissingReport` after the first replay.
    """
    config = _tiny_config(tmp_path, HYBRID)
    #: eval_every=1 makes every step a boundary, so every step record carries
    #: its loss (production cadence reports loss at boundaries only).
    config = dataclasses.replace(
        config, train=dataclasses.replace(config.train, cuda_graph=True, eval_every=1)
    )

    Trainer(config, steps=2, device="cuda").run()

    steps = [r for r in _records(config) if r["kind"] == "step"]
    assert [r["step"] for r in steps] == [0, 1]
    assert all(math.isfinite(float(r["loss"])) for r in steps)
    start = next(r for r in _records(config) if r["kind"] == "start")
    assert start["cuda_graph"] is True


@needs_cuda
@pytest.mark.gpu
def test_a_resumed_graph_run_keeps_the_trajectory(tmp_path: Path) -> None:
    """A checkpoint maps to the host; capturable AdamW needs the rate on the card.

    The loop's exposure curriculum is a function of `step / total`, so the split
    run is pinned flat: only then is a shorter first process the same trajectory.
    """
    flat = dataclasses.replace(HYBRID, loop_bias_start=0.0, loop_bias_end=0.0)
    full = _tiny_config(tmp_path, flat, out=tmp_path / "full", ckpt_every=2)
    split = _tiny_config(tmp_path, flat, out=tmp_path / "split", ckpt_every=2)
    full = dataclasses.replace(
        full, train=dataclasses.replace(full.train, cuda_graph=True, eval_every=1)
    )
    split = dataclasses.replace(
        split, train=dataclasses.replace(split.train, cuda_graph=True, eval_every=1)
    )

    Trainer(full, steps=4, device="cuda").run()
    Trainer(split, steps=2, device="cuda").run()
    Trainer(split, steps=4, device="cuda", resume=True).run()

    assert _losses(split) == pytest.approx(_losses(full), abs=1e-6)
    assert [r["step"] for r in _records(split) if r["kind"] == "step"] == [0, 1, 2, 3]


#: The store arm is the one measured architectural win; it must replay, not fall back.
STORE = dataclasses.replace(SMALL, keystore_bits=4)


@needs_cuda
@pytest.mark.gpu
def test_the_captured_step_matches_eager_with_the_key_store() -> None:
    """The store's cells, gate statistic and read are inside the graph, not beside it.

    A captured step that silently stopped writing cells would still train a model whose
    gate is frozen at 0.5; the counters and the read parity are what rule that out.
    """
    eager_model, eager_optimizer = _pair(23, STORE)
    graph_model, graph_optimizer = _pair(23, STORE)
    counters = Counters()
    counters.enable("cuda_graph", counter="graph_replay")
    counters.enable("keystore_read", counter="keystore_read")
    counters.enable("keystore_write", counter="keystore_write")
    graph = GraphStep(
        graph_model,
        graph_optimizer,
        batch=BATCH,
        seq_len=STORE.seq_len,
        clip=1.0,
        device=DEVICE,
        counters=counters,
    )
    x, y = _batch(24, STORE)
    want = train_step(eager_model, eager_optimizer, x.to(DEVICE), y.to(DEVICE), clip=1.0)
    got = graph.step(x, y, lr=LR)

    assert float(got.loss) == pytest.approx(float(want.loss), abs=1e-5)
    #: Two identical eager runs differ by ~1e-5 in the norm on a shared card: the
    #: backward's bf16 reductions are not bit-stable, so the tolerance is the floor.
    assert float(got.grad_norm) == pytest.approx(float(want.grad_norm), abs=1e-4)
    eager_store = eager_model.keystore
    graph_store = graph_model.keystore
    assert eager_store is not None and graph_store is not None
    torch.testing.assert_close(
        graph_store.last_read.float(), eager_store.last_read.float(), atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        graph_store.last_gate.float(), eager_store.last_gate.float(), atol=0.0, rtol=0.0
    )
    assert graph_store.gate_stats()["mean"] == pytest.approx(
        eager_store.gate_stats()["mean"], abs=1e-7
    )
    assert graph_store.gate_stats()["count"] == eager_store.gate_stats()["count"]
    snap = counters.snapshot()
    assert snap["graph_replay"] == 1
    assert snap["keystore_read"] == STORE.seq_len
    assert snap["keystore_write"] == STORE.seq_len
