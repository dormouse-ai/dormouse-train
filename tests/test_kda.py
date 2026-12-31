"""KDA: the chunk form against the recurrence, the hybrid stack, counters, state.

The numeric anchor is the delta rule itself, written twice: once as the layer's
`recurrent` (the paper's eq. 1, one token at a time) and once as a local loop in
this file that shares no code with the layer. The chunk path has to reproduce
both, forward and backward, in float64. A chunked algorithm that agrees with
itself but not with the recurrence is the defect class this project already paid
for once.

The stack checks are the ones a hybrid can fail silently: a pattern that puts the
wrong mechanism in a layer, a KDA counter that never fires, a checkpoint that
loads into a different architecture, and a GQA slot that the port changed.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch.nn import functional as F

from dormouse_train.config import ModelConfig, expand_pattern
from dormouse_train.model import GQA, KDA, DormouseModel

#: Small enough to run the O(T) recurrence in a test, wide enough to have heads.
HEADS, KV_HEADS, HEAD_DIM = 4, 2, 8
D_MODEL, D_FFN = 32, 64
CHUNK = 8
SEQ = 16

HYBRID = ModelConfig(
    layers=4,
    d_model=D_MODEL,
    n_heads=HEADS,
    n_kv_heads=KV_HEADS,
    head_dim=HEAD_DIM,
    d_ffn=D_FFN,
    vocab=512,
    seq_len=SEQ,
    attn_pattern=("kda", "kda", "gqa", "kda"),
    c_lat=8,
    kda_chunk=CHUNK,
)


def kda_layer(**overrides: object) -> KDA:
    """A float64 KDA with the test geometry; callers may override any width."""
    kwargs: dict[str, object] = {
        "n_kv_heads": KV_HEADS,
        "c_lat": 8,
        "chunk": CHUNK,
        "device": torch.device("cpu"),
    }
    kwargs.update(overrides)
    return KDA(D_MODEL, HEADS, HEAD_DIM, **kwargs).double()


def kernel_inputs(batch: int = 2, seed: int = 0) -> tuple[torch.Tensor, ...]:
    """`q, k, v, alpha [b, h, s, d]` and `beta [b, h, s]`, all in float64."""
    generator = torch.Generator().manual_seed(seed)
    shape = (batch, HEADS, SEQ, HEAD_DIM)
    q = torch.randn(shape, generator=generator, dtype=torch.float64)
    k = torch.randn(shape, generator=generator, dtype=torch.float64)
    v = torch.randn(shape, generator=generator, dtype=torch.float64)
    alpha = torch.exp(-F.softplus(torch.randn(shape, generator=generator, dtype=torch.float64)))
    beta = torch.sigmoid(torch.randn((batch, HEADS, SEQ), generator=generator, dtype=torch.float64))
    return q, k, v, alpha, beta


def split_chunks(tile: torch.Tensor) -> torch.Tensor:
    """`[b, h, seq, ·]` → `[b, h, chunks, chunk, ·]`."""
    return tile.reshape(*tile.shape[:2], SEQ // CHUNK, CHUNK, tile.shape[-1])


def reference_rule(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor
) -> torch.Tensor:
    """Eq. 1 as an explicit loop, written here so the layer is not its own oracle."""
    state = torch.zeros(*q.shape[:2], HEAD_DIM, HEAD_DIM, dtype=q.dtype)
    out = []
    for t in range(SEQ):
        kt, vt = k[:, :, t], v[:, :, t]
        step = beta[:, :, t].unsqueeze(-1).unsqueeze(-1)
        state = state * alpha[:, :, t].unsqueeze(-1)
        state = state - step * kt.unsqueeze(-1) * (kt.unsqueeze(-2) @ state)
        state = state + step * kt.unsqueeze(-1) * vt.unsqueeze(-2)
        out.append(torch.einsum("bhdv,bhd->bhv", state, q[:, :, t]))
    return torch.stack(out, dim=2)


def test_the_chunk_form_matches_the_explicit_delta_rule() -> None:
    layer = kda_layer()
    q, k, v, alpha, beta = kernel_inputs()
    got, got_state = layer._chunks(
        split_chunks(q),
        split_chunks(k),
        split_chunks(v),
        split_chunks(alpha),
        beta.reshape(2, HEADS, SEQ // CHUNK, CHUNK),
    )
    want = reference_rule(q, k, v, alpha, beta)
    assert torch.allclose(got.reshape(2, HEADS, SEQ, HEAD_DIM), want, atol=1e-10)
    # The final state is the same recurrence's last step, not a separate code path.
    _, want_state = layer.recurrent(q, k, v, alpha, beta)
    assert torch.allclose(got_state, want_state, atol=1e-10)


def test_the_chunk_form_matches_the_recurrent_path_forward() -> None:
    layer = kda_layer()
    q, k, v, alpha, beta = kernel_inputs(seed=1)
    chunked, chunked_state = layer._chunkwise(q, k, v, alpha, beta)
    recurrent, recurrent_state = layer.recurrent(q, k, v, alpha, beta)
    assert torch.allclose(chunked, recurrent, atol=1e-10)
    assert torch.allclose(chunked_state, recurrent_state, atol=1e-10)


def test_the_chunk_gradients_match_the_explicit_rule() -> None:
    """Backward parity: the same five operands, gradients from two code paths."""
    layer = kda_layer()
    base = kernel_inputs(seed=2)

    chunk_inputs = [t.clone().requires_grad_(True) for t in base]
    out, _ = layer._chunks(
        split_chunks(chunk_inputs[0]),
        split_chunks(chunk_inputs[1]),
        split_chunks(chunk_inputs[2]),
        split_chunks(chunk_inputs[3]),
        chunk_inputs[4].reshape(2, HEADS, SEQ // CHUNK, CHUNK),
    )
    chunk_grads = torch.autograd.grad(out.square().sum(), chunk_inputs)

    loop_inputs = [t.clone().requires_grad_(True) for t in base]
    loop_grads = torch.autograd.grad(reference_rule(*loop_inputs).square().sum(), loop_inputs)
    for index, (got, want) in enumerate(zip(chunk_grads, loop_grads, strict=True)):
        assert torch.allclose(got, want, atol=1e-9), index


def test_a_collapsed_decay_is_clamped_to_the_floor() -> None:
    """A channel that would forget inside a token is clamped, not allowed to poison Gamma."""
    layer = kda_layer()
    with torch.no_grad():
        layer.a_bias.fill_(30.0)
    x = torch.randn(2, SEQ, D_MODEL, dtype=torch.float64)
    out, state = layer.run(x)
    assert torch.isfinite(out).all() and torch.isfinite(state).all()
    assert float(layer._project(x)[3].min()) == pytest.approx(layer.alpha_floor)


def test_the_fused_path_stays_eager_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from dormouse_train.model.kda import fla_requested

    #: FLA is the default since the shipped-shape gate; the env is the escape.
    assert fla_requested() is True
    monkeypatch.setenv("DORMOUSE_KDA_FLA", "0")
    assert fla_requested() is False
    monkeypatch.setenv("DORMOUSE_KDA_FLA", "1")
    assert fla_requested() is True
    layer = kda_layer()
    counters = Counters()
    y = layer(torch.randn(2, SEQ, D_MODEL, dtype=torch.float64), counters)
    assert torch.isfinite(y).all()
    # No CUDA tensor, so no FLA call; the eager counters are the proof.
    assert counters.counts["kda_fwd"] == 2 * SEQ
    assert counters.counts["kda_fla"] == 0


def test_the_kernel_gate_floor_is_the_alpha_floor_in_log_space() -> None:
    """The FLA gate path clamps raw logits; it must land on the same alpha floor."""
    import math

    layer = kda_layer()
    x = torch.randn(2, SEQ, D_MODEL, dtype=torch.float64)
    work = layer._decay_work(x)
    assert not bool(work.amax() > layer._decay_wmax)
    assert math.isclose(
        -math.log(layer.alpha_floor),
        float(F.softplus(work.new_tensor(layer._decay_wmax))),
        rel_tol=1e-9,
        abs_tol=1e-12,
    )
    with torch.no_grad():
        layer.a_bias.fill_(30.0)
    work = layer._decay_work(x)
    assert bool(work.amax() > layer._decay_wmax)
    log_alpha = -F.softplus(work.clamp_max(layer._decay_wmax))
    alpha = torch.exp(-F.softplus(work)).clamp_min(layer.alpha_floor)
    assert torch.allclose(torch.exp(log_alpha), alpha, atol=1e-12, rtol=1e-12)


def test_gqa_heads_share_one_state_through_the_broadcast() -> None:
    layer = kda_layer(n_kv_heads=1)
    y, state = layer.run(torch.randn(2, SEQ, D_MODEL, dtype=torch.float64))
    assert y.shape == (2, SEQ, D_MODEL)
    assert state.shape == (2, HEADS, HEAD_DIM, HEAD_DIM)
    assert torch.isfinite(y).all()


def test_the_hybrid_stack_places_the_pattern() -> None:
    torch.manual_seed(0)
    model = DormouseModel(HYBRID)
    kinds = [type(block.attn).__name__ for block in model.blocks]
    assert kinds == ["KDA", "KDA", "GQA", "KDA"]


def test_an_empty_pattern_is_the_unchanged_dense_gqa_stack() -> None:
    torch.manual_seed(1)
    plain = DormouseModel(
        ModelConfig(
            layers=2,
            d_model=D_MODEL,
            n_heads=HEADS,
            n_kv_heads=KV_HEADS,
            head_dim=HEAD_DIM,
            d_ffn=D_FFN,
            vocab=512,
            seq_len=SEQ,
        )
    )
    explicit = DormouseModel(
        ModelConfig(
            layers=2,
            d_model=D_MODEL,
            n_heads=HEADS,
            n_kv_heads=KV_HEADS,
            head_dim=HEAD_DIM,
            d_ffn=D_FFN,
            vocab=512,
            seq_len=SEQ,
            attn_pattern=("gqa", "gqa"),
        )
    )
    for block in plain.blocks:
        assert type(block.attn) is GQA
    x = torch.randint(0, 512, (1, SEQ))
    plain.load_state_dict(explicit.state_dict())
    assert torch.equal(plain(x), explicit(x))


def test_the_hybrid_forward_counts_both_mechanisms() -> None:
    torch.manual_seed(2)
    model = DormouseModel(HYBRID)
    counters = Counters()
    counters.enable("kda", counter="kda_fwd", why="three of four layers are KDA")
    x = torch.randint(0, 512, (2, SEQ))
    model(x, counters)
    assert counters.counts["kda_fwd"] == 2 * SEQ * 3
    assert counters.counts["kda_chunks"] == 2 * (SEQ // CHUNK) * 3
    assert counters.counts["gqa_fwd"] == 2 * SEQ * 1
    counters.check()


def test_the_kda_backward_reports_itself() -> None:
    torch.manual_seed(3)
    model = DormouseModel(HYBRID)
    counters = Counters()
    x = torch.randint(0, 512, (2, SEQ))
    model(x, counters).square().sum().backward()
    assert counters.counts["kda_bwd"] == 2 * SEQ * 3


def test_the_hybrid_is_causal() -> None:
    torch.manual_seed(4)
    model = DormouseModel(HYBRID)
    x = torch.randint(0, 512, (1, SEQ))
    before = model(x)
    moved = x.clone()
    moved[:, -1] = (moved[:, -1] + 1) % 512
    after = model(moved)
    assert torch.equal(before[:, :-1], after[:, :-1])
    assert not torch.equal(before[:, -1], after[:, -1])


def test_the_hybrid_checkpoint_round_trips() -> None:
    torch.manual_seed(5)
    model = DormouseModel(HYBRID).double()
    state = model.state_dict()
    assert not any("_alpha_floor_hit" in name for name in state)
    assert "blocks.0.attn.conv.weight" in state
    clone = DormouseModel(HYBRID).double()
    clone.load_state_dict(state)
    x = torch.randint(0, 512, (1, SEQ))
    assert torch.equal(model(x), clone(x))


def test_gradient_checkpointing_matches_the_hybrid_eager_step() -> None:
    torch.manual_seed(6)
    eager = DormouseModel(HYBRID)
    recomputed = DormouseModel(HYBRID, grad_checkpoint=True)
    recomputed.load_state_dict(eager.state_dict())
    x = torch.randint(0, 512, (2, SEQ))
    y = torch.randint(0, 512, (2, SEQ))
    eager.loss(x, y).backward()
    recomputed.loss(x, y).backward()
    for name, param in eager.named_parameters():
        other = dict(recomputed.named_parameters())[name]
        assert other.grad is not None, name
        assert torch.allclose(param.grad, other.grad, atol=1e-6), name


def test_the_shipped_18_layer_pattern_is_14_kda_and_4_gqa() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "archive" / "train_100m_v2_kda_gqa.toml"
    model = tomllib.loads(config_path.read_text(encoding="utf-8"))["model"]
    pattern = tuple(model["attn_pattern"])
    assert len(pattern) == model["layers"] == 18
    assert pattern.count("kda") == 14 and pattern.count("gqa") == 4
    # App order: KDA carries the stack, the full slots sit at the end.
    assert pattern == ("kda",) * 14 + ("gqa",) * 4
    assert expand_pattern(pattern, model["layers"]) == pattern


def test_the_pattern_must_tile_and_name_real_mechanisms() -> None:
    with pytest.raises(ValueError, match="not a multiple"):
        expand_pattern(("kda", "gqa", "kda"), 4)
    with pytest.raises(ValueError, match="not an attention mechanism"):
        expand_pattern(("kda", "csa"), 2)
    assert expand_pattern((), 5) == ("gqa",) * 5


def numpy_rule(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    """Eq. 1 in numpy float64: an anchor that shares no line with the torch path."""
    q, k, v, alpha, beta = (
        tile.detach().cpu().numpy().astype(np.float64) for tile in (q, k, v, alpha, beta)
    )
    batch, heads, seq, width = q.shape
    state = np.zeros((batch, heads, width, width), dtype=np.float64)
    out = np.empty_like(q)
    for t in range(seq):
        kt, vt = k[:, :, t], v[:, :, t]
        step = beta[:, :, t][..., None, None]
        state = state * alpha[:, :, t][..., None]
        state = state - step * kt[..., None] * (kt[..., None, :] @ state)
        state = state + step * kt[..., None] * vt[..., None, :]
        out[:, :, t] = np.einsum("bhdv,bhd->bhv", state, q[:, :, t])
    return out, state


@pytest.mark.parametrize("decay", [0.5, 0.2, 0.05])
def test_the_chunk_core_matches_numpy_fp64_at_fast_decay(decay: float) -> None:
    """A decay this fast makes `1/a_i` large; the chunk must still equal eq. 1."""
    layer = kda_layer()
    q, k, v, _, beta = kernel_inputs(seed=3)
    alpha = torch.full_like(q, decay)
    got, got_state = layer._chunks(
        split_chunks(q),
        split_chunks(k),
        split_chunks(v),
        split_chunks(alpha),
        beta.reshape(2, HEADS, SEQ // CHUNK, CHUNK),
    )
    want, want_state = numpy_rule(q, k, v, alpha, beta)
    assert np.allclose(got.reshape(2, HEADS, SEQ, HEAD_DIM).numpy(), want, atol=1e-12)
    assert np.allclose(got_state.numpy(), want_state, atol=1e-12)


def test_the_chunk_core_accepts_the_autocast_dtype_mix() -> None:
    """bf16 q/k/v/beta with an fp32 decay is what a CUDA autocast step hands in.

    The old core built `state` from `q` (bf16) and multiplied it by an fp32 query,
    which raised instead of computing. One dtype for every operand is the fix.
    """
    layer = kda_layer()
    q, k, v, alpha, beta = kernel_inputs(seed=4)
    mixed = (q.bfloat16(), k.bfloat16(), v.bfloat16(), alpha.float(), beta.bfloat16())
    got, got_state = layer._chunks(
        split_chunks(mixed[0]),
        split_chunks(mixed[1]),
        split_chunks(mixed[2]),
        split_chunks(mixed[3]),
        mixed[4].reshape(2, HEADS, SEQ // CHUNK, CHUNK),
    )
    assert got.dtype == torch.bfloat16 and got_state.dtype == torch.bfloat16
    assert torch.isfinite(got).all() and torch.isfinite(got_state).all()
    wide, _ = layer._chunks(
        split_chunks(q),
        split_chunks(k),
        split_chunks(v),
        split_chunks(alpha),
        beta.reshape(2, HEADS, SEQ // CHUNK, CHUNK),
    )
    assert torch.allclose(got.float(), wide.float(), atol=0.05, rtol=0.05)


def test_the_eager_forward_runs_under_bf16_autocast() -> None:
    """The CPU mirror of the CUDA crash: autocast feeds bf16 into an fp32 decay."""
    torch.manual_seed(5)
    layer = KDA(
        D_MODEL,
        HEADS,
        HEAD_DIM,
        n_kv_heads=KV_HEADS,
        c_lat=8,
        chunk=CHUNK,
        device=torch.device("cpu"),
    )
    x = torch.randn(2, SEQ, D_MODEL)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = layer(x)
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = layer(x)
    y.float().square().sum().backward()
    for name, parameter in layer.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_eager_forward_runs_under_cuda_bf16_autocast() -> None:
    """The reported failure, forward and backward, on the device it happens on."""
    torch.manual_seed(6)
    layer = KDA(
        D_MODEL,
        HEADS,
        HEAD_DIM,
        n_kv_heads=KV_HEADS,
        c_lat=8,
        chunk=CHUNK,
        device=torch.device("cuda"),
    )
    x = torch.randn(2, SEQ, D_MODEL, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = layer(x)
    assert torch.isfinite(y).all()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = layer(x)
    y.float().square().sum().backward()
    for name, parameter in layer.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_a_floor_pinned_chunk_keeps_its_backward_finite() -> None:
    """The forward of a floor-pinned chunk is finite; its backward used to be NaN.

    `alpha` clamped to the floor makes one chunk's cumulative decay `2·tiny`. The old
    core split the Γ gram into `a·k` and `k/a`, and the reciprocal's backward is
    `-1/a² ≈ 1e75`: every gradient became non-finite while the loss stayed finite.
    The kernel is called directly because `run()`'s RMSNorm makes its last position
    scale-invariant, which hides the failure.
    """
    layer = KDA(32, 2, 16, n_kv_heads=1, chunk=8)
    with torch.no_grad():
        layer.a_bias.fill_(50.0)  # alpha = exp(-softplus(50)) is far below the floor
    x = torch.randn(1, 8, 32)
    q, k, v, alpha, beta = layer._project(x)
    assert float(alpha.detach().min()) == pytest.approx(layer.alpha_floor)
    alpha.retain_grad()
    groups = layer.n_heads // layer.n_kv_heads
    out, state = layer._chunkwise(
        q.transpose(1, 2),
        k.repeat_interleave(groups, dim=2).transpose(1, 2),
        v.repeat_interleave(groups, dim=2).transpose(1, 2),
        alpha.transpose(1, 2),
        beta.transpose(1, 2),
    )
    assert torch.isfinite(out).all() and torch.isfinite(state).all()
    (out.square().sum() + state.square().sum()).backward()
    assert alpha.grad is not None and torch.isfinite(alpha.grad).all()
    for name, parameter in layer.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name


def test_the_masterpiece_checkpoint_has_a_finite_sft_backward() -> None:
    """The reported blocker: one SFT step from the pretrain checkpoint, every grad finite.

    The checkpoint's decay saturates the alpha floor for a large share of channels, so
    this is a real-data version of the floor-pinned chunk above. Skipped when the
    200 MB checkpoint is not on this machine.
    """
    from dormouse_train.config_load import load_config
    from dormouse_train.train.checkpoint import load

    root = Path(__file__).parents[1]
    checkpoint = root / "runs" / "masterpiece" / "ckpt.pt"
    if not checkpoint.exists():
        pytest.skip("runs/masterpiece/ckpt.pt is not present")
    config = load_config(root / "configs" / "archive" / "sft_masterpiece.toml")
    torch.manual_seed(1)
    model = DormouseModel(config.model, grad_checkpoint=False)
    model.load_state_dict(load(checkpoint).model)
    x = torch.randint(0, 1000, (1, config.model.seq_len))
    model.loss(x, x.clone()).backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
    #: The KDA decay is the reported fault: it must have received a finite gradient.
    assert model.blocks[0].attn.a_bias.grad is not None  # type: ignore[attr-defined]
    assert torch.isfinite(model.blocks[0].attn.a_bias.grad).all()  # type: ignore[attr-defined]


def test_a_fast_chunk_decay_is_clamped_before_it_underflows() -> None:
    """alpha ~ 0.05 over a 64-token chunk would be 1e-83, so the floor lifts it first."""
    layer = KDA(
        D_MODEL,
        HEADS,
        HEAD_DIM,
        n_kv_heads=KV_HEADS,
        c_lat=8,
        chunk=64,
        device=torch.device("cpu"),
    )
    with torch.no_grad():
        layer.a_bias.fill_(2.944)  # softplus(2.944) ~ 2.996, so alpha ~ 0.05 before the clamp
    out, state = layer.run(torch.randn(1, 64, D_MODEL))
    assert torch.isfinite(out).all() and torch.isfinite(state).all()
    assert float(layer._project(torch.randn(1, 64, D_MODEL))[3].min()) == pytest.approx(
        layer.alpha_floor
    )


def test_a_zero_state_is_the_current_chunk_path() -> None:
    """`state0=0` must be the literal `S_0` the chunk form already had."""
    layer = kda_layer()
    q, k, v, alpha, beta = kernel_inputs(seed=7)
    base, base_state = layer._chunks(
        split_chunks(q),
        split_chunks(k),
        split_chunks(v),
        split_chunks(alpha),
        beta.reshape(2, HEADS, SEQ // CHUNK, CHUNK),
    )
    zero, zero_state = layer._chunks(
        split_chunks(q),
        split_chunks(k),
        split_chunks(v),
        split_chunks(alpha),
        beta.reshape(2, HEADS, SEQ // CHUNK, CHUNK),
        state0=torch.zeros_like(base_state),
    )
    assert torch.equal(base, zero)
    assert torch.equal(base_state, zero_state)


def test_two_carried_chunks_match_one_recurrent_run() -> None:
    """Offline recurrence: the second half starts from the first half's S."""
    layer = kda_layer()
    q, k, v, alpha, beta = kernel_inputs(seed=8)
    half = SEQ // 2
    first, state = layer.recurrent(
        q[:, :, :half], k[:, :, :half], v[:, :, :half], alpha[:, :, :half], beta[:, :, :half]
    )
    second, carried = layer.recurrent(
        q[:, :, half:],
        k[:, :, half:],
        v[:, :, half:],
        alpha[:, :, half:],
        beta[:, :, half:],
        state0=state,
    )
    want, want_state = layer.recurrent(q, k, v, alpha, beta)
    assert torch.allclose(torch.cat([first, second], dim=2), want, atol=1e-10)
    assert torch.allclose(carried, want_state, atol=1e-10)


def test_the_chunkwise_path_carries_state_across_calls() -> None:
    """Two `_chunkwise` calls with a carried S equal one run over both halves."""
    layer = kda_layer()
    q, k, v, alpha, beta = kernel_inputs(seed=9)
    whole, whole_state = layer._chunkwise(q, k, v, alpha, beta)
    first, state = layer._chunkwise(
        q[:, :, :CHUNK], k[:, :, :CHUNK], v[:, :, :CHUNK], alpha[:, :, :CHUNK], beta[:, :, :CHUNK]
    )
    second, carried = layer._chunkwise(
        q[:, :, CHUNK:],
        k[:, :, CHUNK:],
        v[:, :, CHUNK:],
        alpha[:, :, CHUNK:],
        beta[:, :, CHUNK:],
        state0=state,
    )
    assert torch.allclose(torch.cat([first, second], dim=2), whole, atol=1e-10)
    assert torch.allclose(carried, whole_state, atol=1e-10)


def test_the_carried_state_carries_gradient() -> None:
    """A loss on the write must reach an external state0, not stop at it."""
    layer = kda_layer()
    q, k, v, alpha, beta = kernel_inputs(batch=1, seed=10)
    state0 = torch.zeros(1, HEADS, HEAD_DIM, HEAD_DIM, dtype=torch.float64, requires_grad=True)
    out, _ = layer._chunks(
        split_chunks(q),
        split_chunks(k),
        split_chunks(v),
        split_chunks(alpha),
        beta.reshape(1, HEADS, SEQ // CHUNK, CHUNK),
        state0=state0,
    )
    out.square().sum().backward()
    assert state0.grad is not None
    assert torch.isfinite(state0.grad).all()
    assert state0.grad.abs().sum() > 0


def test_the_alpha_floor_keeps_a_chunk_product_representable() -> None:
    from dormouse_train.model.kda import representable_alpha_floor

    for chunk in (8, 16, 32, 64):
        floor = representable_alpha_floor(chunk)
        assert floor**chunk > float(torch.finfo(torch.float32).tiny)
    assert representable_alpha_floor(1) >= 1e-6


def test_a_collapsing_decay_is_clamped_not_refused() -> None:
    layer = KDA(32, 2, 16, n_kv_heads=1, chunk=8)
    layer.a_up.weight.data.fill_(0.0)
    layer.a_bias.data.fill_(50.0)
    x = torch.randn(1, 8, 32)
    out, state = layer.run(x)
    assert torch.isfinite(out).all() and torch.isfinite(state).all()
    assert float(layer._project(x)[3].min()) == pytest.approx(layer.alpha_floor)


def test_the_alpha_clamp_counter_is_per_forward() -> None:
    """A clamp in one forward must not be reported again by the next, clean one."""
    from dormouse_core.counters import Counters

    layer = KDA(32, 2, 16, n_kv_heads=1, chunk=8)
    counters = Counters()
    with torch.no_grad():
        layer.a_bias.fill_(50.0)
    layer.run(torch.randn(1, 8, 32), counters)
    assert counters.snapshot().get("alpha_clamped") == 1
    with torch.no_grad():
        layer.a_bias.fill_(-4.0)
    layer.run(torch.randn(1, 8, 32), counters)
    assert counters.snapshot().get("alpha_clamped") == 1


def test_a_clamp_survives_the_next_eager_forward() -> None:
    """The evaluation forward clears the per-forward flag, so a probe after it reports nothing.

    This is how a run decays at the floor for a billion tokens with nothing in the log: the
    training step clamps, then the held-out forward resets the flag, then the probe reads zero.
    """
    from dormouse_train.model.clamp import alpha_clamped, reset_alpha_clamped

    layer = KDA(
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        chunk=8,
        device="cpu",
    )
    layer._alpha_floor_hit = torch.ones((), dtype=torch.bool)
    layer._alpha_floor_seen = torch.ones((), dtype=torch.bool)
    # An eager forward reads and clears the per-forward flag.
    layer._alpha_floor_hit.zero_()
    assert bool(alpha_clamped(type("M", (), {"modules": lambda self: iter([layer])})()))
    reset_alpha_clamped(type("M", (), {"modules": lambda self: iter([layer])})())
    assert not bool(alpha_clamped(type("M", (), {"modules": lambda self: iter([layer])})()))


def _backward_nodes(root: torch.Tensor) -> list[str]:
    """Every autograd node reachable from `root`, by class name."""
    names: list[str] = []
    seen: set[int] = set()
    stack = [root.grad_fn]
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        names.append(type(node).__name__)
        stack.extend(fn for fn, _ in node.next_functions)
    return names


def test_the_chunk_loop_does_not_select_per_chunk() -> None:
    """`t[..., i, :, :]` per chunk is a SelectBackward each: backward zero-fills the
    full tensor and scatters the chunk into it, thousands of launches per eager
    step. The loop reads every chunk exactly once, so the slices are hoisted to
    `unbind`: one stack per tensor, and the node count stops scaling with chunks.
    """
    layer = kda_layer()
    q, k, v, alpha, beta = kernel_inputs(seed=11)
    leaves = [t.clone().requires_grad_(True) for t in (q, k, v, alpha, beta)]
    out, state = layer._chunks(
        split_chunks(leaves[0]),
        split_chunks(leaves[1]),
        split_chunks(leaves[2]),
        split_chunks(leaves[3]),
        leaves[4].reshape(2, HEADS, SEQ // CHUNK, CHUNK),
    )
    names = _backward_nodes(out.sum() + state.sum())
    #: Only `a[..., -1, :]` outside the loop is a select; the loop contributes none.
    assert names.count("SelectBackward0") <= 1


def test_grouped_decay_broadcasts_within_each_group() -> None:
    """SDA group-16 form: one learned gate per group, constant over its channels."""
    layer = kda_layer(decay_groups=2)
    assert layer.a_up.out_features == HEADS * 2
    assert layer.a_bias.shape == (HEADS, 2)
    x = torch.randn(2, SEQ, D_MODEL, dtype=torch.float64)
    work = layer._decay_work(x).reshape(2, SEQ, HEADS, 2, HEAD_DIM // 2)
    assert torch.equal(work[..., :, 0:1].expand_as(work), work)
    _, _, _, alpha, _ = layer._project(x)
    grouped = alpha.reshape(2, SEQ, HEADS, 2, HEAD_DIM // 2)
    assert torch.equal(grouped[..., :, 0:1].expand_as(grouped), grouped)


def test_grouped_decay_chunk_matches_the_recurrent_rule() -> None:
    layer = kda_layer(decay_groups=4)
    x = torch.randn(2, SEQ, D_MODEL, dtype=torch.float64)
    q, k, v, alpha, beta = layer._project(x)
    groups = HEADS // KV_HEADS
    k = k.repeat_interleave(groups, dim=2)
    v = v.repeat_interleave(groups, dim=2)
    chunked, chunk_state = layer._chunkwise(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        alpha.transpose(1, 2),
        beta.transpose(1, 2),
    )
    looped, loop_state = layer.recurrent(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        alpha.transpose(1, 2),
        beta.transpose(1, 2),
    )
    assert torch.allclose(chunked, looped, atol=1e-10, rtol=1e-10)
    assert torch.allclose(chunk_state, loop_state, atol=1e-10, rtol=1e-10)


def test_grouped_decay_keeps_paired_init_weights_aligned() -> None:
    """The smaller grouped a_up must not shift the RNG stream for shared params."""
    torch.manual_seed(3)
    plain = kda_layer()
    torch.manual_seed(3)
    grouped = kda_layer(decay_groups=2)
    for name in ("a_down", "gate", "beta", "proj"):
        left = getattr(plain, name).weight
        right = getattr(grouped, name).weight
        assert torch.equal(left, right), name
    assert torch.equal(plain.conv.weight, grouped.conv.weight)
    assert torch.equal(plain.head_norm, grouped.head_norm)


def test_grouped_decay_refuses_a_non_divisor() -> None:
    with pytest.raises(LoudError):
        kda_layer(decay_groups=3)


def test_the_bf16_fla_path_is_default_with_an_env_escape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dormouse_train.model.kda import _bf16_fla_requested

    monkeypatch.delenv("DORMOUSE_KDA_BF16", raising=False)
    assert _bf16_fla_requested() is True
    monkeypatch.setenv("DORMOUSE_KDA_BF16", "0")
    assert _bf16_fla_requested() is False
    monkeypatch.setenv("DORMOUSE_KDA_BF16", "1")
    assert _bf16_fla_requested() is True


def test_broadcast_log_decay_gradient_sums_each_group() -> None:
    from dormouse_train.model.kda import _BroadcastLogDecay

    raw = torch.randn(2, 5, 3, 4, dtype=torch.float64, requires_grad=True)
    want_input = raw.detach().clone().requires_grad_(True)
    want = (-F.softplus(want_input)).repeat_interleave(4, dim=-1)
    got = _BroadcastLogDecay.apply(raw, 4)
    assert torch.allclose(got, want, atol=1e-12, rtol=1e-12)
    grad = torch.randn_like(want)
    (got_grad,) = torch.autograd.grad(got, raw, grad)
    (want_grad,) = torch.autograd.grad(want, want_input, grad)
    assert torch.allclose(got_grad, want_grad, atol=1e-10, rtol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="RMS gate kernel needs CUDA")
def test_rms_gate_backward_fuses_weight_gradient() -> None:
    """The fused dx/dgate/weight backward matches the explicit bf16-rounded formula."""
    from dormouse_train.model.kda import _RmsGate

    torch.manual_seed(5)
    device = torch.device("cuda")
    batch, seq, heads, dim = 1, 8, 4, 64
    out = torch.randn(
        batch, seq, heads, dim, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    gate = torch.randn_like(out, requires_grad=True)
    weight = torch.randn(dim, device=device, dtype=torch.float32, requires_grad=True)
    dy = torch.randn_like(out)
    got = _RmsGate.apply(out, gate, weight, 1e-6)
    got.backward(dy)
    x = out.float()
    g = gate.float()
    w = weight.float()
    d = dy.float()
    r = 1.0 / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6)
    n = x * r * w
    nb = n.bfloat16().float()
    s = torch.sigmoid(g)
    sb = s.bfloat16().float()
    dn = d * sb
    want_dg = d * nb * sb * (1.0 - sb)
    dot = (dn * n).sum(-1, keepdim=True)
    want_dx = r * w * dn - (r * r * x / dim) * dot
    want_dw = (dn * x * r).sum(dim=(0, 1, 2))
    assert torch.equal(got, (nb * sb).bfloat16())
    assert torch.allclose(out.grad.float(), want_dx, atol=2e-2, rtol=2e-2)
    assert torch.allclose(gate.grad.float(), want_dg, atol=2e-2, rtol=2e-2)
    assert torch.allclose(weight.grad.float(), want_dw, atol=2e-2, rtol=2e-2)


def test_conv_carry_matches_one_full_window() -> None:
    """KDA `state0` + `conv0` carry across chunks equals one forward over both."""
    torch.manual_seed(41)
    layer = KDA(D_MODEL, HEADS, HEAD_DIM, n_kv_heads=KV_HEADS, c_lat=8, chunk=CHUNK)
    layer.train()
    x = torch.randn(2, SEQ * 2, D_MODEL, requires_grad=True)
    width = layer.conv.kernel_size[0] - 1
    full, full_state = layer.run(x)
    first, state = layer.run(x[:, :SEQ])
    conv = layer.project(x[:, :SEQ])[:, -width:]
    second, carried = layer.run(x[:, SEQ:], None, state, conv)
    got = torch.cat((first, second), dim=1)
    #: fp32 chunk carry equals the full window up to reduction-order noise across CPU
    #: BLAS builds (values ~0.06, so 1e-10 was tighter than one ulp on the CI host).
    assert torch.allclose(got, full, atol=5e-6, rtol=5e-6)
    assert torch.allclose(carried, full_state, atol=5e-6, rtol=5e-6)
    weight = torch.randn_like(full)
    got_grads = torch.autograd.grad(
        (got * weight).sum(), [x, *layer.parameters()], allow_unused=True
    )
    full_grads = torch.autograd.grad(
        (full * weight).sum(), [x, *layer.parameters()], allow_unused=True
    )
    for a, b in zip(got_grads, full_grads, strict=True):
        if a is not None and b is not None:
            assert torch.allclose(a, b, atol=2e-4, rtol=2e-4)
