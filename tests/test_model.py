"""The S1 stack: shapes, causality, finite gradients, the 100M budget, the tied head.

The checks are the ones a dense stack can fail silently:

* logits must exist for every position, and moving a later token must not change an
  earlier logit — with RoPE rotating by absolute position, the causal mask is the
  only thing tying `logit_t` to `s <= t`;
* every parameter must get a finite gradient, and the tied head must be one matrix,
  not two copies that drift apart;
* the shipped 18-layer recipe must land in the 95-115M band the run is quoted at;
* the initial loss must sit near `ln(vocab)` - a unit-variance token table tied to
  the head starts at 580 instead of 10.4 and is silent in every shape check;
* the chunked loss must equal one full cross-entropy, otherwise the cheaper path is
  a different objective.

The 100M config below uses three key/value heads. The shipped
`configs/train_100m_gqa.toml` says `n_kv_heads = 2` for 9 query heads, which no GQA
tiling allows; `test_a_head_split_that_does_not_tile_is_refused` pins that refusal
so the TOML cannot enter a run silently.
"""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch.nn import functional as F

from dormouse_train.config import ModelConfig
from dormouse_train.model import GQA, KDA, DormouseModel, SwiGLU

SMALL = ModelConfig(
    layers=2,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=256,
    vocab=512,
    seq_len=64,
)

#: 18L x 576, 9 heads x 64, 3 KV heads - 106.5M parameters.
BIG = ModelConfig(
    layers=18,
    d_model=576,
    n_heads=9,
    n_kv_heads=3,
    head_dim=64,
    d_ffn=2304,
    vocab=32768,
    seq_len=8192,
)


MSA2_SMALL = ModelConfig(
    layers=2,
    d_model=256,
    n_heads=4,
    n_kv_heads=2,
    head_dim=64,
    d_ffn=64,
    vocab=128,
    seq_len=64,
    attn_pattern=("msa2",),
    msa2_top_k=1,
    msa2_kl_coeff=0.1,
)


def test_msa2_pattern_runs_forward_backward_and_reports_counter() -> None:
    torch.manual_seed(3)
    model = DormouseModel(MSA2_SMALL, grad_checkpoint=True)
    counters = Counters()
    x = torch.randint(0, MSA2_SMALL.vocab, (1, 64))
    y = torch.randint(0, MSA2_SMALL.vocab, (1, 64))
    loss = model.loss(x, y, counters=counters)
    assert torch.isfinite(loss)
    assert counters.counts["msa2_fwd"] == 2 * 64
    loss.backward()
    for name, param in model.named_parameters():
        if ".attn." in name and param.requires_grad:
            assert param.grad is not None and torch.isfinite(param.grad).all(), name


def test_msa2_runs_under_attnres_with_unckpt_attn() -> None:
    torch.manual_seed(4)
    cfg = dataclasses.replace(
        MSA2_SMALL,
        seq_len=128,
        msa2_top_k=2,
        attnres=True,
        msa2_kl_coeff=0.1,
        unckpt_attn="msa2",
        unckpt_mlp="msa2",
    )
    model = DormouseModel(cfg, grad_checkpoint=True)
    x = torch.randint(0, cfg.vocab, (1, cfg.seq_len))
    y = torch.randint(0, cfg.vocab, (1, cfg.seq_len))
    loss = model.loss(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    grad = dict(model.named_parameters())["blocks.1.attn.q_i_proj.weight"].grad
    assert grad is not None and grad.abs().sum() > 0


def test_forward_returns_logits_for_every_position() -> None:
    torch.manual_seed(0)
    model = DormouseModel(SMALL)
    x = torch.randint(0, SMALL.vocab, (2, 16))
    assert model(x).shape == (2, 16, SMALL.vocab)


def test_a_later_token_cannot_change_an_earlier_logit() -> None:
    """Position 15 is invisible to positions 0..14, by the mask alone."""
    torch.manual_seed(1)
    model = DormouseModel(SMALL)
    x = torch.randint(0, SMALL.vocab, (1, 16))
    before = model(x)
    moved = x.clone()
    moved[:, -1] = (moved[:, -1] + 1) % SMALL.vocab
    after = model(moved)
    assert torch.equal(before[:, :-1], after[:, :-1])
    assert not torch.equal(before[:, -1], after[:, -1])


def test_every_parameter_gets_a_finite_gradient() -> None:
    torch.manual_seed(2)
    model = DormouseModel(SMALL)
    x = torch.randint(0, SMALL.vocab, (2, 16))
    y = torch.randint(0, SMALL.vocab, (2, 16))
    model.loss(x, y).backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


def test_the_forward_reports_gqa() -> None:
    torch.manual_seed(3)
    model = DormouseModel(SMALL)
    counters = Counters()
    model(torch.randint(0, SMALL.vocab, (2, 16)), counters)
    assert counters.counts["gqa_fwd"] == 2 * 16 * SMALL.layers


def test_the_chunked_loss_matches_one_full_cross_entropy() -> None:
    torch.manual_seed(4)
    model = DormouseModel(SMALL)
    x = torch.randint(0, SMALL.vocab, (2, 16))
    y = torch.randint(0, SMALL.vocab, (2, 16))
    want = F.cross_entropy(model(x).reshape(-1, SMALL.vocab), y.reshape(-1))
    # chunk=7 over 32 tokens exercises five chunks, not the single-chunk path.
    assert torch.allclose(model.loss(x, y, chunk=7), want, atol=1e-5)


def test_chunked_slice_loss_matches_one_call_per_slice() -> None:
    """The shared head pass must return the whole mean and each slice's own mean."""
    import torch.nn as nn

    from dormouse_train.model.loss import chunked_loss, chunked_slice_loss

    torch.manual_seed(6)
    head = nn.Linear(8, 16, bias=False)
    hidden = torch.randn(32, 8)
    targets = torch.randint(0, 16, (32,))
    weights = (torch.rand(32) > 0.3).float()
    for mask in (None, weights):
        total, pieces = chunked_slice_loss(head, hidden, targets, width=8, weights=mask, chunk=16)
        assert torch.allclose(
            total, chunked_loss(head, hidden, targets, weights=mask, chunk=16), atol=1e-6
        )
        for index, piece in enumerate(pieces):
            rows = slice(index * 8, (index + 1) * 8)
            want = chunked_loss(
                head, hidden[rows], targets[rows], weights=None if mask is None else mask[rows]
            )
            assert torch.allclose(piece, want, atol=1e-6)


def test_the_initial_loss_starts_near_the_uniform_floor() -> None:
    torch.manual_seed(5)
    model = DormouseModel(SMALL)
    x = torch.randint(0, SMALL.vocab, (2, 16))
    y = torch.randint(0, SMALL.vocab, (2, 16))
    with torch.no_grad():
        loss = float(model.loss(x, y))
    floor = math.log(SMALL.vocab)
    assert 0.8 * floor <= loss <= 1.5 * floor, (loss, floor)


def test_the_100m_stack_holds_the_declared_parameter_budget() -> None:
    model = DormouseModel(BIG)
    total = sum(param.numel() for param in model.parameters())
    assert 95_000_000 <= total <= 115_000_000, total


def test_the_head_and_the_token_table_share_one_matrix() -> None:
    model = DormouseModel(SMALL)
    assert model.head.weight is model.embed.weight
    assert model.head.weight.data_ptr() == model.embed.weight.data_ptr()


def test_gqa_without_rope_leaves_q_and_k_unrotated() -> None:
    """`rope=False` skips `_rotate`; RoPE still rotates the same projections."""
    torch.manual_seed(8)
    x = torch.randn(2, 16, 64)
    nope = GQA(64, 4, 2, 16, max_seq=16, rope=False)
    q, k, v = nope._project(x)
    assert torch.equal(q, nope.q_proj(x).view(2, 16, 4, 16).transpose(1, 2))
    assert torch.equal(k, nope.k_proj(x).view(2, 16, 2, 16).transpose(1, 2))
    assert torch.equal(v, nope.v_proj(x).view(2, 16, 2, 16).transpose(1, 2))

    rope = GQA(64, 4, 2, 16, max_seq=16, rope=True)
    rope.load_state_dict(nope.state_dict())
    _, rotated, _ = rope._project(x)
    assert not torch.equal(rotated, k)


def test_nope_attention_matches_the_unrotated_reference() -> None:
    torch.manual_seed(9)
    gqa = GQA(64, 4, 2, 16, max_seq=16, rope=False)
    x = torch.randn(1, 16, 64)
    q, k, v = gqa._project(x)
    want = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=gqa.scale, enable_gqa=True)
    want = gqa.o_proj(want.transpose(1, 2).reshape(1, 16, 64))
    assert torch.allclose(gqa(x), want, atol=1e-6)


def test_long_sequence_without_rope_is_refused_before_the_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """seq > max_seq refuses even with rope=False and a CUDA-like fast-path input."""
    from dormouse_train.model import gqa as gqa_module

    class _CudaLike(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    monkeypatch.setattr(gqa_module, "_FLA_UNAVAILABLE", set())
    monkeypatch.setattr(gqa_module, "_fla_available", lambda q: False)
    gqa = GQA(64, 4, 2, 64, max_seq=4, rope=False).to(torch.bfloat16)
    x = torch.randn(1, 8, 64, dtype=torch.bfloat16).as_subclass(_CudaLike)
    with pytest.raises(LoudError, match="exceeds max_seq=4"):
        gqa(x)


def test_causal_attention_falls_back_to_math_when_fla_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Triton/FLA failure must fall back to MATH SDPA, as the docstring promises."""
    from dormouse_train.model import gqa as gqa_module

    def failing(*args: object, **kwargs: object) -> torch.Tensor:
        raise RuntimeError("triton kernel failed")

    monkeypatch.setattr(gqa_module, "_FLA_UNAVAILABLE", set())
    monkeypatch.setattr(gqa_module, "_fla_available", lambda q: True)
    monkeypatch.setattr(gqa_module, "_fla_attention", failing)
    q = torch.randn(1, 2, 128, 8)
    k = torch.randn(1, 2, 128, 8)
    v = torch.randn(1, 2, 128, 8)
    scale = 8**-0.5
    out = gqa_module._causal_attention(q, k, v, scale=scale, enable_gqa=False)
    want = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
    assert torch.allclose(out, want, atol=1e-6)


def test_fla_available_checks_head_dim_not_sequence_length() -> None:
    """`q` is `[b, h, s, d]`: the fast-path gate reads head_dim (last axis), not seq."""
    from dormouse_train.model import gqa as gqa_module

    class _Stub:
        def __init__(self, shape: tuple[int, ...], cuda: bool) -> None:
            self.shape = shape
            self.is_cuda = cuda
            self.dtype = torch.bfloat16
            self.device = torch.device("cuda:0" if cuda else "cpu")

    assert gqa_module._fla_available(_Stub((1, 2, 16, 128), True)) is True
    assert gqa_module._fla_available(_Stub((1, 2, 16, 64), True)) is True
    assert gqa_module._fla_available(_Stub((1, 2, 128, 8), True)) is False
    assert gqa_module._fla_available(_Stub((1, 2, 16, 128), False)) is False


def test_fla_failure_pins_the_device_to_math_sdpa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One Triton/FLA failure is sticky: later steps on that device skip FLA."""
    from dormouse_train.model import gqa as gqa_module

    calls: list[int] = []

    def failing(*args: object, **kwargs: object) -> torch.Tensor:
        calls.append(1)
        raise RuntimeError("triton kernel failed")

    monkeypatch.setattr(gqa_module, "_FLA_UNAVAILABLE", set())
    monkeypatch.setattr(gqa_module, "_fla_available", lambda q: True)
    monkeypatch.setattr(gqa_module, "_fla_attention", failing)
    q = torch.randn(1, 2, 8, 16)
    k = torch.randn(1, 2, 8, 16)
    v = torch.randn(1, 2, 8, 16)
    scale = 16**-0.5
    first = gqa_module._causal_attention(q, k, v, scale=scale, enable_gqa=False)
    second = gqa_module._causal_attention(q, k, v, scale=scale, enable_gqa=False)
    want = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
    assert len(calls) == 1
    assert torch.equal(first, second)
    assert torch.allclose(first, want, atol=1e-6)


def test_fla_fallback_does_not_swallow_fatal_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OOM/MemoryError propagate instead of pinning the device to MATH SDPA."""
    from dormouse_train.model import gqa as gqa_module

    q = torch.randn(1, 2, 8, 16)
    k = torch.randn(1, 2, 8, 16)
    v = torch.randn(1, 2, 8, 16)
    for fatal in (MemoryError("oom"), torch.cuda.OutOfMemoryError("cuda oom")):
        unavailable: set[torch.device] = set()
        monkeypatch.setattr(gqa_module, "_FLA_UNAVAILABLE", unavailable)
        monkeypatch.setattr(gqa_module, "_fla_available", lambda q: True)

        def failing(*args: object, _fatal: BaseException = fatal, **kwargs: object) -> torch.Tensor:
            raise _fatal

        monkeypatch.setattr(gqa_module, "_fla_attention", failing)
        with pytest.raises(type(fatal)):
            gqa_module._causal_attention(q, k, v, scale=16**-0.5, enable_gqa=False)
        assert unavailable == set()


def test_forward_fast_path_does_not_swallow_fatal_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The forward fast path re-raises MemoryError and leaves the device unstuck."""
    from dormouse_train.model import gqa as gqa_module

    class _CudaLike(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def fatal(*args: object, **kwargs: object) -> torch.Tensor:
        raise MemoryError("oom")

    unavailable: set[torch.device] = set()
    monkeypatch.setattr(gqa_module, "_FLA_UNAVAILABLE", unavailable)
    monkeypatch.setattr(gqa_module, "_fla_available", lambda q: True)
    monkeypatch.setattr(gqa_module, "_fla_attn_bshd", fatal)
    gqa = GQA(64, 4, 2, 64, max_seq=4, rope=False).to(torch.bfloat16)
    x = torch.randn(1, 4, 64, dtype=torch.bfloat16).as_subclass(_CudaLike)
    with pytest.raises(MemoryError):
        gqa(x)
    assert unavailable == set()


def test_tuned_ready_reraises_fatal_capability_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A capability-query OOM propagates; a non-fatal driver error still caches False."""
    from dormouse_train.model import gqa as gqa_module

    class _CudaLike(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    monkeypatch.setattr(gqa_module, "_TUNED_ON", True)
    monkeypatch.setattr(gqa_module, "_TUNED_READY", {})
    q = torch.randn(1, 2, 8, 64, dtype=torch.bfloat16).as_subclass(_CudaLike)

    def oom(device: object) -> tuple[int, int]:
        raise torch.cuda.OutOfMemoryError("cuda oom")

    monkeypatch.setattr(torch.cuda, "get_device_capability", oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        gqa_module._tuned_ready(q)
    assert gqa_module._TUNED_READY == {}

    def driver_error(device: object) -> tuple[int, int]:
        raise RuntimeError("driver query failed")

    monkeypatch.setattr(torch.cuda, "get_device_capability", driver_error)
    assert gqa_module._tuned_ready(q) is False
    assert gqa_module._TUNED_READY


def test_the_arch_flags_reach_every_block() -> None:
    torch.manual_seed(10)
    config = dataclasses.replace(SMALL, rope=False, ffn_act="situ")
    model = DormouseModel(config)
    for block in model.blocks:
        assert block.attn.rope is False
        assert block.mlp.act == "situ"
    logits = model(torch.randint(0, SMALL.vocab, (2, 16)))
    assert torch.isfinite(logits).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SDPA backend determinism needs CUDA")
def test_gqa_backward_is_repeatable_on_cuda() -> None:
    """The same GQA forward/backward twice must hand back bitwise-equal gradients.

    The default Flash/Efficient SDPA backward accumulates dQ with atomics, which made
    two identical training runs drift; the deterministic backend selection must hold.
    """
    torch.manual_seed(11)
    gqa = GQA(256, 4, 2, 64, max_seq=512).to("cuda").to(torch.bfloat16)
    x = torch.randn(1, 512, 256, device="cuda", dtype=torch.bfloat16) * 0.1

    def grads() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        gqa.zero_grad(set_to_none=True)
        inp = x.detach().clone().requires_grad_(True)
        out = gqa(inp)
        out.float().pow(2).mean().backward()
        assert inp.grad is not None
        return inp.grad.detach().clone(), {
            name: p.grad.detach().clone()
            for name, p in gqa.named_parameters()
            if p.grad is not None
        }

    first_in, first = grads()
    second_in, second = grads()
    assert torch.equal(first_in, second_in)
    assert first.keys() == second.keys()
    for name in first:
        assert torch.equal(first[name], second[name]), name


def test_an_unknown_ffn_act_is_refused() -> None:
    with pytest.raises(LoudError, match="not a gate activation"):
        SwiGLU(64, 256, act="gelu")


def test_a_head_split_that_does_not_tile_is_refused() -> None:
    """The shipped TOML's 9 query / 2 KV pair is not a GQA geometry."""
    with pytest.raises(LoudError, match="does not tile"):
        GQA(576, 9, 2, 64, max_seq=8)


def test_gradient_checkpointing_matches_the_eager_step() -> None:
    """Recompute the blocks, not the mathematics: loss and every gradient agree."""
    torch.manual_seed(6)
    eager = DormouseModel(SMALL)
    recomputed = DormouseModel(SMALL, grad_checkpoint=True)
    recomputed.load_state_dict(eager.state_dict())
    x = torch.randint(0, SMALL.vocab, (2, 16))
    y = torch.randint(0, SMALL.vocab, (2, 16))

    eager.loss(x, y).backward()
    recomputed.loss(x, y).backward()

    for name, param in eager.named_parameters():
        other = dict(recomputed.named_parameters())[name]
        assert other.grad is not None, name
        assert torch.allclose(param.grad, other.grad, atol=1e-6), name


def test_gradient_checkpointing_reports_every_block() -> None:
    torch.manual_seed(7)
    model = DormouseModel(SMALL, grad_checkpoint=True)
    counters = Counters()
    model(torch.randint(0, SMALL.vocab, (2, 16)), counters)
    assert counters.counts["ckpt_blocks"] == SMALL.layers


#: 2 KDA layers, seq 16 = two sleep chunks of 8, each one KDA chunk.
SLEEP = ModelConfig(
    layers=2,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=512,
    seq_len=16,
    attn_pattern=("kda", "kda"),
    c_lat=8,
    kda_chunk=8,
)


def test_sleep_off_is_the_unchunked_loss() -> None:
    """`sleep_chunks=0` is the anchor: the old single-window objective, bit for bit."""
    torch.manual_seed(11)
    model = DormouseModel(SLEEP)
    x = torch.randint(0, SLEEP.vocab, (2, SLEEP.seq_len))
    y = torch.randint(0, SLEEP.vocab, (2, SLEEP.seq_len))
    want = F.cross_entropy(model(x).reshape(-1, SLEEP.vocab), y.reshape(-1))
    assert torch.allclose(model.loss(x, y), want, atol=1e-6)


def test_one_sleep_chunk_is_the_unchunked_path() -> None:
    torch.manual_seed(12)
    DormouseModel(SLEEP)
    x = torch.randint(0, SLEEP.vocab, (2, SLEEP.seq_len))
    y = torch.randint(0, SLEEP.vocab, (2, SLEEP.seq_len))
    off = DormouseModel(dataclasses.replace(SLEEP, sleep_chunks=0))
    one = DormouseModel(dataclasses.replace(SLEEP, sleep_chunks=1))
    one.load_state_dict(off.state_dict())
    assert torch.allclose(one.loss(x, y), off.loss(x, y), atol=1e-6)


def test_two_sleep_chunks_match_an_explicit_carried_recurrence() -> None:
    torch.manual_seed(13)
    model = DormouseModel(dataclasses.replace(SLEEP, sleep_chunks=2))
    x = torch.randint(0, SLEEP.vocab, (2, SLEEP.seq_len))
    y = torch.randint(0, SLEEP.vocab, (2, SLEEP.seq_len))
    size = SLEEP.seq_len // 2
    states: list[torch.Tensor | None] | None = None
    total = torch.zeros(())
    for start in range(0, SLEEP.seq_len, size):
        out: list[torch.Tensor | None] = []
        hidden = model._hidden(x[:, start : start + size], state=states, state_out=out)
        states = out
        total = total + F.cross_entropy(
            model.head(hidden).reshape(-1, SLEEP.vocab),
            y[:, start : start + size].reshape(-1),
            reduction="sum",
        )
    want = total / x.numel()
    assert torch.allclose(model.loss(x, y), want, atol=1e-5)


def test_the_second_chunk_reads_the_first_chunks_state() -> None:
    """Perturbing chunk 0 must move chunk 1's hidden stream through S."""
    torch.manual_seed(14)
    model = DormouseModel(dataclasses.replace(SLEEP, sleep_chunks=2))
    x = torch.randint(0, SLEEP.vocab, (1, SLEEP.seq_len))
    size = SLEEP.seq_len // 2

    first: list[torch.Tensor | None] = []
    model._hidden(x[:, :size], state=None, state_out=first)
    before = model._hidden(x[:, size:], state=first, state_out=[])

    moved = x.clone()
    moved[0, 0] = (moved[0, 0] + 1) % SLEEP.vocab
    second: list[torch.Tensor | None] = []
    model._hidden(moved[:, :size], state=None, state_out=second)
    after = model._hidden(moved[:, size:], state=second, state_out=[])
    assert not torch.equal(before, after)


def test_gradient_reaches_the_first_chunk_through_the_state() -> None:
    """A loss on chunk 1 alone must still reach chunk 0's KDA parameters."""
    torch.manual_seed(15)
    model = DormouseModel(dataclasses.replace(SLEEP, sleep_chunks=2))
    x = torch.randint(0, SLEEP.vocab, (1, SLEEP.seq_len))
    y = torch.randint(0, SLEEP.vocab, (1, SLEEP.seq_len))
    size = SLEEP.seq_len // 2
    out: list[torch.Tensor | None] = []
    model._hidden(x[:, :size], state=None, state_out=out)
    hidden = model._hidden(x[:, size:], state=out, state_out=[])
    F.cross_entropy(model.head(hidden).reshape(-1, SLEEP.vocab), y[:, size:].reshape(-1)).backward()
    first = model.blocks[0].attn
    assert isinstance(first, KDA)
    grads = [p.grad for p in first.parameters() if p.grad is not None]
    assert grads
    assert sum(float(g.abs().sum()) for g in grads) > 0


def test_the_sleep_path_reports_each_chunk_and_its_backward() -> None:
    torch.manual_seed(16)
    model = DormouseModel(dataclasses.replace(SLEEP, sleep_chunks=2))
    x = torch.randint(0, SLEEP.vocab, (2, SLEEP.seq_len))
    y = torch.randint(0, SLEEP.vocab, (2, SLEEP.seq_len))
    counters = Counters()
    model.loss(x, y, counters=counters).backward()
    assert counters.counts["sleep_fwd"] == 2 * 2
    assert counters.counts["sleep_bwd"] == 2 * 2
    counters.check()


def test_sleep_skips_a_chunk_with_no_assistant_target() -> None:
    """SFT + sleep: an empty chunk must not turn into a zero-denominator crash."""
    config = dataclasses.replace(SLEEP, sleep_chunks=2)
    model = DormouseModel(config)
    x = torch.randint(0, config.vocab, (1, config.seq_len))
    y = torch.randint(0, config.vocab, (1, config.seq_len))
    mask = torch.zeros(1, config.seq_len)
    mask[:, : config.seq_len // 2] = 1.0  # only the first sleep chunk is supervised
    assert torch.isfinite(model.loss(x, y, mask=mask))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused mix accumulation needs CUDA")
def test_attnres_shared_candidate_accumulation_matches_autograd() -> None:
    """Fusing the shared candidates' gradient accumulation must be bitwise equal."""
    from dormouse_train.model import attnres_mix

    torch.manual_seed(21)
    device = "cuda"
    batch, seq, width = 2, 32, 128
    q = torch.randn(width, device=device, dtype=torch.bfloat16, requires_grad=True)
    if not attnres_mix.can_accumulate(
        torch.empty((batch, seq, width), device=device, dtype=torch.bfloat16)
    ):
        pytest.skip("fused mix accumulation disabled or unsupported on this device")

    def run(shared: bool) -> tuple[torch.Tensor, ...]:
        torch.manual_seed(22)
        c0 = torch.randn(batch, seq, width, device=device, dtype=torch.bfloat16, requires_grad=True)
        c1 = torch.randn(batch, seq, width, device=device, dtype=torch.bfloat16, requires_grad=True)
        unique = torch.randn(
            batch, seq, width, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        s0 = attnres_mix.shared(c0) if shared else c0
        s1 = attnres_mix.shared(c1) if shared else c1
        running = unique
        total = running.float().square().sum()
        for step in range(4):
            mixed = attnres_mix.mix(q, [s0, s1, running, unique] if step % 2 else [s0, s1, running])
            total = total + mixed.float().square().sum()
            running = mixed + 0.01 * unique
        total = total + running.float().square().sum()
        grads = torch.autograd.grad(total, (q, c0, c1, unique))
        return (total.detach(), *grads)

    ref = run(False)
    got = run(True)
    assert torch.equal(ref[0], got[0])
    for want, have in zip(ref[1:], got[1:], strict=True):
        assert torch.equal(want, have)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="tuned FLA attention needs CUDA")
def test_tuned_gqa_attention_matches_fla_parallel_attn() -> None:
    """The 4-warp Blackwell wrapper must match FLA's default kernel path."""
    from fla.ops.attn import parallel_attn

    from dormouse_train.model import gqa as gqa_module

    torch.manual_seed(23)
    batch, seq, hq, heads, dim = 1, 128, 8, 2, 64
    q = torch.randn(batch, seq, hq, dim, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    k = torch.randn(batch, seq, heads, dim, device="cuda", dtype=torch.bfloat16).requires_grad_(
        True
    )
    v = torch.randn(batch, seq, heads, dim, device="cuda", dtype=torch.bfloat16).requires_grad_(
        True
    )
    if not gqa_module._tuned_ready(q):
        pytest.skip("tuned GQA wrapper does not apply on this device")
    weight = torch.randn(batch, seq, hq, dim, device="cuda", dtype=torch.bfloat16)

    def run(use_tuned: bool) -> tuple[torch.Tensor, ...]:
        inp = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
        out = (
            gqa_module._fla_attn_bshd(*inp, scale=dim**-0.5)
            if use_tuned
            else parallel_attn(*inp, scale=dim**-0.5)
        )
        grads = torch.autograd.grad((out.float() * weight).sum(), inp)
        return (out.detach(), *grads)

    ref = run(False)
    got = run(True)
    for want, have in zip(ref, got, strict=True):
        assert torch.allclose(want.float(), have.float(), atol=1e-2, rtol=1e-2)


CARRY = ModelConfig(
    layers=3,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=256,
    seq_len=32,
    attn_pattern=("kda", "gqa", "kda"),
    c_lat=8,
    kda_chunk=8,
    sleep_chunks=4,
    gqa_window=8,
    attnres=True,
)


def test_sleep_carry_matches_full_window_forward_and_grads() -> None:
    """KDA S+conv + GQA sliding KV carry reproduces the full window (AttnRes P1)."""
    torch.manual_seed(31)
    carry = DormouseModel(CARRY)
    full = DormouseModel(dataclasses.replace(CARRY, sleep_chunks=0))
    full.load_state_dict(carry.state_dict())
    x = torch.randint(0, CARRY.vocab, (2, CARRY.seq_len))
    y = torch.randint(0, CARRY.vocab, (2, CARRY.seq_len))
    hidden_full = full._hidden(x)
    want = F.cross_entropy(full.head(hidden_full).reshape(-1, CARRY.vocab), y.reshape(-1))
    got = carry.loss(x, y)
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-5)
    got.backward()
    got_grads = {name: p.grad.clone() for name, p in carry.named_parameters() if p.grad is not None}
    full.zero_grad(set_to_none=True)
    want.backward()
    for name in (
        "blocks.0.attn.proj.weight",
        "blocks.1.attn.q_proj.weight",
        "blocks.1.attn.v_proj.weight",
        "embed.weight",
    ):
        want_g = dict(full.named_parameters())[name].grad
        got_g = got_grads.get(name)
        assert want_g is not None and got_g is not None, name
        assert torch.allclose(got_g, want_g, atol=2e-4, rtol=2e-4), name


MSA2_SLEEP = ModelConfig(
    layers=3,
    d_model=256,
    n_heads=4,
    n_kv_heads=2,
    head_dim=64,
    d_ffn=64,
    vocab=257,
    seq_len=256,
    attn_pattern=("kda", "kda", "msa2"),
    c_lat=32,
    kda_chunk=64,
    msa2_top_k=2,
    msa2_kl_coeff=0.0,
    attnres=True,
    loop_passes=1,
    loop_start_frac=0.0,
    loop_end_frac=1.0,
    sleep_chunks=2,
    sleep_detach=True,
)


def test_msa2_sleep_carry_attnres_matches_full_and_checkpoints() -> None:
    """KDA+MSA2 global-KV carry with AttnRes matches full forward; checkpoint trains."""
    torch.manual_seed(33)
    carry = DormouseModel(MSA2_SLEEP)
    full = DormouseModel(dataclasses.replace(MSA2_SLEEP, sleep_chunks=0))
    full.load_state_dict(carry.state_dict())
    x = torch.randint(0, MSA2_SLEEP.vocab, (2, MSA2_SLEEP.seq_len))
    y = torch.randint(0, MSA2_SLEEP.vocab, (2, MSA2_SLEEP.seq_len))
    carry.eval()
    full.eval()
    with torch.no_grad():
        want = full.loss(x, y)
        got = carry.loss(x, y)
    assert torch.allclose(got, want, atol=1e-6, rtol=1e-6)
    ckpt = DormouseModel(MSA2_SLEEP, grad_checkpoint=True)
    ckpt.load_state_dict(carry.state_dict())
    ckpt.train()
    loss = ckpt.loss(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    params = dict(ckpt.named_parameters())
    for name in (
        "blocks.2.attn.q_proj.weight",
        "blocks.2.attn.c_proj.weight",
        "blocks.2.attn.o_proj.weight",
        "blocks.1.attn.proj.weight",
    ):
        grad = params[name].grad
        assert grad is not None and grad.abs().sum() > 0, name
    assert all(torch.isfinite(p.grad).all() for p in ckpt.parameters() if p.grad is not None)


def test_sleep_chunk_checkpoint_matches_plain_and_detach_keeps_forward() -> None:
    """Chunk-level checkpointing is gradient-exact; `sleep_detach` changes grads only."""
    torch.manual_seed(32)
    cfg = dataclasses.replace(CARRY, attnres=False)
    plain = DormouseModel(cfg, grad_checkpoint=False)
    x = torch.randint(0, cfg.vocab, (2, cfg.seq_len))
    y = torch.randint(0, cfg.vocab, (2, cfg.seq_len))
    want = plain.loss(x, y)
    want.backward()
    ref = {name: p.grad.clone() for name, p in plain.named_parameters() if p.grad is not None}
    ckpt = DormouseModel(cfg, grad_checkpoint=True)
    ckpt.load_state_dict(plain.state_dict())
    got = ckpt.loss(x, y)
    assert torch.allclose(got, want, atol=1e-6)
    got.backward()
    for name, p in ckpt.named_parameters():
        if p.grad is not None and name in ref:
            assert torch.allclose(p.grad, ref[name], atol=2e-5, rtol=2e-5), name
    detached = DormouseModel(dataclasses.replace(cfg, sleep_detach=True), grad_checkpoint=True)
    detached.load_state_dict(plain.state_dict())
    loss_d = detached.loss(x, y)
    assert torch.allclose(loss_d, want, atol=1e-6)
    loss_d.backward()
    assert all(torch.isfinite(p.grad).all() for p in detached.parameters() if p.grad is not None)
