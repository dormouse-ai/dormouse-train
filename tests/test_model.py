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
from pathlib import Path

import pytest
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch.nn import functional as F

from dormouse_train.config import ModelConfig
from dormouse_train.model import GQA, KDA, DormouseModel, Projector, SwiGLU

SMALL = ModelConfig(
    layers=2,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=256,
    vocab=512,
    seq_len=64,
    weight_qat="none",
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


def test_a_scan_pass_loss_reuses_the_main_head_pass() -> None:
    """With no experts the pass rows are the main rows, so the head runs once, not once more."""
    config = dataclasses.replace(
        SMALL,
        loop_scan=True,
        loop_passes=4,
        kda_chunk=4,
        loop_loss_weight=0.5,
    )
    model = DormouseModel(config).train()
    x = torch.randint(0, config.vocab, (1, 16))
    y = torch.randint(0, config.vocab, (1, 16))
    calls = []
    inner = model.head.forward

    def counted(hidden: torch.Tensor) -> torch.Tensor:
        calls.append(hidden.shape)
        return inner(hidden)

    model.head.forward = counted  # type: ignore[method-assign]
    value = model.loss(x, y)
    assert torch.isfinite(value)
    assert len(calls) == 1, calls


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


def test_the_arch_flags_reach_every_block() -> None:
    torch.manual_seed(10)
    config = dataclasses.replace(SMALL, rope=False, ffn_act="situ")
    model = DormouseModel(config)
    for block in model.blocks:
        assert block.attn.rope is False
        assert block.mlp.act == "situ"
    logits = model(torch.randint(0, SMALL.vocab, (2, 16)))
    assert torch.isfinite(logits).all()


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


#: The text-only state dict `vision=False` must keep producing, key for key.
TEXT_KEYS = (
    "blocks.0.attn.k_proj.weight",
    "blocks.0.attn.o_proj.weight",
    "blocks.0.attn.q_proj.weight",
    "blocks.0.attn.v_proj.weight",
    "blocks.0.mlp.down.weight",
    "blocks.0.mlp.gate.weight",
    "blocks.0.mlp.up.weight",
    "blocks.0.norm1.weight",
    "blocks.0.norm2.weight",
    "blocks.1.attn.k_proj.weight",
    "blocks.1.attn.o_proj.weight",
    "blocks.1.attn.q_proj.weight",
    "blocks.1.attn.v_proj.weight",
    "blocks.1.mlp.down.weight",
    "blocks.1.mlp.gate.weight",
    "blocks.1.mlp.up.weight",
    "blocks.1.norm1.weight",
    "blocks.1.norm2.weight",
    "embed.weight",
    "head.weight",
    "norm.weight",
)

#: `SMALL`'s parameter count before the vision interface existed.
TEXT_PARAMS = 155_968

VISION = dataclasses.replace(SMALL, vision=True, vision_tokens=2)


def test_vision_off_keeps_the_text_only_state_dict() -> None:
    model = DormouseModel(SMALL)
    assert tuple(sorted(model.state_dict())) == TEXT_KEYS
    assert not any(name.startswith("projector.") for name in model.state_dict())
    assert sum(param.numel() for param in model.parameters()) == TEXT_PARAMS
    assert model.projector is None


def test_vision_on_adds_only_the_projector() -> None:
    text = DormouseModel(SMALL)
    model = DormouseModel(VISION)
    assert isinstance(model.projector, Projector)
    assert set(model.state_dict()) - set(text.state_dict()) == {
        "projector.inp.weight",
        "projector.out.weight",
    }
    projector_params = sum(
        param.numel() for name, param in model.named_parameters() if name.startswith("projector.")
    )
    assert projector_params == 3 * SMALL.d_model**2
    assert sum(p.numel() for p in model.parameters()) == TEXT_PARAMS + projector_params

    x = torch.randint(0, SMALL.vocab, (2, 16))
    vision = torch.randn(2, VISION.vision_tokens, SMALL.d_model)
    assert model(x, vision=vision).shape == (2, 16, SMALL.vocab)


def test_the_placeholder_positions_are_not_supervised() -> None:
    torch.manual_seed(11)
    model = DormouseModel(VISION)
    x = torch.randint(0, SMALL.vocab, (2, 16))
    y = torch.randint(0, SMALL.vocab, (2, 16))
    vision = torch.randn(2, VISION.vision_tokens, SMALL.d_model)
    logits = model(x, vision=vision)
    tail = VISION.vision_tokens
    want = F.cross_entropy(logits[:, tail:].reshape(-1, SMALL.vocab), y[:, tail:].reshape(-1))
    assert torch.allclose(model.loss(x, y, vision=vision), want, atol=1e-5)

    mask = torch.ones_like(x)
    masked = model.loss(x, y, mask=mask, vision=vision)
    assert torch.allclose(masked, want, atol=1e-5)
    assert torch.equal(mask, torch.ones_like(x)), "the caller's mask must not be mutated"


def test_the_projector_gets_a_gradient_from_the_placeholders() -> None:
    torch.manual_seed(12)
    model = DormouseModel(VISION)
    x = torch.randint(0, SMALL.vocab, (2, 16))
    y = torch.randint(0, SMALL.vocab, (2, 16))
    vision = torch.randn(2, VISION.vision_tokens, SMALL.d_model)
    model.loss(x, y, vision=vision).backward()
    grads = {
        name: param.grad
        for name, param in model.named_parameters()
        if name.startswith("projector.")
    }
    assert set(grads) == {"projector.inp.weight", "projector.out.weight"}
    for name, grad in grads.items():
        assert grad is not None, name
        assert torch.isfinite(grad).all(), name
        assert float(grad.abs().sum()) > 0.0, name


def test_a_vision_state_dict_round_trips(tmp_path: Path) -> None:
    torch.manual_seed(13)
    model = DormouseModel(VISION)
    path = tmp_path / "vision.pt"
    torch.save(model.state_dict(), path)
    restored = DormouseModel(VISION)
    restored.load_state_dict(torch.load(path, weights_only=True))
    x = torch.randint(0, SMALL.vocab, (2, 16))
    vision = torch.randn(2, VISION.vision_tokens, SMALL.d_model)
    with torch.no_grad():
        assert torch.equal(model(x, vision=vision), restored(x, vision=vision))


def test_the_vision_branch_reports_its_tokens() -> None:
    torch.manual_seed(14)
    model = DormouseModel(VISION)
    counters = Counters()
    x = torch.randint(0, SMALL.vocab, (2, 16))
    vision = torch.randn(2, VISION.vision_tokens, SMALL.d_model)
    model(x, counters, vision)
    assert counters.counts["vision_tokens"] == 2 * VISION.vision_tokens
    counters.check()


def test_vision_on_without_features_is_refused() -> None:
    model = DormouseModel(VISION)
    with pytest.raises(LoudError, match="no vision features"):
        model(torch.randint(0, SMALL.vocab, (2, 16)))


def test_vision_features_must_match_the_placeholders() -> None:
    model = DormouseModel(VISION)
    with pytest.raises(LoudError, match="placeholders want"):
        model(
            torch.randint(0, SMALL.vocab, (2, 16)),
            vision=torch.zeros(2, VISION.vision_tokens + 1, SMALL.d_model),
        )


def test_vision_features_are_refused_when_vision_is_off() -> None:
    model = DormouseModel(SMALL)
    with pytest.raises(LoudError, match="text-only model"):
        model(
            torch.randint(0, SMALL.vocab, (2, 16)),
            vision=torch.zeros(2, 1, SMALL.d_model),
        )


def test_vision_tokens_without_vision_is_refused() -> None:
    with pytest.raises(LoudError, match="with vision off"):
        DormouseModel(dataclasses.replace(SMALL, vision_tokens=2))


def test_vision_needs_a_placeholder_inside_the_window() -> None:
    with pytest.raises(LoudError, match=r"1\.\.seq_len-1"):
        DormouseModel(dataclasses.replace(SMALL, vision=True, vision_tokens=SMALL.seq_len))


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
