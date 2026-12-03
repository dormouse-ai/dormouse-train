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
from dormouse_train.model import GQA, DormouseModel, SwiGLU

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
