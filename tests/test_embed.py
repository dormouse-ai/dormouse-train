"""The factorised token table and its tied head: shapes, tying, size and checkpoint."""

from __future__ import annotations

import dataclasses

import torch
from torch import nn

from dormouse_train.config import ModelConfig
from dormouse_train.model.embed import FactoredEmbedding
from dormouse_train.model.model import DormouseModel

SMALL = ModelConfig(
    layers=2,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=256,
    vocab=512,
    seq_len=32,
    embed_rank=16,
)


def test_the_table_is_two_factors() -> None:
    torch.manual_seed(0)
    table = FactoredEmbedding(512, 16, 64)
    assert table.a.shape == (512, 16)
    assert table.b.shape == (16, 64)
    ids = torch.randint(0, 512, (2, 5))
    assert torch.allclose(table(ids), table.a[ids] @ table.b)


def test_the_head_reuses_the_factors_instead_of_a_second_copy() -> None:
    torch.manual_seed(1)
    model = DormouseModel(SMALL)
    hidden = torch.randn(3, 64)
    want = hidden @ (model.embed.a.detach() @ model.embed.b.detach()).T
    assert torch.allclose(model.head(hidden), want, atol=1e-6)
    assert sum(parameter.numel() for parameter in model.head.parameters()) == 0
    state = model.state_dict()
    assert "embed.a" in state and "embed.b" in state
    assert not any(key.startswith("head.") for key in state)


def test_it_stores_rank_times_vocab_plus_d_model_instead_of_vocab_times_d_model() -> None:
    dense = DormouseModel(dataclasses.replace(SMALL, embed_rank=0))
    factored = DormouseModel(SMALL)
    difference = sum(p.numel() for p in dense.parameters()) - sum(
        p.numel() for p in factored.parameters()
    )
    assert difference == SMALL.vocab * SMALL.d_model - SMALL.embed_rank * (
        SMALL.vocab + SMALL.d_model
    )


def test_gradients_reach_both_factors_from_the_head_and_the_table() -> None:
    torch.manual_seed(2)
    model = DormouseModel(SMALL)
    x = torch.randint(0, SMALL.vocab, (2, 8))
    y = torch.randint(0, SMALL.vocab, (2, 8))
    model.loss(x, y).backward()
    for factor in (model.embed.a, model.embed.b):
        assert factor.grad is not None
        assert torch.count_nonzero(factor.grad) > 0


def test_the_same_config_loads_its_own_checkpoint() -> None:
    torch.manual_seed(3)
    model = DormouseModel(SMALL)
    restored = DormouseModel(SMALL)
    restored.load_state_dict(model.state_dict())
    x = torch.randint(0, SMALL.vocab, (2, 8))
    assert torch.equal(model(x), restored(x))


def test_the_dense_arm_keeps_the_tied_nn_embedding() -> None:
    model = DormouseModel(dataclasses.replace(SMALL, embed_rank=0))
    assert type(model.embed) is nn.Embedding
    assert type(model.head) is nn.Linear
    assert model.head.weight is model.embed.weight
