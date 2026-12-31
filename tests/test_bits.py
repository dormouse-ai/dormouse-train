"""The budget must count what the file really holds, and it must refuse to lie."""

from __future__ import annotations

import torch
from torch import nn

from dormouse_train.config import ModelConfig
from dormouse_train.model.bits import bits_per_parameter, buckets_of, file_size_mb
from dormouse_train.model.model import DormouseModel

BASE = {
    "layers": 2,
    "d_model": 64,
    "n_heads": 4,
    "n_kv_heads": 2,
    "head_dim": 16,
    "d_ffn": 128,
    "vocab": 32768,
    "seq_len": 16,
    "attn_pattern": ("gqa", "gqa"),
}


def test_the_buckets_hold_every_parameter() -> None:
    model = DormouseModel(ModelConfig(**BASE))
    design = buckets_of(model)
    assert design.stored == sum(p.numel() for p in model.parameters())


def test_a_low_rank_pair_is_counted_as_a_pair_not_as_a_dense_matrix() -> None:
    model = DormouseModel(ModelConfig(**BASE, ffn_tsct_rank=8))
    design = buckets_of(model)
    assert design.low_rank > 0
    assert design.stored < sum(p.numel() for p in DormouseModel(ModelConfig(**BASE)).parameters())


def test_the_same_model_is_smaller_at_four_bits_than_at_eight() -> None:
    design = buckets_of(DormouseModel(ModelConfig(**BASE, ffn_tsct_rank=8)))
    assert file_size_mb(design, factor_bits=4) < file_size_mb(design, factor_bits=8)
    assert bits_per_parameter(design, factor_bits=4) < bits_per_parameter(design, factor_bits=8)


def test_ternary_never_goes_below_two_bits_per_parameter() -> None:
    """Two bits is the packed ternary floor; a lower number means the accounting is wrong."""
    design = buckets_of(DormouseModel(ModelConfig(**BASE)))
    assert bits_per_parameter(design, weight_bits=2, factor_bits=2, embed_bits=2) >= 2.0


def test_stacked_three_dimensional_experts_count_as_ternary_weights() -> None:
    """A stacked MoE expert tensor `[E, ffn, dim]` is a matrix weight, not 16-bit scalar."""

    class Stacked(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_weight = nn.Parameter(torch.empty(4, 8, 16))
            self.gate_scale = nn.Parameter(torch.empty(4, 1, 1))

    design = buckets_of(Stacked())
    assert design.ternary == 4 * 8 * 16
    assert design.other == 4
    assert design.stored == 4 * 8 * 16 + 4


def test_a_factored_embedding_is_rank_times_vocab_plus_d_model() -> None:
    dense = buckets_of(DormouseModel(ModelConfig(**BASE)))
    design = buckets_of(DormouseModel(ModelConfig(**BASE, embed_rank=16)))
    assert design.embedding == 0
    assert design.embedding_factored == 16 * (BASE["vocab"] + BASE["d_model"])
    factored = DormouseModel(ModelConfig(**BASE, embed_rank=16))
    assert design.stored == sum(p.numel() for p in factored.parameters())
    assert file_size_mb(design) < file_size_mb(dense)
