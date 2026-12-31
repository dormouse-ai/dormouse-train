"""Paired init (common random numbers) keeps unrelated modules identical across shapes."""

from __future__ import annotations

import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.name_seed import init_seed, seeded_init


def _dense(d_ffn: int, **extra: object) -> ModelConfig:
    return ModelConfig(
        layers=2,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ffn=d_ffn,
        vocab=257,
        seq_len=32,
        **extra,  # type: ignore[arg-type]
    )


def test_seeded_init_restores_the_ambient_rng() -> None:
    torch.manual_seed(123)
    expected = torch.randn(4)
    torch.manual_seed(123)
    with seeded_init(7, "blocks.0"):
        drawn = torch.randn(4)
    assert not torch.equal(drawn, expected)
    after = torch.randn(4)
    assert torch.equal(after, expected)


def test_init_seed_is_stable_and_name_keyed() -> None:
    assert init_seed(7, "blocks.0") == init_seed(7, "blocks.0")
    assert init_seed(7, "blocks.0") != init_seed(7, "blocks.1")
    assert init_seed(7, "blocks.0") != init_seed(8, "blocks.0")


def test_paired_init_pairs_non_ffn_params_across_ffn_widths() -> None:
    narrow = DormouseModel(_dense(48), init_seed=7, paired_init=True)
    wide = DormouseModel(_dense(64), init_seed=7, paired_init=True)
    left = narrow.state_dict()
    right = wide.state_dict()
    assert left.keys() == right.keys()
    changed = [name for name in left if left[name].shape != right[name].shape]
    assert len(changed) == 6  # gate/up/down in each of two blocks
    for name in left:
        if left[name].shape == right[name].shape:
            assert torch.equal(left[name], right[name]), name


def test_default_init_still_uses_one_sequential_stream() -> None:
    torch.manual_seed(7)
    narrow = DormouseModel(_dense(48))
    torch.manual_seed(7)
    wide = DormouseModel(_dense(64))
    assert not torch.equal(
        narrow.state_dict()["blocks.1.attn.q_proj.weight"],
        wide.state_dict()["blocks.1.attn.q_proj.weight"],
    )


def test_paired_init_pairs_shared_and_experts_across_expert_counts() -> None:
    def moe(experts: int) -> ModelConfig:
        return _dense(
            32,
            moe_experts=experts,
            moe_topk=1,
            moe_shared=1,
            moe_expert_ffn=48,
            moe_dispatch="capacity",
        )

    two = DormouseModel(moe(2), init_seed=5, paired_init=True).state_dict()
    three = DormouseModel(moe(3), init_seed=5, paired_init=True).state_dict()
    for name, value in two.items():
        if ".mlp.router." in name:
            continue
        assert name in three, name
        assert torch.equal(value, three[name]), name
    assert "blocks.0.mlp.experts_list.2.gate.weight" in three


def test_paired_init_shares_ffn_prefix_across_widths() -> None:
    narrow = DormouseModel(_dense(48), init_seed=7, paired_init=True).state_dict()
    wide = DormouseModel(_dense(64), init_seed=7, paired_init=True).state_dict()
    for layer in (0, 1):
        for name in ("gate", "up"):
            key = f"blocks.{layer}.mlp.{name}.weight"
            assert torch.equal(narrow[key], wide[key][:48]), key
        key = f"blocks.{layer}.mlp.down.weight"
        assert torch.equal(narrow[key], wide[key][:, :48]), key


def _moe(width: int, dispatch: str = "capacity") -> ModelConfig:
    return _dense(
        width,
        moe_experts=2,
        moe_topk=1,
        moe_shared=1,
        moe_expert_ffn=width,
        moe_dispatch=dispatch,
    )


def test_paired_init_shares_moe_shared_and_experts_prefix_across_widths() -> None:
    narrow = DormouseModel(_moe(48), init_seed=7, paired_init=True).state_dict()
    wide = DormouseModel(_moe(64), init_seed=7, paired_init=True).state_dict()
    for layer in (0, 1):
        for name in ("gate", "up"):
            shared = f"blocks.{layer}.mlp.shared.{name}.weight"
            assert torch.equal(narrow[shared], wide[shared][:48]), shared
            expert = f"blocks.{layer}.mlp.experts_list.0.{name}.weight"
            assert torch.equal(narrow[expert], wide[expert][:48]), expert
        shared_down = f"blocks.{layer}.mlp.shared.down.weight"
        assert torch.equal(narrow[shared_down], wide[shared_down][:, :48]), shared_down
        expert_down = f"blocks.{layer}.mlp.experts_list.0.down.weight"
        assert torch.equal(narrow[expert_down], wide[expert_down][:, :48]), expert_down


def test_paired_init_capacity_and_stacked_start_identical() -> None:
    """Same init_seed and paired_init give identical weights in both MoE stores."""
    for paired in (True, False):
        torch.manual_seed(5)
        capacity = DormouseModel(_moe(48, "capacity"), init_seed=5, paired_init=paired)
        torch.manual_seed(5)
        stacked = DormouseModel(_moe(48, "stacked"), init_seed=5, paired_init=paired)
        left = capacity.state_dict()
        right = stacked.state_dict()
        assert left.keys() == right.keys()
        for name, value in left.items():
            assert torch.equal(value, right[name]), f"paired={paired} {name}"
