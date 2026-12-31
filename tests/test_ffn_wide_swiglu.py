"""E=1 FFN collapse: one wide SwiGLU in place of shared + routed SwiGLU + router.

`ffn_wide_swiglu` replaces the per-block `MoEFFN` (shared SwiGLU + one routed
SwiGLU + router) with one SwiGLU at the summed width `d_ffn + expert_ffn`. At the
650M arm (`d_ffn=5120`) both bodies hold `2 * 3 * 1280 * 5120 = 39,321,600`
parameters, and the wide SwiGLU at `d_ffn=10240` holds `3 * 1280 * 10240` too.
The only count delta is the dropped router (`d_model` weights plus ternary
scales), 19,256 parameters over the 15-layer stack.

The default path stays unchanged: the test below checks determinism, the token
cross-entropy against an independent `F.cross_entropy` reference, and the state-dict
key layout without a self-run golden hash.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from dormouse_core.counters import Counters
from torch import nn
from torch.nn import functional as F

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_validate import validate
from dormouse_train.model import SwiGLU
from dormouse_train.model.model import DormouseModel

SMALL = ModelConfig(
    layers=2,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=257,
    seq_len=16,
    weight_qat="ternary_native",
    lowbit_mode="nvfp4",
    hi_precision_blocks=1,
    factor_bits=2,
    embed_rank=8,
    ffn_tsct_rank=0,
    moe_experts=1,
    moe_dispatch="capacity",
    moe_topk=1,
    moe_shared=1,
    attn_pattern=("kda", "gqa"),
    c_lat=8,
    kda_chunk=8,
    loop_passes=1,
    attnres=True,
    loop_start_frac=0.0,
    loop_end_frac=1.0,
    activation_store="bf16",
)

#: The 650M arm's geometry (`configs/loop_ab/a2.toml`), built on meta.
BIG = dataclasses.replace(
    SMALL,
    layers=15,
    d_model=1280,
    n_heads=20,
    n_kv_heads=2,
    head_dim=64,
    d_ffn=5120,
    vocab=32773,
    seq_len=2048,
    attn_pattern=("kda", "kda", "gqa"),
    c_lat=64,
    kda_chunk=64,
    embed_rank=128,
)


def _meta(config: ModelConfig) -> DormouseModel:
    with torch.device("meta"):
        return DormouseModel(config)


def _ffn_body(model: DormouseModel, index: int) -> int:
    """SwiGLU body weights only: no router and no ternary scale parameters."""
    mlp = cast(nn.Module, model.blocks[index].mlp)
    return sum(
        parameter.numel()
        for name, parameter in mlp.named_parameters()
        if "router" not in name and not name.endswith(".scale")
    )


def _small_run() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, DormouseModel]:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(0)
        model = DormouseModel(SMALL).eval()
        x = torch.randint(
            0, SMALL.vocab, (1, SMALL.seq_len), generator=torch.Generator().manual_seed(3)
        )
        y = torch.randint(
            0, SMALL.vocab, (1, SMALL.seq_len), generator=torch.Generator().manual_seed(4)
        )
        with torch.no_grad():
            logits = model(x)
            loss = model.loss(x, y)
    finally:
        torch.set_num_threads(previous_threads)
    return x, y, logits, loss, model


def test_default_path_is_deterministic_and_matches_manual_ce() -> None:
    """Unchanged default: same seed -> same logits/loss; loss == independent CE."""
    x_a, y_a, logits_a, loss_a, model_a = _small_run()
    x_b, y_b, logits_b, loss_b, model_b = _small_run()

    assert torch.equal(x_a, x_b) and torch.equal(y_a, y_b)
    assert logits_a.shape == (1, SMALL.seq_len, SMALL.vocab)
    assert torch.isfinite(logits_a).all()
    assert torch.equal(logits_a, logits_b)
    assert torch.equal(loss_a, loss_b)

    # Independent anchor: plain torch CE on the returned logits, not a stored run.
    manual = F.cross_entropy(logits_a.reshape(-1, SMALL.vocab), y_a.reshape(-1))
    assert torch.allclose(loss_a, manual, atol=1e-5, rtol=0.0)

    # Structural layout, checked on two independent builds rather than a hash.
    keys_a = sorted((name, tuple(value.shape)) for name, value in model_a.state_dict().items())
    keys_b = sorted((name, tuple(value.shape)) for name, value in model_b.state_dict().items())
    assert keys_a == keys_b
    names = {name for name, _ in keys_a}
    assert "blocks.0.mlp.router.weight" in names
    assert "blocks.0.mlp.experts_list.0.gate.weight" in names
    assert not any(name.startswith("blocks.0.mlp.gate.") for name in names)


def test_650m_wide_ffn_keeps_the_two_swiglu_parameter_count() -> None:
    base = _meta(BIG)
    wide = _meta(dataclasses.replace(BIG, ffn_wide_swiglu=True))

    assert isinstance(wide.blocks[0].mlp, SwiGLU)
    assert wide.blocks[0].mlp.gate.weight.shape == (10_240, 1280)
    assert wide.blocks[0].mlp.up.weight.shape == (10_240, 1280)
    assert wide.blocks[0].mlp.down.weight.shape == (1280, 10_240)
    assert _ffn_body(wide, 0) == _ffn_body(base, 0) == 39_321_600
    assert _ffn_body(wide, 1) == _ffn_body(base, 1) == 39_321_600

    base_total = sum(parameter.numel() for parameter in base.parameters())
    wide_total = sum(parameter.numel() for parameter in wide.parameters())
    # Dropped per block: the router weight (d_model). On ternary blocks its scale
    # and the 3 scales of the removed second SwiGLU also go: 4 more per ternary block.
    router_delta = BIG.layers * BIG.d_model + (BIG.layers - BIG.hi_precision_blocks) * 4
    assert base_total - wide_total == router_delta
    assert wide_total == 659_527_767


def test_wide_ffn_forward_backward_finite_and_counters_clean() -> None:
    torch.manual_seed(1)
    config = dataclasses.replace(SMALL, ffn_wide_swiglu=True)
    model = DormouseModel(config).train()
    x = torch.randint(0, config.vocab, (1, config.seq_len))
    y = torch.randint(0, config.vocab, (1, config.seq_len))
    counters = Counters()
    loss = model.loss(x, y, counters=counters)
    assert torch.isfinite(loss)
    loss.backward()  # type: ignore[no-untyped-call]
    counters.check()
    assert "moe_route" not in counters.required
    assert "moe_route" not in counters.counts
    for name, parameter in model.named_parameters():
        if ".mlp." in name:
            assert parameter.grad is not None, name
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name


def test_collapsed_state_dict_strict_loads_only_into_collapsed() -> None:
    torch.manual_seed(2)
    config = dataclasses.replace(SMALL, ffn_wide_swiglu=True)
    first = DormouseModel(config)
    second = DormouseModel(config)
    second.load_state_dict(first.state_dict(), strict=True)
    keys = first.state_dict()
    assert "blocks.0.mlp.gate.weight" in keys
    assert "blocks.0.mlp.router.weight" not in keys
    plain = DormouseModel(SMALL)
    with pytest.raises(RuntimeError):
        plain.load_state_dict(first.state_dict(), strict=True)


def _valid_config(tmp_path: Path, **model_fields: Any) -> Config:
    data = tmp_path / "data.bin"
    data.write_bytes(b"\0" * 16)
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("{}", encoding="utf-8")
    return Config(
        model=dataclasses.replace(SMALL, **model_fields),
        data=DataConfig(train=data, heldout=data, tokenizer=tokenizer),
        train=TrainConfig(
            tokens=1000,
            batch=1,
            lr=1e-3,
            warmup=0.1,
            schedule="wsd",
            seed=1,
            out=tmp_path / "run",
            eval_batches=1,
            eval_every=10,
            ckpt_every=10,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
            cuda_graph=False,
            optimizer="adamw",
        ),
    )


def test_validation_requires_the_e1_shared_routed_pair(tmp_path: Path) -> None:
    validate(_valid_config(tmp_path, ffn_wide_swiglu=True))
    for fields in (
        {"moe_experts": 2, "moe_topk": 1},
        {"moe_experts": 2, "moe_topk": 2},
        {"moe_shared": 0},
    ):
        with pytest.raises(ValueError, match="ffn_wide_swiglu collapses"):
            validate(_valid_config(tmp_path, ffn_wide_swiglu=True, **fields))
    with pytest.raises(ValueError, match="ffn_wide_swiglu needs ffn_tsct_rank=0"):
        validate(_valid_config(tmp_path, ffn_wide_swiglu=True, ffn_tsct_rank=16))
