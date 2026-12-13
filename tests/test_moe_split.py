"""Fine-grained MoE split: shared width distinct from routed expert width.

Spec: `MOE3B.md` section 7 (in the research tree) and the Stage 0 probe in
`RESEARCH50-moe-revolution.md`: `moe_expert_ffn=0` means routed width equals
`d_ffn` (the shared width), so every pre-split config builds bit-identical
parameters. PRIMARY-FG is L15 d768, shared 512, routed 256, E320, k8.

Meta totals are measured anchors, not arithmetic: the FG total is the probe's
builder-true F256/E320 meta count (2,869,469,973) plus the shared-width delta
15 * 3 * 768 * (512 - 256) = 8,847,360, i.e. 2,878,317,333. The spec sheet's
2,878,303,831 is 13,502 lower: it omits the factored blocks' scale parameters,
the router extra and the measured attention bucket (21,451,101, not ...095).
Active body+router below counts, per block, every non-routed parameter plus
k routed experts at their real (factored) size, excluding embed and the final
norm: 113,634,533. Against the spec's 113,611,095 the delta is 23,040 of block
norms (counted here, not in the spec's attn term) plus 398 of scale/attention/
router extras.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.config import ModelConfig
from dormouse_train.config_load import load_config
from dormouse_train.config_validate import validate
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.moe import MoEFFN

REPO = Path(__file__).resolve().parents[1]

#: `runs/moe3b/moe3b_primary.toml` (MOE3B.md section 2) as a direct config, so
#: this test needs no file outside the repo. Fields set are exactly the ones
#: that differ from the dataclass defaults; it meta-builds to the same total
#: and keys as the loaded file.
PRIMARY = ModelConfig(
    layers=15,
    d_model=768,
    n_heads=12,
    n_kv_heads=2,
    head_dim=64,
    d_ffn=512,
    vocab=32768,
    seq_len=2048,
    weight_qat="ternary_native",
    lowbit_mode="nvfp4",
    activation_store="bf16",
    embed_rank=128,
    hi_precision_blocks=1,
    moe_experts=160,
    moe_topk=4,
    moe_shared=1,
    attn_pattern=("kda", "kda", "gqa"),
    c_lat=64,
    loop_start_frac=0.0,
    loop_end_frac=1.0,
)

FG = dataclasses.replace(PRIMARY, moe_expert_ffn=256, moe_experts=320, moe_topk=8)


def _meta_model(config: ModelConfig) -> DormouseModel:
    with torch.device("meta"):
        return DormouseModel(config)


def _active_body_router(model: DormouseModel, top_k: int) -> int:
    """Block parameters outside the routed experts, plus `top_k` experts/layer."""
    non_routed = 0
    expert_sizes: dict[tuple[str, int], int] = {}
    for name, parameter in model.named_parameters():
        if ".mlp.experts_list." not in name:
            if name.startswith("blocks."):
                non_routed += parameter.numel()
            continue
        layer, tail = name.split(".mlp.experts_list.", 1)
        key = (layer, int(tail.split(".", 1)[0]))
        expert_sizes[key] = expert_sizes.get(key, 0) + parameter.numel()
    active = non_routed
    for layer in {layer for layer, _ in expert_sizes}:
        sizes = {size for (owner, _), size in expert_sizes.items() if owner == layer}
        assert len(sizes) == 1, f"{layer} experts disagree on size: {sizes}"
        active += top_k * sizes.pop()
    return active


@pytest.fixture(scope="module")
def primary_meta() -> DormouseModel:
    return _meta_model(PRIMARY)


@pytest.fixture(scope="module")
def fg_meta() -> DormouseModel:
    return _meta_model(FG)


def test_default_expert_ffn_resolves_to_shared_width() -> None:
    moe = MoEFFN(32, 48, experts=4, top_k=2, shared=1, write_std=0.02)
    assert moe.expert_ffn == 48
    assert moe.shared.gate.weight.shape == (48, 32)
    assert moe.experts_list[0].gate.weight.shape == (48, 32)
    assert moe.experts_list[0].down.weight.shape == (32, 48)


def test_default_state_dict_matches_explicit_equal_width() -> None:
    """0 (the default) builds the pre-split module: same keys, same shapes."""
    default = MoEFFN(32, 48, experts=4, top_k=2, shared=1, write_std=0.02)
    explicit = MoEFFN(32, 48, experts=4, top_k=2, shared=1, write_std=0.02, expert_ffn=48)
    default_shapes = {name: tuple(v.shape) for name, v in default.state_dict().items()}
    explicit_shapes = {name: tuple(v.shape) for name, v in explicit.state_dict().items()}
    assert default_shapes == explicit_shapes


def test_split_widths_shapes_forward_and_router_grad() -> None:
    torch.manual_seed(0)
    moe = MoEFFN(32, 48, experts=4, top_k=2, shared=1, write_std=0.02, expert_ffn=16)
    assert moe.expert_ffn == 16
    assert moe.shared.gate.weight.shape == (48, 32)
    assert moe.shared.down.weight.shape == (32, 48)
    assert moe.experts_list[0].gate.weight.shape == (16, 32)
    assert moe.experts_list[0].down.weight.shape == (32, 16)
    x = torch.randn(2, 8, 32)
    out = moe(x)
    assert out.shape == x.shape
    moe.zero_grad(set_to_none=True)
    moe(x).pow(2).mean().backward()
    assert moe.router.weight.grad is not None
    assert torch.count_nonzero(moe.router.weight.grad) > 0


def test_split_capacity_dispatch_still_runs() -> None:
    moe = MoEFFN(
        32,
        48,
        experts=4,
        top_k=2,
        shared=1,
        write_std=0.02,
        dispatch="capacity",
        capacity=64,
        expert_ffn=16,
    )
    x = torch.randn(2, 8, 32)
    assert moe(x).shape == x.shape


def test_negative_expert_ffn_refused() -> None:
    with pytest.raises(ValueError, match="moe_expert_ffn=-1"):
        MoEFFN(32, 48, experts=4, top_k=2, shared=1, write_std=0.02, expert_ffn=-1)


def test_config_refuses_negative_and_orphan_expert_ffn() -> None:
    base = load_config(REPO / "configs" / "train138m.toml")
    with pytest.raises(ValueError, match="moe_expert_ffn must be >= 0"):
        validate(
            dataclasses.replace(base, model=dataclasses.replace(base.model, moe_expert_ffn=-1))
        )
    with pytest.raises(LoudError, match="moe_expert_ffn=128 needs moe_experts > 0"):
        validate(
            dataclasses.replace(
                base,
                model=dataclasses.replace(
                    base.model, moe_experts=0, moe_dispatch="eager", moe_expert_ffn=128
                ),
            )
        )
    #: The same width with routed experts present validates.
    validate(dataclasses.replace(base, model=dataclasses.replace(base.model, moe_expert_ffn=256)))


def test_fg_meta_total_and_active(primary_meta: DormouseModel, fg_meta: DormouseModel) -> None:
    # measured total /active anchors, docstring shows the arithmetic
    assert sum(p.numel() for p in primary_meta.parameters()) == 2_876_467_413
    assert sum(p.numel() for p in fg_meta.parameters()) == 2_878_317_333
    # fg - primary = 1,849,920 (shared delta plus E 160->320 at F256 minus dropped
    # F512 routed copies); the pinned totals above are the anchors.
    assert (
        sum(p.numel() for p in fg_meta.parameters())
        - sum(p.numel() for p in primary_meta.parameters())
        == 1_849_920
    )
    assert _active_body_router(fg_meta, top_k=8) == 113_634_533
    keys = {name: tuple(v.shape) for name, v in fg_meta.state_dict().items()}
    assert keys["blocks.0.mlp.shared.gate.weight"] == (512, 768)
    assert keys["blocks.0.mlp.shared.down.weight"] == (768, 512)
    assert keys["blocks.0.mlp.experts_list.0.gate.weight"] == (256, 768)
    assert keys["blocks.0.mlp.experts_list.0.down.weight"] == (768, 256)
    assert keys["blocks.0.mlp.experts_list.319.gate.weight"] == (256, 768)
    assert keys["blocks.0.mlp.experts_list.319.down.weight"] == (768, 256)
    assert "blocks.0.mlp.router.weight" in keys


def test_builder_primary_regression_total(primary_meta: DormouseModel) -> None:
    """MOE3B primary (equal widths by default) is unchanged to the parameter."""
    assert sum(p.numel() for p in primary_meta.parameters()) == 2_876_467_413
    assert _active_body_router(primary_meta, top_k=4) == 111_791_165
    keys = {name: tuple(v.shape) for name, v in primary_meta.state_dict().items()}
    assert keys["blocks.0.mlp.shared.gate.weight"] == (512, 768)
    assert keys["blocks.0.mlp.experts_list.0.gate.weight"] == (512, 768)


def test_shipped_moe_config_regression_total() -> None:
    """`configs/train138m.toml` (E1 k1) meta total recorded before the split."""
    shipped = load_config(REPO / "configs" / "train138m.toml").model
    assert shipped.moe_expert_ffn == 0
    model = _meta_model(shipped)
    assert sum(p.numel() for p in model.parameters()) == 191_351_292
