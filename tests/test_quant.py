"""Ternary weights and low-rank FFN: dequant parity, STE gradients, checkpoint, wiring.

The checks a quantised arm can fail silently, and how each is caught here:

* the forward must equal the manual `scale·{-1,0,+1}` read (a dequant bug that only
  swaps a scale for a shadow passes every shape check);
* scaling the fp32 shadow must not move the output (the code is scale-invariant at a
  fixed scale, so a changing output means a raw weight value reached the GEMM);
* the STE must hand the shadow exactly the dense matrix's gradient and the scale
  `Σ grad·t` (a wrong sign or a detached scale still trains, just not to ternary);
* `weight_qat` must swap the block projections and leave the tied head alone;
* `ffn_tsct_rank > 0` must replace all three FFN matrices, and rank 0 must stay the
  dense `nn.Linear` bit for bit.
"""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F

from dormouse_train.config import ModelConfig
from dormouse_train.model import DormouseModel, lowbit
from dormouse_train.model.hbit import quantize_int4
from dormouse_train.model.quant import (
    NativeTernaryLinear,
    cached_ternarized,
    native_ternarize,
    prepare,
    set_code_cache,
    take_ste_backward,
    ternarized,
    ternary_codes,
)
from dormouse_train.model.tsct import (
    FactorLinear,
    NativeFactorLinear,
    factor_std,
    project,
)

SMALL = ModelConfig(
    layers=2,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=256,
    seq_len=16,
    weight_qat="none",
)

TERNARY = ModelConfig(
    layers=2,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=256,
    seq_len=16,
    weight_qat="ternary_native",
    ffn_tsct_rank=8,
    #: The code-cache test is about the ternary read; a four-bit segment store would
    #: refuse the scan arm before the cache is exercised.
    activation_store="bf16",
)


def codes(shadow: torch.Tensor) -> torch.Tensor:
    """The `{-1,0,+1}` code the module's forward must read."""
    threshold = shadow.detach().abs().mean().clamp_min(1e-8)
    return (shadow.detach() / threshold).round().clamp(-1, 1)


def test_forward_equals_the_manual_ternary_read() -> None:
    torch.manual_seed(0)
    layer = NativeTernaryLinear(8, 4)
    x = torch.randn(3, 8)
    want = F.linear(x, layer.scale.detach() * codes(layer.weight))
    assert torch.allclose(layer(x), want, atol=1e-6)
    assert set(torch.unique(codes(layer.weight)).tolist()) <= {-1.0, 0.0, 1.0}


def test_scaling_the_shadow_does_not_move_the_forward() -> None:
    """The read is the code at a fixed scale; a raw fp32 value in the GEMM would move."""
    torch.manual_seed(1)
    layer = NativeTernaryLinear(8, 4)
    x = torch.randn(3, 8)
    before = layer(x)
    with torch.no_grad():
        layer.weight.mul_(1.7)
    assert torch.equal(before, layer(x))


def test_the_initial_scale_restores_the_shadow_rms() -> None:
    torch.manual_seed(2)
    layer = NativeTernaryLinear(16, 8)
    code = layer.scale.detach() * codes(layer.weight)
    assert torch.allclose(
        code.square().mean().sqrt(),
        layer.weight.detach().square().mean().sqrt(),
        rtol=1e-6,
    )


def test_ste_gradients_match_the_dense_matrix_with_the_same_codes() -> None:
    torch.manual_seed(3)
    take_ste_backward()
    layer = NativeTernaryLinear(8, 4)
    x = torch.randn(3, 8)
    out = layer(x)
    (out * out).sum().backward()

    t = codes(layer.weight)
    grad_out = 2 * out.detach()
    grad_code = grad_out.transpose(0, 1) @ x
    assert torch.allclose(layer.weight.grad, grad_code, atol=1e-6)
    assert torch.allclose(layer.scale.grad, (grad_code * t).sum(), atol=1e-6)
    assert layer.scale.ndim == 0
    assert take_ste_backward() > 0


def test_ternarized_is_the_forward_read_with_ste() -> None:
    torch.manual_seed(4)
    shadow = torch.randn(4, 4)
    scale = torch.tensor(0.5)
    assert torch.allclose(ternarized(shadow, scale), 0.5 * codes(shadow))


def test_prepare_builds_every_code_once_before_the_forward() -> None:
    """A captured step reads one code per weight: `prepare` fills the cache uses hit."""
    torch.manual_seed(21)
    module = nn.Sequential(NativeTernaryLinear(8, 4), NativeTernaryLinear(4, 4))
    set_code_cache(True)
    assert prepare(module) == 2
    first = module[0].__dict__["_codes"]["weight"][3]
    assert torch.equal(first, ternary_codes(module[0].weight))
    #: A second prepare is the next replay's rebuild, not a no-op: the graph records it.
    assert prepare(module) == 2
    second = module[0].__dict__["_codes"]["weight"][3]
    assert second is not first
    #: A use between prepares must hand back the prepared tensor, not build another.
    cached_ternarized(module[0], "weight", module[0].weight, module[0].scale)
    assert module[0].__dict__["_codes"]["weight"][3] is second
    set_code_cache(False)
    assert prepare(module) == 0
    set_code_cache(True)


def test_the_cached_code_is_one_per_weight_and_recodes_after_a_step() -> None:
    """The scan reads one code per weight; an in-place update must invalidate it."""
    torch.manual_seed(5)
    layer = NativeTernaryLinear(8, 4)
    #: A previous test may have switched the global cache off, and then no cache entry is made.
    #: The cache is a global, so this test must set the state it depends on rather than inherit it.
    set_code_cache(True)
    out = cached_ternarized(layer, "weight", layer.weight, layer.scale)
    cache = layer.__dict__.setdefault("_codes", {})
    code = cache["weight"][3]
    cached_ternarized(layer, "weight", layer.weight, layer.scale)
    assert layer.__dict__["_codes"]["weight"][3] is code
    assert torch.equal(out, layer.scale.detach() * ternary_codes(layer.weight))
    with torch.no_grad():
        layer.weight.mul_(1.7)
    cached_ternarized(layer, "weight", layer.weight, layer.scale)
    rebuilt = layer.__dict__["_codes"]["weight"][3]
    assert rebuilt is not code, "an in-place weight update must rebuild the code"
    assert torch.equal(rebuilt, ternary_codes(layer.weight))
    assert torch.equal(rebuilt, code)


def test_two_uses_of_one_cached_code_sum_their_gradients() -> None:
    """Caching the code must not cache the straight-through node: both uses count."""
    torch.manual_seed(6)
    layer = NativeTernaryLinear(8, 4)
    x = torch.randn(3, 8)
    take_ste_backward()
    out = layer(x)
    (out * out).sum().backward()
    alone = layer.weight.grad.detach().clone()
    layer.zero_grad(set_to_none=True)
    take_ste_backward()
    first = layer(x)
    second = layer(x)
    ((first * first).sum() + (second * second).sum()).backward()
    assert take_ste_backward() == 2
    assert torch.equal(layer.weight.grad, 2 * alone)


@pytest.mark.parametrize("scan", [True, False])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_the_code_cache_does_not_move_the_loss_or_the_gradients(
    scan: bool, checkpoint: bool
) -> None:
    """Same seed, cached against uncached: the loss and every gradient are bit-identical."""
    from dormouse_train.model.model import DormouseModel

    config = dataclasses.replace(TERNARY, loop_scan=scan, loop_passes=4 if scan else 2, kda_chunk=4)
    runs = []
    for enabled in (False, True):
        torch.manual_seed(7)
        model = DormouseModel(config, grad_checkpoint=checkpoint)
        set_code_cache(enabled)
        x = torch.randint(0, config.vocab, (1, 16))
        y = torch.randint(0, config.vocab, (1, 16))
        loss = model.loss(x, y)
        loss.backward()
        grads = {
            name: p.grad.detach().clone()
            for name, p in model.named_parameters()
            if p.grad is not None
        }
        runs.append((float(loss.detach()), grads))
    set_code_cache(True)
    assert runs[0][0] == runs[1][0]
    assert runs[0][1].keys() == runs[1][1].keys()
    for name, want in runs[0][1].items():
        assert torch.equal(want, runs[1][1][name]), name


def test_weight_qat_swaps_block_projections_and_leaves_the_head() -> None:
    torch.manual_seed(5)
    model = DormouseModel(TERNARY)
    block = model.blocks[0]
    assert isinstance(block.attn.q_proj, NativeTernaryLinear)
    assert isinstance(block.attn.o_proj, NativeTernaryLinear)
    assert isinstance(block.mlp.gate, NativeFactorLinear)
    assert type(model.head) is nn.Linear
    assert model.head.weight is model.embed.weight


def test_ternary_model_backward_is_finite_and_reports_ste() -> None:
    torch.manual_seed(6)
    take_ste_backward()
    model = DormouseModel(TERNARY)
    x = torch.randint(0, TERNARY.vocab, (2, 8))
    y = torch.randint(0, TERNARY.vocab, (2, 8))
    model.loss(x, y).backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
    assert take_ste_backward() > 0


def test_factor_std_reproduces_the_dense_variance() -> None:
    for rank in (1, 4, 16):
        sigma = factor_std(0.02, rank)
        assert math.isclose(rank * sigma**4, 0.02**2, rel_tol=1e-12)


def test_rank_zero_is_the_dense_linear() -> None:
    module = project(8, 4, 0, std=0.02)
    assert type(module) is nn.Linear


def test_a_positive_rank_stores_the_factor_pair() -> None:
    module = project(32, 64, 8, std=0.02)
    assert isinstance(module, FactorLinear)
    assert type(module) is FactorLinear
    assert module.u.shape == (32, 8)
    assert module.v.shape == (8, 64)
    assert module.u.numel() + module.v.numel() == 8 * (32 + 64)


@pytest.mark.parametrize("rank", [0, 33])
def test_a_rank_outside_the_short_side_is_refused(rank: int) -> None:
    with pytest.raises(LoudError, match="rank"):
        FactorLinear(32, 64, rank, std=0.02)


def test_ffn_rank_replaces_all_three_matrices() -> None:
    torch.manual_seed(7)
    model = DormouseModel(
        ModelConfig(
            layers=1,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            d_ffn=64,
            vocab=256,
            seq_len=16,
            ffn_tsct_rank=8,
            weight_qat="none",
        )
    )
    mlp = model.blocks[0].mlp
    assert isinstance(mlp.gate, FactorLinear)
    assert isinstance(mlp.up, FactorLinear)
    assert isinstance(mlp.down, FactorLinear)
    assert mlp.gate.rank == 8 and mlp.down.rank == 8
    assert type(mlp.gate) is FactorLinear, "rank alone must not ternarise"


def test_native_factor_reads_codes_and_keeps_the_shadow() -> None:
    torch.manual_seed(8)
    module = NativeFactorLinear(8, 6, 4, std=0.02)
    x = torch.randn(2, 8)
    want = (x @ (module.scale_u.detach() * codes(module.u))) @ (
        module.scale_v.detach() * codes(module.v)
    )
    assert torch.allclose(module(x), want, atol=1e-6)
    before = module(x)
    with torch.no_grad():
        module.u.mul_(1.3)
    assert torch.equal(before, module(x))


def test_checkpoint_state_dict_round_trips_the_new_parameters() -> None:
    torch.manual_seed(9)
    model = DormouseModel(TERNARY)
    state = model.state_dict()
    assert "blocks.0.attn.q_proj.scale" in state
    assert "blocks.0.mlp.gate.scale_u" in state
    assert "blocks.0.mlp.gate.scale_v" in state

    restored = DormouseModel(TERNARY)
    restored.load_state_dict(state)
    x = torch.randint(0, TERNARY.vocab, (2, 8))
    assert torch.equal(model(x), restored(x))


def test_native_ternarize_counts_the_swapped_linears() -> None:
    torch.manual_seed(10)
    block = DormouseModel(SMALL).blocks[0]
    linears = sum(type(module) is nn.Linear for module in block.modules())
    assert native_ternarize(block) == linears


def test_four_bit_factors_read_per_row_int4() -> None:
    torch.manual_seed(11)
    module = NativeFactorLinear(8, 6, 4, std=0.02, bits=4)
    x = torch.randn(2, 8)
    want = (x @ quantize_int4(module.u.detach())) @ quantize_int4(module.v.detach())
    assert torch.allclose(module(x), want, atol=1e-6)
    rows = module.u.detach().abs().mean(dim=1, keepdim=True) / math.sqrt(7.0)
    codes = module.u_code().detach() / rows
    assert codes.round().abs().max() <= 8


def test_four_bit_factors_straight_through_to_the_shadows() -> None:
    torch.manual_seed(12)
    module = NativeFactorLinear(8, 6, 4, std=0.02, bits=4)
    module(torch.randn(2, 8)).sum().backward()
    assert module.u.grad is not None
    assert torch.count_nonzero(module.u.grad) == module.u.numel()
    assert module.v.grad is not None
    assert torch.count_nonzero(module.v.grad) == module.v.numel()
    assert not hasattr(module, "scale_u")


def test_native_ternarize_carries_the_bit_width() -> None:
    torch.manual_seed(13)
    model = DormouseModel(dataclasses.replace(TERNARY, factor_bits=4))
    gate = model.blocks[0].mlp.gate
    assert type(gate) is NativeFactorLinear
    assert gate.bits == 4
    assert not hasattr(gate, "scale_u")
    assert not any(name.endswith("scale_u") for name, _ in model.named_parameters())


def test_hi_precision_first_block_factors_are_four_bit_the_rest_ternary() -> None:
    """`hi_precision_blocks=1` reads block 0 at four bits, factors included.

    The global config declares the ternary width (`factor_bits=2`) for the blocks past
    the first; block 0's Linears swap to INT4, so its `FactorLinear`s must read at 4
    too, or the widest block would carry the narrowest factors. The width is the
    `NativeFactorLinear.bits` attribute the read branches on.
    """
    torch.manual_seed(14)
    model = DormouseModel(dataclasses.replace(TERNARY, hi_precision_blocks=1))
    first, rest = model.blocks
    for projection in (first.mlp.gate, first.mlp.up, first.mlp.down):
        assert type(projection) is NativeFactorLinear
        assert projection.bits == 4
        assert not hasattr(projection, "scale_u"), "a four-bit factor carries no ternary scale"
    assert isinstance(first.attn.q_proj, lowbit.NativeInt4Linear)
    for projection in (rest.mlp.gate, rest.mlp.up, rest.mlp.down):
        assert type(projection) is NativeFactorLinear
        assert projection.bits == 2
        assert hasattr(projection, "scale_u")


def test_global_int4_body_reads_every_factor_at_four_bits() -> None:
    torch.manual_seed(15)
    model = DormouseModel(dataclasses.replace(TERNARY, weight_qat="int4_native", factor_bits=4))
    factors = [module for module in model.modules() if isinstance(module, FactorLinear)]
    assert len(factors) == TERNARY.layers * 3
    assert all(factor.bits == 4 for factor in factors)


def test_an_unknown_factor_width_is_refused() -> None:
    with pytest.raises(LoudError, match="factor bits"):
        NativeFactorLinear(8, 6, 4, std=0.02, bits=3)


def test_the_binary_read_is_half_the_ternary_file() -> None:
    """One bit per weight is the point of the arm; the accounting must show it."""
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.bits import bits_per_parameter, buckets_of
    from dormouse_train.model.model import DormouseModel

    model = DormouseModel(
        ModelConfig(
            layers=1,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            d_ffn=64,
            vocab=32768,
            seq_len=16,
        )
    )
    design = buckets_of(model)
    binary = bits_per_parameter(design, weight_bits=1, factor_bits=1, embed_bits=1)
    ternary = bits_per_parameter(design, weight_bits=2, factor_bits=2, embed_bits=2)
    assert binary < ternary
    assert binary <= 1.05


def test_the_binary_read_keeps_the_shadow_rms() -> None:
    import torch

    from dormouse_train.model.lowbit import binarize
    from dormouse_train.model.quant import scale_for_rms

    torch.manual_seed(0)
    shadow = torch.randn(64, 128)
    scale = scale_for_rms(shadow)
    read = binarize(shadow, scale)
    assert set(read.unique().tolist()) <= {-1.0 * float(scale), float(scale)}
    assert abs(float(read.pow(2).mean().sqrt()) - float(shadow.pow(2).mean().sqrt())) < 0.35


def test_the_binary_backward_moves_the_shadow_and_the_scale() -> None:
    import torch

    from dormouse_train.model.lowbit import binarize

    shadow = torch.randn(16, 32, requires_grad=True)
    scale = torch.tensor(0.1, requires_grad=True)
    binarize(shadow, scale).sum().backward()
    assert shadow.grad is not None and torch.count_nonzero(shadow.grad) > 0
    assert scale.grad is not None


def test_the_optimal_ternary_boundary_beats_bitnet_on_a_gaussian() -> None:
    """The whole point of the gaussian mode: 0.612 sigma spends the alphabet better."""
    import torch

    from dormouse_train.model import quant

    torch.manual_seed(0)
    w = torch.randn(4096, 256)
    quant.set_threshold_mode("absmean")
    scale_a = quant.scale_for_rms(w)
    a = quant.ternarized(w, scale_a)
    quant.set_threshold_mode("gaussian")
    try:
        scale_g = quant.scale_for_rms(w)
        g = quant.ternarized(w, scale_g)
    finally:
        quant.set_threshold_mode("absmean")

    def mse(x: torch.Tensor, y: torch.Tensor) -> float:
        """Mean squared error."""
        return float((x - y).pow(2).mean())

    assert mse(w, g) < mse(w, a) * 0.90
    #: The optimal three-level rule zeroes *more* weights than BitNet's: the boundary is
    #: 0.612 sigma against BitNet's effective 0.399 sigma. Sparsity is not the objective;
    #: squared error is.
    assert (g == 0).float().mean() > (a == 0).float().mean()


def test_fp4_beats_uniform_int4_at_the_same_bits() -> None:
    """The logarithmic E2M1 grid is the reason to ship FP4 weights instead of INT4."""
    import math

    import torch

    from dormouse_train.model.lowbit import E2M1_LEVELS, int4_quantized

    torch.manual_seed(0)
    w = torch.randn(2048, 256) * 0.02
    levels = torch.tensor(E2M1_LEVELS)
    fp4 = int4_quantized(w, levels)
    rows = w.reshape(-1, 32)
    scale = rows.abs().amax(dim=1, keepdim=True) / math.sqrt(7.0)
    uniform = (torch.round(rows / scale).clamp(-8, 7) * scale).reshape(w.shape)

    def mse(q: torch.Tensor) -> float:
        """Mean squared error against the shadow."""
        return float((w - q).pow(2).mean())

    assert mse(fp4) < mse(uniform)


def test_fp4_codes_follow_the_e2m1_grid() -> None:
    import torch

    from dormouse_train.model.lowbit import int4_quantized

    row = [0.0, 1.0, 6.0, -6.0, 3.0, 0.4] + [0.0] * 26
    w = torch.tensor([row])
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    q = int4_quantized(w, levels)
    assert torch.allclose(q[0, :4], torch.tensor([0.0, 1.0, 6.0, -6.0]), atol=1e-6)
    assert torch.allclose(q[0, 4], torch.tensor(3.0), atol=1e-6)
    assert torch.allclose(q[0, 5], torch.tensor(0.5), atol=1e-6)


#: The four-bit weight arm: same block shape as `SMALL`, four bits per weight.
FOUR_BIT = dataclasses.replace(SMALL, weight_qat="int4_native")


def test_int4_native_swaps_block_projections_and_leaves_the_head() -> None:
    torch.manual_seed(14)
    model = DormouseModel(FOUR_BIT)
    block = model.blocks[0]
    assert isinstance(block.attn.q_proj, lowbit.NativeInt4Linear)
    assert isinstance(block.attn.o_proj, lowbit.NativeInt4Linear)
    assert isinstance(block.mlp.down, lowbit.NativeInt4Linear)
    assert type(model.head) is nn.Linear
    assert model.head.weight is model.embed.weight
    assert not [name for name, _ in model.named_parameters() if name.endswith(".scale")]


def test_int4_native_forward_is_the_e2m1_read_not_the_shadow() -> None:
    torch.manual_seed(15)
    module = lowbit.NativeInt4Linear(64, 32)
    x = torch.randn(2, 64)
    want = F.linear(x, lowbit.int4_quantized(module.weight.detach(), module.levels))
    assert torch.allclose(module(x), want, atol=1e-6)


def test_int4_native_backward_is_finite_and_reports_ste() -> None:
    torch.manual_seed(16)
    take_ste_backward()
    model = DormouseModel(FOUR_BIT)
    x = torch.randint(0, FOUR_BIT.vocab, (2, 8))
    y = torch.randint(0, FOUR_BIT.vocab, (2, 8))
    model.loss(x, y).backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
    assert take_ste_backward() > 0


def test_int4_checkpoint_state_dict_round_trips() -> None:
    torch.manual_seed(17)
    model = DormouseModel(FOUR_BIT)
    state = model.state_dict()
    assert "blocks.0.attn.q_proj.scale" not in state
    restored = DormouseModel(FOUR_BIT)
    restored.load_state_dict(state)
    x = torch.randint(0, FOUR_BIT.vocab, (2, 8))
    assert torch.equal(model(x), restored(x))
