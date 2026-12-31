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
    quantize_int4,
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
    first = module[0].__dict__["_codes"]["weight"][2]
    assert torch.equal(first, ternary_codes(module[0].weight))
    #: A second prepare is the next replay's rebuild, not a no-op: the graph records it.
    assert prepare(module) == 2
    second = module[0].__dict__["_codes"]["weight"][2]
    assert second is not first
    #: A use between prepares must hand back the prepared tensor, not build another.
    cached_ternarized(module[0], "weight", module[0].weight, module[0].scale)
    assert module[0].__dict__["_codes"]["weight"][2] is second
    set_code_cache(False)
    assert prepare(module) == 0
    set_code_cache(True)


def test_prepare_resets_the_fp4_shift_state(monkeypatch: pytest.MonkeyPatch) -> None:
    from dormouse_train.model import fp4_bwd, lowbit_mm

    module = nn.Linear(64, 64, bias=False)
    module.__dict__["_fp4_shift"] = {
        "dw": (torch.ones(2), torch.zeros(64, dtype=torch.int32), [True])
    }

    def noop_launch(*args: object, **kwargs: object) -> None:
        return None

    class _Launch:
        def __getitem__(self, grid: object) -> object:
            return noop_launch

    monkeypatch.setattr(fp4_bwd, "_pack_t_kernel", _Launch())
    monkeypatch.setattr(fp4_bwd, "_step_shift_kernel", _Launch())
    x = torch.randn(64, 64)
    for _ in range(2):
        lowbit_mm.prepare(module)
        assert "_fp4_shift" not in module.__dict__
        fp4_bwd.quantise_transposed(x, module, "dw")
        first = module.__dict__["_fp4_shift"]["dw"][0].clone()
        module.__dict__["_fp4_shift"]["dw"][0].fill_(99.0)
        lowbit_mm.prepare(module)
        assert "_fp4_shift" not in module.__dict__
        fp4_bwd.quantise_transposed(x, module, "dw")
        assert torch.equal(module.__dict__["_fp4_shift"]["dw"][0], first)


def test_prepare_reseeds_the_fp4_shift_from_each_step(monkeypatch: pytest.MonkeyPatch) -> None:
    from dormouse_train.model import fp4_bwd, lowbit_mm

    module = nn.Linear(64, 64, bias=False)

    class _Pack:
        def __getitem__(self, grid: object) -> object:
            return lambda *args, **kwargs: None

    class _Shift:
        def __getitem__(self, grid: object) -> object:
            def launch(amax: torch.Tensor, state: torch.Tensor, c: int, block: int) -> None:
                value = max(float(amax.view(torch.float32).abs().amax()), 1e-30)
                k = math.ceil(math.log2((8.0 * fp4_bwd.FLOOR * fp4_bwd.CEIL) / value))
                k = min(max(k, 0), 24)
                state[0].fill_(2.0**k)
                state[1].fill_(2.0**-k)
                amax.zero_()

            return launch

    monkeypatch.setattr(fp4_bwd, "_pack_t_kernel", _Pack())
    monkeypatch.setattr(fp4_bwd, "_step_shift_kernel", _Shift())
    x_large = torch.ones(64, 64)
    x_small = torch.ones(64, 64) * 1e-6
    shifts: list[float] = []
    for x in (x_large, x_small):
        lowbit_mm.prepare(module)
        fp4_bwd.quantise_transposed(x, module, "dw")
        shifts.append(float(module.__dict__["_fp4_shift"]["dw"][0][0]))
    assert shifts[0] != shifts[1]
    #: The same operand reseeded after prepare gives the same shift again.
    lowbit_mm.prepare(module)
    fp4_bwd.quantise_transposed(x_large, module, "dw")
    assert float(module.__dict__["_fp4_shift"]["dw"][0][0]) == shifts[0]


def test_the_cached_code_is_one_per_weight_and_recodes_after_a_step() -> None:
    """The scan reads one code per weight; an in-place update must invalidate it."""
    torch.manual_seed(5)
    layer = NativeTernaryLinear(8, 4)
    #: A previous test may have switched the global cache off, and then no cache entry is made.
    #: The cache is a global, so this test must set the state it depends on rather than inherit it.
    set_code_cache(True)
    out = cached_ternarized(layer, "weight", layer.weight, layer.scale)
    cache = layer.__dict__.setdefault("_codes", {})
    code = cache["weight"][2]
    cached_ternarized(layer, "weight", layer.weight, layer.scale)
    assert layer.__dict__["_codes"]["weight"][2] is code
    assert torch.equal(out, layer.scale.detach() * ternary_codes(layer.weight))
    with torch.no_grad():
        layer.weight.mul_(1.7)
    cached_ternarized(layer, "weight", layer.weight, layer.scale)
    rebuilt = layer.__dict__["_codes"]["weight"][2]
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


#: The nvfp4 weight arm: per-16 E4M3 scale on the same E2M1 grid.
NVFP4 = dataclasses.replace(SMALL, weight_qat="nvfp4")


def _nvfp4_reference(w: torch.Tensor) -> torch.Tensor:
    x = w.float().reshape(-1, 16)
    amax = x.abs().amax(dim=1, keepdim=True)
    step = (amax / 6.0).clamp_min(1e-8).clamp_max(448.0)
    sf = step.to(torch.float8_e4m3fn).to(torch.float32).clamp_min(2.0**-9)
    q = x / sf
    a = q.abs()
    idx = torch.zeros_like(a, dtype=torch.long)
    for bound in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        idx += (a > bound).long()
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    return (torch.sign(q) * levels[idx] * sf).to(w.dtype).reshape(w.shape)


def test_nvfp4_codes_follow_per16_e4m3_scales_including_the_floor() -> None:
    torch.manual_seed(18)
    w = torch.randn(8, 32)
    w[0, :] = 0.0
    w[1, :] = 0.0
    w[1, 0] = 0.003  # amax/6 rounds to zero in e4m3; scale floor 2^-9 keeps it
    w[1, 16] = 0.003
    got = lowbit.nvfp4_quantized(w)
    assert torch.equal(got, _nvfp4_reference(w))
    assert got[1, 0].abs() > 0.0
    assert got[1, 16].abs() > 0.0
    assert got[0].abs().max() == 0.0


def test_nvfp4_native_swaps_block_projections_and_leaves_the_head() -> None:
    torch.manual_seed(19)
    model = DormouseModel(NVFP4)
    block = model.blocks[0]
    assert isinstance(block.attn.q_proj, lowbit.NativeNvfp4Linear)
    assert isinstance(block.attn.o_proj, lowbit.NativeNvfp4Linear)
    assert isinstance(block.mlp.down, lowbit.NativeNvfp4Linear)
    assert type(model.head) is nn.Linear
    assert model.head.weight is model.embed.weight
    assert not [name for name, _ in model.named_parameters() if name.endswith(".scale")]
    assert set(lowbit.NativeNvfp4Linear(64, 32).state_dict()) == {"weight"}


def test_nvfp4_native_forward_is_the_per16_e4m3_read_not_the_shadow() -> None:
    torch.manual_seed(20)
    module = lowbit.NativeNvfp4Linear(64, 32)
    x = torch.randn(2, 64)
    want = F.linear(x, lowbit.nvfp4_quantized(module.weight.detach()))
    assert torch.allclose(module(x), want, atol=1e-6)
    assert not torch.equal(want, F.linear(x, module.weight.detach()))


def test_tetraback_refuses_misaligned_k_before_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from dormouse_train.model import lowbit_mm

    monkeypatch.setattr(lowbit_mm, "_tetraback_torch", lambda x, dx: pytest.fail("twin reached"))
    x = torch.randn(2, 20)
    dx = torch.ones(2, 20)
    with pytest.raises(ValueError, match=r"k % 16 == 0"):
        lowbit_mm._tetraback_inplace(x, dx)
    assert torch.equal(dx, torch.ones(2, 20))


def test_tetraback_matches_fp64_autograd_scale_gradient() -> None:
    """External anchor: fp64 autograd of the smooth per-16 amax scale.

    Codes stay fixed (straight-through through the E2M1 rounding) and
    y = q * clamp(amax/6, 2^-9, 448) is differentiated with autograd, not the
    closed form under test. Blocks below the 2^-9 scale floor add nothing.
    """
    from dormouse_train.model import lowbit_mm

    torch.manual_seed(24)
    x = torch.randn(4, 32) * 2.0
    x[1, 16:] = 1e-5  # amax <= 6 * 2^-9: scale sits on the floor
    dx = torch.randn(4, 32)

    xb = x.reshape(-1, 8, 16)
    amax = xb.abs().amax(-1, keepdim=True)
    step = (amax / 6.0).clamp_min(1e-8).clamp_max(448.0)
    sf = step.to(torch.float8_e4m3fn).float().clamp_min(2.0**-9)
    v = xb / sf
    idx = torch.zeros_like(v, dtype=torch.long)
    for bound in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        idx += (v.abs() > bound).long()
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    q = (torch.sign(v) * levels[idx]).double()

    db = dx.double().reshape_as(xb)
    xvar = x.double().reshape_as(xb).requires_grad_(True)
    smooth = (xvar.abs().amax(-1, keepdim=True) / 6.0).clamp_min(2.0**-9).clamp_max(448.0)
    (scale_grad,) = torch.autograd.grad((db * q * smooth).sum(), xvar)
    want = (db + scale_grad).reshape(dx.shape).float()

    got = lowbit_mm._tetraback_torch(x, dx)
    assert torch.allclose(got, want, atol=1e-6, rtol=1e-5)
    assert torch.equal(got[1, 16:], dx[1, 16:])
    assert not torch.allclose(got, dx)


def test_nvfp4_native_backward_is_finite_and_reports_ste() -> None:
    torch.manual_seed(21)
    take_ste_backward()
    model = DormouseModel(NVFP4)
    x = torch.randint(0, NVFP4.vocab, (2, 8))
    y = torch.randint(0, NVFP4.vocab, (2, 8))
    model.loss(x, y).backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
    assert take_ste_backward() > 0


def test_nvfp4_checkpoint_state_dict_round_trips() -> None:
    torch.manual_seed(22)
    model = DormouseModel(NVFP4)
    state = model.state_dict()
    assert "blocks.0.attn.q_proj.scale" not in state
    restored = DormouseModel(NVFP4)
    restored.load_state_dict(state)
    x = torch.randint(0, NVFP4.vocab, (2, 8))
    assert torch.equal(model(x), restored(x))


def test_nvfp4_prepare_caches_code_and_refreshes_each_step() -> None:
    from dormouse_train.model import lowbit_mm

    torch.manual_seed(23)
    module = lowbit.NativeNvfp4Linear(64, 32)
    x = torch.randn(3, 64)
    assert lowbit_mm.prepare(module) == 0
    first = module.__dict__["_reads"]["nvfp4/code/weight"][2]
    assert torch.equal(first, lowbit.nvfp4_quantized(module.weight.detach()))
    lowbit_mm.prepare(module)
    second = module.__dict__["_reads"]["nvfp4/code/weight"][2]
    assert second is not first
    with torch.no_grad():
        module.weight.add_(0.5)
    want = F.linear(x, lowbit.nvfp4_quantized(module.weight.detach()))
    assert torch.equal(module(x), want)


def test_int8_codes_are_the_same_three_integers_and_the_same_ste() -> None:
    """The code dtype is a memory decision: int8 holds the fp32 code's values exactly.

    The cache keeps one code per weight for the whole step and the STE saves it for the
    backward, so a dtype change here must be value-identical. The reference is the same
    `_TernarySTE` fed the fp32 code: forward, shadow grad and scale grad must all match
    bit for bit.
    """
    from dormouse_train.model.quant import _TernarySTE

    torch.manual_seed(11)
    shadow = torch.randn(8, 4)
    scale = torch.tensor(0.37)
    code = ternary_codes(shadow)
    assert code.dtype == torch.int8, "the cached code must be the compact exact integer"
    wide = code.to(torch.float32)
    expected = torch.clamp(torch.round(shadow / shadow.abs().mean()), -1.0, 1.0)
    assert torch.equal(wide, expected), "int8 must store exactly the fp32 codes"

    grad = torch.randn(8, 4)
    results = []
    for codes in (code, wide):
        held_shadow = shadow.detach().clone().requires_grad_()
        held_scale = scale.detach().clone().requires_grad_()
        out = _TernarySTE.apply(held_shadow, held_scale, codes)
        out.backward(grad)
        results.append((out.detach(), held_shadow.grad, held_scale.grad))
    for got, want in zip(results[0], results[1], strict=True):
        assert torch.equal(got, want), "the int8 code changed the read or a gradient"


class _DispatchCount:
    """Context manager recording every ATen op dispatched inside (CPU or CUDA)."""

    def __init__(self) -> None:
        from torch.utils._python_dispatch import TorchDispatchMode

        self.names: list[str] = []
        outer = self

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
                outer.names.append(str(func))
                return func(*args, **(kwargs or {}))

        self._mode = Mode()

    def __enter__(self) -> _DispatchCount:
        self._mode.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self._mode.__exit__(*exc)


def test_threshold_keeps_the_floor_and_is_linear() -> None:
    from dormouse_train.model import quant

    zero = torch.zeros(8, 4)
    assert torch.equal(quant._threshold(zero), torch.tensor(1e-8))
    shadow = torch.randn(16, 8)
    assert torch.allclose(quant._threshold(3.0 * shadow), 3.0 * quant._threshold(shadow), rtol=1e-6)


def test_ternary_codes_fold_the_clamp_into_one_kernel_bitwise() -> None:
    """`maximum(-1).minimum(1)` is two full passes; one clamp is the same values exactly."""
    torch.manual_seed(6)
    shadow = torch.randn(64, 16).to(torch.bfloat16)
    with _DispatchCount() as seen:
        code = ternary_codes(shadow)
    assert not any(name.startswith(("aten.maximum", "aten.minimum")) for name in seen.names)
    assert sum(name.startswith("aten.clamp_.") for name in seen.names) == 1
    assert torch.equal(code, codes(shadow).to(torch.int8))


def test_step_code_cache_is_on_by_default_and_invalidates_across_steps() -> None:
    """Body-only graphs run with `_code_cache=False`; the step cache must still work."""
    from dormouse_train.model import quant

    assert quant._step_cache is True, "DORMOUSE_STEP_CODE_CACHE must default to on"
    assert quant.step_code_cache_enabled() is True


def test_step_code_cache_reuses_then_invalidates_on_version_or_step() -> None:
    """`cached_read` with full cache off: one build per step, rebuilt on update or prepare."""
    from torch import nn

    from dormouse_train.model import quant
    from dormouse_train.model.quant import (
        begin_step_code_cache,
        cached_read,
        set_code_cache,
        set_step_code_cache,
    )

    module = nn.Linear(4, 4, bias=False)
    shadow = module.weight
    builds: list[torch.Tensor] = []

    def build() -> torch.Tensor:
        value = shadow.detach().clone() * 2
        builds.append(value)
        return value

    previous_full, previous_step = quant._code_cache, quant._step_cache
    try:
        set_code_cache(False)
        set_step_code_cache(True)
        first = cached_read(module, "probe", (shadow,), build)
        second = cached_read(module, "probe", (shadow,), build)
        assert second is first and len(builds) == 1, "same weight, same step: one build"
        with torch.no_grad():
            shadow.mul_(1.5)
        rebuilt = cached_read(module, "probe", (shadow,), build)
        assert rebuilt is not first and len(builds) == 2, "in-place weight update invalidates"
        begin_step_code_cache()
        next_step = cached_read(module, "probe", (shadow,), build)
        assert next_step is not rebuilt and len(builds) == 3, "new step rebuilds"
        forced = cached_read(module, "probe", (shadow,), build, force=True)
        assert forced is not next_step and len(builds) == 4, "prepare force rebuilds"
        set_step_code_cache(False)
        one = cached_read(module, "probe", (shadow,), build)
        two = cached_read(module, "probe", (shadow,), build)
        assert one is not two and len(builds) == 6, "step cache off: every call builds"
    finally:
        set_code_cache(previous_full)
        set_step_code_cache(previous_step)


def test_lowbit_code_reads_respect_the_step_cache_generation() -> None:
    """Stale `_reads` entries from an earlier step are not reused when only step cache is on."""
    from torch import nn

    from dormouse_train.model import lowbit_mm, quant

    module = nn.Linear(4, 4, bias=False)
    shadow = module.weight
    grad = torch.ones_like(shadow, dtype=torch.bfloat16)
    int8 = torch.ones(shadow.shape, dtype=torch.int8)
    typed = int8.to(torch.bfloat16)
    previous_full, previous_step = quant._code_cache, quant._step_cache
    previous_gen = quant._step_gen
    try:
        quant.set_code_cache(False)
        quant.set_step_code_cache(True)
        lowbit_mm._store_read(module, "lowbit/t/w", shadow, int8)
        lowbit_mm._store_read(module, f"lowbit/c/w/{grad.dtype}", shadow, typed)
        assert quant._lowbit_int8_code(module, "w", shadow, grad) is int8
        assert quant._lowbit_typed_code(module, "w", shadow, grad) is typed
        quant.begin_step_code_cache()
        assert quant._lowbit_int8_code(module, "w", shadow, grad) is None
        assert quant._lowbit_typed_code(module, "w", shadow, grad) is None
        #: Full cache ignores the step generation, matching cached_read.
        quant.set_code_cache(True)
        assert quant._lowbit_int8_code(module, "w", shadow, grad) is int8
        assert quant._lowbit_typed_code(module, "w", shadow, grad) is typed
    finally:
        quant._step_gen = previous_gen
        quant.set_code_cache(previous_full)
        quant.set_step_code_cache(previous_step)


def test_prepare_runs_step_hooks_when_full_code_cache_is_off() -> None:
    """Module-owned code buffers refresh inside the graph even with `_code_cache=False`."""
    from torch import nn

    from dormouse_train.model import quant
    from dormouse_train.model.quant import prepare, set_code_cache, set_step_code_cache

    module = nn.Linear(4, 4, bias=False)
    calls: list[int] = []
    module.__dict__["_step_prepare"] = lambda: calls.append(1) or 3
    previous_full, previous_step = quant._code_cache, quant._step_cache
    try:
        set_code_cache(False)
        set_step_code_cache(True)
        assert prepare(module) == 3
        assert prepare(module) == 3
        assert len(calls) == 2
        set_step_code_cache(False)
        assert prepare(module) == 0
        assert len(calls) == 2, "hook must not run when the step cache is disabled"
    finally:
        set_code_cache(previous_full)
        set_step_code_cache(previous_step)


def test_int4_prepare_caches_code_and_refreshes_each_step() -> None:
    from dormouse_train.model import lowbit_mm

    torch.manual_seed(19)
    module = lowbit.NativeInt4Linear(64, 32)
    x = torch.randn(3, 64)
    assert lowbit_mm.prepare(module) == 0  # lowbit mode off; int4 code still refreshed
    first = module.__dict__["_reads"]["int4/code/weight"][2]
    assert torch.equal(first, lowbit.int4_quantized(module.weight.detach(), module.levels))
    lowbit_mm.prepare(module)
    second = module.__dict__["_reads"]["int4/code/weight"][2]
    assert second is not first, "a replay's prepare rebuilds the captured code"
    with torch.no_grad():
        module.weight.add_(0.5)
    out = module(x)
    want = F.linear(x, lowbit.int4_quantized(module.weight.detach(), module.levels))
    assert torch.equal(out, want)


def test_triton_optimizer_writes_bump_versions_and_refresh_step_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raw-pointer update must bump `_version`, or version-keyed code caches stay stale."""
    from dormouse_train.model import quant
    from dormouse_train.optim import eightbit_triton
    from dormouse_train.optim.eightbit import AdamW8Bit

    torch.manual_seed(4)
    module = nn.Linear(8, 4, bias=False)
    shadow = module.weight
    with torch.no_grad():
        shadow.copy_(torch.randn_like(shadow) * 0.05)

    def build() -> torch.Tensor:
        return quant.ternary_codes(shadow.detach())

    def fake_batched(
        items: object, coeff: object, seed: object, meta: object, **kw: object
    ) -> object:
        with torch.no_grad():
            for item in items:  # type: ignore[union-attr]
                item[0].data.mul_(-1.0)
        return meta

    def fake_launch(param: torch.Tensor, *args: object, **kw: object) -> None:
        with torch.no_grad():
            param.data.mul_(-1.0)

    previous_full, previous_step = quant._code_cache, quant._step_cache
    try:
        quant.set_code_cache(False)
        quant.set_step_code_cache(True)
        first = quant.cached_read(module, "probe", (shadow,), build)
        assert torch.equal(first, ternary_codes(shadow.detach()))
        version = shadow._version
        monkeypatch.setattr(eightbit_triton, "launch_batched", fake_batched)
        monkeypatch.setattr(eightbit_triton, "launch", fake_launch)
        optimizer = AdamW8Bit([shadow], lr=1e-3, mode="triton")
        shadow.grad = torch.ones_like(shadow)
        optimizer.step()
        assert shadow._version > version, "triton parameter write must bump the version"
        second = quant.cached_read(module, "probe", (shadow,), build)
        assert not torch.equal(second, first), "stale code survived a weight update"
        assert torch.equal(second, ternary_codes(shadow.detach()))
    finally:
        quant.set_code_cache(previous_full)
        quant.set_step_code_cache(previous_step)


def test_stacked_expert_weight_cache_invalidates_after_triton_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dormouse_train.model import quant
    from dormouse_train.model.moe import MoEFFN
    from dormouse_train.optim import eightbit_triton
    from dormouse_train.optim.eightbit import AdamW8Bit

    torch.manual_seed(5)
    moe = MoEFFN(
        16,
        8,
        experts=4,
        top_k=1,
        shared=0,
        write_std=0.02,
        expert_ffn=8,
        dispatch="stacked",
        weight_qat="ternary_native",
    )
    stacked = moe.experts_list

    def fake_batched(
        items: object, coeff: object, seed: object, meta: object, **kw: object
    ) -> object:
        with torch.no_grad():
            for item in items:  # type: ignore[union-attr]
                if item[0].ndim == 1:
                    item[0].data.mul_(-1.0)
        return meta

    def fake_launch(param: torch.Tensor, *args: object, **kw: object) -> None:
        if param.ndim == 1:
            with torch.no_grad():
                param.data.mul_(-1.0)

    previous_full, previous_step = quant._code_cache, quant._step_cache
    try:
        quant.set_code_cache(False)
        quant.set_step_code_cache(True)
        x = torch.randn(2, 3, 16)
        with torch.no_grad():
            moe(x)
        params = list(stacked.parameters())
        for parameter in params:
            parameter.grad = torch.zeros_like(parameter)
        monkeypatch.setattr(eightbit_triton, "launch_batched", fake_batched)
        monkeypatch.setattr(eightbit_triton, "launch", fake_launch)
        AdamW8Bit(params, lr=1e-3, mode="triton").step()
        with torch.no_grad():
            gate_w, _, _ = stacked.effective_weights(torch.float32)
        want = stacked.gate_scale.detach().reshape(-1, 1, 1) * stacked._build_ternary_code(
            stacked.gate_weight.detach()
        ).to(torch.float32)
        assert torch.equal(gate_w.detach().float(), want), "stale cached expert weight"
    finally:
        quant.set_code_cache(previous_full)
        quant.set_step_code_cache(previous_step)
