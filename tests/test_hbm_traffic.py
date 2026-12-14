"""HBM traffic of one production step, and the two in-file reductions.

The traffic table is the analytical model of `configs/production.toml`
(8192 tokens/step, 17.78 M parameters, grad checkpointing on): every tensor
group that crosses HBM between kernels in forward, backward and the optimizer,
aggregated by category. It is NOT a GPU measurement: the card was occupied, so
the model is static (shapes from the built model, reads/writes per kernel).

The two reductions implemented beside it:
- `block.SwiGLU` factorised ternary arm -> tiled GLU epilogue: gate/up and their
  adjoints are never `[tokens, d_ffn]` tensors.
- `model.DormouseModel._tail` -> one fused `residual_norm` for the delta-expert
  correction instead of add-then-norm.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from dormouse_train.model import fused, tsct
from dormouse_train.model.block import FACTOR_GLU, GLU_TILE, SwiGLU, _FactorGlu

FP32_ATOL = 1e-6
#: bf16 has 8 mantissa bits; the epilogue keeps the reference's per-element dots
#: and only re-tiles N, so the gate is the bf16 round trip, not a new algorithm.
BF16_ATOL = 1e-3
BF16_RTOL = 1e-2

#: GB moved per step, by category (read+write), from the static model.
#: Production geometry: T=8192, d=768, d_ffn=3072, vocab=32768, 3 layers
#: (KDA, KDA, GQA), 16 ternary/int4 projections, factored embed rank 128,
#: AdamW on 17.78 M fp32 parameters.
TRAFFIC_GB = {
    "CE logits": 17.25,
    "activations": 4.49,
    "weights": 2.85,
    "optimizer state": 1.35,
    "casts": 1.08,
    "residuals": 0.53,
    "quant packs/scales": 0.25,
    "masks": 0.0,
}
TOTAL_GB = 27.8
#: step_s median in the journal (ENGINE-PRO.md) for the 8192-token step.
STEP_S = 0.3233


def test_the_traffic_model_sums_and_the_ce_chain_dominates() -> None:
    """CE logits (head + the fp32 autocast chain) is the one category above half."""
    assert abs(sum(TRAFFIC_GB.values()) - TOTAL_GB) < 0.1
    ranked = sorted(TRAFFIC_GB.items(), key=lambda kv: -kv[1])
    assert ranked[0][0] == "CE logits"
    assert ranked[0][1] > TOTAL_GB / 2
    assert sum(v for _, v in ranked[:3]) > 0.85 * TOTAL_GB


def test_implied_effective_bandwidth_is_far_below_the_card() -> None:
    """27.8 GB in 0.3233 s: the step is latency-bound, not bandwidth-bound."""
    bandwidth = TOTAL_GB / STEP_S
    assert 80 < bandwidth < 95
    assert bandwidth < 300  # a 16 GB card moves several hundred GB/s


def _ternary_ffn(d_model: int = 16, d_ffn: int = 24, rank: int = 4) -> SwiGLU:
    """A factorised SwiGLU in the production class-swapped state."""
    torch.manual_seed(0)
    ffn = SwiGLU(d_model, d_ffn, rank=rank)
    assert tsct.native_ternarize(ffn) == 3
    return ffn


def test_the_factorised_ternary_arm_runs_the_tiled_epilogue() -> None:
    """The production arm (NativeFactorLinear, bits=2) takes the tiled path."""
    from dormouse_core.counters import Counters

    ffn = _ternary_ffn()
    counters = Counters()
    x = torch.randn(3, 5, 16)
    out = ffn(x, counters)
    hidden_elems = x.shape[0] * x.shape[1] * ffn.d_ffn
    assert counters.counts[FACTOR_GLU] == hidden_elems
    assert fused.GLU_PACKED_FWD not in counters.counts  # dense epilogue did not run
    out.square().sum().backward()
    assert counters.counts[FACTOR_GLU + "_bwd"] == hidden_elems


def test_the_tiled_epilogue_matches_the_materialising_chain_fp32() -> None:
    """Forward and every factor gradient against the two-GEMM reference."""
    ffn = _ternary_ffn()
    x = torch.randn(3, 5, 16, requires_grad=True)
    got = ffn(x)
    want = ffn.down(F.silu(ffn.gate(x)) * ffn.up(x))
    assert torch.allclose(got, want, atol=FP32_ATOL, rtol=0)
    got.square().sum().backward()

    torch.manual_seed(0)
    ref = _ternary_ffn()
    ref.load_state_dict(ffn.state_dict())
    xr = x.detach().clone().requires_grad_(True)
    ref.down(F.silu(ref.gate(xr)) * ref.up(xr)).square().sum().backward()
    assert torch.allclose(x.grad, xr.grad, atol=FP32_ATOL, rtol=0)
    for (name, factor), (_, other) in zip(
        ffn.named_parameters(), ref.named_parameters(), strict=True
    ):
        assert factor.grad is not None and other.grad is not None, name
        assert torch.allclose(factor.grad, other.grad, atol=FP32_ATOL, rtol=0), name


def test_the_tiled_epilogue_matches_the_materialising_chain_bf16() -> None:
    """Under bf16 autocast (the production dtype) at the stated bf16 gate."""
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ffn = _ternary_ffn()
        x = torch.randn(3, 5, 16)
        got = ffn(x)
        want = ffn.down(F.silu(ffn.gate(x)) * ffn.up(x))
    assert got.dtype == torch.bfloat16
    assert torch.allclose(got.float(), want.float(), atol=BF16_ATOL, rtol=BF16_RTOL)


def test_the_tiled_epilogue_keeps_no_gate_up_tensor() -> None:
    """Retention contract: saved tensors are the operands, never [tokens, d_ffn]."""
    ffn = _ternary_ffn()
    x = torch.randn(3, 5, 16, requires_grad=True)
    out = _FactorGlu.apply(
        x, ffn.gate.u_code(), ffn.gate.v_code(), ffn.up.u_code(), ffn.up.v_code(), GLU_TILE, None
    )
    saved = out.grad_fn.saved_tensors  # type: ignore[union-attr]
    shapes = [tuple(t.shape) for t in saved]
    assert (15, 24) not in shapes  # neither gate nor up
    assert shapes == [(15, 16), (15, 4), (15, 4), (16, 4), (16, 4), (4, 24), (4, 24)]


def test_tile_width_does_not_change_the_tiled_epilogue() -> None:
    """A remainder tile and the widest tile agree with the reference."""
    ffn = _ternary_ffn(d_ffn=25)
    x = torch.randn(2, 7, 16)
    want = F.silu(ffn.gate(x)) * ffn.up(x)
    for tile in (1, 3, GLU_TILE):
        with torch.no_grad():
            hidden = _FactorGlu.apply(
                x,
                ffn.gate.u_code(),
                ffn.gate.v_code(),
                ffn.up.u_code(),
                ffn.up.v_code(),
                tile,
                None,
            )
        assert torch.allclose(hidden, want, atol=FP32_ATOL, rtol=0)


def test_the_plain_factor_arm_keeps_the_materialising_path() -> None:
    """A non-native `FactorLinear` is not the production arm: no tiled epilogue."""
    from dormouse_core.counters import Counters

    torch.manual_seed(1)
    ffn = SwiGLU(16, 24, rank=4)
    counters = Counters()
    ffn(torch.randn(3, 5, 16), counters)
    assert FACTOR_GLU not in counters.counts
    assert counters.counts[fused.EAGER_COUNTER] == 3 * 5 * 24


def test_the_tail_fuses_the_delta_correction_into_the_norm() -> None:
    """One `residual_norm` call replaces add-then-norm for the expert correction."""
    import dormouse_train.model.model as model_module
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    small = ModelConfig(
        layers=1,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        vocab=512,
        seq_len=32,
        delta_experts=4,
        delta_rank=8,
        embed_rank=0,
    )
    torch.manual_seed(2)
    model = DormouseModel(small)
    calls = []
    original = fused.residual_norm

    def counting(*args: object, **kwargs: object) -> object:
        calls.append(args[0].shape)  # type: ignore[union-attr]
        return original(*args, **kwargs)  # type: ignore[arg-type]

    model_module.fused.residual_norm = counting  # type: ignore[assignment]
    try:
        h = torch.randn(2, 8, 64)
        out = model._tail(h)
    finally:
        model_module.fused.residual_norm = original  # type: ignore[assignment]
    correction, _, _ = model.experts(h)  # type: ignore[union-attr]
    want = model.norm(h + correction)
    assert calls == [(2, 8, 64)]
    assert torch.equal(out, want)
