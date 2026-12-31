"""V3 M5 quant: triple-anchor CPU checks (old oracle, BitNet/NVFP4 specs, infra deltas).

Anchors: BitNet b1.58 arXiv:2402.17764 eq.1-3 (absmean gamma, RoundClip);
NVIDIA NVFP4 blog (E2M1 x E4M3 scale, x=xq*s); TSCT var identity rank*sigma^4.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from dormouse_core.errors import LoudError
from torch import nn

torch.set_num_threads(2)

from dormouse_train.model import actstore, lowbit, lowbit_mm, packed, quant, tsct  # noqa: E402
from dormouse_train.model.tsct import quantize_int4  # noqa: E402

LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
BOUNDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])


def _e4m3(v: float) -> float:
    """Round to e4m3fn from the format definition (bias 7, 3-bit mantissa, subn. 2^-9)."""
    v = min(v, 448.0)
    if v <= 0:
        return 0.0
    step = 2.0**-9 if v < 2.0**-6 else 2.0 ** (math.floor(math.log2(v)) - 3)
    return float(min(np.rint(v / step) * step, 448.0))


def _nvfp4_groups(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spec recompute: per-16-block e4m3 scale floor(e4m3(min(max(amax/6,1e-8),448))), codes."""
    codes = np.empty(x.shape, dtype=np.uint8)
    scales = np.empty(x.shape[0] // 16, dtype=np.float64)
    for group in range(x.shape[0] // 16):
        block = x[group * 16 : (group + 1) * 16]
        amax = float(np.abs(block).max())
        sf = max(_e4m3(min(max(amax / 6.0, 1e-8), 448.0)), 2.0**-9)
        q = block / sf
        idx = np.searchsorted(BOUNDS, np.abs(q), side="left")
        codes[group * 16 : (group + 1) * 16] = (idx | ((q < 0).astype(np.int64) << 3)).astype(
            np.uint8
        )
        scales[group] = sf
    return scales, codes


def test_ternary_codes_match_bitnet_absmean_and_bound_vs_numpy() -> None:
    """vs-paper: gamma=mean|w|, RoundClip(w/gamma); unsaturated err <= gamma/2 (elementwise)."""
    prev = quant.threshold_mode()
    quant.set_threshold_mode("absmean")
    try:
        rng = np.random.default_rng(7)
        for shape, amp in [((7, 13), 1.0), ((32, 32), 0.01), ((16, 48), 100.0)]:
            w = (rng.standard_normal(shape) * amp).astype(np.float64)
            gamma = float(np.abs(w).mean())
            want = np.clip(np.rint(w / gamma), -1.0, 1.0)
            got = quant.ternary_codes(torch.from_numpy(w)).numpy()
            assert np.array_equal(got, want)
            unsat = np.abs(w) <= 1.5 * gamma
            err = np.abs(gamma * got - w)[unsat]
            assert err.max() <= gamma / 2.0 + 1e-9
    finally:
        quant.set_threshold_mode(prev)


def test_ste_and_deferred_scale_grads_vs_fp64_dense() -> None:
    """Known-regression class: deferred scale grad == fp64 dense sum(grad*code)."""
    torch.manual_seed(3)
    layer = quant.NativeTernaryLinear(8, 6)
    x = torch.randn(4, 8)
    code64 = quant.ternary_codes(layer.weight.detach()).double()
    scale64 = layer.scale.detach().double()
    x64 = x.double()
    out64 = x64 @ (scale64 * code64).t()
    grad_w64 = 2.0 * out64.t() @ x64
    want_scale = float((grad_w64 * code64).sum())
    out = layer(x)
    (out * out).sum().backward()
    assert torch.allclose(layer.weight.grad.double(), grad_w64, atol=1e-5)
    assert float(layer.scale.grad) == pytest.approx(want_scale, rel=1e-4)

    torch.manual_seed(3)
    layer = quant.NativeTernaryLinear(8, 6)
    with quant.deferred_scale():
        (layer(x) ** 2).sum().backward()
        assert layer.scale.grad is None
        assert quant.scale_grads(layer) == 1
    assert float(layer.scale.grad) == pytest.approx(want_scale, rel=1e-4)


def test_stashed_dense_identity_consume_once_sequence() -> None:
    """F2: grad-None retains stash -> grad present consumes -> grad-None no zeroing."""
    torch.manual_seed(4)
    layer = quant.NativeTernaryLinear(8, 6)
    g64 = torch.arange(48, dtype=torch.float64).reshape(6, 8) / 7.0
    code64 = quant.ternary_codes(layer.weight.detach()).double()
    identity = float((g64 * code64).sum())  # == sum(g*(x@code^T)) by linearity
    quant.stash_dscale(layer, "weight", layer.scale, torch.tensor(identity))
    assert layer.weight.grad is None
    assert quant.scale_grads(layer) == 0
    assert layer.scale.grad is None  # untouched while grad is None (f9c skip form)
    layer.weight.grad = torch.randn_like(layer.weight)
    assert quant.scale_grads(layer) == 1
    assert float(layer.scale.grad) == pytest.approx(identity, rel=1e-5)
    layer.weight.grad = None
    assert quant.scale_grads(layer) == 0
    assert float(layer.scale.grad) == pytest.approx(identity, rel=1e-5)  # not zeroed
    quant.stash_dscale(layer, "weight", layer.scale, torch.tensor(0.75))
    layer.weight.grad = torch.randn_like(layer.weight)
    assert quant.scale_grads(layer) == 1
    assert float(layer.scale.grad) == pytest.approx(0.75, rel=1e-6)  # stale identity not reused


def test_quantise_pair_declines_misaligned_shapes_on_cpu() -> None:
    """Shape refusal is pure Python: misaligned M or K declines before any launch."""
    from dormouse_train.model import fp4_bwd

    assert fp4_bwd.quantise_pair(torch.zeros(8, 2048)) is None
    assert fp4_bwd.quantise_pair(torch.zeros(64, 96)) is None
    assert fp4_bwd.quantise_pair(torch.zeros(64, 32)) is None


def test_nvfp4_quantise_vs_spec_recompute_incl_zero_tiny_overflow_group128() -> None:
    """vs-spec: per-16-block E4M3 scale semantics, 128-row tile layout, zero/tiny/overflow rows."""
    torch.manual_seed(0)
    x = torch.randn(128, 64) * 0.5
    x[0, 0] = 3.0
    x[1, :] = 0.0
    x[2, :] = 0.0
    x[2, 0] = 0.005
    x[3, :] = 0.0
    x[3, 0] = 3000.0
    codes, scales = lowbit_mm.quantise(x, "fp4")
    nib = codes.view(torch.uint8).numpy()
    got_code = np.stack([nib & 0xF, (nib >> 4) & 0xF], axis=-1).reshape(128, 64)
    scale32 = scales.to(torch.float32).numpy()
    for r in (0, 1, 2, 3, 32, 127):
        want_sf, want = _nvfp4_groups(x[r].numpy().astype(np.float64))
        assert np.array_equal(got_code[r], want), r
        base = (r // 128) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4
        for group in range(4):
            assert scale32[base + group] == pytest.approx(want_sf[group], rel=1e-6)
    assert scale32[1 * 16] == pytest.approx(max(_e4m3(0.0), 2.0**-9))  # row1 zero block -> floor
    assert scale32[3 * 16] == 448.0  # overflow block saturates at the e4m3 maximum
    assert scale32[3 * 16 + 1] == pytest.approx(max(_e4m3(0.0), 2.0**-9))


def test_actstore_roundtrip_vs_recompute_zero_and_tiny_groups() -> None:
    """Pack/unpack identity vs numpy recompute from the stored bf16 scale."""
    rng = np.random.default_rng(1)
    x = torch.from_numpy(rng.standard_normal((3, 64)).astype(np.float32))
    x[1] = 0.0
    x[2] *= 1e-4
    packed_t, scales_t = actstore.store_fp4(x)
    got = actstore.load_fp4(packed_t, scales_t, tuple(x.shape), x.dtype).numpy()
    scales = scales_t.float().numpy()
    for i in range(3):
        for g in range(2):
            grp = x[i, g * 32 : (g + 1) * 32].numpy()
            s = float(scales[i, g])
            idx = np.searchsorted(BOUNDS, np.abs(grp / s), side="right")
            want = np.sign(grp) * LEVELS[idx] * s
            assert np.array_equal(got[i, g * 32 : (g + 1) * 32], want.astype(np.float32))
    assert actstore.fp4_error(x * 1e-4)["rel_l2"] < 0.25


def test_packed_pack_unpack_identity() -> None:
    torch.manual_seed(5)
    codes = torch.randint(-1, 2, (4, 64)).float()
    assert torch.equal(packed.unpack_ternary(packed.pack_ternary(codes), 64), codes)
    nib = torch.randint(0, 16, (4, 64), dtype=torch.uint8)
    assert torch.equal(packed.unpack_int4(packed.pack_int4(nib), 64), nib)


def _dense_int4_ref(m: torch.Tensor) -> torch.Tensor:
    rows = m.reshape(-1, 32)
    s = (rows.abs().amax(1, keepdim=True) / 6.0).clamp_min(1e-8)
    lev = torch.tensor(lowbit.E2M1_LEVELS)
    idx = (rows.abs().unsqueeze(-1) / s.unsqueeze(-1) - lev.view(1, 1, -1)).abs().argmin(-1)
    return (torch.sign(rows) * lev[idx] * s).reshape(m.shape)


def test_factor_transpose_nonsquare_and_square_refusal() -> None:
    """(c) int4 factor: packed(transposed) == dense read of the transpose; square refused."""
    torch.manual_seed(6)
    module = nn.Module()
    u = torch.randn(64, 32) * 0.1
    v = torch.randn(32, 96) * 0.1
    ut, su = packed.transposed_int4_codes(module, "u", u)
    vt, sv = packed.transposed_int4_codes(module, "v", v)
    assert torch.equal(packed.dense_int4(ut, su), _dense_int4_ref(u.T))
    assert torch.equal(packed.dense_int4(vt, sv), _dense_int4_ref(v.T))
    x = torch.randn(1, 64)
    packed_out = packed.int4_matmul(packed.int4_matmul(x, ut, su), vt, sv)
    dense_out = (x @ _dense_int4_ref(u.T).t()) @ _dense_int4_ref(v.T).t()
    assert torch.allclose(packed_out, dense_out, atol=1e-6)
    with pytest.raises(LoudError, match="square"):
        packed.transposed_int4_codes(module, "s", torch.randn(32, 32))


def test_factor_variance_identity_and_state_dicts() -> None:
    """var(u.v)=rank*sigma^4 -> factor_std; state_dict keys/shapes vs old HEAD."""
    assert tsct.factor_std(0.04, 16) == pytest.approx(math.sqrt(0.04) * 16**-0.25, rel=1e-12)
    torch.manual_seed(0)
    rank, std = 64, 0.02
    s = tsct.factor_std(std, rank)
    w = (torch.randn(128, rank) * s) @ (torch.randn(rank, 128) * s)
    assert float(w.var()) == pytest.approx(std**2, rel=0.35)
    f2 = tsct.NativeFactorLinear(64, 96, 32, std=std, bits=2)
    assert set(f2.state_dict()) == {"u", "v", "scale_u", "scale_v"}
    f4 = tsct.NativeFactorLinear(64, 96, 32, std=std, bits=4)
    assert set(f4.state_dict()) == {"u", "v"}
    x = torch.randn(2, 64)
    with torch.no_grad():
        assert torch.allclose(f4(x), (x @ quantize_int4(f4.u)) @ quantize_int4(f4.v))
    assert set(quant.NativeTernaryLinear(8, 4).state_dict()) == {"weight", "scale"}
    assert set(lowbit.NativeInt4Linear(8, 4).state_dict()) == {"weight"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA parity only")
def test_actstore_triton_store_matches_torch_path_exactly() -> None:
    """Q2 parity: Triton store == torch store bitwise (packed bytes + scales)."""

    def old_store(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape, width = x.shape, x.shape[-1]
        rows = x.detach().reshape(-1, 32).float()
        scale = (rows.abs().amax(dim=1, keepdim=True) / 6.0).clamp_min(1e-30)
        scale = scale.to(torch.bfloat16).float()
        normal = rows / scale
        index = torch.bucketize(normal.abs(), actstore._bounds(x.device, torch.float32))
        code = index.to(torch.uint8) | ((normal < 0).to(torch.uint8) << 3)
        packed_t = code[:, 0::2] | (code[:, 1::2] << 4)
        scales = scale.reshape(*shape[:-1], width // 32).to(torch.bfloat16)
        return packed_t.reshape(*shape[:-1], width // 2).contiguous(), scales.contiguous()

    torch.manual_seed(0)
    for shape in [(2, 96), (1, 32), (512, 768)]:
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        x.view(-1)[0] = 0.0
        p1, s1 = old_store(x)
        p2, s2 = actstore.store_fp4(x)
        assert torch.equal(p1, p2), shape
        assert torch.equal(s1, s2), shape


def test_weight_codes_fp4_exact_and_api_surface() -> None:
    t = torch.tensor([[-1, 0, 1, 1], [0, -1, 0, 1]], dtype=torch.int8)
    nib = lowbit_mm.weight_codes(t, "fp4").view(torch.uint8)
    got = np.stack([nib.numpy() & 0xF, (nib.numpy() >> 4) & 0xF], axis=-1).reshape(2, 4)
    signed = np.where(got & 8, -LEVELS[got & 7], LEVELS[got & 7])
    assert np.array_equal(signed, t.numpy().astype(np.float64))
    for name in (
        "NativeTernaryLinear",
        "cached_ternarized",
        "prepare",
        "scale_grads",
        "ternary_codes",
        "stash_dscale",
        "begin_step_code_cache",
    ):
        assert name in quant.__all__
    assert "transposed_int4_codes" in packed.__all__
    assert not hasattr(lowbit_mm, "register_fused_pack")  # dead def removed (F-fix)


def test_weight_codes_fp4_needs_one_cast_not_two_compares() -> None:
    """The ternary code's int8 bits already carry level and sign: compare kernels are waste.

    {-1, 0, +1} as int8 is {255, 0, 1} as uint8, so bit 0 is |code| and bit 7 is the
    sign. The old path ran `t != 0` and `t < 0` (each followed by a cast); this pins
    that the nibble comes from one cast and bit ops, and that the values are exact.
    """
    from torch.utils._python_dispatch import TorchDispatchMode

    class Count(TorchDispatchMode):
        def __init__(self) -> None:
            self.names: list[str] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            self.names.append(str(func))
            return func(*args, **(kwargs or {}))

    t = torch.tensor([[-1, 0, 1, 1], [0, -1, 0, 1]], dtype=torch.int8)
    mode = Count()
    with mode:
        nib = lowbit_mm.weight_codes(t, "fp4").view(torch.uint8)
    assert not any(name.startswith(("aten.ne", "aten.lt")) for name in mode.names), mode.names
    assert sum(name.startswith("aten._to_copy") for name in mode.names) == 1, mode.names
    got = np.stack([nib.numpy() & 0xF, (nib.numpy() >> 4) & 0xF], axis=-1).reshape(2, 4)
    signed = np.where(got & 8, -LEVELS[got & 7], LEVELS[got & 7])
    assert np.array_equal(signed, t.numpy().astype(np.float64))
