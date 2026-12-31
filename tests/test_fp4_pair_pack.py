"""One pass over the activation must produce the bytes both GEMMs read.

The forward reads an activation packed down K; the backward's `gᵀ·x` reads the same
activation packed down M, with one scale per 16 rows of a column. Both scales are
maxes over a 16-wide group, so a 16-row tile owns every extent either packaging needs:
the fused quantiser writes both nibble streams from one read, and the backward no
longer repacks the activation.

The four claims, and why each has teeth:
  * the row pack is byte-identical to the unfused `quantise(x, "fp4")` for 100 shapes
    (a different tiling, so only an exact reduction can match);
  * the column pack is byte-identical to `quantise_transposed(x)` for 100 shapes,
    which is the 128x4 scale layout the GEMM reads;
  * the backward's weight gradient equals the unfused arm's bitwise, and the fused
    counter proves which arm ran;
  * outside the shapes the tile can serve, the fused quantiser declines.

Run on the GPU interpreter; `make check` skips it.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

import pytest
import torch

from dormouse_train.model import fp4_bwd, lowbit_mm

#: The kernel tests need a card; the shape refusal is pure Python and runs anywhere.
needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the fused quantiser is a CUDA kernel"
)

#: The shapes the one-pass tile serves: the dw GEMM needs K on 128, the tile needs M
#: on 16, and above K=1024 a 16-row tile stops fitting in registers.
WIDTHS = (128, 256, 384, 512, 640, 768, 896, 1024)


@pytest.fixture(autouse=True)
def _restore() -> Iterator[None]:
    """Leave the low-bit arm off and the caches empty; each test arms what it needs."""
    yield
    lowbit_mm.set_mode("off")
    lowbit_mm.set_backward("off")
    fp4_bwd.clear_tpacks()


def _shapes() -> list[tuple[int, int]]:
    """The real step's width, then 100 seeded shapes the tiling must survive."""
    shapes = [(8192, 768), (64, 768), (192, 1024), (128, 128)]
    rng = random.Random(20261209)
    shapes += [(64 * rng.randint(1, 32), rng.choice(WIDTHS)) for _ in range(100)]
    return shapes


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8)


def _row_scale_idx(m: int, k: int) -> torch.Tensor:
    """The 128x4 tile slots one e4m3 scale per row occupies; the rest is not written."""
    rows = torch.arange(m, device="cuda")
    base = (rows // 128) * ((k // 64) * 512) + (rows % 32) * 16 + ((rows % 128) // 32) * 4
    kg = torch.arange(k // 64, device="cuda")
    lane = torch.arange(4, device="cuda")
    return torch.unique((base[:, None, None] + kg[None, :, None] * 512 + lane).reshape(-1))


def _t_scale_idx(m: int, k: int) -> torch.Tensor:
    """The same tile for the column pack: one scale per column per 16-row group."""
    cols = torch.arange(k, device="cuda")
    base = (cols // 128) * ((m // 64) * 512) + (cols % 32) * 16 + ((cols % 128) // 32) * 4
    m64 = torch.arange(m // 64, device="cuda")
    lane = torch.arange(4, device="cuda")
    return torch.unique((base[None, :, None] + m64[:, None, None] * 512 + lane).reshape(-1))


@needs_cuda
def test_both_packs_are_byte_identical_for_100_shapes() -> None:
    torch.manual_seed(0)
    lowbit_mm.set_mode("fp4")
    lowbit_mm.set_backward("dw")
    for m, k in _shapes():
        x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 2.0
        want_codes, want_scales = lowbit_mm.quantise(x, "fp4")
        want_tcodes, want_tscales = fp4_bwd.quantise_transposed(x)
        got = fp4_bwd.quantise_pair(x)
        assert got is not None, f"no pair for {m}x{k}"
        codes, scales, tcodes, tscales = got
        where = f"{m}x{k}"
        assert torch.equal(_bytes(codes), _bytes(want_codes)), f"row codes at {where}"
        rows = _row_scale_idx(m, k)
        assert torch.equal(_bytes(scales)[rows], _bytes(want_scales)[rows]), (
            f"row scales at {where}"
        )
        assert torch.equal(_bytes(tcodes), _bytes(want_tcodes)), f"dw codes at {where}"
        cols = _t_scale_idx(m, k)
        assert torch.equal(_bytes(tscales)[cols], _bytes(want_tscales)[cols]), (
            f"dw scales at {where}"
        )


def test_the_quantiser_declines_outside_its_window() -> None:
    for m, k in ((8192, 64), (8192, 96), (16, 768)):
        #: The refusal is shape arithmetic, so it must hold on a CPU-only host.
        x = torch.zeros((m, k), dtype=torch.bfloat16)
        assert fp4_bwd.quantise_pair(x) is None, f"{m}x{k}"


def _arm(m: int, k: int, n: int, seed: int) -> tuple[torch.nn.Module, torch.Tensor, torch.Tensor]:
    """A bf16 activation and a ternary projection armed for the fp4 backward."""
    from dormouse_train.model.quant import scale_for_rms

    torch.manual_seed(seed)
    module = torch.nn.Linear(k, n, bias=False, device="cuda")
    module.scale = torch.nn.Parameter(scale_for_rms(module.weight.detach()))
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    shadow = module.weight.detach().clone().requires_grad_(True)
    return module, x, shadow


def _weight_grad(module: torch.nn.Module, x: torch.Tensor, shadow: torch.Tensor) -> torch.Tensor:
    """`gᵀ·x` through the armed backward for `loss = sum(x·Wᵀ)`."""
    out = lowbit_mm.ternary_linear(module, x, shadow, module.scale, slot="w")
    out.sum().backward()
    assert shadow.grad is not None
    return shadow.grad.clone()


def _input_grad(
    module: torch.nn.Module,
    x: torch.Tensor,
    shadow: torch.Tensor,
    grad: torch.Tensor | None = None,
) -> torch.Tensor:
    """`g·W` through the armed backward, optionally with `grad` as the incoming gradient."""
    out = lowbit_mm.ternary_linear(module, x, shadow, module.scale, slot="w")
    out.backward(torch.ones_like(out) if grad is None else grad)
    assert x.grad is not None
    return x.grad.clone()


@needs_cuda
def test_wide_rows_chunk_the_pair_without_changing_the_dw_pack() -> None:
    """K=3072 (a down projection) chunks over columns; the dw pack is per column,
    so it stays byte-identical to the separate transposed pack, and the backward
    takes the fused pack instead of repacking the activation."""
    torch.manual_seed(0)
    lowbit_mm.set_mode("fp4")
    lowbit_mm.set_backward("dw")
    m, k = 8192, 3072
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 2.0
    want_tcodes, want_tscales = fp4_bwd.quantise_transposed(x)
    got = fp4_bwd.quantise_pair(x)
    assert got is not None, "no pair for 8192x3072"
    _codes, _scales, tcodes, tscales = got
    assert torch.equal(_bytes(tcodes), _bytes(want_tcodes)), "dw codes at 8192x3072"
    cols = _t_scale_idx(m, k)
    assert torch.equal(_bytes(tscales)[cols], _bytes(want_tscales)[cols]), "dw scales at 8192x3072"

    module, xa, shadow = _arm(128, k, 768, seed=3)
    module.__dict__.pop("_fp4_shift", None)
    _weight_grad(module, xa, shadow)
    stats = lowbit_mm.take_stats()
    assert stats.get("bwd_dw_fused", 0) == 1, stats
    assert stats.get("bwd_dw_pack", 0) == 0, stats
    assert stats.get("quantise_pair", 0) == 1, stats


@needs_cuda
def test_the_backward_takes_the_quantiser_pack() -> None:
    m, k, n = 128, 768, 128
    lowbit_mm.set_mode("fp4")
    lowbit_mm.set_backward("dw")
    module, x, shadow = _arm(m, k, n, seed=1)

    #: Arm 1: the forward's quantiser published the dw pack, so the backward must
    #: reuse it and launch no pack of its own.
    module.__dict__.pop("_fp4_shift", None)
    fused = _weight_grad(module, x, shadow)
    stats = lowbit_mm.take_stats()
    assert stats.get("bwd_dw_fused", 0) == 1, stats
    assert stats.get("bwd_dw_pack", 0) == 0, stats
    assert stats.get("quantise_pair", 0) == 1, stats

    #: Arm 2: same weights, same input, the fused quantiser disabled: the backward
    #: packs the activation itself, and must land on the same gradient.
    fp4_bwd.clear_tpacks()
    module.__dict__.pop("_fp4_shift", None)
    shadow.grad = None
    lowbit_mm.quantise_pair = lambda *a, **kw: None  # type: ignore[assignment]
    try:
        separate = _weight_grad(module, x, shadow)
    finally:
        del lowbit_mm.quantise_pair
    stats = lowbit_mm.take_stats()
    assert stats.get("bwd_dw_pack", 0) == 1, stats
    assert stats.get("bwd_dw_fused", 0) == 0, stats
    assert torch.equal(fused, separate), "the reused pack is not the separate pack"


@needs_cuda
def test_nothing_is_published_when_the_dw_arm_is_off() -> None:
    m, k = 128, 768
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    lowbit_mm.set_mode("fp4")
    lowbit_mm.set_backward("off")
    codes, _ = lowbit_mm._quantised(x, "fp4")
    assert fp4_bwd.take_tpack(x) is None
    want, _ = lowbit_mm.quantise(x, "fp4")
    assert torch.equal(_bytes(codes), _bytes(want))


@needs_cuda
def test_a_ragged_window_matches_the_aligned_reference() -> None:
    """648 rows must equal the same call at 704 with an explicit zero tail, bitwise.

    648 = 8x81 is off 64 and used to raise inside `quantise_rows`. The padding is
    exact, not an approximation: the gradient and the saved operand gain zero rows,
    which contribute nothing to either product.
    """
    m, k, n = 648, 768, 128
    lowbit_mm.set_mode("fp4")
    lowbit_mm.set_backward("both")
    module, x, shadow = _arm(704, k, n, seed=7)

    #: Reference: the same arithmetic on 704 rows, with the last 56 rows of both the
    #: activation and the incoming gradient zero.
    tail = torch.zeros((704 - m, k), device="cuda", dtype=torch.bfloat16)
    x_ref = torch.cat((x[:m].detach(), tail)).requires_grad_(True)
    grad = torch.zeros((704, n), device="cuda", dtype=torch.bfloat16)
    grad[:m] = 1.0
    want = _input_grad(module, x_ref, shadow, grad)
    assert shadow.grad is not None
    want_dw = shadow.grad.clone()

    module.__dict__.pop("_fp4_shift", None)
    shadow.grad = None
    lowbit_mm.take_stats()
    x_ragged = x[:m].detach().clone().requires_grad_(True)
    got = _input_grad(module, x_ragged, shadow)
    stats = lowbit_mm.take_stats()

    assert got.shape == (m, k)
    assert torch.equal(got, want[:m]), "the padded rows changed the ragged result"
    assert stats.get("bwd_pad") == 1, stats
    assert stats.get("bwd_dx_fp4") == 1, stats
    #: The padded operands are zero rows, which contribute nothing to `gᵀ·x`, so the
    #: dw arm runs four-bit on the padded pack instead of falling back to dense.
    assert stats.get("bwd_dw_fp4") == 1, stats
    assert stats.get("bwd_dw_dense", 0) == 0, stats
    assert shadow.grad is not None
    dw_rel = float((shadow.grad - want_dw).norm() / want_dw.norm().clamp_min(1e-30))
    assert dw_rel <= 0.01, dw_rel


@needs_cuda
def test_a_64_aligned_window_keeps_the_whole_fp4_backward() -> None:
    """A shape already on 64 must not take the padding branch nor lose an arm."""
    m, k, n = 704, 768, 128
    lowbit_mm.set_mode("fp4")
    lowbit_mm.set_backward("both")
    module, x, shadow = _arm(m, k, n, seed=8)

    dx = _input_grad(module, x, shadow)
    stats = lowbit_mm.take_stats()

    assert dx.shape == (m, k)
    assert stats.get("bwd_pad", 0) == 0, stats
    assert stats.get("bwd_dx_fp4") == 1, stats
    assert stats.get("bwd_dw_fp4") == 1, stats
    assert stats.get("bwd_dw_dense", 0) == 0, stats
    assert shadow.grad is not None and shadow.grad.shape == (n, k)


@needs_cuda
def test_the_narrow_widths_take_the_fp4_backward() -> None:
    """K=64 (the KDA latent up-projections) and N=64 (the down-projections) used
    to fall back dense on the %128 gates; `_scaled_mm` serves both widths, so
    the whole backward runs four-bit and lands within quantiser error."""
    from dormouse_train.model.quant import ternary_codes

    lowbit_mm.set_mode("fp4")
    lowbit_mm.set_backward("both")
    for m, k, n in ((8192, 64, 768), (8192, 64, 256), (8192, 768, 64), (648, 64, 768)):
        module, x, shadow = _arm(m, k, n, seed=11)
        module.__dict__.pop("_fp4_shift", None)
        lowbit_mm.take_stats()
        grad = torch.randn((m, n), device="cuda", dtype=torch.bfloat16)
        dx = _input_grad(module, x, shadow, grad)
        stats = lowbit_mm.take_stats()
        where = f"{m}x{k}->{n}"
        assert stats.get("bwd_dx_fp4") == 1, (where, stats)
        assert stats.get("bwd_dw_fp4") == 1, (where, stats)
        assert stats.get("bwd_dx_dense", 0) == 0, (where, stats)
        assert stats.get("bwd_dw_dense", 0) == 0, (where, stats)
        code = ternary_codes(shadow.detach()).double()
        want_dx = grad.double() @ (code * module.scale.detach().double())
        dx_rel = float((dx.double() - want_dx).norm() / want_dx.norm())
        assert dx_rel <= 0.15, (where, dx_rel)
        assert shadow.grad is not None
        want_dw = grad.double().t() @ x.detach().double()
        dw_rel = float((shadow.grad.double() - want_dw).norm() / want_dw.norm())
        assert dw_rel <= 0.15, (where, dw_rel)


@needs_cuda
def test_the_scale_gradient_survives_the_fp4_dw() -> None:
    """`dscale = sum(dt * code)` over the whole weight amplifies the fp4 dw
    error by cancellation: dt's 13% elementwise error becomes a multiple of
    the (small, cancelling) dense scale gradient, sign flips included, and
    AdamW turns that into full-size steps on every ternary scale. The scale
    gradient must come from the dense identity `<g, x @ code^T>` whenever
    the dw arm ran four-bit, so it stays at dense accuracy."""
    lowbit_mm.set_mode("fp4")
    worst = 0.0
    for seed in range(8):
        # A random-signed incoming gradient, as in training: dt then has no
        # systematic alignment with the codes, and the scale sum cancels.
        torch.manual_seed(1000 + seed)
        grad = torch.randn((1024, 768), device="cuda", dtype=torch.bfloat16)
        lowbit_mm.set_backward("off")
        mod_d, xd, sh_d = _arm(1024, 768, 768, seed=seed)
        mod_d.__dict__.pop("_fp4_shift", None)
        _input_grad(mod_d, xd, sh_d, grad)
        assert mod_d.scale.grad is not None
        want = mod_d.scale.grad.detach().double()
        lowbit_mm.set_backward("dw")
        mod_w, xw, sh_w = _arm(1024, 768, 768, seed=seed)
        mod_w.__dict__.pop("_fp4_shift", None)
        _input_grad(mod_w, xw, sh_w, grad)
        assert mod_w.scale.grad is not None
        got = mod_w.scale.grad.detach().double()
        rel = float((got - want).norm() / want.norm().clamp_min(1e-12))
        worst = max(worst, rel)
    assert worst < 0.35, worst


@needs_cuda
def test_the_deferred_scale_gradient_survives_the_fp4_dw() -> None:
    """Production runs backward under `deferred_scale()`, which used to bypass the
    dense-identity fix above: `_LowBitLinear.backward` returned `dscale=None` and
    `quant.scale_grads` fell back to `sum(shadow.grad * code)` over the fp4 dw `dt`,
    the cancelling sum. The deferred path must now stash the same dense identity per
    use and `scale_grads` must prefer it, at dense accuracy and with no sign flips,
    accumulating over uses and starting clean after each consumption."""
    from dormouse_train.model import quant

    lowbit_mm.set_mode("fp4")
    m, k, n = 8192, 768, 768
    for seed in range(4):
        torch.manual_seed(2000 + seed)
        grad = torch.randn((m, n), device="cuda", dtype=torch.bfloat16)
        grad2 = torch.randn((m, n), device="cuda", dtype=torch.bfloat16)

        lowbit_mm.set_backward("off")
        mod_d, xd, sh_d = _arm(m, k, n, seed=seed)
        mod_d.__dict__.pop("_fp4_shift", None)
        _input_grad(mod_d, xd, sh_d, grad)
        _input_grad(mod_d, xd, sh_d, grad2)
        assert mod_d.scale.grad is not None
        want = mod_d.scale.grad.detach().double()

        lowbit_mm.set_backward("dw")
        mod_w, xw, sh_w = _arm(m, k, n, seed=seed)
        mod_w.__dict__.pop("_fp4_shift", None)
        quant._register(mod_w, "weight", sh_w, mod_w.scale)
        with quant.deferred_scale():
            _input_grad(mod_w, xw, sh_w, grad)
            _input_grad(mod_w, xw, sh_w, grad2)
            assert mod_w.scale.grad is None, "deferred backward must not set the scale grad"
            quant.scale_grads(mod_w)
        assert mod_w.scale.grad is not None
        got = mod_w.scale.grad.detach().double()
        rel = float((got - want).norm() / want.norm().clamp_min(1e-12))
        cos = float(torch.nn.functional.cosine_similarity(got.reshape(-1), want.reshape(-1), dim=0))
        assert rel <= 0.05, (seed, rel)
        assert cos > 0.9, (seed, cos)

        #: Consumption zeroes the stash: a fresh single use lands on the dense answer
        #: for that use alone, not on the stale sum of the two uses above.
        sh_w.grad = None
        mod_w.scale.grad = None
        with quant.deferred_scale():
            _input_grad(mod_w, xw, sh_w, grad)
            quant.scale_grads(mod_w)
        lowbit_mm.set_backward("off")
        mod_1, x1, sh_1 = _arm(m, k, n, seed=seed)
        mod_1.__dict__.pop("_fp4_shift", None)
        _input_grad(mod_1, x1, sh_1, grad)
        assert mod_1.scale.grad is not None and mod_w.scale.grad is not None
        rel1 = float(
            (mod_w.scale.grad.double() - mod_1.scale.grad.double()).norm()
            / mod_1.scale.grad.double().norm().clamp_min(1e-12)
        )
        assert rel1 <= 0.05, (seed, rel1)
        lowbit_mm.set_backward("dw")
