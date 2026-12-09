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

pytestmark = pytest.mark.skipif(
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
    for m, k in ((8192, 3072), (8192, 2048), (8192, 64), (8192, 96), (16, 768)):
        x = torch.zeros((m, k), device="cuda", dtype=torch.bfloat16)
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


def test_nothing_is_published_when_the_dw_arm_is_off() -> None:
    m, k = 128, 768
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    lowbit_mm.set_mode("fp4")
    lowbit_mm.set_backward("off")
    codes, _ = lowbit_mm._quantised(x, "fp4")
    assert fp4_bwd.take_tpack(x) is None
    want, _ = lowbit_mm.quantise(x, "fp4")
    assert torch.equal(_bytes(codes), _bytes(want))
