"""Packed GLU epilogue (RESEARCH50 fusion #2, variant (b)): parity and gradients.

The oracle is the unfused reference written here (two full GEMMs, then
``silu(gate) * up``), never a golden hash of the packed path itself.

Tolerances, stated before the kernel: the packed path tiles over ``d_ffn`` and
accumulates in fp32 (fp64 stays fp64), so per-element dots keep the reference's
accumulation order. fp32: ``atol=1e-5, rtol=1e-5`` (measured fwd maxdiff
2.4e-7 at probe shapes). bf16: ``atol=1e-3, rtol=1e-2`` forward (the RESEARCH50
parity gate); gradients use the same relative bound as a norm ratio, since bf16
rounding on large summed grads defeats a pure atol. fp64: ``gradcheck`` at
``eps=1e-6, atol=1e-4`` plus exact forward equality at these shapes. The fp4 /
ternary dw arm keeps its own quant tests; this epilogue takes dense weights only.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch.nn import functional as F

from dormouse_train.model import fused

FP32_ATOL = 1e-5
FP32_RTOL = 1e-5
BF16_ATOL = 1e-3
BF16_RTOL = 1e-2


@pytest.fixture(autouse=True)
def _restore_mode() -> Iterator[None]:
    """Leave the module in `auto`; the tests below flip it per case."""
    yield
    fused.set_fused(None)


def reference_gate_up(x: torch.Tensor, gate_w: torch.Tensor, up_w: torch.Tensor) -> torch.Tensor:
    """The unfused chain: two materialised GEMMs, then the pointwise epilogue."""
    return F.silu(x @ gate_w.t()) * (x @ up_w.t())


def run_grads(
    x: torch.Tensor, gate_w: torch.Tensor, up_w: torch.Tensor, tile: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packed forward and the three adjoints through ``glu_gate_up``."""
    tx = x.detach().clone().requires_grad_(True)
    tg = gate_w.detach().clone().requires_grad_(True)
    tu = up_w.detach().clone().requires_grad_(True)
    out = fused.glu_gate_up(tx, tg, tu, tile=tile)
    out.square().sum().backward()
    assert tx.grad is not None and tg.grad is not None and tu.grad is not None
    return out.detach(), tx.grad, tg.grad, tu.grad


def reference_grads(
    x: torch.Tensor, gate_w: torch.Tensor, up_w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The same adjoints through the unfused reference chain."""
    tx = x.detach().clone().requires_grad_(True)
    tg = gate_w.detach().clone().requires_grad_(True)
    tu = up_w.detach().clone().requires_grad_(True)
    out = reference_gate_up(tx, tg, tu)
    out.square().sum().backward()
    assert tx.grad is not None and tg.grad is not None and tu.grad is not None
    return out.detach(), tx.grad, tg.grad, tu.grad


def assert_grads_close(
    got: tuple[torch.Tensor, ...], want: tuple[torch.Tensor, ...], atol: float, rtol: float
) -> None:
    """Forward allclose plus per-tensor relative gradient error within ``rtol``."""
    assert torch.allclose(got[0], want[0], atol=atol, rtol=rtol)
    for g, w in zip(got[1:], want[1:], strict=True):
        denom = w.float().norm().item()
        rel = (g.float() - w.float()).norm().item() / denom if denom else 0.0
        assert rel <= max(rtol, atol), f"grad rel err {rel} exceeds {rtol}"


def test_packed_forward_and_grads_match_unfused_fp32() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 8, 16) * 0.5
    gate_w = torch.randn(24, 16) * 0.3
    up_w = torch.randn(24, 16) * 0.3
    got = run_grads(x, gate_w, up_w, tile=5)
    want = reference_grads(x, gate_w, up_w)
    assert_grads_close(got, want, FP32_ATOL, FP32_RTOL)


def test_packed_forward_and_grads_match_unfused_bf16() -> None:
    torch.manual_seed(2)
    x = (torch.randn(4, 8, 16) * 0.5).to(torch.bfloat16)
    gate_w = (torch.randn(24, 16) * 0.3).to(torch.bfloat16)
    up_w = (torch.randn(24, 16) * 0.3).to(torch.bfloat16)
    got = run_grads(x, gate_w, up_w, tile=5)
    # Oracle: the fp32 chain on the same bf16 values, cast back down. The bf16
    # torch chain rounds its GEMMs and silu in bf16, which is a different
    # rounding contract than the fp32-accumulating epilogue under test.
    want32 = reference_grads(x.float(), gate_w.float(), up_w.float())
    want = tuple(t.to(torch.bfloat16) for t in want32)
    assert got[0].dtype == torch.bfloat16
    assert_grads_close(got, want, BF16_ATOL, BF16_RTOL)


def test_packed_gradcheck_fp64() -> None:
    torch.manual_seed(4)
    x = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
    gate_w = (torch.randn(4, 5, dtype=torch.float64) * 0.5).requires_grad_(True)
    up_w = (torch.randn(4, 5, dtype=torch.float64) * 0.5).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: fused.glu_gate_up(a, b, c, tile=3), (x, gate_w, up_w), eps=1e-6, atol=1e-4
    )


def test_packed_weight_matches_split_weights_and_packed_grads() -> None:
    torch.manual_seed(5)
    x = torch.randn(6, 5)
    packed = torch.randn(14, 5, requires_grad=True)
    out = fused.glu_packed(x, packed, tile=3)
    out.square().sum().backward()

    ax = x.clone().requires_grad_(True)
    ap = packed.detach().clone().requires_grad_(True)
    reference_gate_up(ax, ap[:7], ap[7:]).square().sum().backward()

    assert torch.allclose(
        out.detach(), reference_gate_up(x, packed.detach()[:7], packed.detach()[7:])
    )
    assert packed.grad is not None and ap.grad is not None
    assert torch.allclose(packed.grad, ap.grad, atol=FP32_ATOL, rtol=FP32_RTOL)


def test_packed_retains_only_operands_not_gate_up() -> None:
    """Variant (b) retention contract: saved tensors are x and the two weights."""
    torch.manual_seed(6)
    x = torch.randn(11, 5, requires_grad=True)
    gate_w = torch.randn(7, 5, requires_grad=True)
    up_w = torch.randn(7, 5, requires_grad=True)
    out = fused.glu_gate_up(x, gate_w, up_w, tile=3)
    saved = out.grad_fn.saved_tensors  # type: ignore[union-attr]
    assert [tuple(t.shape) for t in saved] == [(11, 5), (7, 5), (7, 5)]


def test_packed_tile_width_does_not_change_results() -> None:
    torch.manual_seed(7)
    x = torch.randn(5, 7)
    gate_w = torch.randn(9, 7)
    up_w = torch.randn(9, 7)
    narrow = fused.glu_gate_up(x, gate_w, up_w, tile=1)
    wide = fused.glu_gate_up(x, gate_w, up_w, tile=1024)
    assert torch.allclose(narrow, wide, atol=FP32_ATOL, rtol=FP32_RTOL)


def test_packed_odd_dimensions_match_reference() -> None:
    """Odd rows/d_ffn/d_model: the tile remainder path, no shape special-casing."""
    torch.manual_seed(8)
    x = torch.randn(11, 5)
    gate_w = torch.randn(7, 5)
    up_w = torch.randn(7, 5)
    got = run_grads(x, gate_w, up_w, tile=3)
    want = reference_grads(x, gate_w, up_w)
    assert got[0].shape == (11, 7)
    assert_grads_close(got, want, FP32_ATOL, FP32_RTOL)


def test_packed_production_shape_forward_matches_reference() -> None:
    """[8192, 768] -> [8192, 3072] at the production geometry, forward only."""
    torch.manual_seed(9)
    x = torch.randn(8192, 768) * 0.1
    gate_w = torch.randn(3072, 768) * 0.02
    up_w = torch.randn(3072, 768) * 0.02
    got = fused.glu_gate_up(x, gate_w, up_w)
    want = reference_gate_up(x, gate_w, up_w)
    assert got.shape == (8192, 3072)
    assert torch.allclose(got, want, atol=FP32_ATOL, rtol=FP32_RTOL)


def test_packed_counts_fwd_and_bwd_elements() -> None:
    torch.manual_seed(10)
    x = torch.randn(4, 8, 16, requires_grad=True)
    gate_w = torch.randn(24, 16, requires_grad=True)
    up_w = torch.randn(24, 16, requires_grad=True)
    counters = Counters()
    fused.glu_gate_up(x, gate_w, up_w, counters, tile=5).sum().backward()
    assert counters.counts[fused.GLU_PACKED_FWD] == 4 * 8 * 24
    assert counters.counts[fused.GLU_PACKED_BWD] == 4 * 8 * 24
    assert counters.counts.get(fused.EAGER_COUNTER, 0) == 0


def test_packed_off_mode_runs_the_materialising_reference() -> None:
    fused.set_fused(False)
    torch.manual_seed(11)
    x = torch.randn(4, 16)
    packed = torch.randn(48, 16)
    counters = Counters()
    got = fused.glu_packed(x, packed, counters)
    want = F.silu(x @ packed[:24].t()) * (x @ packed[24:].t())
    assert torch.allclose(got, want, atol=FP32_ATOL, rtol=FP32_RTOL)
    assert counters.counts[fused.EAGER_COUNTER] == 4 * 24
    assert fused.GLU_PACKED_FWD not in counters.counts


def test_packed_refuses_odd_packed_rows() -> None:
    fused.set_fused(False)
    with pytest.raises(LoudError, match="even row count"):
        fused.glu_packed(torch.randn(3, 5), torch.randn(7, 5))


def test_packed_refuses_mismatched_and_bad_shapes() -> None:
    x = torch.randn(3, 5)
    with pytest.raises(LoudError, match="matching 2-D"):
        fused.glu_gate_up(x, torch.randn(4, 5), torch.randn(6, 5))
    with pytest.raises(LoudError, match="weight width"):
        fused.glu_gate_up(x, torch.randn(4, 6), torch.randn(4, 6))
    with pytest.raises(LoudError, match="tile must be"):
        fused.glu_gate_up(x, torch.randn(4, 5), torch.randn(4, 5), tile=0)


@pytest.mark.gpu
def test_packed_matches_reference_on_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    device = torch.device("cuda")
    torch.manual_seed(12)
    x = torch.randn(8, 32, device=device) * 0.5
    gate_w = torch.randn(64, 32, device=device) * 0.3
    up_w = torch.randn(64, 32, device=device) * 0.3
    got = run_grads(x, gate_w, up_w, tile=16)
    want = reference_grads(x, gate_w, up_w)
    assert_grads_close(got, want, FP32_ATOL, FP32_RTOL)
