"""Fused pointwise ops: the torch reference, the counters, and the CUDA kernel.

The contract has three halves. The torch path must compute the formulas it says it
computes, with the same adjoints as a hand-written chain. The accounting must name
the path that actually ran: `fused_eager` on the fallback and the library's
`fused_*_fwd/bwd` on the kernel. And the kernel must reproduce the reference in the
dtypes the step uses, because a fused path that is 1e-2 off is a different model.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch.nn import functional as F

from dormouse_train.model import fused

ATOL = 1e-6


@pytest.fixture(autouse=True)
def _restore_mode() -> Iterator[None]:
    """Leave the module in `auto`; the tests below flip it per case."""
    yield
    fused.set_fused(None)


def reference_norm(
    x: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The residual and its RMSNorm, written here so the wrapper is not its oracle."""
    residual = x + delta
    xf = residual.to(torch.float32)
    normed = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight).to(x.dtype)
    return residual, normed


def test_eager_residual_norm_matches_the_formula() -> None:
    torch.manual_seed(0)
    fused.set_fused(False)
    x = torch.randn(2, 4, 8)
    delta = torch.randn(2, 4, 8)
    weight = torch.randn(8)
    residual, normed = fused.residual_norm(x, delta, weight, 1e-6)
    want_residual, want_normed = reference_norm(x, delta, weight, 1e-6)
    assert torch.allclose(residual, want_residual)
    assert torch.allclose(normed, want_normed, atol=ATOL)
    assert fused.mode() == "off"


def test_eager_glu_is_silu_times_up() -> None:
    torch.manual_seed(1)
    fused.set_fused(False)
    gate = torch.randn(2, 4, 8)
    up = torch.randn(2, 4, 8)
    assert torch.allclose(fused.glu(gate, up), F.silu(gate) * up)


def test_eager_situ_is_x_tanh_sigmoid_x() -> None:
    torch.manual_seed(11)
    fused.set_fused(False)
    gate = torch.randn(2, 4, 8)
    up = torch.randn(2, 4, 8)
    want = gate * torch.tanh(torch.sigmoid(gate)) * up
    assert torch.allclose(fused.glu(gate, up, act="situ"), want)


def test_situ_gradients_match_the_torch_chain() -> None:
    torch.manual_seed(12)
    fused.set_fused(False)
    gate = torch.randn(2, 4, 8, requires_grad=True)
    up = torch.randn(2, 4, 8, requires_grad=True)
    fused.glu(gate, up, act="situ").sum().backward()

    ag = gate.detach().clone().requires_grad_(True)
    au = up.detach().clone().requires_grad_(True)
    (ag * torch.tanh(torch.sigmoid(ag)) * au).sum().backward()
    assert torch.allclose(gate.grad, ag.grad, atol=1e-6)
    assert torch.allclose(up.grad, au.grad, atol=1e-6)


def test_situ_counts_the_eager_rows() -> None:
    fused.set_fused(False)
    gate = torch.randn(2, 4, 8)
    counters = Counters()
    fused.glu(gate, gate, counters, act="situ")
    assert counters.counts[fused.EAGER_COUNTER] == gate.numel()


def test_eager_residual_scale_broadcasts_one_scalar_per_row() -> None:
    torch.manual_seed(2)
    fused.set_fused(False)
    x = torch.randn(2, 4, 8)
    delta = torch.randn(2, 4, 8)
    scale = torch.rand(2, 4)
    want = x + delta * scale.unsqueeze(-1)
    assert torch.allclose(fused.residual_scale(x, delta, scale), want)


def test_the_eager_path_counts_the_rows_it_processed() -> None:
    fused.set_fused(False)
    x = torch.randn(2, 4, 8)
    delta = torch.randn(2, 4, 8)
    weight = torch.randn(8)
    gate = torch.randn(2, 4, 8)
    counters = Counters()
    fused.residual_norm(x, delta, weight, 1e-6, counters)
    fused.glu(gate, gate, counters)
    fused.residual_scale(x, delta, torch.rand(2, 4), counters)
    assert counters.counts[fused.EAGER_COUNTER] == 8 + 64 + 8


def test_residual_norm_gradients_match_the_torch_chain() -> None:
    torch.manual_seed(3)
    fused.set_fused(False)
    x = torch.randn(2, 4, 8, requires_grad=True)
    delta = torch.randn(2, 4, 8, requires_grad=True)
    weight = torch.randn(8, requires_grad=True)
    residual, normed = fused.residual_norm(x, delta, weight, 1e-6)
    (normed.square().sum() + residual.sum()).backward()
    got = (x.grad, delta.grad, weight.grad)

    ax = x.detach().clone().requires_grad_(True)
    ad = delta.detach().clone().requires_grad_(True)
    aw = weight.detach().clone().requires_grad_(True)
    ares, anorm = reference_norm(ax, ad, aw, 1e-6)
    (anorm.square().sum() + ares.sum()).backward()
    for other, want in zip(got, (ax.grad, ad.grad, aw.grad), strict=True):
        assert other is not None and want is not None
        assert torch.allclose(other, want, atol=1e-6)


def test_glu_gradients_match_the_torch_chain() -> None:
    torch.manual_seed(4)
    fused.set_fused(False)
    gate = torch.randn(2, 4, 8, requires_grad=True)
    up = torch.randn(2, 4, 8, requires_grad=True)
    fused.glu(gate, up).sum().backward()

    ag = gate.detach().clone().requires_grad_(True)
    au = up.detach().clone().requires_grad_(True)
    (F.silu(ag) * au).sum().backward()
    assert torch.allclose(gate.grad, ag.grad, atol=1e-6)
    assert torch.allclose(up.grad, au.grad, atol=1e-6)


def test_residual_scale_gradients_match_the_torch_chain() -> None:
    torch.manual_seed(5)
    fused.set_fused(False)
    x = torch.randn(2, 4, 8, requires_grad=True)
    delta = torch.randn(2, 4, 8, requires_grad=True)
    scale = torch.rand(2, 4, requires_grad=True)
    fused.residual_scale(x, delta, scale).sum().backward()

    ax = x.detach().clone().requires_grad_(True)
    ad = delta.detach().clone().requires_grad_(True)
    ascale = scale.detach().clone().requires_grad_(True)
    (ax + ad * ascale.unsqueeze(-1)).sum().backward()
    assert torch.allclose(delta.grad, ad.grad, atol=1e-6)
    assert torch.allclose(scale.grad, ascale.grad, atol=1e-6)


def test_mixed_dtype_residual_norm_matches_eager_and_keeps_the_delta_dtype() -> None:
    """The fp32 stream and a bf16 autocast write: cast the delta, not the stream."""
    torch.manual_seed(7)
    fused.set_fused(False)
    x = torch.randn(2, 4, 8, requires_grad=True)
    delta = torch.randn(2, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(8, requires_grad=True)
    residual, normed = fused.residual_norm(x, delta, weight, 1e-6)
    (normed.square().sum() + residual.sum()).backward()

    ax = x.detach().clone().requires_grad_(True)
    ad = delta.detach().clone().requires_grad_(True)
    aw = weight.detach().clone().requires_grad_(True)
    ares, anorm = reference_norm(ax, ad, aw, 1e-6)
    (anorm.square().sum() + ares.sum()).backward()

    assert residual.dtype == torch.float32 and normed.dtype == torch.float32
    assert torch.allclose(residual, ares)
    assert torch.allclose(normed, anorm, atol=ATOL)
    assert delta.grad is not None and delta.grad.dtype == torch.bfloat16
    for other, want in zip(
        (x.grad, delta.grad, weight.grad), (ax.grad, ad.grad, aw.grad), strict=True
    ):
        assert other is not None and want is not None
        assert torch.allclose(other, want, atol=1e-6)


def test_mixed_dtype_residual_scale_matches_eager_and_keeps_the_delta_dtype() -> None:
    """`x + delta * scale` with an fp32 stream and a bf16 write."""
    torch.manual_seed(8)
    fused.set_fused(False)
    x = torch.randn(2, 4, 8, requires_grad=True)
    delta = torch.randn(2, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    scale = torch.rand(2, 4, requires_grad=True)
    out = fused.residual_scale(x, delta, scale)
    out.sum().backward()

    ax = x.detach().clone().requires_grad_(True)
    ad = delta.detach().clone().requires_grad_(True)
    ascale = scale.detach().clone().requires_grad_(True)
    want = ax + ad.to(ax.dtype) * ascale.unsqueeze(-1)
    want.sum().backward()

    assert out.dtype == torch.float32
    assert torch.allclose(out, want)
    assert delta.grad is not None and delta.grad.dtype == torch.bfloat16
    for other, expected in zip(
        (x.grad, delta.grad, scale.grad), (ax.grad, ad.grad, ascale.grad), strict=True
    ):
        assert other is not None and expected is not None
        assert torch.allclose(other, expected, atol=1e-6)


def test_strict_mode_refuses_a_silent_cpu_fallback() -> None:
    fused.set_fused(True)
    assert fused.mode() == "on"
    x = torch.randn(2, 4, 8)
    with pytest.raises(LoudError, match="fused kernel requested"):
        fused.residual_norm(x, x, torch.randn(8), 1e-6)


def test_the_kernel_counter_names_the_norm_backward() -> None:
    """`None` without the package; otherwise the library's own backward counter."""
    assert fused.kernel_counter() in (None, "fused_norm_bwd")


def test_available_is_false_on_a_cpu_only_host() -> None:
    if torch.cuda.is_available():
        pytest.skip("this check pins the CPU decision")
    assert fused.available() is False


def run_residual_norm(
    x: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    strict: bool,
    counters: Counters,
) -> tuple[torch.Tensor, ...]:
    """Forward and the three adjoints through one path, returned detached."""
    tx = x.detach().clone().requires_grad_(True)
    td = delta.detach().clone().requires_grad_(True)
    tw = weight.detach().clone().requires_grad_(True)
    fused.set_fused(strict)
    residual, normed = fused.residual_norm(tx, td, tw, 1e-6, counters)
    normed.float().square().sum().backward()
    assert tx.grad is not None and td.grad is not None and tw.grad is not None
    return residual.detach(), normed.detach(), tx.grad, td.grad, tw.grad


@pytest.mark.gpu
def test_the_kernel_matches_eager_with_a_mixed_dtype_delta() -> None:
    """The live step: an fp32 residual stream and a bf16 autocast sublayer write."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    kernels = pytest.importorskip("dormouse_kernels.fused")
    if not kernels.available():
        pytest.skip("Triton is not installed")
    device = torch.device("cuda")
    torch.manual_seed(9)
    x = torch.randn(4, 8, 16, device=device, dtype=torch.float32)
    delta = torch.randn(4, 8, 16, device=device, dtype=torch.bfloat16)
    weight = torch.randn(16, device=device, dtype=torch.float32)
    eager = run_residual_norm(x, delta, weight, False, Counters())
    counters = Counters()
    kernel = run_residual_norm(x, delta, weight, True, counters)
    for got, want in zip(kernel, eager, strict=True):
        assert torch.allclose(got, want, atol=2e-2)
    assert kernel[3].dtype == torch.bfloat16
    rows = x.numel() // x.shape[-1]
    assert counters.counts[kernels.FUSED_NORM_FWD] == rows
    assert counters.counts[kernels.FUSED_NORM_BWD] == rows


def run_norm(
    x: torch.Tensor, weight: torch.Tensor, strict: bool, counters: Counters
) -> tuple[torch.Tensor, ...]:
    """Forward and the two adjoints of the pre-norm, returned detached."""
    tx = x.detach().clone().requires_grad_(True)
    tw = weight.detach().clone().requires_grad_(True)
    fused.set_fused(strict)
    normed = fused.norm(tx, tw, 1e-6, counters)
    normed.float().square().sum().backward()
    assert tx.grad is not None and tw.grad is not None
    return normed.detach(), tx.grad, tw.grad


def test_eager_norm_matches_the_formula() -> None:
    torch.manual_seed(5)
    fused.set_fused(False)
    x = torch.randn(2, 4, 8)
    weight = torch.randn(8)
    got = fused.norm(x, weight, 1e-6)
    xf = x.to(torch.float32)
    want = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * weight
    assert torch.allclose(got, want, atol=ATOL)


@pytest.mark.gpu
def test_the_norm_kernel_matches_eager_in_fp32_and_bf16() -> None:
    """One launch replaces the pre-norm's eager chain; same value, same adjoints.

    A block applies this norm twice, so a pre-norm that disagreed with the reference
    by 1e-2 would put the residual stream on a different trajectory by layer three.
    """
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    kernels = pytest.importorskip("dormouse_kernels.fused")
    if not kernels.available():
        pytest.skip("Triton is not installed")
    device = torch.device("cuda")
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        torch.manual_seed(4)
        x = torch.randn(4, 8, 16, device=device, dtype=dtype)
        weight = torch.randn(16, device=device, dtype=dtype)
        want = run_norm(x, weight, False, Counters())
        counters = Counters()
        got = run_norm(x, weight, True, counters)
        for a, b in zip(got, want, strict=True):
            assert torch.allclose(a, b, atol=atol)
        rows = x.numel() // x.shape[-1]
        assert counters.counts[kernels.FUSED_NORM_FWD] == rows
        assert counters.counts[kernels.FUSED_NORM_BWD] == rows
        assert counters.counts[fused.EAGER_COUNTER] == 0


@pytest.mark.gpu
def test_the_kernel_matches_eager_in_fp32_and_fp16() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    kernels = pytest.importorskip("dormouse_kernels.fused")
    if not kernels.available():
        pytest.skip("Triton is not installed")
    device = torch.device("cuda")
    for dtype, atol in ((torch.float32, 1e-5), (torch.float16, 2e-2)):
        torch.manual_seed(6)
        x = torch.randn(4, 8, 16, device=device, dtype=dtype)
        delta = torch.randn(4, 8, 16, device=device, dtype=dtype)
        weight = torch.randn(16, device=device, dtype=dtype)
        eager = run_residual_norm(x, delta, weight, False, Counters())
        counters = Counters()
        kernel = run_residual_norm(x, delta, weight, True, counters)
        for got, want in zip(kernel, eager, strict=True):
            assert torch.allclose(got, want, atol=atol)
        rows = x.numel() // x.shape[-1]
        assert counters.counts[kernels.FUSED_NORM_FWD] == rows
        assert counters.counts[kernels.FUSED_NORM_BWD] == rows
        assert counters.counts[fused.EAGER_COUNTER] == 0
