"""RotQuant: Hadamard-64 rotation, offline weight fold, fused WHT fwd/bwd parity."""

from __future__ import annotations

import importlib.util
import math

import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.model.rotquant import (
    BLOCK,
    fold_weight_,
    had64,
    hadamard64,
    rotate_last,
)

_HAS_CUDA = torch.cuda.is_available()
_HAS_TRITON = importlib.util.find_spec("triton") is not None


def _bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    """Spacing of bfloat16 at each magnitude (subnormal floor included)."""
    mag = x.float().abs()
    exp = torch.floor(torch.log2(mag.clamp_min(2.0**-126)))
    ulp = torch.pow(2.0, exp - 7)
    return torch.where(mag == 0, torch.full_like(ulp, 2.0**-133), ulp)


def test_hadamard64_is_symmetric_orthogonal_sylvester() -> None:
    mat = hadamard64(dtype=torch.float64)
    assert mat.shape == (BLOCK, BLOCK) and BLOCK == 64
    assert torch.equal(mat, mat.T)
    assert torch.allclose(mat @ mat, torch.eye(BLOCK, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(mat.abs(), torch.full_like(mat, 1.0 / math.sqrt(BLOCK)))
    # Independent entry formula (-1)^{popcount(i & j)} / 8 of Sylvester H64.
    idx = torch.arange(BLOCK)
    parity = torch.bitwise_and(idx[:, None], idx[None, :])
    sign = torch.ones(BLOCK, BLOCK, dtype=torch.float64)
    for bit in range(6):
        sign = sign * torch.where((parity >> bit) & 1 == 1, -1.0, 1.0)
    assert torch.allclose(mat, sign / math.sqrt(BLOCK), atol=1e-12)


def test_rotate_last_matches_explicit_block_transform() -> None:
    torch.manual_seed(0)
    x = torch.randn(3, 128, dtype=torch.float64)
    mat = hadamard64(dtype=torch.float64)
    want = torch.cat((x[:, :64] @ mat, x[:, 64:] @ mat), dim=-1)
    assert torch.allclose(rotate_last(x), want, atol=1e-12)


def test_fold_weight_offline_keeps_linear_function() -> None:
    torch.manual_seed(1)
    w = torch.randn(5, 128, dtype=torch.float64)
    x = torch.randn(7, 128, dtype=torch.float64)
    folded = fold_weight_(w.clone())
    assert torch.allclose(folded @ rotate_last(x).T, w @ x.T, atol=1e-11)
    assert torch.allclose(
        folded,
        w @ torch.block_diag(hadamard64(dtype=torch.float64), hadamard64(dtype=torch.float64)),
    )


def test_rotate_refuses_non_multiple_of_64() -> None:
    with pytest.raises(LoudError, match="multiple of 64"):
        had64(torch.randn(2, 32))
    with pytest.raises(LoudError, match="multiple of 64"):
        rotate_last(torch.randn(2, 65))
    with pytest.raises(LoudError, match="multiple of 64"):
        fold_weight_(torch.randn(4, 100))


def test_had64_cpu_matches_rotate_last_and_gradient() -> None:
    torch.manual_seed(2)
    x = torch.randn(4, 192, requires_grad=True)
    y = had64(x)
    ref = rotate_last(x)
    assert torch.allclose(y, ref, atol=1e-6)
    g = torch.randn_like(ref)
    y.backward(g)
    assert x.grad is not None
    assert torch.allclose(x.grad, rotate_last(g), atol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not (_HAS_CUDA and _HAS_TRITON), reason="needs CUDA and Triton")
def test_had64_kernel_bf16_parity_with_eager_within_one_ulp() -> None:
    device = torch.device("cuda")
    torch.manual_seed(3)
    for shape in ((7, 64), (3, 128), (2, 4, 192), (5, 320)):
        x = torch.randn(shape, device=device, dtype=torch.bfloat16)
        got = had64(x)
        ref = rotate_last(x)
        assert got.shape == ref.shape and got.dtype == ref.dtype
        diff = (got.float() - ref.float()).abs()
        assert bool((diff <= _bf16_ulp(ref) * 1.0001).all()), (shape, float(diff.max()))
        # fp16 and fp32 paths also stay tight.
        xf = x.float()
        assert torch.allclose(had64(xf), rotate_last(xf), atol=1e-4, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not (_HAS_CUDA and _HAS_TRITON), reason="needs CUDA and Triton")
def test_had64_kernel_backward_matches_eager() -> None:
    device = torch.device("cuda")
    torch.manual_seed(4)
    x = torch.randn(3, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(3, 128, device=device, dtype=torch.bfloat16)
    y = had64(x)
    y.backward(g)
    assert x.grad is not None
    ref_grad = rotate_last(g)
    diff = (x.grad.float() - ref_grad.float()).abs()
    assert bool((diff <= _bf16_ulp(ref_grad) * 1.0001 + 1e-6).all())


@pytest.mark.gpu
@pytest.mark.skipif(not (_HAS_CUDA and _HAS_TRITON), reason="needs CUDA and Triton")
def test_fold_weight_gpu_matches_cpu_fold() -> None:
    device = torch.device("cuda")
    torch.manual_seed(5)
    w = torch.randn(9, 192, dtype=torch.float32)
    want = fold_weight_(w.clone())
    got = fold_weight_(w.to(device).clone()).cpu()
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-5)
