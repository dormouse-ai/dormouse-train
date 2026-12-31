"""RotQuant Hadamard-64 block rotation: offline weight fold + fused WHT fwd/bwd.

The rotation is a fixed normalized Sylvester Hadamard matrix `M = H_64 / 8`
applied independently to each 64-element block of the input dimension:
weights fold offline (`W @ blockdiag(M)`, no runtime cost) and activations
rotate `x @ blockdiag(M)` with a six-stage butterfly Triton kernel in fp32,
rounded once to the input dtype. The matrix is symmetric and orthogonal
(`M^T = M = M^{-1}`), so backward is the same WHT on the incoming gradient.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from dormouse_core.errors import LoudError

# Triton's decorator and kernels are untyped by construction (repo convention).
# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"

__all__ = ["BLOCK", "fold_weight_", "had64", "hadamard64", "rotate_last"]

BLOCK = 64

_HADAMARD: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _triton_ok() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


if _triton_ok():  # pragma: no cover - kernel body runs only on CUDA
    import triton
    import triton.language as tl

    @triton.jit
    def _butterfly(x, HALF: tl.constexpr, OUT: tl.constexpr, BLK: tl.constexpr):
        """One Hadamard stage on `BLK` independent 64-vectors (add/sub pairs)."""
        p = tl.permute(tl.reshape(x, (BLK, OUT, 2, HALF)), (0, 1, 3, 2))
        a, b = tl.split(p)
        joined = tl.join(a + b, a - b)
        return tl.reshape(tl.permute(joined, (0, 1, 3, 2)), (BLK, 64))

    @triton.jit
    def _had64_kernel(X, OUT, N, BLK: tl.constexpr, SPLIT: tl.constexpr):
        """Normalized Hadamard-64 on BLK blocks per program: 6 fp32 add stages."""
        pid = tl.program_id(0)
        off = pid * (BLK * 64) + tl.arange(0, BLK * 64)
        mask = off < N
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        x = tl.reshape(x, (BLK, 64))
        x = _butterfly(x, 1, 32, BLK)
        x = _butterfly(x, 2, 16, BLK)
        x = _butterfly(x, 4, 8, BLK)
        x = _butterfly(x, 8, 4, BLK)
        x = _butterfly(x, 16, 2, BLK)
        x = _butterfly(x, 32, 1, BLK)
        out = tl.reshape(x * 0.125, (BLK * 64,))
        tl.store(OUT + off, out, mask=mask)


def hadamard64(
    device: torch.device | str | None = None, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Normalized Sylvester Hadamard-64 matrix `H_64 / 8` (row action `x @ M`)."""
    key = (str(torch.device(device)) if device is not None else "cpu", dtype)
    cached = _HADAMARD.get(key)
    if cached is not None:
        return cached
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < BLOCK:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    mat: torch.Tensor = (h / (BLOCK**0.5)).to(device=device, dtype=dtype)
    _HADAMARD[key] = mat
    return mat


def rotate_last(x: torch.Tensor) -> torch.Tensor:
    """Eager reference `x @ blockdiag(M)` along the last dim (64-blocks)."""
    if x.shape[-1] % BLOCK:
        raise LoudError(
            f"RotQuant last dim {x.shape[-1]} is not tiled by {BLOCK}",
            "the Hadamard-64 block rotation needs a multiple of 64 input dim",
        )
    if x.numel() == 0:
        return x.clone()
    shape = x.shape
    blocks = x.reshape(*shape[:-1], shape[-1] // BLOCK, BLOCK)
    return (blocks @ hadamard64(x.device, x.dtype)).reshape(shape)


def _launch_had64(x: torch.Tensor, out: torch.Tensor) -> None:
    n = x.numel()
    blocks = 8
    if n == 0:
        return
    grid = ((n + blocks * BLOCK - 1) // (blocks * BLOCK),)
    _had64_kernel[grid](x, out, n, BLK=blocks, SPLIT=0, num_warps=4)


class _Had64Fn(torch.autograd.Function):
    """`x @ M` with the same WHT as backward (`M^T = M`)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        out = torch.empty_like(xc)
        _launch_had64(xc, out)
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:
        gc = grad.contiguous()
        out = torch.empty_like(gc)
        _launch_had64(gc, out)
        return out


def had64(x: torch.Tensor) -> torch.Tensor:
    """`x @ blockdiag(M)` on CUDA (Triton fwd+bwd); eager reference elsewhere."""
    if x.shape[-1] % BLOCK:
        raise LoudError(
            f"RotQuant last dim {x.shape[-1]} is not tiled by {BLOCK}",
            "the Hadamard-64 block rotation needs a multiple of 64 input dim",
        )
    if (
        x.is_cuda
        and _triton_ok()
        and x.dtype
        in (
            torch.float32,
            torch.bfloat16,
            torch.float16,
        )
    ):
        return cast(torch.Tensor, _Had64Fn.apply(x))
    return rotate_last(x)


def fold_weight_(w: torch.Tensor) -> torch.Tensor:
    """Fold the rotation into a weight offline: `w <- w @ blockdiag(M)` in place."""
    if w.shape[-1] % BLOCK:
        raise LoudError(
            f"RotQuant weight last dim {w.shape[-1]} is not tiled by {BLOCK}",
            "the Hadamard-64 block rotation needs a multiple of 64 input dim",
        )
    if w.numel() == 0:
        return w
    shape = w.shape
    nb = shape[-1] // BLOCK
    mat = hadamard64(w.device, w.dtype)
    with torch.no_grad():
        folded = w.reshape(*shape[:-1], nb, BLOCK) @ mat
        w.copy_(folded.reshape(shape))
    return w
