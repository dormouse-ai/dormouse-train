"""Quant arms no shipped config can select, moved out of the engine.

Census (19 shipped configs): ``lowbit_mode`` is ``nvfp4`` 73 field-uses and
``off`` 9; ``int8`` 0, ``fp8`` 0. ``weight_qat`` is ternary_native / int4_native
/ none, never binary. No config field reaches the gaussian threshold. The
engine therefore keeps one path (nvfp4 + ternary/int4 weight formats + off) and
these arms live here, kept rather than deleted so they can be measured again.

Contents:
- int8 / fp8 low-bit GEMM: CPU twin, Triton quantiser, weight codes, matmul.
- binary weight read: ``sign(w)*scale`` STE and its ``nn.Linear``.
- gaussian ternary threshold: the 0.612-sigma code rule.

Tests: ``sandbox/tests/test_quant_variants.py``.
"""

# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"

from __future__ import annotations

from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional

from dormouse_train.model.lowbit_mm import _pow2
from dormouse_train.model.quant import note_ste_backward, scale_for_rms
from dormouse_train.model.scalars import scalar

__all__ = [
    "NativeBinaryLinear",
    "binarize",
    "gaussian_codes",
    "gaussian_scale_for_rms",
    "gaussian_threshold",
    "matmul",
    "quantise",
    "weight_codes",
]


# ---------------------------------------------------------------- int8 / fp8 GEMM


@triton.jit
def _quant_i8_kernel(X, OUT, SC, K: tl.constexpr, BLOCK: tl.constexpr):
    """Per-row int8 codes (round-half-away, clamp +-127) and fp32 scale."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    keep = cols < K
    x = tl.load(X + row * K + cols, mask=keep, other=0.0).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x)) * (1.0 / 127.0), 1e-12)
    v = x / s
    q = tl.where(v >= 0.0, tl.floor(v + 0.5), -tl.floor(-v + 0.5))
    q = tl.maximum(tl.minimum(q, 127.0), -127.0)
    tl.store(OUT + row * K + cols, q.to(tl.int8), mask=keep)
    tl.store(SC + row, s)


@triton.jit
def _quant_fp8_kernel(X, OUT, SC, K: tl.constexpr, BLOCK: tl.constexpr):
    """Per-row e4m3 codes and fp32 scale (amax/448)."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    keep = cols < K
    x = tl.load(X + row * K + cols, mask=keep, other=0.0).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x)) * (1.0 / 448.0), 1e-12)
    tl.store(OUT + row * K + cols, (x / s).to(tl.float8e4nv), mask=keep)
    tl.store(SC + row, s)


def _quantise_cpu(x: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch twin of the 8-bit quantisers (same codes, scales, layouts)."""
    xf = x.contiguous().float()
    if kind == "int8":
        s = (xf.abs().amax(dim=1) / 127.0).clamp_min(1e-12)
        v = xf / s.unsqueeze(1)
        q = (torch.sign(v) * torch.floor(v.abs() + 0.5)).clamp(-127.0, 127.0)
        return q.to(torch.int8), s
    if kind == "fp8":
        s = (xf.abs().amax(dim=1) / 448.0).clamp_min(1e-12)
        return (xf / s.unsqueeze(1)).to(torch.float8_e4m3fn), s
    raise ValueError(f"no 8-bit quantiser for {kind!r}")


def quantise(x: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    """x [M,K] -> (codes, scale) for int8 or fp8. Triton on CUDA, torch twin on CPU."""
    m, k = x.shape
    if not x.is_cuda:
        return _quantise_cpu(x.reshape(-1, k), kind)
    xc = x.contiguous()
    block = _pow2(k)
    if kind == "int8":
        out = torch.empty((m, k), dtype=torch.int8, device=x.device)
        scale = torch.empty((m,), dtype=torch.float32, device=x.device)
        _quant_i8_kernel[(m,)](xc, out, scale, k, block, num_warps=max(4, block // 256))
        return out, scale
    if kind == "fp8":
        out = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
        scale = torch.empty((m,), dtype=torch.float32, device=x.device)
        _quant_fp8_kernel[(m,)](xc, out, scale, k, block, num_warps=max(4, block // 256))
        return out, scale
    raise ValueError(f"no 8-bit quantiser for {kind!r}")


def weight_codes(t: torch.Tensor, kind: str) -> torch.Tensor:
    """Ternary int8 code -> 8-bit GEMM operand. Exact: {-1,0,+1} on every grid."""
    if kind == "fp8":
        return t.to(torch.float8_e4m3fn)
    return t.contiguous()


def matmul(
    x: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    kind: str,
    n: int,
) -> torch.Tensor:
    """The int8 / fp8 GEMM dispatch the engine's `_matmul` used to carry."""
    if kind == "int8":
        codes, s = quantise(x, "int8")
        acc = torch._int_mm(codes, packed)
        out = acc.to(x.dtype) * s.to(x.dtype).unsqueeze(-1)
        out = out * scale.to(x.dtype)
    elif kind == "fp8":
        codes, s = quantise(x, "fp8")
        sb = torch.full((1, n), 1.0, dtype=torch.float32, device=x.device)
        sb.mul_(scale.float())
        out = torch._scaled_mm(
            codes, packed.t(), scale_a=s.unsqueeze(-1), scale_b=sb, out_dtype=x.dtype
        )
    else:
        raise ValueError(f"no 8-bit matmul for {kind!r}")
    return out.reshape(*x.shape[:-1], n)


# ---------------------------------------------------------------- binary weights


class _BinarySTE(torch.autograd.Function):
    @staticmethod
    def forward(shadow: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return torch.sign(shadow) * scale

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        ctx.save_for_backward(torch.sign(inputs[0]))

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        note_ste_backward()
        (codes,) = ctx.saved_tensors
        return grad, (grad * codes).sum()


def binarize(shadow: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return cast("torch.Tensor", _BinarySTE.apply(shadow, scale))


class NativeBinaryLinear(nn.Linear):
    """sign(w)*scale read. state_dict: weight, scale."""

    scale: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        with torch.no_grad():
            self.scale = nn.Parameter(scale_for_rms(self.weight))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return functional.linear(x, binarize(self.weight, self.scale), self.bias)


# ------------------------------------------------------------ gaussian threshold


def gaussian_threshold(shadow: torch.Tensor) -> torch.Tensor:
    """0.612 sigma: the optimal three-level boundary for a gaussian shadow."""
    sigma = shadow.detach().std().clamp_min(scalar(1e-8, shadow))
    return (sigma * scalar(0.6120, shadow)).reshape(())


def gaussian_codes(shadow: torch.Tensor) -> torch.Tensor:
    detached = shadow.detach()
    sigma = detached.std().clamp_min(scalar(1e-8, shadow))
    return torch.sign(detached) * (detached.abs() > scalar(0.6120, shadow) * sigma).to(
        detached.dtype
    )


def gaussian_scale_for_rms(shadow: torch.Tensor) -> torch.Tensor:
    """Scale whose gaussian-thresholded read has the shadow's RMS."""
    with torch.no_grad():
        level = shadow.detach().std().clamp_min(scalar(1e-8, shadow)) * scalar(1.2247, shadow)
        return level.reshape(()).clone()
