"""Binary and FP4 weight arms: the formats below and above ternary.

Both keep the fp32 weight as the optimizer's shadow and read codes in the forward, so no
shadow value reaches a GEMM. The FP4 arm uses the E2M1 level grid in 32-weight groups,
because the logarithmic grid matches a Gaussian weight better than uniform steps at the
same four bits: 19.9 dB against 18.6 dB signal-to-quantisation-noise on our matrices.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional

from . import packed
from .quant import cached_read, note_ste_backward, scale_for_rms

__all__ = [
    "E2M1_LEVELS",
    "NativeBinaryLinear",
    "NativeInt4Linear",
    "binarize",
    "int4_quantized",
    "native_binarize",
    "native_int4ize",
]

#: Group size for the FP4 scale, the same 32 the SQNR measurement used.
INT4_GROUP = 32


class _BinarySTE(torch.autograd.Function):
    """`sign(w)·scale` forward, straight-through backward with a scale gradient."""

    @staticmethod
    def forward(shadow: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Read the sign of every weight, scaled; the shadow never reaches the GEMM."""
        return torch.sign(shadow) * scale

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        """Save the codes, so functorch transforms can differentiate this op."""
        ctx.save_for_backward(torch.sign(inputs[0]))

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pass `grad` to the shadow and `Σ grad·sign` to the learnable scale."""
        note_ste_backward()
        (codes,) = ctx.saved_tensors
        return grad, (grad * codes).sum()


def binarize(shadow: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Return the one-bit read of a matrix: `scale` times a sign."""
    return cast("torch.Tensor", _BinarySTE.apply(shadow, scale))


class NativeBinaryLinear(nn.Linear):
    """An `nn.Linear` whose forward reads one sign bit per weight.

    One bit per weight is half the ternary file, and the price is that the zero state
    disappears: a ternary matrix can silence a weight, a binary one cannot. The scale
    keeps the read's RMS equal to the shadow's, so the block's variance contract holds.
    """

    scale: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Build the dense draw, then size the scale to its binary read's RMS."""
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        with torch.no_grad():
            self.scale = nn.Parameter(scale_for_rms(self.weight))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run `nn.Linear`'s contract on the sign code, never on the fp32 shadow."""
        return functional.linear(x, binarize(self.weight, self.scale), self.bias)


def native_binarize(model: nn.Module) -> int:
    """Swap every plain `nn.Linear` under `model` to the binary arm; return the count."""
    swapped = 0
    for module in model.modules():
        if type(module) is nn.Linear:
            module.__class__ = NativeBinaryLinear
            with torch.no_grad():
                module.scale = nn.Parameter(scale_for_rms(module.weight))
            swapped += 1
    return swapped


#: The non-negative levels of E2M1 (FP4): 0, 0.5, 1, 1.5, 2, 3, 4, 6. A logarithmic grid
#: matches a Gaussian weight far better than uniform steps; measured 19.9 dB versus 18.6 dB
#: for the same four bits with per-group scales.
E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

#: Group size for the FP4 scale, the same 32 the INT4 report measured.
INT4_GROUP = 32


class _Int4STE(torch.autograd.Function):
    """Forward `E2M1(w/s)·s`, straight-through to the shadow."""

    @staticmethod
    def forward(shadow: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
        """Quantise in 32-weight groups; the shadow itself never reaches the GEMM."""
        shape = shadow.shape
        if shadow.numel() % INT4_GROUP:
            raise ValueError(
                f"FP4 groups of {INT4_GROUP} need a multiple of {INT4_GROUP} weights, "
                f"got {shadow.numel()}"
            )
        rows = shadow.reshape(-1, INT4_GROUP)
        scale = rows.detach().abs().amax(dim=1, keepdim=True) / 6.0
        scale = scale.clamp_min(1e-8)
        normalised = rows / scale
        index = (normalised.detach().abs().unsqueeze(-1) - levels.view(1, 1, -1)).abs().argmin(-1)
        code = torch.gather(levels.expand(rows.shape[0], INT4_GROUP, -1), 2, index.unsqueeze(-1))
        signed = torch.sign(rows) * code.squeeze(-1)
        return (signed * scale).reshape(shape)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        """Save the quantised read, so functorch transforms can differentiate this op."""
        ctx.save_for_backward(output.detach())

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Straight-through: the shadow receives the gradient unchanged."""
        note_ste_backward()
        return grad, None


def int4_quantized(shadow: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """Return the FP4 read of a matrix: E2M1 levels with one scale per 32 weights."""
    return cast("torch.Tensor", _Int4STE.apply(shadow, levels))


class NativeInt4Linear(nn.Linear):
    """An `nn.Linear` whose forward reads FP4 weights in 32-weight groups."""

    levels: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Build the dense draw and register the FP4 level grid as a buffer."""
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.register_buffer(
            "levels", torch.tensor(E2M1_LEVELS, dtype=self.weight.dtype), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run `nn.Linear`'s contract on the FP4 code, never on the fp32 shadow."""
        if packed.enabled_for(x):
            code, scales = packed.int4_codes(self, "weight", self.weight)
            return packed.int4_matmul(x, code, scales)
        if torch.is_grad_enabled():
            #: The straight-through node is what carries the gradient to the shadow;
            #: a cached read is a constant, so training keeps the op that has a backward.
            code = int4_quantized(self.weight, self.levels)
        else:
            code = cached_read(
                self, "weight", (self.weight,), lambda: int4_quantized(self.weight, self.levels)
            )
        return functional.linear(x, code if code.dtype == x.dtype else code.to(x.dtype), self.bias)


def native_int4ize(model: nn.Module) -> int:
    """Swap every plain `nn.Linear` under `model` to the FP4 arm; return the count."""
    swapped = 0
    for module in model.modules():
        if type(module) is nn.Linear:
            module.__class__ = NativeInt4Linear
            module.register_buffer(
                "levels", torch.tensor(E2M1_LEVELS, dtype=module.weight.dtype), persistent=False
            )
            swapped += 1
    return swapped
