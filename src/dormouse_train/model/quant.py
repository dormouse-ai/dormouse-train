"""Ternary weights trained from step zero: a learnable scale and a straight-through read.

THE FORWARD READS CODES, NEVER THE SHADOW. A ternarised matrix is `scale · t` with
`t ∈ {-1, 0, +1}` and `t = round(w / mean|w|)` clipped. `w` stays fp32 as the
optimizer's shadow; the matmul sees `scale · t`, so no fp32 weight value reaches the
GEMM. The boundary is `mean|w|` under `detach`, so growing the scale changes the
magnitude of the code, never the codes themselves.

THE SCALE IS LEARNABLE. `round` has zero gradient almost everywhere, and a detached
`mean|w|` scale shrinks a Gaussian draw about six times. The scale is initialised so
the ternary read has the fp32 shadow's own RMS, which keeps the block's activation
statistics where the dense draw put them, and then trains as a scalar.

THE STRAIGHT-THROUGH ESTIMATOR. The backward passes the incoming gradient to the
shadow unchanged and `Σ grad·t` to the scale. The shadow therefore receives exactly
the gradient a dense matrix holding the same ternary values would receive; the
forward, not the backward, is where the quantisation lives.

WHY A CLASS SWAP, NOT A CONSTRUCTOR FLAG. `Block` builds the same dense modules in
both arms and `native_ternarize` swaps their class afterwards. The draw, and a
checkpoint's loaded values, survive the swap; only the scale parameter is added.
The tied head lives outside the blocks and is never swapped: ternarising the token
table would quantise the logits' matrix and the embedding together.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional

__all__ = [
    "NativeBinaryLinear",
    "NativeTernaryLinear",
    "binarize",
    "native_binarize",
    "native_ternarize",
    "scale_for_rms",
    "take_ste_backward",
    "ternarized",
]

#: Straight-through backwards issued since the last read; zeroed by `take_ste_backward`.
_ste_backward = 0

#: Decision boundary for the ternary code. `absmean` is BitNet's, `gaussian` is the
#: MSE-optimal boundary for a Gaussian weight, measured at +1.5 dB SQNR on our matrices.
_THRESHOLD_MODE = "absmean"


def _threshold(shadow: torch.Tensor) -> torch.Tensor:
    """Return the code boundary from the shadow's own magnitude, detached.

    The boundary must not move with the learnable scale: if it did, multiplying the
    scale by two would shift the codes as well as their magnitude.
    """
    if _THRESHOLD_MODE == "gaussian":
        #: For a three-level quantiser on a Gaussian, the MSE-optimal decision boundary is
        #: 0.612 sigma and the level is 1.225 sigma; BitNet's mean absolute value is
        #: 0.798 sigma, which zeroes a third more weights than the optimum.
        return (shadow.detach().std().clamp_min(1e-8) * 0.6120).reshape(())
    return shadow.detach().abs().mean().clamp_min(1e-8)


def set_threshold_mode(mode: str) -> None:
    """Choose the ternary decision boundary: `absmean` (BitNet) or `gaussian` (optimal)."""
    global _THRESHOLD_MODE
    if mode not in ("absmean", "gaussian"):
        raise ValueError(f"threshold mode {mode!r} is not absmean or gaussian")
    _THRESHOLD_MODE = mode


def scale_for_rms(shadow: torch.Tensor) -> torch.Tensor:
    """Return the scale whose ternary read has the shadow's fp32 RMS at init.

    A plain `mean|x|` init would shrink a Gaussian factor about six times after
    rounding, which moves every activation statistic on step 0. Restoring the RMS
    keeps the dense draw's variance contract while the scale stays trainable.
    """
    with torch.no_grad():
        threshold = _threshold(shadow)
        if _THRESHOLD_MODE == "gaussian":
            level = shadow.detach().std().clamp_min(1e-8) * 1.2247
            return level.reshape(()).clone()
        t = (shadow / threshold).round().clamp(-1, 1)
        code_rms = t.square().mean().sqrt().clamp_min(1e-8)
        return (shadow.square().mean().sqrt() / code_rms).reshape(()).clone()


class _TernarySTE(torch.autograd.Function):
    """Forward `scale·{-1,0,+1}`; straight-through to the shadow, real gradient to scale."""

    @staticmethod
    def forward(
        ctx: Any, shadow: torch.Tensor, scale: torch.Tensor, threshold: torch.Tensor
    ) -> torch.Tensor:
        """Return the ternary read; no fp32 shadow value reaches the matmul."""
        if _THRESHOLD_MODE == "gaussian":
            sigma = shadow.detach().std().clamp_min(1e-8)
            t = torch.sign(shadow) * (shadow.abs() > 0.6120 * sigma).to(shadow.dtype)
        else:
            t = (shadow / threshold).round().clamp(-1, 1)
        ctx.save_for_backward(t)
        return scale * t

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Pass `grad` to the shadow unchanged and `Σ grad·t` to the learnable scale."""
        global _ste_backward
        _ste_backward += 1
        (t,) = ctx.saved_tensors
        return grad, (grad * t).sum(), None


def ternarized(shadow: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Return the only forward read of a ternarised matrix: `scale·{-1,0,+1}`."""
    return cast("torch.Tensor", _TernarySTE.apply(shadow, scale, _threshold(shadow)))


def take_ste_backward() -> int:
    """Return and reset the number of STE backwards since the previous read."""
    global _ste_backward
    seen = _ste_backward
    _ste_backward = 0
    return seen


class NativeTernaryLinear(nn.Linear):
    """An `nn.Linear` whose forward reads a ternary code, not its fp32 weight.

    The fp32 weight is the optimizer's shadow only. `scale` is sized at construction
    (or at `native_ternarize`) to keep the layer's ternary RMS equal to the dense
    draw's, and is the one parameter that can move every code's magnitude at once.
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
        """Build the dense draw, then size the scale to its ternary read's RMS."""
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        with torch.no_grad():
            self.scale = nn.Parameter(scale_for_rms(self.weight))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run `nn.Linear`'s contract on the ternary code, never on the fp32 shadow."""
        return functional.linear(x, ternarized(self.weight, self.scale), self.bias)


def native_ternarize(model: nn.Module) -> int:
    """Swap every plain `nn.Linear` under `model` to the native arm; return the count.

    A class swap, not a rebuild: the weight keeps the draw (or a checkpoint's loaded
    values) and only the scale parameter is added.
    """
    swapped = 0
    for module in model.modules():
        if type(module) is nn.Linear:
            module.__class__ = NativeTernaryLinear
            with torch.no_grad():
                module.scale = nn.Parameter(scale_for_rms(module.weight))
            swapped += 1
    return swapped


class _BinarySTE(torch.autograd.Function):
    """`sign(w)·scale` forward, straight-through backward with a scale gradient."""

    @staticmethod
    def forward(ctx: Any, shadow: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Read the sign of every weight, scaled; the shadow never reaches the GEMM."""
        codes = torch.sign(shadow)
        ctx.save_for_backward(codes)
        return codes * scale

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pass `grad` to the shadow and `Σ grad·sign` to the learnable scale."""
        global _ste_backward
        _ste_backward += 1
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
