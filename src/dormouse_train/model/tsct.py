"""Low-rank (TSCT) projections: `W = u·v`, and a ternary arm that reads both factors.

THE STORAGE. A dense `[out, in]` matrix stores `in·out` values; `u [in, rank]` and
`v [rank, out]` store `rank·(in + out)`. The read is `(x·u)·v`, two GEMMs instead of
one, and the module answers `module(x)` exactly like the `nn.Linear` it replaces so a
block never branches on storage.

THE INITIAL VARIANCE. `W' = u·v` has entries `sum_i u_ji·v_ik`: `rank` products of two
`N(0, sigma²)` draws, so `Var(W') = rank·sigma⁴`. Setting that to the dense draw's
`std²` gives `sigma = √std · rank^{-1/4}`, which is `factor_std`; the dense arm's
output variance is then reproduced without a second calibration constant.

THE TERNARY ARM. With `weight_qat="ternary_native"` both factors are read as
`scale · {-1, 0, +1}` (see `quant.py`), which makes the effective matrix a sum of
`rank` ternary outer products. The fp32 factors stay as the optimizer's shadow; the
scales are learned. The arithmetic is `(x·u_code)·v_code`, so the storage, the
forward and the STE all describe the same ternary matrix.
"""

from __future__ import annotations

import math

import torch
from dormouse_core.errors import LoudError
from torch import nn

from . import lowbit_mm, packed
from .hbit import quantize_int4
from .quant import _register, cached_read, cached_ternarized, scale_for_rms

__all__ = ["FactorLinear", "NativeFactorLinear", "factor_std", "project"]

#: Two public classes: the dense factor pair and its ternary arm.
__concepts__ = ("FactorLinear", "NativeFactorLinear")


def factor_std(std: float, rank: int) -> float:
    """Return `√std·rank^{-1/4}`: the per-factor std whose product has the dense std.

    `Var(W') = rank·sigma⁴`; equating it to `std²` gives `sigma = √std·rank^{-1/4}`.
    """
    return float(math.sqrt(std) * rank**-0.25)


class FactorLinear(nn.Module):
    """`y = (x·u)·v`, a bias-free linear whose rank-`r` factors are the parameters."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        std: float,
        device: torch.device | str | None = None,
    ) -> None:
        """Validate the rank and draw both factors at `√std·rank^{-1/4}`."""
        super().__init__()
        short = min(in_features, out_features)
        if rank < 1:
            raise LoudError(
                f"TSCT rank={rank} keeps no direction",
                f"use a rank in [1, {short}], or rank=0 for the dense arm",
            )
        if rank > short:
            raise LoudError(
                f"TSCT rank={rank} is wider than the short side {short} of "
                f"{in_features}x{out_features}",
                f"a rank above min(in, out)={short} stores directions the matrix does "
                "not have; rank=0 is the dense arm",
            )
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        scale = factor_std(std, rank)
        self.u = nn.Parameter(torch.randn(in_features, rank, device=device) * scale)
        self.v = nn.Parameter(torch.randn(rank, out_features, device=device) * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`x [..., in_features]` → `[..., out_features]` through the two factors."""
        return (x @ self.u) @ self.v

    def extra_repr(self) -> str:
        """Show the shapes the bill is quoted for."""
        return f"in_features={self.in_features}, out_features={self.out_features}, rank={self.rank}"


class NativeFactorLinear(FactorLinear):
    """A factorised linear trained as ternary from step 0, not converted afterwards.

    `u`/`v` stay fp32 only as the optimizer's shadow state. At `bits=2` every forward
    reads `scale·{-1,0,+1}` with a learnable scale; at `bits=4` it reads per-row INT4
    codes with the row's absmean scale. The straight-through estimator sends each
    shadow's gradient through unchanged.
    """

    scale_u: torch.Tensor
    scale_v: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        std: float,
        bits: int = 2,
        device: torch.device | str | None = None,
    ) -> None:
        """Draw the shadows as before; at 2 bits size both scales to restore the RMS."""
        if bits not in (2, 4):
            raise LoudError(
                f"factor bits={bits} has no read",
                "use 2 for the ternary arm or 4 for the per-row INT4 arm",
            )
        super().__init__(in_features, out_features, rank, std=std, device=device)
        self.bits = bits
        if bits == 2:
            with torch.no_grad():
                self.scale_u = nn.Parameter(scale_for_rms(self.u))
                self.scale_v = nn.Parameter(scale_for_rms(self.v))
            _register(self, "u", self.u, self.scale_u)
            _register(self, "v", self.v, self.scale_v)

    def u_code(self) -> torch.Tensor:
        """Return the only `u` value a forward may read at this bit width."""
        if self.bits == 4:
            if torch.is_grad_enabled():
                return quantize_int4(self.u)
            return cached_read(self, "u", (self.u,), lambda: quantize_int4(self.u))
        return cached_ternarized(self, "u", self.u, self.scale_u)

    def v_code(self) -> torch.Tensor:
        """Return the only `v` value a forward may read at this bit width."""
        if self.bits == 4:
            if torch.is_grad_enabled():
                return quantize_int4(self.v)
            return cached_read(self, "v", (self.v,), lambda: quantize_int4(self.v))
        return cached_ternarized(self, "v", self.v, self.scale_v)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Two GEMMs on ternary codes, one STE backward to the fp32 shadows."""
        if packed.enabled_for(x):
            if self.bits == 4:
                u, su = packed.transposed_int4_codes(self, "u", self.u)
                v, sv = packed.transposed_int4_codes(self, "v", self.v)
                return packed.int4_matmul(packed.int4_matmul(x, u, su), v, sv)
            half = packed.ternary_matmul(
                x, packed.transposed_codes(self, "u", self.u), self.scale_u
            )
            return packed.ternary_matmul(
                half, packed.transposed_codes(self, "v", self.v), self.scale_v
            )
        if lowbit_mm.enabled() and self.bits == 2:
            low = lowbit_mm.ternary_linear(self, x, self.u, self.scale_u, slot="u", transpose=True)
            if low is not None:
                low = lowbit_mm.ternary_linear(
                    self, low, self.v, self.scale_v, slot="v", transpose=True
                )
            if low is not None:
                return low
        return (x @ self.u_code()) @ self.v_code()


def project(
    in_features: int,
    out_features: int,
    rank: int,
    *,
    std: float,
    device: torch.device | str | None = None,
) -> nn.Linear | FactorLinear:
    """Build the dense `nn.Linear` at `rank=0`, the `FactorLinear` above it.

    One function so the block never branches on storage: the dense arm is the control
    the factorised arm is measured against, and both answer `module(x)` with the same
    shape and the same initial output variance.
    """
    if rank == 0:
        linear = nn.Linear(in_features, out_features, bias=False, device=device)
        nn.init.normal_(linear.weight, std=std)
        return linear
    return FactorLinear(in_features, out_features, rank, std=std, device=device)


def native_ternarize(model: nn.Module, *, bits: int = 2) -> int:
    """Swap every built `FactorLinear` to the quantised arm at `bits`."""
    if bits not in (2, 4):
        raise LoudError(
            f"factor bits={bits} has no read",
            "use 2 for the ternary arm or 4 for the per-row INT4 arm",
        )
    swapped = 0
    for module in model.modules():
        if type(module) is FactorLinear:
            module.__class__ = NativeFactorLinear
            module.bits = bits  # type: ignore[assignment]
            if bits == 2:
                with torch.no_grad():
                    module.scale_u = nn.Parameter(scale_for_rms(module.u))
                    module.scale_v = nn.Parameter(scale_for_rms(module.v))
                _register(module, "u", module.u, module.scale_u)
                _register(module, "v", module.v, module.scale_v)
            swapped += 1
    return swapped
