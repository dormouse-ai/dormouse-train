"""Fused pointwise ops with an eager fallback: the chains a step repeats.

    residual_norm(x, delta, w)  → (x + delta, rmsnorm(x + delta))
    glu(gate, up, act)          → act(gate) * up
    residual_scale(x, d, s)     → x + d * s

`glu` carries the FFN gate: `swiglu` is `silu`, `situ` is `x·tanh(sigmoid(x))`.
Only `swiglu` has a Triton kernel; `situ` takes the torch path and counts it.

The Triton kernels live in ``dormouse_kernels.fused``; this module is the engine's
switch over them. ``DORMOUSE_TRAIN_FUSED=auto|on|off`` (default ``auto``) picks the
path: ``on`` refuses a silent fallback, ``auto`` uses the kernel only when the device
is CUDA and the package is importable.

TWO PATHS, ONE ACCOUNTING. The torch fallback increments ``fused_eager``; the kernel
path increments the library's ``fused_*_fwd``/``fused_*_bwd`` counters. The trainer
enables the kernel counter only when the path is expected to run, so a flag that
claims a kernel cannot report zero.

MIXED DTYPE IS THE LIVE STEP. Under bf16 autocast the residual stream stays fp32
while the attention/FFN projections write bf16, so ``residual_norm`` receives an
fp32 stream and a bf16 delta. The second operand is cast to the first one's dtype
before either path runs: bf16 -> fp32 is exact, and the cast's backward hands the
gradient back at the operand's own dtype. The two tensors must still agree on shape
and device; a mismatch there is still a bug, not a recipe.
"""

from __future__ import annotations

import os
from typing import Any, cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch.nn import functional as F

from . import scalars

__all__ = [
    "EAGER_COUNTER",
    "available",
    "glu",
    "kernel_counter",
    "mode",
    "norm",
    "residual_norm",
    "residual_scale",
    "set_fused",
    "situ",
]

#: Set on the torch path, per row, so a bench can prove which path produced the step.
EAGER_COUNTER = "fused_eager"

#: Environment switch read once at import; tests and benches call `set_fused`.
MODE_ENV = "DORMOUSE_TRAIN_FUSED"

_MODE = os.environ.get(MODE_ENV, "auto").lower()
_LIB: Any | None = None
_LOADED = False


def set_fused(on: bool | None) -> None:
    """``True`` requires the Triton path, ``False`` forces eager, ``None`` is auto."""
    global _MODE
    _MODE = "auto" if on is None else ("on" if on else "off")
    if _LIB is not None:
        _LIB.set_fused(None if _MODE == "auto" else _MODE == "on")


def mode() -> str:
    """Return the current mode: ``auto``, ``on`` or ``off``."""
    return _MODE


def _lib() -> Any | None:
    """Import ``dormouse_kernels.fused`` once; ``None`` when it is not installed."""
    global _LIB, _LOADED
    if not _LOADED:
        _LOADED = True
        try:
            from dormouse_kernels import fused as module
        except ImportError:
            _LIB = None
            return _LIB
        module.set_fused(None if _MODE == "auto" else _MODE == "on")
        _LIB = module
    return _LIB


def available() -> bool:
    """Return whether the kernel path can run here."""
    lib = _lib()
    return _MODE != "off" and lib is not None and bool(lib.available())


def kernel_counter() -> str | None:
    """The library counter that proves the fused norm backward ran, or ``None``."""
    lib = _lib()
    if lib is None:
        return None
    return str(lib.FUSED_NORM_BWD)


def _use(t: torch.Tensor) -> bool:
    """Choose the kernel for this tensor; an explicit ``on`` never falls back."""
    if _MODE == "off":
        return False
    if t.is_cuda and available():
        return True
    if _MODE == "on":
        raise LoudError(
            f"fused kernel requested but unavailable (cuda={t.is_cuda}, "
            f"package={_lib() is not None})",
            "call set_fused(None) for the torch reference, or install dormouse-kernels "
            "and run on CUDA",
        )
    return False


def _eager(counters: Counters | None, rows: int) -> None:
    if counters is not None:
        counters.count(EAGER_COUNTER, rows)


def _check_pair(a: torch.Tensor, b: torch.Tensor, what: str) -> None:
    if a.shape != b.shape or a.device != b.device:
        raise LoudError(
            f"fused {what} inputs disagree on shape or device",
            f"{tuple(a.shape)} {a.device} vs {tuple(b.shape)} {b.device}",
        )


def _cast_like(primary: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """Return ``other`` at ``primary``'s dtype; the cast's backward restores its own."""
    return other if other.dtype == primary.dtype else other.to(primary.dtype)


def _check_weight(x: torch.Tensor, weight: torch.Tensor) -> None:
    if weight.ndim != 1 or weight.shape[0] != x.shape[-1] or weight.device != x.device:
        raise LoudError(
            f"fused norm weight must be a 1-D vector of width {x.shape[-1]} on {x.device}",
            f"got {tuple(weight.shape)} on {weight.device}",
        )


def _pair_ok(x: torch.Tensor) -> bool:
    """Whether the norm+quantise epilogue can take this tensor (structural, not a flag).

    The fused kernel owns one 1024-wide chunk and both fp4 packings, so it needs a
    CUDA, contiguous, grad-enabled tensor whose width tiles 128 and whose row count
    tiles 64, in bf16 or fp32, with the fp4 mode actually selected: outside that the
    library/eager path below is the only norm. Grad-enabled excludes decode and
    eval, whose projections never read a producer dw pack.
    """
    if not (x.is_cuda and torch.is_grad_enabled() and x.is_contiguous()):
        return False
    if x.dtype not in (torch.bfloat16, torch.float32):
        return False
    width = x.shape[-1]
    if width % 128 or width > 1024 or x.numel() // width % 64:
        return False
    from . import lowbit_mm

    return lowbit_mm.enabled() and lowbit_mm.mode() == "fp4" and _MODE != "off"


def residual_norm(
    x: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    counters: Counters | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(x + delta, rmsnorm(x + delta))``; one launch or the torch chain."""
    _check_pair(x, delta, "residual_norm")
    _check_weight(x, weight)
    if _pair_ok(x) and delta.is_contiguous():
        from . import fp4_bwd

        return fp4_bwd.residual_norm_quantise(x, delta, weight, eps, counters)
    delta = _cast_like(x, delta)
    if _use(x):
        lib = cast(Any, _lib())
        return cast(
            tuple[torch.Tensor, torch.Tensor], lib.residual_norm(x, delta, weight, eps, counters)
        )
    _eager(counters, x.numel() // x.shape[-1])
    residual = x + delta
    xf = residual.to(torch.float32) if residual.dtype != torch.float32 else residual
    normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + scalars.scalar(eps, xf)) * weight
    if normed.dtype != x.dtype:
        normed = normed.to(x.dtype)
    return residual, normed


def norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    counters: Counters | None = None,
) -> torch.Tensor:
    """Return `rmsnorm(x)`; one launch, or the torch chain when the kernel cannot run."""
    _check_weight(x, weight)
    if _pair_ok(x):
        from . import fp4_bwd

        return fp4_bwd.norm_quantise(x, weight, eps, counters)
    if _use(x):
        lib = cast(Any, _lib())
        return cast(torch.Tensor, lib.rmsnorm(x, weight, eps, counters))
    _eager(counters, x.numel() // x.shape[-1])
    xf = x.to(torch.float32) if x.dtype != torch.float32 else x
    normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + scalars.scalar(eps, xf)) * weight
    return normed.to(x.dtype) if normed.dtype != x.dtype else normed


def situ(x: torch.Tensor) -> torch.Tensor:
    """SiTU gate: ``x * tanh(sigmoid(x))``."""
    return x * torch.tanh(torch.sigmoid(x))


def glu(
    gate: torch.Tensor,
    up: torch.Tensor,
    counters: Counters | None = None,
    *,
    act: str = "swiglu",
) -> torch.Tensor:
    """Return ``act(gate) * up``; one launch for SwiGLU, the torch chain for SiTU."""
    _check_pair(gate, up, "glu")
    up = _cast_like(gate, up)
    if act == "situ":
        _eager(counters, gate.numel())
        return situ(gate) * up
    if act != "swiglu":
        raise LoudError(
            f"glu(act={act!r}) is not a gate activation",
            "use swiglu or situ",
        )
    if _use(gate):
        lib = cast(Any, _lib())
        return cast(torch.Tensor, lib.glu(gate, up, counters))
    _eager(counters, gate.numel())
    return F.silu(gate) * up


def residual_scale(
    x: torch.Tensor,
    delta: torch.Tensor,
    scale: torch.Tensor,
    counters: Counters | None = None,
) -> torch.Tensor:
    """Return ``x + delta * scale`` with ``scale`` broadcast to ``x.shape[:-1] + (1,)``."""
    _check_pair(x, delta, "residual_scale")
    delta = _cast_like(x, delta)
    target = (*x.shape[:-1], 1)
    if scale.shape != target:
        scale = scale.unsqueeze(-1).expand(target)
    if _use(x):
        lib = cast(Any, _lib())
        return cast(torch.Tensor, lib.residual_scale(x, delta, scale, counters))
    _eager(counters, x.numel() // x.shape[-1])
    return x + delta * scale.to(x.dtype)
