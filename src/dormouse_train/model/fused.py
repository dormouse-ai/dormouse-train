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

``glu_packed`` / ``glu_gate_up`` are the RESEARCH50 fusion #2 variant-(b) epilogue:
one packed gate+up GEMM whose epilogue writes only ``silu(gate) * up``. The first
forward computes column tiles under the custom Function (no full gate/up tensor is
ever written or retained; the Function saves only the operands ``x`` and the two
weights) and the backward recomputes gate/up tile by tile from those operands, so
only one tile of gate/up exists at a time in either pass. No Triton packed-GEMM
kernel exists yet, so the tiled torch Function is the implementation on every
device; ``off`` selects the materialising reference instead. Dense weight tensors
only (the nvfp4/ternary dw arm dequantises through its own readers).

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
    "GLU_PACKED_BWD",
    "GLU_PACKED_FWD",
    "available",
    "glu",
    "glu_gate_up",
    "glu_packed",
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

#: Set by the variant-(b) packed epilogue, per output element, fwd and bwd.
GLU_PACKED_FWD = "fused_glu_packed_fwd"
GLU_PACKED_BWD = "fused_glu_packed_bwd"

#: Default epilogue tile width (columns of d_ffn per fused pass).
GLU_PACKED_TILE = 1024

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


def _work_dtype(dtype: torch.dtype) -> torch.dtype:
    """fp64 stays fp64 for the external anchor; everything else accumulates in fp32."""
    return torch.float64 if dtype == torch.float64 else torch.float32


class _GluPacked(torch.autograd.Function):
    """``silu(x@gate_w.T) * (x@up_w.T)`` tiled over d_ffn; operands saved, gate/up never.

    Forward writes each output tile from transient gate/up tiles and discards them;
    backward recomputes the same tiles from the saved ``x``/weights (variant (b):
    the recompute materialises one tile at a time, never a full ``[rows, d_ffn]``
    gate or up). All arithmetic runs in the work dtype (fp32, or fp64 for fp64
    inputs) so no python scalar can promote the epilogue; results cast back to each
    operand's own dtype. Shapes only are read from tensors: no host sync in-step.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        gate_w: torch.Tensor,
        up_w: torch.Tensor,
        counters: Counters | None,
        tile: int,
    ) -> torch.Tensor:
        width = x.shape[-1]
        ffn = gate_w.shape[0]
        work = _work_dtype(x.dtype)
        xw = x.reshape(-1, width).to(work)
        out = torch.empty((xw.shape[0], ffn), device=x.device, dtype=x.dtype)
        for start in range(0, ffn, tile):
            stop = min(start + tile, ffn)
            gate = xw @ gate_w[start:stop].to(work).t()
            up = xw @ up_w[start:stop].to(work).t()
            out[:, start:stop] = (F.silu(gate) * up).to(x.dtype)
        if counters is not None:
            counters.count(GLU_PACKED_FWD, out.numel())
        ctx.save_for_backward(x.detach(), gate_w.detach(), up_w.detach())
        ctx.shape, ctx.tile, ctx.counters = x.shape, tile, counters
        return out.view((*x.shape[:-1], ffn))

    @staticmethod
    def backward(
        ctx: Any, grad_out: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None]:
        x, gate_w, up_w = ctx.saved_tensors
        if grad_out is None:
            return None, None, None, None, None
        if ctx.counters is not None:
            ctx.counters.count(GLU_PACKED_BWD, grad_out.numel())
        width = x.shape[-1]
        ffn = gate_w.shape[0]
        work = _work_dtype(x.dtype)
        xw = x.reshape(-1, width).to(work)
        d = grad_out.reshape(-1, ffn).to(work)
        grad_x = torch.zeros_like(xw)
        grad_gate = torch.empty((ffn, width), device=x.device, dtype=work)
        grad_up = torch.empty((ffn, width), device=x.device, dtype=work)
        for start in range(0, ffn, ctx.tile):
            stop = min(start + ctx.tile, ffn)
            gw = gate_w[start:stop].to(work)
            uw = up_w[start:stop].to(work)
            gate = xw @ gw.t()
            up = xw @ uw.t()
            sig = torch.sigmoid(gate)
            d_gate = d[:, start:stop] * up * sig * (1.0 + gate * (1.0 - sig))
            d_up = d[:, start:stop] * gate * sig
            grad_gate[start:stop] = d_gate.t() @ xw
            grad_up[start:stop] = d_up.t() @ xw
            grad_x += d_gate @ gw + d_up @ uw
        return (
            grad_x.reshape(ctx.shape).to(x.dtype),
            grad_gate.to(gate_w.dtype),
            grad_up.to(up_w.dtype),
            None,
            None,
        )


def _check_glu_weights(
    x: torch.Tensor, gate_w: torch.Tensor, up_w: torch.Tensor, tile: int
) -> None:
    if tile < 1:
        raise LoudError(
            f"glu packed tile must be >= 1, got {tile}",
            "pass a positive epilogue tile width in columns of d_ffn",
        )
    if gate_w.shape != up_w.shape or gate_w.ndim != 2:
        raise LoudError(
            "glu packed gate/up weights must be matching 2-D [d_ffn, d_model] tensors",
            f"got {tuple(gate_w.shape)} vs {tuple(up_w.shape)}",
        )
    if x.ndim < 1 or x.shape[-1] != gate_w.shape[1]:
        raise LoudError(
            f"glu packed input width {x.shape[-1:] if x.ndim else ()} disagrees with "
            f"weight width {gate_w.shape[1]}",
            f"x {tuple(x.shape)} vs weights {tuple(gate_w.shape)}",
        )
    if gate_w.device != x.device or up_w.device != x.device:
        raise LoudError(
            "glu packed inputs disagree on device",
            f"x {x.device} vs gate {gate_w.device} vs up {up_w.device}",
        )


def glu_gate_up(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    counters: Counters | None = None,
    *,
    tile: int = GLU_PACKED_TILE,
) -> torch.Tensor:
    """Return ``silu(x@gate_w.T) * (x@up_w.T)`` with the epilogue fused per tile.

    Variant (b): the first forward never writes a full gate/up tensor (only the
    output); the backward recomputes gate/up one tile at a time from the saved
    operands. ``DORMOUSE_TRAIN_FUSED=off`` selects the materialising reference (two
    full GEMMs, then ``silu(gate) * up``), counted on ``fused_eager``.
    """
    _check_glu_weights(x, gate_w, up_w, tile)
    if _MODE == "off":
        _eager(counters, x.numel() // x.shape[-1] * gate_w.shape[0])
        work = _work_dtype(x.dtype)
        gate = x.to(work) @ gate_w.to(work).t()
        up = x.to(work) @ up_w.to(work).t()
        return (F.silu(gate) * up).to(x.dtype)
    return cast(torch.Tensor, _GluPacked.apply(x, gate_w, up_w, counters, tile))


def glu_packed(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    counters: Counters | None = None,
    *,
    tile: int = GLU_PACKED_TILE,
) -> torch.Tensor:
    """Return ``silu(x@Wg.T) * (x@Wu.T)`` from one packed ``[2*d_ffn, d_model]`` weight.

    Rows ``[:d_ffn]`` are the gate, rows ``[d_ffn:]`` the up projection (the
    ``nn.Linear`` layout). The packed GEMM runs as split views (no copy); each
    tile's epilogue writes only ``silu(gate) * up``. ``off`` runs the single
    materialising packed GEMM this fusion exists to replace.
    """
    if packed_w.ndim != 2 or packed_w.shape[0] % 2:
        raise LoudError(
            "glu packed weight must be 2-D [2*d_ffn, d_model] with an even row count",
            f"got {tuple(packed_w.shape)}",
        )
    ffn = packed_w.shape[0] // 2
    if _MODE == "off":
        _check_glu_weights(x, packed_w[:ffn], packed_w[ffn:], tile)
        _eager(counters, x.numel() // x.shape[-1] * ffn)
        work = _work_dtype(x.dtype)
        both = x.to(work) @ packed_w.to(work).t()
        return (F.silu(both[..., :ffn]) * both[..., ffn:]).to(x.dtype)
    return glu_gate_up(x, packed_w[:ffn], packed_w[ffn:], counters, tile=tile)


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
