"""FP4 activation store for checkpoint recompute: E2M1 codes + one scale per 32.

Stored tensor IS the backward's input: `x + (decoded-x).detach()` (value = fp4
upcast, grad = identity). Scale is bf16-rounded BEFORE dividing, so codes are
cut with the scale load multiplies by (no half-ulp systematic error). bf16
scales are the one ledgered bf16 in M5 (group scales underflow fp8, NO-BF16 s3).
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from dormouse_core.errors import LoudError
from torch.utils.checkpoint import checkpoint

__all__ = [
    "E2M1_LEVELS",
    "GROUP",
    "error_stats",
    "fp4_checkpoint",
    "load_fp4",
    "store_fp4",
]

GROUP = 32
E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_BOUND_VALUES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_LEVELS: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_BOUNDS: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _bounds(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), dtype)
    table = _BOUNDS.get(key)
    if table is None:
        table = torch.tensor(_BOUND_VALUES, device=device, dtype=dtype)
        _BOUNDS[key] = table
    return table


def _levels(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), dtype)
    table = _LEVELS.get(key)
    if table is None:
        table = torch.tensor(E2M1_LEVELS, device=device, dtype=dtype)
        _LEVELS[key] = table
    return table


def _check_width(x: torch.Tensor) -> None:
    if x.shape[-1] % GROUP:
        raise LoudError(
            f"activation width {x.shape[-1]} is not tiled by {GROUP}",
            "the fp4 group scale is one value per 32 elements; pad the width or "
            "use a different storage mode",
        )


def store_fp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack x: two E2M1 codes/byte (low first) + bf16 scale per 32."""
    _check_width(x)
    shape = x.shape
    width = shape[-1]
    rows = x.detach().reshape(-1, GROUP).float()
    scale = (rows.abs().amax(dim=1, keepdim=True) / 6.0).clamp_min(1e-30)
    scale = scale.to(torch.bfloat16).float()
    normal = rows / scale
    index = torch.bucketize(normal.abs(), _bounds(x.device, torch.float32))
    code = index.to(torch.uint8) | ((normal < 0).to(torch.uint8) << 3)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    scales = scale.reshape(*shape[:-1], width // GROUP).to(torch.bfloat16)
    return packed.reshape(*shape[:-1], width // 2).contiguous(), scales.contiguous()


def load_fp4(
    packed: torch.Tensor, scales: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor:
    """Upcast packed E2M1 codes to `dtype` at `shape`."""
    width = shape[-1]
    flat = packed.reshape(-1, width // 2)
    code = torch.stack((flat & 0x0F, (flat >> 4) & 0x0F), dim=-1).reshape(-1, width)
    magnitude = _levels(packed.device, torch.float32)[(code & 0x07).long()]
    signed = torch.where((code & 0x08) != 0, -magnitude, magnitude)
    return (signed.reshape(-1, GROUP) * scales.reshape(-1, 1).float()).reshape(shape).to(dtype)


def fp4_checkpoint(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Checkpoint fn on the fp4 upcast of x, gradient identity (STE input)."""
    packed, scales = store_fp4(x)
    decoded = load_fp4(packed, scales, tuple(x.shape), x.dtype)
    stored = x + (decoded - x).detach()
    return checkpoint(fn, stored, use_reentrant=False)


def _group_rel(err: torch.Tensor, x: torch.Tensor, group: int) -> torch.Tensor:
    numerator = err.reshape(-1, group).square().sum(dim=1)
    denominator = x.reshape(-1, group).square().sum(dim=1).clamp_min(1e-30)
    return (numerator / denominator).sqrt()


def _quantiles(value: torch.Tensor) -> dict[str, float]:
    flat = value.reshape(-1).float()
    if flat.numel() == 0:
        return {"p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}
    q = torch.quantile(flat, flat.new_tensor([0.5, 0.9, 0.99]))
    return {"p50": float(q[0]), "p90": float(q[1]), "p99": float(q[2]), "max": float(flat.max())}


def error_stats(x: torch.Tensor, stored: torch.Tensor, group: int) -> dict[str, object]:
    """Rel-error stats of an upcast vs source (keys unchanged from the old arm)."""
    xf = x.detach().float()
    qf = stored.detach().float()
    err = qf - xf
    rel_l2 = float(err.square().sum().sqrt() / xf.square().sum().sqrt().clamp_min(1e-30))
    group_rel = _group_rel(err, xf, group) if xf.numel() >= group else xf.new_zeros(1)
    flat = xf.reshape(-1, group)
    eflat = qf.reshape(-1, group) - flat
    absmax = flat.abs().amax(dim=1, keepdim=True)
    nonzero = flat != 0
    small = flat.abs() < 0.1 * absmax
    small_err, small_x = eflat[small], flat[small]
    return {
        "rel_l2": rel_l2,
        "group_rel": _quantiles(group_rel),
        "elem_err": _quantiles((eflat / absmax).abs().reshape(-1)),
        "zeroed_frac": float((nonzero & (qf.reshape(-1, group) == 0)).sum())
        / max(1, int(nonzero.sum())),
        "small_frac": float(small.sum()) / max(1, xf.numel()),
        "small_rel_l2": float(
            small_err.square().sum().sqrt() / small_x.square().sum().sqrt().clamp_min(1e-30)
        ),
        "small_zeroed_frac": float(((qf.reshape(-1, group) == 0) & small).sum())
        / max(1, int(small.sum())),
        "max_abs_err": float(err.abs().max()),
    }


def fp8_error(x: torch.Tensor) -> dict[str, object]:
    """Plain E4M3 cast error (the fp8 checkpoint mode)."""
    return error_stats(x, x.detach().to(torch.float8_e4m3fn).to(x.dtype), group=x.shape[-1])


def fp4_error(x: torch.Tensor) -> dict[str, object]:
    """E2M1 group-32 store error on the same tensor."""
    packed, scales = store_fp4(x)
    return error_stats(x, load_fp4(packed, scales, tuple(x.shape), x.dtype), group=GROUP)
