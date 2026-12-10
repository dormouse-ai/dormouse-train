"""Activation storage for recompute: bf16, fp8 e4m3, or fp4 e2m1.

THE STORED TENSOR IS THE ONE THE BACKWARD READS. A checkpointed segment keeps
only its input alive. `store_fp4` writes two four-bit codes per byte plus one
bf16 absmax scale per 32 values; its upcast is what the segment actually runs
on, and that upcast is the checkpoint's input, with the identity gradient.

FP4 is the same grid the `int4_native` weight arm uses (`lowbit.E2M1_LEVELS`):
0, 0.5, 1, 1.5, 2, 3, 4, 6, scaled so the group's largest magnitude lands on 6.
The scale is bf16 rather than fp16 because an early-training activation can be
smaller than fp16's `6e-5` normal minimum, and an underflowed scale would zero
the whole group.

WHY A STRAIGHT-THROUGH INPUT TO `torch.checkpoint`. Packing nibbles is not
differentiable, and the checkpoint's saved input must stay connected to the
tensor that entered the loop: `checkpoint(segment, packed, scales)` would drop
the gradient to that tensor, because the codes are detached. The input is
therefore `x + (decoded - x).detach()`: its value is the fp4 upcast, its
gradient is the identity, and `torch.checkpoint` stores that one tensor and
frees the segment's saved tensors as the backward consumes them. Storing the
codes themselves would drop dL/dx, so this path does not bank the 4-bit size:
0.88 MB of codes saves 2.3 MB on a 2048-token bf16 input, and the measured peak
is 0.89 GiB either way. What moves the peak is checkpointing the replay's inner
passes and blocks (`loops.py`); without them the whole twelve-pass replay is
rebuilt at once and the peak returns to 4.7 GiB.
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

#: Group size for the absmax scale, the same 32 the int4 weight arm uses.
GROUP = 32

#: The non-negative E2M1 levels; signs are carried by the high code bit.
E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

#: Midpoints between adjacent levels: nearest-level rounding as one bucketize.
_BOUND_VALUES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

_LEVELS: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_BOUNDS: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _bounds(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """The bucket edges on `device`, cached: a CUDA copy cannot happen in a graph."""
    key = (str(device), dtype)
    table = _BOUNDS.get(key)
    if table is None:
        table = torch.tensor(_BOUND_VALUES, device=device, dtype=dtype)
        _BOUNDS[key] = table
    return table


def _levels(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """The eight non-negative levels, cached per device and dtype."""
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
    """Pack `x` into E2M1 codes (two per byte) and one bf16 scale per 32 values.

    The divisor is the bf16 rounding of `amax/6`, not the fp32 value: `load_fp4`
    multiplies by the stored bf16 scale, and a group divided by a step it was not
    multiplied by carries a systematic error of up to half a bf16 ulp.
    """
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
    return (
        packed.reshape(*shape[:-1], width // 2).contiguous(),
        scales.contiguous(),
    )


def load_fp4(
    packed: torch.Tensor, scales: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor:
    """Upcast packed E2M1 codes back to `dtype` at `shape`."""
    width = shape[-1]
    flat = packed.reshape(-1, width // 2)
    low = flat & 0x0F
    high = (flat >> 4) & 0x0F
    code = torch.stack((low, high), dim=-1).reshape(-1, width)
    magnitude = _levels(packed.device, torch.float32)[(code & 0x07).long()]
    signed = torch.where((code & 0x08) != 0, -magnitude, magnitude)
    scale = scales.reshape(-1, 1).float()
    return (signed.reshape(-1, GROUP) * scale).reshape(shape).to(dtype)


def fp4_checkpoint(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Checkpoint `fn` on an fp4-quantised input, with the gradient passed through."""
    packed, scales = store_fp4(x)
    decoded = load_fp4(packed, scales, tuple(x.shape), x.dtype)
    #: The value is the upcast; the gradient is the identity, so dL/dx survives.
    stored = x + (decoded - x).detach()
    return checkpoint(fn, stored, use_reentrant=False)


def _group_rel(err: torch.Tensor, x: torch.Tensor, group: int) -> torch.Tensor:
    """Per-group `||err|| / ||x||`, in float32."""
    numerator = err.reshape(-1, group).square().sum(dim=1)
    denominator = x.reshape(-1, group).square().sum(dim=1).clamp_min(1e-30)
    return (numerator / denominator).sqrt()


def _quantiles(value: torch.Tensor) -> dict[str, float]:
    """p50/p90/p99/max of one distribution, as plain floats."""
    flat = value.reshape(-1).float()
    if flat.numel() == 0:
        return {"p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}
    q = torch.quantile(flat, flat.new_tensor([0.5, 0.9, 0.99]))
    return {
        "p50": float(q[0]),
        "p90": float(q[1]),
        "p99": float(q[2]),
        "max": float(flat.max()),
    }


def error_stats(x: torch.Tensor, stored: torch.Tensor, group: int) -> dict[str, object]:
    """How far the upcast moved the tensor, including the small-value tail.

    `group=32` is the fp4 scale group; `group=x.shape[-1]` is a single scale per
    row (the fp8 e4m3 cast has no group scale at all).
    """
    xf = x.detach().float()
    qf = stored.detach().float()
    err = qf - xf
    rel_l2 = float(err.square().sum().sqrt() / xf.square().sum().sqrt().clamp_min(1e-30))
    group_rel = _group_rel(err, xf, group) if xf.numel() >= group else xf.new_zeros(1)
    flat = xf.reshape(-1, group)
    qflat = qf.reshape(-1, group)
    eflat = qflat - flat
    absmax = flat.abs().amax(dim=1, keepdim=True)
    normal_err = (eflat / absmax).abs().reshape(-1)
    nonzero = flat != 0
    zeroed = nonzero & (qflat == 0)
    small = flat.abs() < 0.1 * absmax
    small_err = eflat[small]
    small_x = flat[small]
    return {
        "rel_l2": rel_l2,
        "group_rel": _quantiles(group_rel),
        "elem_err": _quantiles(normal_err),
        "zeroed_frac": float(zeroed.sum()) / max(1, int(nonzero.sum())),
        "small_frac": float(small.sum()) / max(1, xf.numel()),
        "small_rel_l2": float(
            small_err.square().sum().sqrt() / small_x.square().sum().sqrt().clamp_min(1e-30)
        ),
        "small_zeroed_frac": float(((qflat == 0) & small).sum()) / max(1, int(small.sum())),
        "max_abs_err": float(err.abs().max()),
    }


def fp8_error(x: torch.Tensor) -> dict[str, object]:
    """The plain E4M3 cast the current `fp8` checkpoint mode stores."""
    stored = x.detach().to(torch.float8_e4m3fn).to(x.dtype)
    return error_stats(x, stored, group=x.shape[-1])


def fp4_error(x: torch.Tensor) -> dict[str, object]:
    """The E2M1 group-32 store, measured on the same tensor."""
    packed, scales = store_fp4(x)
    return error_stats(x, load_fp4(packed, scales, tuple(x.shape), x.dtype), group=GROUP)
