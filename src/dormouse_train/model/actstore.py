"""FP4 activation store for checkpoint recompute: E2M1 codes + one bf16 scale per 32.

The checkpoint saves the packed codes and scales, not a bf16 activation, and
replays the segment on their upcast in backward; the gradient is the identity on
the original input (straight-through). The scale is bf16-rounded BEFORE dividing,
so codes are cut with the scale the load multiplies by. CUDA store is one Triton
pass, bitwise the torch path for finite inputs (fp32 division, RNE bf16, strict->
boundaries); NaN elements diverge and activations are finite by contract. CPU
keeps torch.
"""

# Triton's decorator/kernels are untyped by construction (repo convention,
# cf. lowbit_mm/fp4_bwd headers): every kernel arg is a pointer or constexpr.
# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from dormouse_core.errors import LoudError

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


def _table(
    cache: dict[tuple[str, torch.dtype], torch.Tensor],
    values: tuple[float, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    key = (str(device), dtype)
    table = cache.get(key)
    if table is None:
        table = torch.tensor(values, device=device, dtype=dtype)
        cache[key] = table
    return table


def _bounds(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return _table(_BOUNDS, _BOUND_VALUES, device, dtype)


def _levels(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return _table(_LEVELS, E2M1_LEVELS, device, dtype)


def _check_width(x: torch.Tensor) -> None:
    if x.shape[-1] % GROUP:
        raise LoudError(
            f"activation width {x.shape[-1]} is not tiled by {GROUP}",
            "the fp4 group scale is one value per 32 elements; pad the width or "
            "use a different storage mode",
        )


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
    def _store_fp4_kernel(
        X, OUT, SC, N, NG, BLOCK: tl.constexpr, GROUPS: tl.constexpr, GB: tl.constexpr
    ):
        """BLOCK flat elements (GROUPS groups of 32): scale=bf16(amax/6), codes, pack."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offs, mask=offs < N, other=0.0).to(tl.float32)
        x2 = tl.reshape(x, (GROUPS, GB))
        amax = tl.max(tl.abs(x2), axis=1)
        step = tl.maximum(amax / 6.0, 1e-30)
        sf = step.to(tl.bfloat16).to(tl.float32)
        # Bucketise by |x| vs bound*sf (exact: bounds and bf16 sf have <=11
        # mantissa bits, product is exact in fp32) with strict >, matching
        # torch.bucketize(right=False) tie rule. Dividing first is NOT used:
        # Triton division rounds across exact boundaries (measured: 1540/6.3M
        # elements off by one level on [8192,768] bf16).
        a = tl.abs(x2)
        idx = (
            (a > 0.25 * sf[:, None]).to(tl.int32)
            + (a > 0.75 * sf[:, None]).to(tl.int32)
            + (a > 1.25 * sf[:, None]).to(tl.int32)
            + (a > 1.75 * sf[:, None]).to(tl.int32)
            + (a > 2.5 * sf[:, None]).to(tl.int32)
            + (a > 3.5 * sf[:, None]).to(tl.int32)
            + (a > 5.0 * sf[:, None]).to(tl.int32)
        )
        code = idx.to(tl.uint8) | ((x2 < 0).to(tl.uint8) << 3)
        lo, hi = tl.split(tl.reshape(code, (GROUPS, GB // 2, 2)))
        pair_off = pid * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
        tl.store(OUT + pair_off, (lo | (hi << 4)).reshape(BLOCK // 2), mask=pair_off < N // 2)
        gids = pid * GROUPS + tl.arange(0, GROUPS)
        tl.store(SC + gids, step.to(tl.bfloat16), mask=gids < NG)

    @triton.jit
    def _load_fp4_kernel(PACKED, SCALES, LEVELS, OUT, N, BLOCK: tl.constexpr, GB: tl.constexpr):
        """BLOCK output elements: nibble -> E2M1 level -> x group scale, one pass."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        byte = tl.load(PACKED + offs // 2, mask=mask, other=0).to(tl.int32)
        code = tl.where(offs % 2 == 0, byte & 0x0F, (byte >> 4) & 0x0F)
        magnitude = tl.load(LEVELS + (code & 0x07))
        signed = tl.where((code & 0x08) != 0, -magnitude, magnitude)
        scale = tl.load(SCALES + offs // GB, mask=mask, other=1.0).to(tl.float32)
        tl.store(OUT + offs, signed * scale, mask=mask)


def store_fp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack x: two E2M1 codes/byte (low first) + bf16 scale per 32."""
    _check_width(x)
    shape = x.shape
    width = shape[-1]
    if x.numel() == 0:  # grid would be 0 on CUDA; empty round-trips as empty
        return (
            torch.empty((*shape[:-1], width // 2), dtype=torch.uint8, device=x.device),
            torch.empty((*shape[:-1], width // GROUP), dtype=torch.bfloat16, device=x.device),
        )
    if x.is_cuda and _triton_ok():
        flat = x.detach().contiguous().reshape(-1)
        n = flat.numel()
        ngroups = n // GROUP
        packed = torch.empty(n // 2, dtype=torch.uint8, device=x.device)
        scales = torch.empty(ngroups, dtype=torch.bfloat16, device=x.device)
        block = 1024
        _store_fp4_kernel[((n + block - 1) // block,)](
            flat,
            packed,
            scales,
            n,
            ngroups,
            BLOCK=block,
            GROUPS=block // GROUP,
            GB=GROUP,
            num_warps=4,
        )
        return packed.reshape(*shape[:-1], width // 2), scales.reshape(*shape[:-1], width // GROUP)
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
    if packed.numel() == 0:  # reshape(-1, 0) is ambiguous for (..., 0) widths
        return torch.empty(shape, dtype=dtype, device=packed.device)
    width = shape[-1]
    if packed.is_cuda and _triton_ok():
        # One pass: the eager chain (stack/and/gather/where/mul) writes six full-size
        # fp32 temporaries per load; this writes only the output.
        n = packed.numel() * 2
        out = torch.empty(n, dtype=dtype, device=packed.device)
        block = 1024
        _load_fp4_kernel[((n + block - 1) // block,)](
            packed.reshape(-1),
            scales.reshape(-1),
            _levels(packed.device, torch.float32),
            out,
            n,
            BLOCK=block,
            GB=GROUP,
            num_warps=4,
        )
        return out.reshape(shape)
    flat = packed.reshape(-1, width // 2)
    code = torch.stack((flat & 0x0F, (flat >> 4) & 0x0F), dim=-1).reshape(-1, width)
    magnitude = _levels(packed.device, torch.float32)[(code & 0x07).long()]
    signed = torch.where((code & 0x08) != 0, -magnitude, magnitude)
    return (signed.reshape(-1, GROUP) * scales.reshape(-1, 1).float()).reshape(shape).to(dtype)


def _autocast_state() -> tuple[bool, torch.dtype]:
    """The forward's autocast state, so the replay runs under the same casting."""
    enabled = torch.is_autocast_enabled("cuda")
    return enabled, (torch.get_autocast_dtype("cuda") if enabled else torch.bfloat16)


class _FP4Checkpoint(torch.autograd.Function):
    """A checkpoint whose saved input is fp4 codes, not a bf16 activation."""

    @staticmethod
    def forward(
        ctx: Any, fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor
    ) -> torch.Tensor:
        """Store `x` as fp4, run `fn` on the upcast, keep no graph inside it."""
        packed, scales = store_fp4(x)
        ctx.save_for_backward(packed, scales)
        ctx.fn = fn
        ctx.shape = tuple(x.shape)
        ctx.dtype = x.dtype
        ctx.autocast, ctx.autocast_dtype = _autocast_state()
        with torch.no_grad():
            out = fn(load_fp4(packed, scales, ctx.shape, ctx.dtype))
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[None, torch.Tensor | None]:
        """Replay `fn` on the same upcast and pass its input gradient through."""
        packed, scales = ctx.saved_tensors
        x = load_fp4(packed, scales, ctx.shape, ctx.dtype).requires_grad_(True)
        with (
            torch.autocast(device_type="cuda", dtype=ctx.autocast_dtype, enabled=ctx.autocast),
            torch.enable_grad(),
        ):
            out = ctx.fn(x)
        torch.autograd.backward(out, grad)
        return None, x.grad


def fp4_checkpoint(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Checkpoint fn on the fp4 upcast of x, saving packed codes (STE input)."""
    return _FP4Checkpoint.apply(fn, x)  # type: ignore[no-any-return]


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
