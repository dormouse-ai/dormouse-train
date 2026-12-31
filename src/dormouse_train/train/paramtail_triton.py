"""The two Triton kernels that walk the parameter table: the cap and the average.

They live in their own module so `paramtail` and everything above it imports without
Triton, the way `eightbit.py` reaches `eightbit_triton` only when it launches.

FLAT GRID, NOT ONE PROGRAM PER PARAMETER. Gradients differ in size by four orders, so a
grid of one program per parameter leaves the card idle behind the largest tensor and
strands the small ones. The grid is one program per 4096-element block of the padded
concatenation instead, and `param_of_block` maps a block to its parameter. The cap needs
two passes (it cannot scale before it knows the peak), so it is three launches: block
maxima, the per-parameter scalar algebra, and the scale.

ROUNDING IS THE OLD PATH'S. Both kernels reproduce the exact number of storage-dtype
roundings that the torch calls they replace performed: `stored.mul_().add_()` rounds
twice, `lerp_` and `mul_` compute in fp32 and round once. The `_rn` intrinsics are there
because the compiler is free to contract a bare multiply into the add that consumes it,
and torch's kernels write the intermediate to memory first.

DIVISION IS `div.rn`. Triton's `/` on fp32 is the fast full-range divide (a couple of ulp
off); `factor_kernel` calls `libdevice.div_rn`, which is what `torch.div` computes.
"""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice

__all__ = ["average_kernel", "factor_kernel", "max_finite", "peak_kernel", "scale_kernel"]

#: Elements one program reads per iteration. 4096 bf16 is 8 KiB: four 16-byte loads a
#: thread at eight warps, which is the depth the loop needs to stay on the memory pipe.
BLOCK = 4096

#: The storage dtype's largest finite value: what `nan_to_num_` writes for an infinity.
#: A table, because a captured graph cannot read `finfo` at replay time.
_MAX = {0: 3.3895313892515355e38, 1: 3.4028234663852886e38}


def max_finite(code: int) -> float:
    """The dtype's largest finite value, for the infinity branch of `nan_to_num_`."""
    return _MAX[code]


@triton.jit
def _round(x, CODE: tl.constexpr):
    """One rounding to the storage dtype, the way the torch opmath kernels write."""
    if CODE == 0:
        return x.to(tl.bfloat16).to(tl.float32)
    return x


@triton.jit
def _mul(x, s, CODE: tl.constexpr):
    """`x * s` with one rounding to the storage dtype.

    A bf16 product of two bf16 values is exact in fp32, so the cast is the whole
    rounding; an fp32 product needs `mul_rn` to stop the compiler contracting it into
    the add that consumes it.
    """
    if CODE == 0:
        return (x * s).to(tl.bfloat16).to(tl.float32)
    return libdevice.mul_rn(x, s)


@triton.jit
def _sub(x, y, CODE: tl.constexpr):
    """`x - y`, one rounding; exact for bf16 operands and explicit for fp32."""
    if CODE == 0:
        return x - y
    return libdevice.sub_rn(x, y)


@triton.jit
def _fma(a, x, c, CODE: tl.constexpr):
    """`c + a * x` with one rounding: what `add_(alpha=)` and `lerp_` compute."""
    if CODE == 0:
        return libdevice.fma_rn(a, x, c).to(tl.bfloat16).to(tl.float32)
    return libdevice.fma_rn(a, x, c)


@triton.jit
def peak_kernel(
    table,
    starts,
    param_of_block,
    block_max,
    BLOCK: tl.constexpr,
    CODE: tl.constexpr,
):
    """One block's `max|g|` into `block_max`; a parameter with no gradient writes zero."""
    pid = tl.program_id(0)
    row = tl.load(param_of_block + pid)
    n = tl.load(table + 3 * row).to(tl.int32)
    source = tl.load(table + 3 * row + 1)
    if source == 0:
        tl.store(block_max + pid, 0.0)
        return
    if CODE == 0:
        grad = tl.cast(source, tl.pointer_type(tl.bfloat16))
    else:
        grad = tl.cast(source, tl.pointer_type(tl.float32))
    offsets = pid * BLOCK - tl.load(starts + row) + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(grad + offsets, mask=mask, other=0.0).to(tl.float32)
    peak = tl.max(tl.abs(x), axis=0)
    #: `amax` propagates a NaN; `maxnumf` does not, so the flag is what keeps this
    #: reduction from quietly dropping one.
    bad = tl.max((x != x).to(tl.int32), axis=0)
    tl.store(block_max + pid, tl.where(bad > 0, float("nan"), peak))


@triton.jit
def factor_kernel(
    table,
    starts,
    block_start,
    block_max,
    ref,
    seeded,
    factors,
    scaled,
    worst,
    multiple,
    alpha,
    clip_count,
    clip_min_bits,
    BLOCK: tl.constexpr,
    CODE: tl.constexpr,
):
    """The scalar part: peak, ceiling, factor, and the reference update, per parameter."""
    pid = tl.program_id(0)
    n = tl.load(table + 3 * pid).to(tl.int32)
    source = tl.load(table + 3 * pid + 1)
    if source == 0:
        #: No gradient this step: the reference is untouched and the factor is one, so a
        #: parameter a sparse model skipped neither counts nor lowers the minimum.
        tl.store(factors + pid, 1.0)
        return
    blocks = tl.cdiv(n, BLOCK)
    first = tl.load(block_start + pid)
    peak = 0.0
    bad = 0
    for index in range(tl.cdiv(blocks, BLOCK)):
        offs = index * BLOCK + tl.arange(0, BLOCK)
        mask = offs < blocks
        got = tl.load(block_max + first + offs, mask=mask, other=0.0)
        peak = tl.maximum(peak, tl.max(got, axis=0))
        bad = tl.maximum(bad, tl.max((got != got).to(tl.int32), axis=0))
    peak = tl.where(bad > 0, float("nan"), peak)
    peak = _round(peak, CODE)

    flag = tl.load(seeded + pid)
    kept = tl.load(ref + pid).to(tl.float32)
    empty = kept <= 0.0
    #: A parameter whose first gradient is exactly zero would keep a zero ceiling and
    #: multiply every later gradient by zero; `empty` re-seeds it from the first nonzero
    #: peak, which is the rule the eager class documents.
    ceiling = _mul(tl.where(empty, peak, kept), multiple, CODE)
    floor = tl.maximum(peak, 1e-30)
    factor = _round(libdevice.div_rn(ceiling, floor), CODE)
    #: `clamp(max=1)` copies a NaN through, which a `minimum` would flatten to one.
    factor = tl.where(factor > 1.0, 1.0, factor)
    #: The reference only reads the scrubbed peak (a non-finite peak reads as 0,
    #: the loop path's `nan_to_num` rule): seeding or moving from the raw peak
    #: poisoned the reference with nan/inf permanently (audit 2026-12-15).
    #: The factor above still reads the raw peak, as the loop does. The target
    #: is scrubbed too, because `tl.minimum` propagates a NaN ceiling; a merely
    #: overflowing finite ceiling still reads as the (finite) scrubbed peak.
    clean = tl.where((peak != peak) | (peak == float("inf")), 0.0, peak)
    end = tl.minimum(clean, ceiling)
    end = tl.where((end != end) | (end == float("inf")), 0.0, end)
    moved = _fma(alpha, _sub(end, kept, CODE), kept, CODE)
    moved = tl.where(empty, clean, moved)
    moved = tl.where(flag == 0, clean, moved)
    tl.store(ref + pid, moved)
    tl.store(seeded + pid, 1)
    tl.store(factors + pid, factor)

    if factor < 1.0:
        tl.atomic_add(scaled, 1)
        #: No atomic: Triton atomics reject int16, and this grid is one program
        #: per row, so no other program can touch this row's count concurrently.
        tl.store(clip_count + pid, (tl.load(clip_count + pid) + 1).to(tl.int16))
    tl.atomic_min(clip_min_bits + pid, tl.cast(factor, tl.int32, bitcast=True))
    tl.atomic_min(worst, tl.cast(factor, tl.int32, bitcast=True))


@triton.jit
def scale_kernel(
    table,
    starts,
    param_of_block,
    factors,
    top,
    BLOCK: tl.constexpr,
    CODE: tl.constexpr,
):
    """Multiply one block of gradient by its parameter's factor, then clear non-finite."""
    pid = tl.program_id(0)
    row = tl.load(param_of_block + pid)
    n = tl.load(table + 3 * row).to(tl.int32)
    source = tl.load(table + 3 * row + 1)
    if source == 0:
        return
    if CODE == 0:
        grad = tl.cast(source, tl.pointer_type(tl.bfloat16))
    else:
        grad = tl.cast(source, tl.pointer_type(tl.float32))
    offsets = pid * BLOCK - tl.load(starts + row) + tl.arange(0, BLOCK)
    mask = offsets < n
    factor = tl.load(factors + row).to(tl.float32)
    x = tl.load(grad + offsets, mask=mask, other=0.0).to(tl.float32)
    y = _mul(x, factor, CODE)
    #: `nan_to_num_` after the scale: `inf * 0` is a NaN, and a NaN element would
    #: multiply through its whole row downstream.
    y = tl.where(y != y, 0.0, y)
    y = tl.where(y > top, top, y)
    y = tl.where(y < -top, -top, y)
    tl.store(grad + offsets, y, mask=mask)


@triton.jit
def average_kernel(
    table,
    starts,
    param_of_block,
    first,
    decay,
    alpha,
    BLOCK: tl.constexpr,
    CODE: tl.constexpr,
):
    pid = tl.program_id(0)
    row = tl.load(param_of_block + pid)
    n = tl.load(table + 3 * row).to(tl.int32)
    source = tl.load(table + 3 * row + 1)
    target = tl.load(table + 3 * row + 2)
    if CODE == 0:
        weight = tl.cast(source, tl.pointer_type(tl.bfloat16))
        stored = tl.cast(target, tl.pointer_type(tl.bfloat16))
    else:
        weight = tl.cast(source, tl.pointer_type(tl.float32))
        stored = tl.cast(target, tl.pointer_type(tl.float32))
    offsets = pid * BLOCK - tl.load(starts + row) + tl.arange(0, BLOCK)
    mask = offsets < n
    moved = tl.load(weight + offsets, mask=mask, other=0.0).to(tl.float32)
    if first:
        #: The first update copies: seeding the average with the initialisation would
        #: make the run spend its whole horizon forgetting it.
        tl.store(stored + offsets, moved, mask=mask)
        return
    current = tl.load(stored + offsets, mask=mask, other=0.0).to(tl.float32)
    #: Two roundings, because the old path was `stored.mul_(decay).add_(value, ...)`:
    #: one storage write per call, and `add_` reads the rounded product back.
    kept = _mul(current, decay, CODE)
    tl.store(stored + offsets, _fma(alpha, moved, kept, CODE), mask=mask)
