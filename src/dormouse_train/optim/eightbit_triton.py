"""The whole 8-bit AdamW update for one parameter in one Triton kernel.

The per-parameter torch path makes 68 ATen calls per parameter and the chunked
`_foreach` path still makes about 11, mostly view bookkeeping. This kernel makes one:
moment decode, decay, bias correction, the Adam update, stochastic rounding, the master
write and the moment encode all happen on the block in registers, so the fp32 moments
are never materialised for longer than a block.

STOCHASTIC ROUNDING IS COUNTER BASED. `torch.randint` draws from a generator, and a
CUDA graph either freezes that generator's state at capture or replays a stream that no
longer lines up with an eager step. `tl.randint(seed, offsets)` is Philox over the
element index, so the draw is a pure function of (seed, index): the same numbers in an
eager step and in a replay, and a fresh stream each step because the host moves the seed.
That is what makes the step capturable without moving the trained function.

The three host scalars the kernel reads, `[value, sqrt_bias2, keep]`, are device memory
rather than kernel arguments: a captured graph bakes arguments in, so the learning rate,
the bias correction and `1 - lr * decay` have to be read at replay time. The launcher
writes them before each step; a replay sees the new values.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

__all__ = ["BLOCK", "launch", "launch4", "launch_batched"]

#: Quantisation block, the paper's 2048; one program per block.
BLOCK = 2048

#: The smallest normal fp32, the same floor `quantize` clamps to.
TINY = tl.constexpr(1.1754943508222875e-38)


@triton.jit
def _update(
    w_ptr,  # *bf16 or *fp32 master weight
    g_ptr,  # *bf16 gradient
    m_ptr,  # *i8 first moment codes
    v_ptr,  # *i8 second moment codes
    ms_ptr,  # *fp32 per-block absmax, first moment
    vs_ptr,  # *fp32 per-block absmax, second moment
    n,  # i32 real elements; the block tail is masked off
    coeff_ptr,  # *fp32 [value, sqrt_bias2, keep]
    seed_ptr,  # *i32 rounding seed for this step
    salt,  # i32 per-parameter offset into the rounding stream
    factor_ptr,  # *grad dtype per-parameter clip factor (APPLY_SCALE)
    coef_ptr,  # *fp32 deferred global clip coefficient (APPLY_SCALE)
    beta1: tl.constexpr,
    beta2: tl.constexpr,
    eps: tl.constexpr,
    decayed: tl.constexpr,
    round_bf16: tl.constexpr,
    GRAD_BF16: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    m = tl.load(m_ptr + offs, mask=mask, other=0).to(tl.float32) * tl.load(ms_ptr + pid)
    v = tl.load(v_ptr + offs, mask=mask, other=0).to(tl.float32) * tl.load(vs_ptr + pid)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if APPLY_SCALE:
        fac = tl.load(factor_ptr).to(tl.float32)
        y = g * fac
        if GRAD_BF16:
            y = y.to(tl.bfloat16).to(tl.float32)
        finite = (y == y) & (y != float("inf")) & (y != -float("inf"))
        coef = tl.load(coef_ptr)
        if GRAD_BF16:
            cbits = coef.to(tl.int32, bitcast=True)
            cbits = cbits + 0x7FFF + ((cbits >> 16) & 1)
            coef = (cbits & -65536).to(tl.float32, bitcast=True)
        z = tl.where(finite, y * coef, 0.0)
        if GRAD_BF16:
            z = z.to(tl.bfloat16).to(tl.float32)
        g = z
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    #: Exactly the reference's `(v.sqrt() / bias2**0.5).add_(eps)` and
    #: `addcdiv_(m, denom, value=-lr/bias1)`: the host computes both scalars in double
    #: and rounds them to fp32 once, so the kernel cannot drift by a ulp.
    denom = tl.sqrt(v) / tl.load(coeff_ptr + 1) + eps
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if decayed:
        w = w * tl.load(coeff_ptr + 2)
    w = w + tl.load(coeff_ptr) * m / denom
    if round_bf16:
        #: One 16-bit uniform draw per element decides between truncation toward zero
        #: and the next magnitude. Sign-magnitude, so `bits - low` truncates.
        bits = w.to(tl.int32, bitcast=True)
        low = bits & 0xFFFF
        base = bits - low
        draw = tl.randint(tl.load(seed_ptr), offs + salt) & 0xFFFF
        w = tl.where(draw < low, base + 0x10000, base).to(tl.float32, bitcast=True)
    tl.store(w_ptr + offs, w, mask=mask)

    #: `rint` is round-half-to-even, which is what `torch.round` does; `tl.round` would
    #: round halves away from zero and change the codes on exact halves.
    scale_m = tl.maximum(tl.max(tl.abs(m), axis=0) / 127.0, TINY)
    scale_v = tl.maximum(tl.max(tl.abs(v), axis=0) / 127.0, TINY)
    code_m = libdevice.rint(m / scale_m)
    code_v = libdevice.rint(v / scale_v)
    code_m = tl.minimum(tl.maximum(code_m, -127.0), 127.0).to(tl.int8)
    code_v = tl.minimum(tl.maximum(code_v, -127.0), 127.0).to(tl.int8)
    tl.store(m_ptr + offs, code_m, mask=mask)
    tl.store(v_ptr + offs, code_v, mask=mask)
    tl.store(ms_ptr + pid, scale_m)
    tl.store(vs_ptr + pid, scale_v)


@triton.jit
def _update_batched(
    PTRS_W,
    PTRS_G,
    PTRS_M,
    PTRS_V,
    PTRS_MS,
    PTRS_VS,
    PTRS_FACTORS,
    LENS,
    STARTS,
    SALTS,
    GROUPS,
    COEFF,
    SEED,
    COEF,
    T,
    beta1: tl.constexpr,
    beta2: tl.constexpr,
    eps: tl.constexpr,
    decayed: tl.constexpr,
    round_bf16: tl.constexpr,
    P_BF16: tl.constexpr,
    G_BF16: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    lo = 0
    hi = T
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        take = tl.load(STARTS + mid) <= pid
        lo = tl.where(take, mid, lo)
        hi = tl.where(take, hi, mid)
    p = lo
    local = pid - tl.load(STARTS + p)
    n = tl.load(LENS + p)
    offs = local * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    grp = tl.load(GROUPS + p)
    coeff_ptr = COEFF + grp * 3
    seed = tl.load(SEED + grp)
    salt = tl.load(SALTS + p)
    m_ptr = tl.multiple_of(tl.load(PTRS_M + p), 16).to(tl.pointer_type(tl.int8))
    v_ptr = tl.multiple_of(tl.load(PTRS_V + p), 16).to(tl.pointer_type(tl.int8))
    ms_ptr = tl.multiple_of(tl.load(PTRS_MS + p), 16).to(tl.pointer_type(tl.float32))
    vs_ptr = tl.multiple_of(tl.load(PTRS_VS + p), 16).to(tl.pointer_type(tl.float32))
    if P_BF16:
        w_ptr = tl.multiple_of(tl.load(PTRS_W + p), 16).to(tl.pointer_type(tl.bfloat16))
    else:
        w_ptr = tl.multiple_of(tl.load(PTRS_W + p), 16).to(tl.pointer_type(tl.float32))
    if G_BF16:
        g_ptr = tl.multiple_of(tl.load(PTRS_G + p), 16).to(tl.pointer_type(tl.bfloat16))
    else:
        g_ptr = tl.multiple_of(tl.load(PTRS_G + p), 16).to(tl.pointer_type(tl.float32))
    m = tl.load(m_ptr + offs, mask=mask, other=0).to(tl.float32) * tl.load(ms_ptr + local)
    v = tl.load(v_ptr + offs, mask=mask, other=0).to(tl.float32) * tl.load(vs_ptr + local)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if APPLY_SCALE:
        if G_BF16:
            fac_ptr = tl.load(PTRS_FACTORS + p).to(tl.pointer_type(tl.bfloat16))
        else:
            fac_ptr = tl.load(PTRS_FACTORS + p).to(tl.pointer_type(tl.float32))
        fac = tl.load(fac_ptr).to(tl.float32)
        y = g * fac
        if G_BF16:
            y = y.to(tl.bfloat16).to(tl.float32)
        finite = (y == y) & (y != float("inf")) & (y != -float("inf"))
        coef = tl.load(COEF)
        if G_BF16:
            cbits = coef.to(tl.int32, bitcast=True)
            cbits = cbits + 0x7FFF + ((cbits >> 16) & 1)
            coef = (cbits & -65536).to(tl.float32, bitcast=True)
        z = tl.where(finite, y * coef, 0.0)
        if G_BF16:
            z = z.to(tl.bfloat16).to(tl.float32)
        g = z
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    denom = tl.sqrt(v) / tl.load(coeff_ptr + 1) + eps
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if decayed:
        w = w * tl.load(coeff_ptr + 2)
    w = w + tl.load(coeff_ptr) * m / denom
    if round_bf16:
        bits = w.to(tl.int32, bitcast=True)
        low = bits & 0xFFFF
        base = bits - low
        draw = tl.randint(seed, offs + salt) & 0xFFFF
        w = tl.where(draw < low, base + 0x10000, base).to(tl.float32, bitcast=True)
    tl.store(w_ptr + offs, w, mask=mask)
    scale_m = tl.maximum(tl.max(tl.abs(m), axis=0) / 127.0, TINY)
    scale_v = tl.maximum(tl.max(tl.abs(v), axis=0) / 127.0, TINY)
    code_m = libdevice.rint(m / scale_m)
    code_v = libdevice.rint(v / scale_v)
    code_m = tl.minimum(tl.maximum(code_m, -127.0), 127.0).to(tl.int8)
    code_v = tl.minimum(tl.maximum(code_v, -127.0), 127.0).to(tl.int8)
    tl.store(m_ptr + offs, code_m, mask=mask)
    tl.store(v_ptr + offs, code_v, mask=mask)
    tl.store(ms_ptr + local, scale_m)
    tl.store(vs_ptr + local, scale_v)


def _meta_device(values: list[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Host list -> device int tensor, capture-safe when a graph is recording."""
    host = torch.tensor(values, dtype=dtype)
    if torch.cuda.is_current_stream_capturing():
        pinned = host.pin_memory()
        dev = torch.empty(pinned.shape, dtype=dtype, device=device)
        dev.copy_(pinned, non_blocking=True)
        _KEEPALIVE.append((dev, pinned))
        return dev
    return host.to(device)


_KEEPALIVE: list[tuple[torch.Tensor, torch.Tensor]] = []


def launch_batched(
    items: list[tuple[torch.Tensor, torch.Tensor, dict, int, int]],
    coeff: torch.Tensor,
    seed: torch.Tensor,
    meta: Any,
    *,
    beta1: float,
    beta2: float,
    eps: float,
    decay: float,
    factors: list[torch.Tensor] | None = None,
    coef: torch.Tensor | None = None,
    apply_scale: bool = False,
) -> Any:
    """Apply one step to every item in one launch; returns the metadata for reuse.

    Each item is `(param, grad, state, group_index, salt)`.  All items must share
    the parameter/gradient dtype and the optimizer hyper-parameters (the caller
    groups by them).  `meta` is the tuple returned by a previous call; when the
    tensor pointers still match it is reused without a host copy.
    """
    if not items:
        return meta
    device = items[0][0].device
    ptrs_w = [it[0].data_ptr() for it in items]
    ptrs_g = [it[1].data_ptr() for it in items]
    ptrs_m = [it[2]["m"].data_ptr() for it in items]
    ptrs_v = [it[2]["v"].data_ptr() for it in items]
    ptrs_ms = [it[2]["m_scale"].data_ptr() for it in items]
    ptrs_vs = [it[2]["v_scale"].data_ptr() for it in items]
    if apply_scale and factors is not None:
        ptrs_fac = [f.data_ptr() for f in factors]
    else:
        ptrs_fac = [it[1].data_ptr() for it in items]
    if coef is None:
        coef = items[0][2]["m_scale"]
    sig = (
        tuple(ptrs_w),
        tuple(ptrs_g),
        tuple(ptrs_m),
        tuple(ptrs_v),
        tuple(ptrs_ms),
        tuple(ptrs_vs),
        tuple(ptrs_fac) if apply_scale else (),
        tuple(it[4] for it in items),
        tuple(it[3] for it in items),
    )
    if meta is not None and meta[-1] == sig:
        t_w, t_g, t_m, t_v, t_ms, t_vs, t_fac, t_len, t_start, t_salt, t_grp, _sig = meta
    else:
        lens = [it[0].numel() for it in items]
        starts = [0]
        for it in items:
            starts.append(starts[-1] + it[2]["m"].numel() // BLOCK)
        t_w = _meta_device(ptrs_w, device, torch.int64)
        t_g = _meta_device(ptrs_g, device, torch.int64)
        t_m = _meta_device(ptrs_m, device, torch.int64)
        t_v = _meta_device(ptrs_v, device, torch.int64)
        t_ms = _meta_device(ptrs_ms, device, torch.int64)
        t_vs = _meta_device(ptrs_vs, device, torch.int64)
        t_fac = _meta_device(ptrs_fac, device, torch.int64)
        t_len = _meta_device(lens, device, torch.int32)
        t_start = _meta_device(starts, device, torch.int32)
        t_salt = _meta_device([it[4] for it in items], device, torch.int32)
        t_grp = _meta_device([it[3] for it in items], device, torch.int32)
        meta = (t_w, t_g, t_m, t_v, t_ms, t_vs, t_fac, t_len, t_start, t_salt, t_grp, sig)
    total_blocks = sum(it[2]["m"].numel() // BLOCK for it in items)
    if total_blocks == 0:
        return meta
    p = items[0][0]
    g = items[0][1]
    _update_batched[(total_blocks,)](
        t_w,
        t_g,
        t_m,
        t_v,
        t_ms,
        t_vs,
        t_fac,
        t_len,
        t_start,
        t_salt,
        t_grp,
        coeff,
        seed,
        coef,
        len(items),
        beta1,
        beta2,
        eps,
        decay != 0.0,
        p.dtype == torch.bfloat16,
        p.dtype == torch.bfloat16,
        g.dtype == torch.bfloat16,
        apply_scale,
        BLOCK,
        num_warps=16,
    )
    return meta


@triton.jit
def _lower16(cb_ptr, x, BLOCK: tl.constexpr):
    """Count the 16 sorted codebook levels strictly below `x`."""
    lo = tl.zeros((BLOCK,), dtype=tl.int32)
    lo = tl.where(tl.load(cb_ptr + 7) < x, lo + 8, lo)
    lo = lo + tl.where(tl.load(cb_ptr + lo + 3) < x, 4, 0)
    lo = lo + tl.where(tl.load(cb_ptr + lo + 1) < x, 2, 0)
    lo = lo + tl.where(tl.load(cb_ptr + lo) < x, 1, 0)
    return lo


@triton.jit
def _update4(
    w_ptr,  # *bf16 or *fp32 master weight
    g_ptr,  # *bf16 gradient
    m_ptr,  # *u8 packed 4-bit first moment codes (low nibble even index)
    v_ptr,  # *u8 packed 4-bit second moment codes
    ms_ptr,  # *fp32 per-sub-block absmax, first moment
    vs_ptr,  # *fp32 per-sub-block absmax, second moment
    nf4_ptr,  # *fp32 16-level NF4 first-moment codebook
    dyn4_ptr,  # *fp32 16-level zero-inclusive Dyn4 second-moment codebook
    n,  # i32 real elements; the tile tail is masked off
    coeff_ptr,  # *fp32 [value, sqrt_bias2, keep]
    seed_ptr,  # *i32 rounding seed for this step
    salt,  # i32 per-parameter offset into the rounding stream
    factor_ptr,  # *grad dtype per-parameter clip factor (APPLY_SCALE)
    coef_ptr,  # *fp32 deferred global clip coefficient (APPLY_SCALE)
    beta1: tl.constexpr,
    beta2: tl.constexpr,
    eps: tl.constexpr,
    decayed: tl.constexpr,
    round_bf16: tl.constexpr,
    GRAD_BF16: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    M4: tl.constexpr,
    VRULE: tl.constexpr,
    BLOCK: tl.constexpr,
    SUB: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    nbytes: tl.constexpr = BLOCK // 2
    nsub: tl.constexpr = BLOCK // SUB
    byte_offs = pid * nbytes + tl.arange(0, nbytes)
    packed_v = tl.load(v_ptr + byte_offs).to(tl.int32)
    code_v = tl.reshape(tl.join(packed_v & 15, (packed_v >> 4) & 15), (BLOCK,))
    sub = pid * nsub + tl.arange(0, nsub)
    scale_m_sub = tl.load(ms_ptr + sub)
    scale_v_sub = tl.load(vs_ptr + sub)
    scale_m = tl.reshape(tl.broadcast_to(scale_m_sub[:, None], (nsub, SUB)), (BLOCK,))
    scale_v = tl.reshape(tl.broadcast_to(scale_v_sub[:, None], (nsub, SUB)), (BLOCK,))
    if M4:
        packed_m = tl.load(m_ptr + byte_offs).to(tl.int32)
        code_m = tl.reshape(tl.join(packed_m & 15, (packed_m >> 4) & 15), (BLOCK,))
        m = tl.load(nf4_ptr + code_m) * scale_m
    else:
        m = tl.load(m_ptr + offs).to(tl.float32) * scale_m
    v = tl.load(dyn4_ptr + code_v) * scale_v
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if APPLY_SCALE:
        fac = tl.load(factor_ptr).to(tl.float32)
        y = g * fac
        if GRAD_BF16:
            y = y.to(tl.bfloat16).to(tl.float32)
        finite = (y == y) & (y != float("inf")) & (y != -float("inf"))
        coef = tl.load(coef_ptr)
        if GRAD_BF16:
            cbits = coef.to(tl.int32, bitcast=True)
            cbits = cbits + 0x7FFF + ((cbits >> 16) & 1)
            coef = (cbits & -65536).to(tl.float32, bitcast=True)
        z = tl.where(finite, y * coef, 0.0)
        if GRAD_BF16:
            z = z.to(tl.bfloat16).to(tl.float32)
        g = z
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    bc2 = tl.load(coeff_ptr + 1)
    denom = tl.sqrt(tl.maximum(v, 0.0)) / bc2 + eps
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if decayed:
        w = w * tl.load(coeff_ptr + 2)
    w = w + tl.load(coeff_ptr) * m / denom
    if round_bf16:
        bits = w.to(tl.int32, bitcast=True)
        low = bits & 0xFFFF
        base = bits - low
        draw = tl.randint(tl.load(seed_ptr), offs + salt) & 0xFFFF
        w = tl.where(draw < low, base + 0x10000, base).to(tl.float32, bitcast=True)
    tl.store(w_ptr + offs, w, mask=mask)

    #: First moment: NF4 round-to-nearest or int8 blocks.
    m2 = tl.reshape(m, (nsub, SUB))
    if M4:
        scale_m_new_sub = tl.maximum(tl.max(tl.abs(m2), axis=1), 1e-12)
        scale_m_new = tl.reshape(tl.broadcast_to(scale_m_new_sub[:, None], (nsub, SUB)), (BLOCK,))
        x_m = m / scale_m_new
        idx_m = _lower16(nf4_ptr, x_m, BLOCK)
        left_m = tl.maximum(idx_m - 1, 0)
        right_m = tl.minimum(idx_m, 15)
        dl = x_m - tl.load(nf4_ptr + left_m)
        dr = tl.load(nf4_ptr + right_m) - x_m
        code_m_new = tl.where(tl.abs(dl) < tl.abs(dr), left_m, right_m)
    else:
        scale_m_new_sub = tl.maximum(tl.max(tl.abs(m2), axis=1) / 127.0, 1e-12)
        scale_m_new = tl.reshape(tl.broadcast_to(scale_m_new_sub[:, None], (nsub, SUB)), (BLOCK,))
        code_m_new = tl.minimum(tl.maximum(libdevice.rint(m / scale_m_new), -127.0), 127.0)

    #: Second moment: zero-inclusive Dyn4 with Update-SR in preconditioner space.
    v2 = tl.reshape(v, (nsub, SUB))
    scale_v_new_sub = tl.maximum(tl.max(tl.maximum(v2, 0.0), axis=1), 1e-12)
    scale_v_new = tl.reshape(tl.broadcast_to(scale_v_new_sub[:, None], (nsub, SUB)), (BLOCK,))
    x_v = tl.minimum(tl.maximum(v / scale_v_new, 0.0), 1.0)
    idx_v = _lower16(dyn4_ptr, x_v, BLOCK)
    left_v = tl.maximum(idx_v - 1, 0)
    right_v = tl.minimum(idx_v, 15)
    lv = tl.load(dyn4_ptr + left_v)
    rv = tl.load(dyn4_ptr + right_v)
    if VRULE == 0:
        width = rv - lv
        fl = 1.0 / (tl.sqrt(tl.maximum(scale_v_new * lv, 0.0)) / bc2 + eps)
        fr = 1.0 / (tl.sqrt(tl.maximum(scale_v_new * rv, 0.0)) / bc2 + eps)
        fx = 1.0 / (tl.sqrt(tl.maximum(v, 0.0)) / bc2 + eps)
        gap = fl - fr
        prob_left = (fx - fr) / tl.maximum(gap, 1e-30)
        valid = (width > 0.0) & (gap > 0.0)
        prob_left = tl.where(valid, prob_left, 1.0)
        prob_left = tl.minimum(tl.maximum(prob_left, 0.0), 1.0)
        sr_bits = tl.randint(tl.load(seed_ptr) ^ 0x5BD1E995, offs + salt)
        u = sr_bits.to(tl.uint32).to(tl.float32) * 2.3283064365386963e-10
        code_v_new = tl.where(u < prob_left, left_v, right_v)
    elif VRULE == 1 or VRULE == 3:
        pick_left = tl.abs(x_v - lv) < tl.abs(rv - x_v)
        code_v_new = tl.where(pick_left, left_v, right_v)
    else:
        width = rv - lv
        prob_left = (x_v - lv) / tl.maximum(width, 1e-30)
        prob_left = tl.where(width > 0.0, prob_left, 1.0)
        prob_left = tl.minimum(tl.maximum(prob_left, 0.0), 1.0)
        sr_bits = tl.randint(tl.load(seed_ptr) ^ 0x5BD1E995, offs + salt)
        u = sr_bits.to(tl.uint32).to(tl.float32) * 2.3283064365386963e-10
        code_v_new = tl.where(u < prob_left, left_v, right_v)

    if M4:
        cm_even, cm_odd = tl.split(tl.reshape(code_m_new, (nbytes, 2)))
        tl.store(m_ptr + byte_offs, (cm_even | (cm_odd << 4)).to(tl.uint8))
    else:
        tl.store(m_ptr + offs, code_m_new.to(tl.int8))
    cv_even, cv_odd = tl.split(tl.reshape(code_v_new, (nbytes, 2)))
    tl.store(v_ptr + byte_offs, (cv_even | (cv_odd << 4)).to(tl.uint8))
    tl.store(ms_ptr + sub, scale_m_new_sub)
    tl.store(vs_ptr + sub, scale_v_new_sub)


def launch4(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: dict,
    coeff: torch.Tensor,
    seed: torch.Tensor,
    *,
    beta1: float,
    beta2: float,
    eps: float,
    decay: float,
    salt: int,
    block: int = 128,
    factor: torch.Tensor | None = None,
    coef: torch.Tensor | None = None,
    apply_scale: bool = False,
    nf4: torch.Tensor | None = None,
    dyn4: torch.Tensor | None = None,
    m4: bool = True,
    vrule: int = 0,
) -> None:
    """Apply one step to one parameter with packed ZIP-SR 4-bit moments."""
    if nf4 is None or dyn4 is None:
        from .eightbit import codebook

        nf4 = codebook("nf4", param.device)
        dyn4 = codebook("dyn4", param.device)
    tiles = state["v"].numel() // (BLOCK // 2)
    _update4[(tiles,)](
        param,
        grad,
        state["m"],
        state["v"],
        state["m_scale"],
        state["v_scale"],
        nf4,
        dyn4,
        param.numel(),
        coeff,
        seed,
        salt,
        factor if factor is not None else grad,
        coef if coef is not None else state["m_scale"],
        beta1,
        beta2,
        eps,
        decay != 0.0,
        param.dtype == torch.bfloat16,
        grad.dtype == torch.bfloat16,
        apply_scale,
        m4,
        vrule,
        BLOCK,
        block,
        num_warps=8,
    )


def launch(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: dict,
    coeff: torch.Tensor,
    seed: torch.Tensor,
    *,
    beta1: float,
    beta2: float,
    eps: float,
    decay: float,
    salt: int,
    factor: torch.Tensor | None = None,
    coef: torch.Tensor | None = None,
    apply_scale: bool = False,
) -> None:
    """Apply one step to one parameter, one program per quantisation block."""
    blocks = state["m"].numel() // BLOCK
    _update[(blocks,)](
        param,
        grad,
        state["m"],
        state["v"],
        state["m_scale"],
        state["v_scale"],
        param.numel(),
        coeff,
        seed,
        salt,
        factor if factor is not None else grad,
        coef if coef is not None else state["m_scale"],
        beta1,
        beta2,
        eps,
        decay != 0.0,
        param.dtype == torch.bfloat16,
        grad.dtype == torch.bfloat16,
        apply_scale,
        BLOCK,
        num_warps=4,
    )
