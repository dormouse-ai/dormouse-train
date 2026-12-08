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

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

__all__ = ["BLOCK", "launch"]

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
    beta1: tl.constexpr,
    beta2: tl.constexpr,
    eps: tl.constexpr,
    decayed: tl.constexpr,
    round_bf16: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    m = tl.load(m_ptr + offs, mask=mask, other=0).to(tl.float32) * tl.load(ms_ptr + pid)
    v = tl.load(v_ptr + offs, mask=mask, other=0).to(tl.float32) * tl.load(vs_ptr + pid)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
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
        beta1,
        beta2,
        eps,
        decay != 0.0,
        param.dtype == torch.bfloat16,
        BLOCK,
        num_warps=4,
    )
