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

from collections.abc import Callable
from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

__all__ = [
    "BLOCK",
    "bucket_specs",
    "build_bucket",
    "launch",
    "launch_batched",
    "refresh_bucket",
]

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


@triton.jit
def _update_batched(
    ptrs_ptr,  # *i64 [param, 6]: data_ptr of w, g, m, v, m_scale, v_scale
    block_param_ptr,  # *i32 parameter index of each program
    block_local_ptr,  # *i32 quantisation block index within its parameter
    n_ptr,  # *i32 real elements per parameter
    salt_ptr,  # *i32 per-parameter rounding-stream offset, as in `launch`
    coeff_ptr,  # *fp32 [value, sqrt_bias2, keep]
    seed_ptr,  # *i32 rounding seed for this step
    beta1: tl.constexpr,
    beta2: tl.constexpr,
    eps: tl.constexpr,
    decayed: tl.constexpr,
    round_bf16: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    pidx = tl.load(block_param_ptr + pid)
    local = tl.load(block_local_ptr + pid)
    offs = local * BLOCK + tl.arange(0, BLOCK)
    mask = offs < tl.load(n_ptr + pidx)
    salt = tl.load(salt_ptr + pidx)
    row = ptrs_ptr + pidx * 6
    if round_bf16:
        w_ptr = tl.load(row + 0).to(tl.pointer_type(tl.bfloat16))
        g_ptr = tl.load(row + 1).to(tl.pointer_type(tl.bfloat16))
    else:
        w_ptr = tl.load(row + 0).to(tl.pointer_type(tl.float32))
        g_ptr = tl.load(row + 1).to(tl.pointer_type(tl.float32))
    m_ptr = tl.load(row + 2).to(tl.pointer_type(tl.int8))
    v_ptr = tl.load(row + 3).to(tl.pointer_type(tl.int8))
    ms_ptr = tl.load(row + 4).to(tl.pointer_type(tl.float32))
    vs_ptr = tl.load(row + 5).to(tl.pointer_type(tl.float32))
    m = tl.load(m_ptr + offs, mask=mask, other=0).to(tl.float32) * tl.load(ms_ptr + local)
    v = tl.load(v_ptr + offs, mask=mask, other=0).to(tl.float32) * tl.load(vs_ptr + local)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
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
        draw = tl.randint(tl.load(seed_ptr), offs + salt) & 0xFFFF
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


#: One bucket entry: (param, grad, state, salt). The salt is the parameter's
#: position in its group, exactly what the per-parameter launch passes, so the
#: Philox rounding stream is unchanged by bucketing.
Entry = tuple[torch.Tensor, torch.Tensor, dict[str, Any], int]


def bucket_specs(
    groups: list[dict[str, Any]], ready: Callable[[Any, int], Any]
) -> tuple[
    list[tuple[Any, ...]],
    dict[tuple[Any, ...], list[Entry]],
    list[tuple[torch.Tensor, torch.Tensor, dict[str, Any], int, float, float, float, float, int]],
]:
    """Split stepped parameters into launch buckets and per-parameter fallbacks.

    A bucket key is everything the kernel compiles or reads per group: the
    group index (its `prepare` coefficient row holds lr, the bias corrections
    and `1 - lr * decay`), dtype, device, betas, eps, whether decay applies,
    and the block size. Parameters with no gradient are skipped before any
    state is touched, which is also where frozen parameters land when a
    caller hands them to the optimizer directly (the builder excludes them
    from the groups entirely). A zero-element parameter has no block to
    launch. Everything else the batched kernel cannot address (non-CUDA,
    dtype other than fp32/bf16, a grad dtype different from the weight's,
    non-contiguous weight or grad, block size other than 2048) falls back
    to the per-parameter `launch`, bit for bit.
    """
    order: list[tuple[Any, ...]] = []
    specs: dict[tuple[Any, ...], list[Entry]] = {}
    fallbacks: list[
        tuple[torch.Tensor, torch.Tensor, dict[str, Any], int, float, float, float, float, int]
    ] = []
    for gi, group in enumerate(groups):
        beta1, beta2 = (float(b) for b in group["betas"])
        eps = float(group["eps"])
        decay = float(group["weight_decay"])
        block = int(group["block_size"])
        for salt, param in enumerate(group["params"]):
            grad = param.grad
            if grad is None or param.numel() == 0:
                continue
            state: dict[str, Any] = ready(param, block)
            if (
                block != BLOCK
                or param.dtype not in (torch.float32, torch.bfloat16)
                or grad.dtype != param.dtype
                or not param.is_contiguous()
                or not grad.is_contiguous()
                or param.device.type != "cuda"
            ):
                fallbacks.append((param, grad, state, gi, beta1, beta2, eps, decay, salt))
                continue
            key = (gi, param.dtype, param.device, beta1, beta2, eps, decay != 0.0, block)
            if key not in specs:
                specs[key] = []
                order.append(key)
            specs[key].append((param, grad, state, salt))
    return order, specs, fallbacks


def _rows(entries: list[Entry]) -> list[tuple[int, ...]]:
    """The six data pointers the batched kernel dereferences per parameter."""
    return [
        (
            param.data_ptr(),
            grad.data_ptr(),
            state["m"].data_ptr(),
            state["v"].data_ptr(),
            state["m_scale"].data_ptr(),
            state["v_scale"].data_ptr(),
        )
        for param, grad, state, _salt in entries
    ]


def build_bucket(
    entries: list[Entry],
    coeff: torch.Tensor,
    seed: torch.Tensor,
    *,
    beta1: float,
    beta2: float,
    eps: float,
    decayed: bool,
) -> dict[str, Any]:
    """Metadata and pointer table for one bucket, ready to launch repeatedly.

    The pointer table lives twice: pinned on the host so a refresh is one
    small copy, and on the device where the kernel reads it. Everything else
    (which program serves which parameter and block) depends only on the
    bucket's membership, so it is built once here.
    """
    rows = _rows(entries)
    block_param: list[int] = []
    block_local: list[int] = []
    ns: list[int] = []
    salts: list[int] = []
    for idx, (param, _grad, _state, salt) in enumerate(entries):
        ns.append(param.numel())
        salts.append(salt)
        for local in range(-(-param.numel() // BLOCK)):
            block_param.append(idx)
            block_local.append(local)
    device = entries[0][0].device
    ptrs_host = torch.tensor(
        [ptr for row in rows for ptr in row], dtype=torch.int64, pin_memory=True
    )
    return {
        "blocks": len(block_param),
        "rows": tuple(rows),
        "ptrs": ptrs_host.to(device),
        "ptrs_host": ptrs_host,
        "block_param": torch.tensor(block_param, dtype=torch.int32, device=device),
        "block_local": torch.tensor(block_local, dtype=torch.int32, device=device),
        "ns": torch.tensor(ns, dtype=torch.int32, device=device),
        "salts": torch.tensor(salts, dtype=torch.int32, device=device),
        "coeff": coeff,
        "seed": seed,
        "beta1": beta1,
        "beta2": beta2,
        "eps": eps,
        "decayed": decayed,
        "round_bf16": entries[0][0].dtype == torch.bfloat16,
    }


def refresh_bucket(bucket: dict[str, Any], entries: list[Entry]) -> None:
    """Recopy the pointer table if any allocation moved since the last step.

    Grad tensors are reallocated by the next backward and a resumed
    checkpoint rebinds the state tensors, so the table cannot be cached
    blindly; the weights and (in the triton arm) the state tensors do not
    move, and an unchanged table costs only the host-side comparison.
    """
    rows = _rows(entries)
    if tuple(rows) == bucket["rows"]:
        return
    bucket["rows"] = tuple(rows)
    bucket["ptrs_host"].copy_(torch.tensor([ptr for row in rows for ptr in row], dtype=torch.int64))
    bucket["ptrs"].copy_(bucket["ptrs_host"], non_blocking=True)


def launch_batched(bucket: dict[str, Any]) -> None:
    """Apply one step to every parameter in `bucket` in a single launch."""
    _update_batched[(bucket["blocks"],)](
        bucket["ptrs"],
        bucket["block_param"],
        bucket["block_local"],
        bucket["ns"],
        bucket["salts"],
        bucket["coeff"],
        bucket["seed"],
        bucket["beta1"],
        bucket["beta2"],
        bucket["eps"],
        bucket["decayed"],
        bucket["round_bf16"],
        BLOCK,
        num_warps=4,
    )
