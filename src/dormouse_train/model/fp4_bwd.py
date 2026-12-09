"""The backward's two matmuls in nvfp4, with the rescale a gradient needs.

THE SCALE HAS A FLOOR, AND A GRADIENT IS UNDER IT. An fp4 block scale is e4m3: the
smallest it can hold is 2^-9. This model's forward activations are O(1), so the forward
quantiser sits comfortably inside that range; its *gradients* are ~2^-17 (a mean over
2048 tokens times a ternary weight of ~0.02), and `amax/6` for a gradient row rounds to
zero. Quantised naively the codes are all zero and the gradient disappears: measured,
the first layer's dx summed to exactly 0.0 against 34.2 for the dense product.

So each gradient operand is multiplied by a power of two before the quantiser, and the
product is multiplied back after the GEMM. The factor is exact, so it costs no accuracy.
It is chosen from the previous call's amax, which the quantiser writes into a device
buffer: no host read, no second pass over the gradient, and the same buffers a CUDA
graph replays. The first call for a call site seeds it with one amax pass.

THE OPERAND PACKING IS ALONG THE CONTRACTION DIM, AND B IS COLUMN-MAJOR. `_scaled_mm`
reads an fp4 operand as byte pairs, one byte per two values adjacent along the reduction
axis. For `A @ B`, A is packed down its columns (row-major bytes) and B down its rows (a
transposed contiguous pack handed in as `.t()`); cublasLt refuses a row-major fp4 B.

  dx = g (M,N) @ W (N,K)   A = g packed down N, B = W packed down N.
  dW = gᵀ (N,M) @ x (M,K)  A = g transposed, packed down M; B = x transposed, packed down M.

`weight_pack` is the B-shaped weight pack and is exact, because a ternary code is exact
on e2m1; the module's learnable scale rides in the GEMM's `scale_b`.
"""

from __future__ import annotations

from typing import Any

import torch

__all__ = ["quantise_rows", "quantise_transposed", "step", "unscale", "weight_pack"]

#: The e4m3 floor and the e2m1 ceiling: a shifted row's `amax/6` must land between them.
FLOOR = 0.001953125
CEIL = 6.0


if True:  # the kernels are decorated at import; Triton is a hard dependency here
    import triton
    import triton.language as tl

    _FLOOR = tl.constexpr(FLOOR)
    _CEIL = tl.constexpr(CEIL)

    @triton.jit
    def _quant_rows_kernel(
        X,
        OUT,
        SC,
        ROWMAX,
        SHIFT,
        K: tl.constexpr,
        BLOCK: tl.constexpr,
        KB4: tl.constexpr,
        KB4P: tl.constexpr,
    ) -> None:
        """One row: `x·shift` as e2m1 nibbles, one e4m3 scale per 16 values."""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        keep = cols < K
        s = tl.load(SHIFT)
        x = tl.load(X + row * K + cols, mask=keep, other=0.0).to(tl.float32) * s
        amax = tl.max(tl.abs(x))
        step = tl.maximum(amax * (1.0 / _CEIL), 1e-8)
        s8 = step.to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32), _FLOOR)
        v = x / sf
        a = tl.abs(v)
        idx = (
            (a >= 0.25).to(tl.int32)
            + (a >= 0.75).to(tl.int32)
            + (a >= 1.25).to(tl.int32)
            + (a >= 1.75).to(tl.int32)
            + (a >= 2.5).to(tl.int32)
            + (a >= 3.5).to(tl.int32)
            + (a >= 5.0).to(tl.int32)
        )
        code = idx.to(tl.uint8) | ((v < 0).to(tl.uint8) << 3)
        pair = tl.reshape(code, (BLOCK // 2, 2))
        lo, hi = tl.split(pair)
        half = K // 2
        tl.store(
            OUT + row * half + tl.arange(0, BLOCK // 2),
            lo | (hi << 4),
            mask=tl.arange(0, BLOCK // 2) < half,
        )
        #: The un-floored, un-shifted amax, so the next call can size the shift exactly.
        tl.store(ROWMAX + row, (amax / s).to(tl.int32, bitcast=True))
        base = (row // 128) * (KB4 * 512) + (row % 32) * 16 + ((row % 128) // 32) * 4
        kg = tl.arange(0, KB4P)
        lane = tl.arange(0, 4)
        tl.store(
            SC + base + kg[:, None] * 512 + lane[None, :],
            sf + tl.zeros((KB4P, 4), tl.float32),
            mask=kg[:, None] < KB4,
        )

    @triton.jit
    def _pack_t_kernel(
        X,
        OUT,
        SC,
        ROWMAX,
        SHIFT,
        M: tl.constexpr,
        C: tl.constexpr,
        BC: tl.constexpr,
        MB4: tl.constexpr,
    ) -> None:
        """`x [M, C]` → `xᵀ [C, M/2]` bytes, code pair 2j/2j+1 in one byte, per-16 scales."""
        m0 = tl.program_id(0) * 64
        cols = tl.program_id(1) * BC + tl.arange(0, BC)
        keep = cols < C
        j = tl.arange(0, 32)
        rows = m0 + 2 * j
        s = tl.load(SHIFT)
        lo = tl.load(X + rows[:, None] * C + cols[None, :], mask=keep[None, :], other=0.0)
        hi = tl.load(X + (rows + 1)[:, None] * C + cols[None, :], mask=keep[None, :], other=0.0)
        lo = lo.to(tl.float32) * s
        hi = hi.to(tl.float32) * s
        #: Four 16-value groups down M per tile; a group spans 8 even and 8 odd rows.
        g4 = tl.max(tl.abs(tl.reshape(lo, (4, 8, BC))), axis=1)
        g4 = tl.maximum(g4, tl.max(tl.abs(tl.reshape(hi, (4, 8, BC))), axis=1))
        tl.atomic_max(
            ROWMAX + cols, (tl.max(g4, axis=0) / s).to(tl.int32, bitcast=True), mask=keep
        )
        step = tl.maximum(g4 * (1.0 / _CEIL), 1e-8)
        s8 = step.to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32), _FLOOR)
        v = tl.join(lo, hi) / tl.reshape(tl.broadcast_to(sf[:, None, :], (4, 8, BC)), (32, BC))[
            :, :, None
        ]
        a = tl.abs(v)
        idx = (
            (a >= 0.25).to(tl.int32)
            + (a >= 0.75).to(tl.int32)
            + (a >= 1.25).to(tl.int32)
            + (a >= 1.75).to(tl.int32)
            + (a >= 2.5).to(tl.int32)
            + (a >= 3.5).to(tl.int32)
            + (a >= 5.0).to(tl.int32)
        )
        code = idx.to(tl.uint8) | ((v < 0).to(tl.uint8) << 3)
        cl, ch = tl.split(code)
        tl.store(
            OUT + cols[:, None] * (M // 2) + (m0 // 2 + j)[None, :],
            tl.trans(cl | (ch << 4)),
            mask=keep[:, None],
        )
        base = (cols // 128) * (MB4 * 512) + (cols % 32) * 16 + ((cols % 128) // 32) * 4
        tl.store(
            SC + base[None, :] + (m0 // 64) * 512 + tl.arange(0, 4)[:, None],
            sf,
            mask=keep[None, :],
        )

    @triton.jit
    def _step_shift_kernel(ROWMAX, STATE, C: tl.constexpr, BLOCK: tl.constexpr) -> None:
        """`state = [shift, 1/shift]` from this call's amax, then clear the sampler.

        A power of two rounded up so `amax·shift/6` lands in e4m3's normal range, eight
        floors up, leaving headroom for a gradient that grows between calls; clamped so a
        vanishing one cannot ask for a shift that overflows the codes. Non-negative floats
        order as their int32 bits, so the reduction runs in that domain.
        """
        off = tl.arange(0, BLOCK)
        best = tl.zeros((BLOCK,), tl.int32)
        for c0 in range(0, C, BLOCK):
            idx = c0 + off
            best = tl.maximum(best, tl.load(ROWMAX + idx, mask=idx < C, other=0))
        bits = tl.max(best, axis=0)
        amax = tl.maximum(bits.to(tl.float32, bitcast=True), 1e-30)
        k = tl.ceil(tl.log2((8.0 * _FLOOR * _CEIL) / amax))
        k = tl.minimum(tl.maximum(k, 0.0), 24.0)
        shift = tl.exp2(k)
        tl.store(STATE, shift)
        tl.store(STATE + 1, 1.0 / shift)
        tl.store(ROWMAX + off, tl.zeros((BLOCK,), tl.int32), mask=off < C)


def _state(module: Any, key: str, c: int) -> tuple[torch.Tensor, torch.Tensor, list[bool]]:
    """`([shift, inv], row amax bits, [seeded])` for one call site, kept on the module."""
    slots = module.__dict__.setdefault("_fp4_shift", {})
    entry = slots.get(key)
    if entry is None:
        device = torch.device("cuda")
        entry = (
            torch.tensor([0.0, 0.0], dtype=torch.float32, device=device),
            torch.zeros((c,), dtype=torch.int32, device=device),
            [False],
        )
        slots[key] = entry
    return entry


def _seed(module: Any, key: str, x: torch.Tensor, transpose: bool) -> None:
    """One amax pass for the first call, so no step ever runs with an unseeded shift."""
    entry = module.__dict__.setdefault("_fp4_shift", {}).get(key)
    if entry is not None and entry[2][0]:
        return
    amax = x.float().abs().amax(dim=0 if transpose else 1).contiguous().view(torch.int32)
    state, _rowmax, seeded = _state(module, key, amax.numel())
    _step_shift_kernel[(1,)](amax, state, amax.numel(), 4096)
    seeded[0] = True


def quantise_rows(
    x: torch.Tensor, module: Any | None = None, key: str = "dx"
) -> tuple[torch.Tensor, torch.Tensor]:
    """`x [M, K]` → the A operand of `g·W`: bytes `[M, K/2]`, one scale per 16 values."""
    x = x.contiguous()
    m, k = x.shape
    if m % 16 or k % 64:
        raise ValueError(f"fp4 row pack needs M on 16 and K on 64, got {m}x{k}")
    if module is None:
        state = torch.ones((2,), dtype=torch.float32, device=x.device)
        rowmax = torch.zeros((m,), dtype=torch.int32, device=x.device)
    else:
        _seed(module, key, x, False)
        state, rowmax, _ = _state(module, key, m)
    out = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    scale = torch.empty(
        (((m + 127) // 128) * (k // 64) * 512), dtype=torch.float8_e4m3fn, device=x.device
    )
    kb4 = k // 64
    block = _pow2(k)
    _quant_rows_kernel[(m,)](
        x, out, scale, rowmax, state, k, block, kb4, _pow2(kb4), num_warps=max(4, block // 256)
    )
    return out.view(torch.float4_e2m1fn_x2), scale


def quantise_transposed(
    x: torch.Tensor, module: Any | None = None, key: str = "dw"
) -> tuple[torch.Tensor, torch.Tensor]:
    """`x [M, C]` → the pack of `xᵀ`: bytes `[C, M/2]`, scales per row of `xᵀ`."""
    x = x.contiguous()
    m, c = x.shape
    if m % 64 or c % 64:
        raise ValueError(f"fp4 transposed pack needs M and C on 64, got {m}x{c}")
    if module is None:
        state = torch.ones((2,), dtype=torch.float32, device=x.device)
        rowmax = torch.zeros((c,), dtype=torch.int32, device=x.device)
    else:
        _seed(module, key, x, True)
        state, rowmax, _ = _state(module, key, c)
    out = torch.empty((c, m // 2), dtype=torch.uint8, device=x.device)
    scale = torch.empty(
        (((c + 127) // 128) * (m // 64) * 512), dtype=torch.float8_e4m3fn, device=x.device
    )
    _pack_t_kernel[(m // 64, (c + 63) // 64)](
        x, out, scale, rowmax, state, m, c, 64, m // 64, num_warps=4
    )
    _step_shift_kernel[(1,)](rowmax, state, c, 4096)
    return out.view(torch.float4_e2m1fn_x2), scale


def step(module: Any | None, key: str) -> None:
    """Fold this call's amax into the shift for the next one; after the unscale, never before.

    Order matters because `state` is what both the quantiser and `unscale` read: updating
    it inside the quantiser would hand the unscale a different factor than the GEMM used.
    """
    if module is None:
        return
    state, rowmax, seeded = _state(module, key, 1)
    if seeded[0]:
        _step_shift_kernel[(1,)](rowmax, state, rowmax.numel(), 4096)


def unscale(t: torch.Tensor, module: Any | None, key: str) -> torch.Tensor:
    """Multiply a product back by `1/shift`, in place, in one kernel."""
    if module is not None:
        t.mul_(_state(module, key, 1)[0][1])
    return t


def weight_pack(t: torch.Tensor) -> torch.Tensor:
    """A `(N, K)` ternary int8 code → `[K, N/2]` fp4 bytes packed down N, exact."""
    nib = torch.zeros_like(t, dtype=torch.uint8)
    nib[t > 0] = 2
    nib[t < 0] = 2 | 8
    packed = (nib[0::2] | (nib[1::2] << 4)).t().contiguous()
    return packed.view(torch.float4_e2m1fn_x2)


def _pow2(k: int) -> int:
    return 1 << max(0, (k - 1).bit_length())
