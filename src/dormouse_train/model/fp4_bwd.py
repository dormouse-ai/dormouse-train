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

# Triton's decorator and kernels are untyped by construction: py.typed stops at the
# launch, and every kernel argument is a pointer or a constexpr.
# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"

from __future__ import annotations

from typing import Any, cast

import torch

__all__ = [
    "clear_tpacks",
    "dw_armed",
    "norm_quantise",
    "quantise_pair",
    "quantise_rows",
    "quantise_transposed",
    "residual_norm_quantise",
    "step",
    "take_tpack",
    "unscale",
    "weight_pack",
]

#: The e4m3 floor and the e2m1 ceiling: a shifted row's `amax/6` must land between them.
FLOOR = 0.001953125
CEIL = 6.0


if True:  # the kernels are decorated at import; Triton is a hard dependency here
    import triton
    import triton.language as tl

    _FLOOR = tl.constexpr(FLOOR)
    _CEIL = tl.constexpr(CEIL)

    @triton.jit
    def _ceiling(step):
        """Clamp a per-row step to the e4m3 maximum.

        e4m3 tops out at 448: a row whose amax exceeds about 2688 asks for a step beyond
        it, the cast saturates and every nibble clamps to code 7, which is a silent
        under-scale. Every kernel that stores a scale must use this, not only the one that
        happened to be fixed first.
        """
        return tl.minimum(step, 448.0)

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
        s8 = _ceiling(step).to(tl.float8e4nv)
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
        tl.atomic_max(ROWMAX + cols, (tl.max(g4, axis=0) / s).to(tl.int32, bitcast=True), mask=keep)
        step = tl.maximum(g4 * (1.0 / _CEIL), 1e-8)
        s8 = _ceiling(step).to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32), _FLOOR)
        v = (
            tl.join(lo, hi)
            / tl.reshape(tl.broadcast_to(sf[:, None, :], (4, 8, BC)), (32, BC))[:, :, None]
        )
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
    def _codes(v, sf):
        """`v/sf` on the e2m1 grid: magnitude index in the low nibble, sign in bit 3."""
        q = v / sf
        a = tl.abs(q)
        idx = (
            (a >= 0.25).to(tl.int32)
            + (a >= 0.75).to(tl.int32)
            + (a >= 1.25).to(tl.int32)
            + (a >= 1.75).to(tl.int32)
            + (a >= 2.5).to(tl.int32)
            + (a >= 3.5).to(tl.int32)
            + (a >= 5.0).to(tl.int32)
        )
        return idx.to(tl.uint8) | ((q < 0).to(tl.uint8) << 3)

    @triton.jit
    def _quant_pair_kernel(
        X,
        OUT,
        SC,
        TOUT,
        TSC,
        K: tl.constexpr,
        BLOCK: tl.constexpr,
        KB4: tl.constexpr,
        KB4P: tl.constexpr,
        MB4: tl.constexpr,
    ) -> None:
        """One 16-row group: both operand packings from one read of the activation.

        The forward GEMM reads `x` packed down K (two values per byte, one scale per 16
        columns of a row). The backward's `gᵀ·x` reads the same `x` packed down M (two
        rows per byte, one scale per 16 rows of a column). Both are maxes, so the tiling
        does not change a single nibble: the row scale is `max` over the row and the
        column scale is `max` over the 16-row group, and this tile owns both extents.
        That is why the backward no longer needs a pass of its own: the bytes it reads
        are written here, from the values the forward already had in registers.
        """
        m0 = tl.program_id(0) * 16
        rows = m0 + tl.arange(0, 16)
        #: One program per 1024-column chunk: a 16-row tile over a wider row stops
        #: fitting in registers (the old K ceiling), so K>1024 pays a second program
        #: axis instead of a second pass in the backward. BLOCK is the chunk width.
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        keep = cols < K
        x = tl.load(X + rows[:, None] * K + cols[None, :], mask=keep[None, :], other=0.0)
        xf = x.to(tl.float32)
        absx = tl.abs(xf)
        #: The row operand: one e4m3 scale per row, nibble pairs down the row.
        amax = tl.max(absx, 1)
        step = tl.maximum(amax * (1.0 / _CEIL), 1e-8)
        s8 = _ceiling(step).to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32), _FLOOR)
        code = _codes(xf, sf[:, None])
        lo, hi = tl.split(tl.reshape(code, (16, BLOCK // 2, 2)))
        pair_idx = tl.program_id(1) * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
        tl.store(
            OUT + rows[:, None] * (K // 2) + pair_idx[None, :],
            lo | (hi << 4),
            mask=pair_idx[None, :] < K // 2,
        )
        base = (rows // 128) * (KB4 * 512) + (rows % 32) * 16 + ((rows % 128) // 32) * 4
        #: This chunk's 64-column scale groups, at their global indices. The row
        #: scale is per chunk above K=1024 (each chunk's own amax); below it there is
        #: one chunk, so the scale is the row's, byte for byte as before.
        kg = tl.arange(0, KB4P)
        lane = tl.arange(0, 4)
        kbc = tl.minimum(KB4P, KB4 - tl.program_id(1) * KB4P)
        tl.store(
            SC
            + base[:, None, None]
            + (tl.program_id(1) * KB4P + kg)[None, :, None] * 512
            + lane[None, None, :],
            sf[:, None, None] + tl.zeros((16, KB4P, 4), tl.float32),
            mask=kg[None, :, None] < kbc,
        )
        #: The dw operand: one e4m3 scale per 16-row group of a column, pairs down M.
        g16 = tl.max(absx, 0)
        tstep = tl.maximum(g16 * (1.0 / _CEIL), 1e-8)
        ts8 = _ceiling(tstep).to(tl.float8e4nv)
        tsf = tl.maximum(ts8.to(tl.float32), _FLOOR)
        tcode = _codes(xf, tsf[None, :])
        even, odd = tl.split(tl.permute(tl.reshape(tcode, (8, 2, BLOCK)), (0, 2, 1)))
        tl.store(
            TOUT + cols[:, None] * (MB4 * 32) + (m0 // 2 + tl.arange(0, 8))[None, :],
            tl.trans(even | (odd << 4)),
            mask=keep[:, None],
        )
        tbase = (cols // 128) * (MB4 * 512) + (cols % 32) * 16 + ((cols % 128) // 32) * 4
        tl.store(
            TSC + tbase + (m0 // 64) * 512 + (m0 % 64) // 16,
            tsf,
            mask=keep,
        )

    @triton.jit
    def _norm_quant_kernel(
        X,
        D,
        GAIN,
        RES,
        NORMED,
        OUT,
        SC,
        TOUT,
        TSC,
        EPS,
        K: tl.constexpr,
        BLOCK: tl.constexpr,
        KB4: tl.constexpr,
        KB4P: tl.constexpr,
        MB4: tl.constexpr,
        ADD: tl.constexpr,
    ) -> None:
        """RMSNorm epilogue fused with both fp4 packings: one 16-row tile, K in one chunk.

        Loads the raw (optionally residual-added) row once, normalises it in fp32
        registers, rounds the result to bf16 exactly as the materialised normed tensor
        would, and quantises from those rounded values — so every nibble matches the
        unfused norm -> cast -> `quantise_pair` chain whenever the bf16 normed values
        match. The bf16 normed tensor is still written (backwards read it); what this
        removes is the separate norm write, the fp32/bf16 cast pass, and the requantise
        read of the normed row.
        """
        m0 = tl.program_id(0) * 16
        rows = m0 + tl.arange(0, 16)
        cols = tl.arange(0, BLOCK)
        keep = cols < K
        mask = keep[None, :]
        xf = tl.load(X + rows[:, None] * K + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        if ADD:
            df = tl.load(D + rows[:, None] * K + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            xf = xf + df
            tl.store(RES + rows[:, None] * K + cols[None, :], xf, mask=mask)
        ms = tl.sum(xf * xf, 1) / K
        r = tl.rsqrt(ms + EPS)
        gain = tl.load(GAIN + cols, mask=keep, other=0.0).to(tl.float32)
        nb = xf * r[:, None] * gain[None, :]
        qv = nb.to(tl.bfloat16).to(tl.float32)
        tl.store(NORMED + rows[:, None] * K + cols[None, :], qv, mask=mask)
        absx = tl.abs(qv)
        amax = tl.max(absx, 1)
        step = tl.maximum(amax * (1.0 / _CEIL), 1e-8)
        s8 = _ceiling(step).to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32), _FLOOR)
        code = _codes(qv, sf[:, None])
        lo, hi = tl.split(tl.reshape(code, (16, BLOCK // 2, 2)))
        pair_idx = tl.arange(0, BLOCK // 2)
        tl.store(
            OUT + rows[:, None] * (K // 2) + pair_idx[None, :],
            lo | (hi << 4),
            mask=pair_idx[None, :] < K // 2,
        )
        base = (rows // 128) * (KB4 * 512) + (rows % 32) * 16 + ((rows % 128) // 32) * 4
        kg = tl.arange(0, KB4P)
        lane = tl.arange(0, 4)
        tl.store(
            SC + base[:, None, None] + kg[None, :, None] * 512 + lane[None, None, :],
            sf[:, None, None] + tl.zeros((16, KB4P, 4), tl.float32),
            mask=kg[None, :, None] < KB4,
        )
        g16 = tl.max(absx, 0)
        tstep = tl.maximum(g16 * (1.0 / _CEIL), 1e-8)
        ts8 = _ceiling(tstep).to(tl.float8e4nv)
        tsf = tl.maximum(ts8.to(tl.float32), _FLOOR)
        tcode = _codes(qv, tsf[None, :])
        even, odd = tl.split(tl.permute(tl.reshape(tcode, (8, 2, BLOCK)), (0, 2, 1)))
        tl.store(
            TOUT + cols[:, None] * (MB4 * 32) + (m0 // 2 + tl.arange(0, 8))[None, :],
            tl.trans(even | (odd << 4)),
            mask=keep[:, None],
        )
        tbase = (cols // 128) * (MB4 * 512) + (cols % 32) * 16 + ((cols % 128) // 32) * 4
        tl.store(
            TSC + tbase + (m0 // 64) * 512 + (m0 % 64) // 16,
            tsf,
            mask=keep,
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


def _state(
    module: Any, key: str, c: int, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor, list[bool]]:
    """`([shift, inv], row amax bits, [seeded])` for one call site, kept on the module."""
    slots: dict[str, tuple[torch.Tensor, torch.Tensor, list[bool]]] = module.__dict__.setdefault(
        "_fp4_shift", {}
    )
    entry = slots.get(key)
    if entry is None:
        device = torch.device("cuda") if device is None else device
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
    state, _rowmax, seeded = _state(module, key, amax.numel(), amax.device)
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
        state, rowmax, _ = _state(module, key, m, x.device)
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
        state, rowmax, _ = _state(module, key, c, x.device)
    out = torch.empty((c, m // 2), dtype=torch.uint8, device=x.device)
    scale = torch.empty(
        (((c + 127) // 128) * (m // 64) * 512), dtype=torch.float8_e4m3fn, device=x.device
    )
    _pack_t_kernel[(m // 64, (c + 63) // 64)](
        x, out, scale, rowmax, state, m, c, 64, m // 64, num_warps=4
    )
    #: The fold belongs to `step`, after the caller's `unscale`: this call's codes were
    #: divided by the shift already in `state`, so replacing it here would hand the
    #: unscale a different factor. The row maxima this pass wrote stay for that fold.
    return out.view(torch.float4_e2m1fn_x2), scale


def quantise_pair(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """`x [M, K]` → both fp4 packings of it, from one read, or `None`.

    The forward GEMM reads the `[M, K/2]` row pack; the backward's `gᵀ·x` reads the
    `[K, M/2]` column pack. Both scales are maxes over a 16-wide group, so one 16-row
    tile owns every extent either pack needs and the two nibble streams come out with
    no second pass over the activation. `None` outside the shapes where that tile is
    both correct and fast: K above 1024 stops fitting in registers, the dw GEMM needs
    K on 128, and the tile needs M on 16.
    """
    m, k = x.shape
    if m % 64 or k % 128:
        return None
    out = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    scale = torch.empty(
        ((m + 127) // 128) * (k // 64) * 512, dtype=torch.float8_e4m3fn, device=x.device
    )
    tout = torch.empty((k, m // 2), dtype=torch.uint8, device=x.device)
    tscale = torch.empty(
        ((k + 127) // 128) * (m // 64) * 512, dtype=torch.float8_e4m3fn, device=x.device
    )
    kb4 = k // 64
    #: Eight warps: the tile is sixteen rows of one 1024-column chunk, and every scale
    #: here is a `max`, so the launch shape cannot change a nibble. Four warps measured
    #: 79 us a site against eight warps' 47 at 8192x768. A row wider than the chunk
    #: takes one program per chunk on the second grid axis; the dw pack and its
    #: scales are per column, so chunking cannot change a dw nibble, and the row
    #: pack keeps one scale per chunk in the slots the GEMM already reads per group.
    _quant_pair_kernel[(m // 16, (k + 1023) // 1024)](
        x, out, scale, tout, tscale, k, 1024, kb4, 16, m // 64, num_warps=8
    )
    return (
        out.view(torch.float4_e2m1fn_x2),
        scale,
        tout.view(torch.float4_e2m1fn_x2),
        tscale,
    )


def norm_quantise_pair(
    inp: torch.Tensor,
    gain: torch.Tensor,
    eps: float,
    delta: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None
]:
    """`rmsnorm(inp [+ delta])` written once as bf16, its fp4 packs written alongside.

    `inp`/`delta` are `[M, K]` contiguous CUDA tensors, `M % 64 == 0`, `K % 128 == 0`,
    `K <= 1024` (one chunk: the row mean must see the whole row). Returns
    `(normed_bf16, row_codes, row_scales, dw_codes, dw_scales, residual | None)` with
    the pair views `quantise_pair` returns; `residual` is `inp + delta` at `inp`'s
    dtype when `delta` is given. The backward reads `normed_bf16` exactly as it read
    the materialised norm output before this fusion existed.
    """
    m, k = inp.shape
    out = torch.empty((m, k // 2), dtype=torch.uint8, device=inp.device)
    scale = torch.empty(
        ((m + 127) // 128) * (k // 64) * 512, dtype=torch.float8_e4m3fn, device=inp.device
    )
    tout = torch.empty((k, m // 2), dtype=torch.uint8, device=inp.device)
    tscale = torch.empty(
        ((k + 127) // 128) * (m // 64) * 512, dtype=torch.float8_e4m3fn, device=inp.device
    )
    normed = torch.empty((m, k), dtype=torch.bfloat16, device=inp.device)
    residual = torch.empty_like(inp) if delta is not None else None
    _norm_quant_kernel[(m // 16,)](
        inp,
        inp if delta is None else delta,
        gain,
        inp if residual is None else residual,
        normed,
        out,
        scale,
        tout,
        tscale,
        float(eps),
        k,
        1024,
        k // 64,
        16,
        m // 64,
        delta is not None,
        num_warps=8,
    )
    return (
        normed,
        out.view(torch.float4_e2m1fn_x2),
        scale,
        tout.view(torch.float4_e2m1fn_x2),
        tscale,
        residual,
    )


def _rmsnorm_bwd(
    grad_normed: torch.Tensor, inp: torch.Tensor, gain: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(grad_inp, grad_gain)` for `rmsnorm(inp) * gain` (input may be the residual sum)."""
    xf = inp.float()
    r = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    xhat = xf * r
    gf = grad_normed.float()
    grad_gain = (gf.reshape(-1, gf.shape[-1]) * xhat.reshape(-1, xf.shape[-1])).sum(0)
    gxhat = gf * gain.float()
    grad_inp = r * (gxhat - xhat * (gxhat * xhat).mean(-1, keepdim=True))
    return grad_inp, grad_gain.to(gain.dtype)


def _rmsnorm_torch(inp: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    """`rmsnorm(inp) * gain` in fp32, rounded to bf16: the CPU twin of the kernel above."""
    xf = inp.float()
    normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * gain.float()
    return normed.to(torch.bfloat16)


def _register_pair(normed: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> None:
    """Publish a fused producer's packs where `_quantised`/`take_tpack` look for them."""
    from . import lowbit_mm

    lowbit_mm.register_fused_pack(normed, codes, scales)


class _NormQuantise(torch.autograd.Function):
    """`rmsnorm(inp) * gain` -> bf16, with the fp4 packs of the result registered.

    Backward is the RMSNorm jacobian in torch ops (the forward kernel is the win;
    the backward reads the saved raw input and recomputes the row statistics).
    """

    @staticmethod
    def forward(
        ctx: Any, inp: torch.Tensor, gain: torch.Tensor, eps: float, counters: Any
    ) -> torch.Tensor:
        ctx.eps = eps
        ctx.counters = counters
        ctx.save_for_backward(inp, gain)
        if counters is not None:
            counters.count("fused_norm_fwd", inp.numel() // inp.shape[-1])
        if not inp.is_cuda:
            return _rmsnorm_torch(inp, gain, eps)
        flat = inp.reshape(-1, inp.shape[-1])
        normed2, codes, scales, tcodes, tscales, _res = norm_quantise_pair(flat, gain, eps)
        normed = normed2.view(inp.shape)
        _register_pair(normed, codes, scales)
        if dw_armed():
            put_tpack(normed, tcodes, tscales)
        return normed

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        inp, gain = ctx.saved_tensors
        if ctx.counters is not None:
            ctx.counters.count("fused_norm_bwd", inp.numel() // inp.shape[-1])
        grad_inp, grad_gain = _rmsnorm_bwd(grad_out, inp, gain, ctx.eps)
        return grad_inp.to(inp.dtype), grad_gain, None, None


class _ResidualNormQuantise(torch.autograd.Function):
    """`(x + delta, rmsnorm(x + delta) * gain)` -> bf16, packs registered as above."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        delta: torch.Tensor,
        gain: torch.Tensor,
        eps: float,
        counters: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.eps = eps
        ctx.counters = counters
        ctx.save_for_backward(x, delta, gain)
        if counters is not None:
            counters.count("fused_norm_fwd", x.numel() // x.shape[-1])
        if not x.is_cuda:
            residual = x + delta.to(x.dtype)
            return residual, _rmsnorm_torch(residual, gain, eps)
        k = x.shape[-1]
        normed2, codes, scales, tcodes, tscales, residual2 = norm_quantise_pair(
            x.reshape(-1, k), gain, eps, delta.reshape(-1, k)
        )
        assert residual2 is not None
        residual = residual2.view(x.shape)
        normed = normed2.view(x.shape)
        _register_pair(normed, codes, scales)
        if dw_armed():
            put_tpack(normed, tcodes, tscales)
        return residual, normed

    @staticmethod
    def backward(ctx: Any, grad_res: torch.Tensor, grad_normed: torch.Tensor) -> tuple[Any, ...]:
        x, delta, gain = ctx.saved_tensors
        if ctx.counters is not None:
            ctx.counters.count("fused_norm_bwd", x.numel() // x.shape[-1])
        res = x.float() + delta.float()
        grad_res_f32, grad_gain = _rmsnorm_bwd(grad_normed, res, gain, ctx.eps)
        total = grad_res.float() + grad_res_f32
        return total.to(x.dtype), total.to(delta.dtype), grad_gain, None, None


def norm_quantise(
    inp: torch.Tensor, gain: torch.Tensor, eps: float, counters: Any = None
) -> torch.Tensor:
    """`rmsnorm(inp) * gain` as bf16 with its fp4 packs registered for `_quantised`."""
    return cast(torch.Tensor, _NormQuantise.apply(inp, gain, float(eps), counters))


def residual_norm_quantise(
    x: torch.Tensor, delta: torch.Tensor, gain: torch.Tensor, eps: float, counters: Any = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(x + delta, rmsnorm(x + delta) * gain)` as bf16, packs registered."""
    return cast(
        "tuple[torch.Tensor, torch.Tensor]",
        _ResidualNormQuantise.apply(x, delta, gain, float(eps), counters),
    )


#: The dw pack the pass that read the activation already wrote. Keyed on the
#: activation's address and element count, not on its Python object: autograd hands the
#: backward an alias of the saved tensor, so an identity check would miss the tensor
#: the pack belongs to. Within a step the allocator cannot hand a live tensor's address
#: to another one, and `prepare()` clears the map at the top of every step, so a key
#: cannot survive the activation it describes.
_TPACKS: dict[tuple[int, int], tuple[int, torch.Tensor, torch.Tensor]] = {}


def _tkey(x: torch.Tensor) -> tuple[int, int]:
    """Address and element count, which a view of the same buffer answers too."""
    return (x.data_ptr(), x.numel())


def put_tpack(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> None:
    """Publish the pack of `x`, so the backward that reads it does not repack."""
    _TPACKS[_tkey(x)] = (x._version, codes, scales)


def take_tpack(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The already-written pack of `x`, or `None` when no pass wrote one."""
    entry = _TPACKS.get(_tkey(x))
    if entry is None or entry[0] != x._version:
        return None
    return entry[1], entry[2]


def clear_tpacks() -> None:
    """Forget every producer pack: the step that produced them is over."""
    _TPACKS.clear()


def dw_armed() -> bool:
    """Whether a projection's backward will look for a producer's dw pack."""
    from . import lowbit_mm

    return lowbit_mm.mode() == "fp4" and lowbit_mm.backward_mode() in ("dw", "both")


def step(module: Any | None, key: str, device: torch.device | None = None) -> None:
    """Fold this call's amax into the shift for the next one; after the unscale, never before.

    Order matters because `state` is what both the quantiser and `unscale` read: updating
    it inside the quantiser would hand the unscale a different factor than the GEMM used.
    """
    if module is None:
        return
    state, rowmax, seeded = _state(module, key, 1, device)
    if seeded[0]:
        _step_shift_kernel[(1,)](rowmax, state, rowmax.numel(), 4096)


def unscale(t: torch.Tensor, module: Any | None, key: str) -> torch.Tensor:
    """Multiply a product back by `1/shift`, in place, in one kernel."""
    if module is not None:
        t.mul_(_state(module, key, 1, t.device)[0][1])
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
