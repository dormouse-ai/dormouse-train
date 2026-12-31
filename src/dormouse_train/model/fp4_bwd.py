"""Backward dx/dw in nvfp4, with the pow2 shift a gradient operand needs.

Gradients sit below the e4m3 floor (~2^-17 vs floor 2^-9), so each operand is scaled by
an exact power of two (the previous call's amax, device-resident on the module, no host
read) and unscaled after the GEMM; `step` folds the new shift AFTER `unscale` reads the
old one. Stored scales are the ceilinged (<=448), floored (>=2^-9) values the codes were
divided by. Operand packing is along the contraction dim; B is column-major via `.t()`.
`quantise_pair` writes both packings from one read; K>1024 chunks at 256 columns (row
scale per chunk above the ceiling, byte-identical below it).
"""

# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"

from __future__ import annotations

import weakref
from typing import Any

import torch

from .lowbit_mm import _pow2

__all__ = [
    "clear_shifts",
    "clear_tpacks",
    "dot_bf16",
    "dot_bf16_rows",
    "dot_bf16_rows_t",
    "dot_fp32_bf16",
    "dw_armed",
    "quantise_pair",
    "quantise_rows",
    "quantise_transposed",
    "step",
    "take_tpack",
    "unscale",
    "weight_pack",
]

FLOOR = 0.001953125
CEIL = 6.0
_TPACKS: dict[tuple[int, int], tuple[object, int, Any, torch.Tensor, torch.Tensor]] = {}


if True:  # kernels decorated at import; Triton is a hard dependency here
    import triton
    import triton.language as tl

    _FLOOR = tl.constexpr(FLOOR)
    _CEIL = tl.constexpr(CEIL)

    @triton.jit
    def _ceiling(step):
        """Clamp a per-row step to the e4m3 maximum (448) before the cast."""
        return tl.minimum(step, 448.0)

    @triton.jit
    def _codes(v, sf):
        """v/sf on the e2m1 grid: magnitude index low nibble, sign bit 3."""
        q = v / sf
        a = tl.abs(q)
        idx = (
            (a > 0.25).to(tl.int32)
            + (a > 0.75).to(tl.int32)
            + (a > 1.25).to(tl.int32)
            + (a > 1.75).to(tl.int32)
            + (a > 2.5).to(tl.int32)
            + (a > 3.5).to(tl.int32)
            + (a > 5.0).to(tl.int32)
        )
        return idx.to(tl.uint8) | ((q < 0).to(tl.uint8) << 3)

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
        """x[M,K] -> A pack [M,K/2] bytes, one e4m3 scale per 16 values (shifted)."""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        keep = cols < K
        s = tl.load(SHIFT)
        x = tl.load(X + row * K + cols, mask=keep, other=0.0).to(tl.float32) * s
        xb = tl.reshape(x, (BLOCK // 16, 16))
        amax = tl.max(tl.abs(xb), 1)
        step = tl.maximum(amax * (1.0 / _CEIL), 1e-8)
        s8 = _ceiling(step).to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32), _FLOOR)
        code = _codes(xb, sf[:, None])
        code = tl.reshape(code, (BLOCK,))
        pair = tl.reshape(code, (BLOCK // 2, 2))
        lo, hi = tl.split(pair)
        half = K // 2
        tl.store(
            OUT + row * half + tl.arange(0, BLOCK // 2),
            lo | (hi << 4),
            mask=tl.arange(0, BLOCK // 2) < half,
        )
        tl.store(ROWMAX + row, (tl.max(amax, 0) / s).to(tl.int32, bitcast=True))
        base = (row // 128) * (KB4 * 512) + (row % 32) * 16 + ((row % 128) // 32) * 4
        kg = tl.arange(0, KB4P)
        lane = tl.arange(0, 4)
        tl.store(
            SC + base + kg[:, None] * 512 + lane[None, :],
            tl.reshape(sf, (KB4P, 4)),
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
        """x[M,C] -> x^T pack [C,M/2] bytes, pairs down M, scales per 16 rows."""
        m0 = tl.program_id(0) * 64
        cols = tl.program_id(1) * BC + tl.arange(0, BC)
        keep = cols < C
        j = tl.arange(0, 32)
        rows = m0 + 2 * j
        s = tl.load(SHIFT)
        lo = (
            tl.load(
                X + rows[:, None] * C + cols[None, :],
                mask=(rows < M)[:, None] & keep[None, :],
                other=0.0,
            ).to(tl.float32)
            * s
        )
        hi = (
            tl.load(
                X + (rows + 1)[:, None] * C + cols[None, :],
                mask=(rows + 1 < M)[:, None] & keep[None, :],
                other=0.0,
            ).to(tl.float32)
            * s
        )
        g4 = tl.max(tl.abs(tl.reshape(lo, (4, 8, BC))), axis=1)
        g4 = tl.maximum(g4, tl.max(tl.abs(tl.reshape(hi, (4, 8, BC))), axis=1))
        tl.atomic_max(ROWMAX + cols, (tl.max(g4, axis=0) / s).to(tl.int32, bitcast=True), mask=keep)
        step = tl.maximum(g4 * (1.0 / _CEIL), 1e-8)
        s8 = _ceiling(step).to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32), _FLOOR)
        sf32 = tl.reshape(tl.broadcast_to(sf[:, None, :], (4, 8, BC)), (32, BC))[:, :, None]
        code = _codes(tl.join(lo, hi), sf32)
        cl, ch = tl.split(code)
        tl.store(
            OUT + cols[:, None] * (MB4 * 32) + (m0 // 2 + j)[None, :],
            tl.trans(cl | (ch << 4)),
            mask=keep[:, None] & (m0 // 2 + j < M // 2)[None, :],
        )
        base = (cols // 128) * (MB4 * 512) + (cols % 32) * 16 + ((cols % 128) // 32) * 4
        tl.store(
            SC + base[None, :] + (m0 // 64) * 512 + tl.arange(0, 4)[:, None], sf, mask=keep[None, :]
        )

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
        """16-row tile, one BLOCK-col chunk: row pack (down K) + dw pack (down M), one read."""
        m0 = tl.program_id(0) * 16
        rows = m0 + tl.arange(0, 16)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        keep = cols < K
        x = tl.load(X + rows[:, None] * K + cols[None, :], mask=keep[None, :], other=0.0)
        xf = x.to(tl.float32)
        absx = tl.abs(xf)
        xb = tl.reshape(xf, (16, BLOCK // 16, 16))
        amax = tl.max(tl.abs(xb), 2)
        step = tl.maximum(amax * (1.0 / _CEIL), 1e-8)
        s8 = _ceiling(step).to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32), _FLOOR)
        code = _codes(xb, sf[:, :, None])
        code = tl.reshape(code, (16, BLOCK))
        lo, hi = tl.split(tl.reshape(code, (16, BLOCK // 2, 2)))
        pair_idx = tl.program_id(1) * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
        tl.store(
            OUT + rows[:, None] * (K // 2) + pair_idx[None, :],
            lo | (hi << 4),
            mask=pair_idx[None, :] < K // 2,
        )
        base = (rows // 128) * (KB4 * 512) + (rows % 32) * 16 + ((rows % 128) // 32) * 4
        kg = tl.arange(0, KB4P)
        lane = tl.arange(0, 4)
        kbc = tl.minimum(KB4P, KB4 - tl.program_id(1) * KB4P)
        tl.store(
            SC
            + base[:, None, None]
            + (tl.program_id(1) * KB4P + kg)[None, :, None] * 512
            + lane[None, None, :],
            tl.reshape(sf, (16, KB4P, 4)),
            mask=kg[None, :, None] < kbc,
        )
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
        tl.store(TSC + tbase + (m0 // 64) * 512 + (m0 % 64) // 16, tsf, mask=keep)

    @triton.jit
    def _step_shift_kernel(ROWMAX, STATE, C: tl.constexpr, BLOCK: tl.constexpr) -> None:
        """state=[shift,1/shift] from this call's amax (pow2); clear sampler."""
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
        zeros = tl.zeros((BLOCK,), tl.int32)
        for c0 in range(0, C, BLOCK):
            idx = c0 + off
            tl.store(ROWMAX + idx, zeros, mask=idx < C)

    @triton.jit
    def _amax_row_kernel(X, OUT, C: tl.constexpr, BLOCK: tl.constexpr) -> None:
        """Per-row abs max of bf16/fp32 X[M,C] as int32 float bits; no fp32 copy."""
        row = tl.program_id(0)
        best = tl.zeros((BLOCK,), tl.float32)
        for c0 in range(0, C, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            v = tl.load(X + row * C + cols, mask=cols < C, other=0.0).to(tl.float32)
            best = tl.maximum(best, tl.abs(v))
        tl.store(OUT + row, tl.max(best, axis=0).to(tl.int32, bitcast=True))

    @triton.jit
    def _amax_col_kernel(
        X,
        OUT,
        M: tl.constexpr,
        C: tl.constexpr,
        BC: tl.constexpr,
        BR: tl.constexpr,
        SPLITS: tl.constexpr,
    ) -> None:
        """Per-column abs max (over M rows) via split tiles + atomic_max on bits."""
        cols = tl.program_id(0) * BC + tl.arange(0, BC)
        cmask = cols < C
        rows_per = (M + SPLITS - 1) // SPLITS
        r_start = tl.program_id(1) * rows_per
        steps = (rows_per + BR - 1) // BR
        offs = tl.arange(0, BR)
        best = tl.zeros((BC,), tl.float32)
        for s in range(0, steps):
            rows = r_start + s * BR + offs
            mask = (rows[:, None] < M) & cmask[None, :]
            v = tl.load(X + rows[:, None] * C + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            best = tl.maximum(best, tl.max(tl.abs(v), axis=0))
        tl.atomic_max(OUT + cols, best.to(tl.int32, bitcast=True), mask=cmask)

    @triton.jit
    def _dot_row_kernel(X, Y, OUT, N: tl.constexpr, BLOCK: tl.constexpr) -> None:
        """Row dot of two bf16 tensors accumulated in fp32 (exact bf16 products)."""
        row = tl.program_id(0)
        base = row * N
        acc = tl.zeros((BLOCK,), tl.float32)
        for c0 in range(0, N, BLOCK):
            offs = c0 + tl.arange(0, BLOCK)
            mask = offs < N
            x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
            y = tl.load(Y + base + offs, mask=mask, other=0.0).to(tl.float32)
            acc += x * y
        tl.store(OUT + row, tl.sum(acc))

    @triton.jit
    def _dot_expert_kernel(X, Y, OUT, N: tl.constexpr, BLOCK: tl.constexpr) -> None:
        """Row-wise dot of two [E, N] bf16 tensors -> [E] fp32 (exact bf16 products)."""
        row = tl.program_id(0)
        base = row * N
        acc = tl.zeros((BLOCK,), tl.float32)
        for c0 in range(0, N, BLOCK):
            offs = c0 + tl.arange(0, BLOCK)
            mask = offs < N
            x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
            y = tl.load(Y + base + offs, mask=mask, other=0.0).to(tl.float32)
            acc += x * y
        tl.store(OUT + row, tl.sum(acc))

    @triton.jit
    def _dot_expert_t_kernel(
        X,
        YT,
        OUT,
        M: tl.constexpr,
        N: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ) -> None:
        """Per-row dot of X [rows, M, N] with YT [rows, N, M], both row-major."""
        row = tl.program_id(0)
        xb = row * M * N
        yb = row * N * M
        acc = tl.zeros((BM, BN), tl.float32)
        for m0 in range(0, M, BM):
            mo = m0 + tl.arange(0, BM)
            mmask = mo < M
            for n0 in range(0, N, BN):
                no = n0 + tl.arange(0, BN)
                nmask = no < N
                mask = mmask[:, None] & nmask[None, :]
                x = tl.load(X + xb + mo[:, None] * N + no[None, :], mask=mask, other=0.0).to(
                    tl.float32
                )
                yt = tl.load(
                    YT + yb + no[:, None] * M + mo[None, :],
                    mask=nmask[:, None] & mmask[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += x * tl.trans(yt)
        tl.store(OUT + row, tl.sum(acc))

    @triton.jit
    def _reduce_sum_kernel(IN, OUT, N: tl.constexpr, BLOCK: tl.constexpr) -> None:
        """Deterministic single-program sum of N fp32 partials into OUT[0]."""
        off = tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK,), tl.float32)
        for c0 in range(0, N, BLOCK):
            idx = c0 + off
            acc += tl.load(IN + idx, mask=idx < N, other=0.0)
        tl.store(OUT, tl.sum(acc))


def _state(
    module: Any, key: str, c: int, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor, list[bool]]:
    """([shift,inv], row-amax bits, [seeded]) per call site, kept on the module."""
    slots: dict[str, tuple[torch.Tensor, torch.Tensor, list[bool]]] = module.__dict__.setdefault(
        "_fp4_shift", {}
    )
    entry = slots.get(key)
    if entry is None:
        device = torch.device("cuda") if device is None else device
        entry = (
            torch.zeros((2,), dtype=torch.float32, device=device),
            torch.zeros((c,), dtype=torch.int32, device=device),
            [False],
        )
        slots[key] = entry
    return entry


def _seed(module: Any, key: str, x: torch.Tensor, transpose: bool) -> None:
    entry = module.__dict__.setdefault("_fp4_shift", {}).get(key)
    if entry is not None and entry[2][0]:
        return
    rows, cols = x.shape
    n = cols if transpose else rows
    state, rowmax, seeded = _state(module, key, n, x.device)
    if x.is_cuda:
        if transpose:
            bc, splits = 128, 8
            _amax_col_kernel[((cols + bc - 1) // bc, splits)](
                x, rowmax, rows, cols, bc, 16, splits, num_warps=4
            )
        else:
            block = min(_pow2(cols), 1024)
            _amax_row_kernel[(rows,)](x, rowmax, cols, block, num_warps=4)
    else:
        bits = x.float().abs().amax(dim=0 if transpose else 1).contiguous().view(torch.int32)
        rowmax.copy_(bits)
    _step_shift_kernel[(1,)](rowmax, state, n, 4096)
    seeded[0] = True


def quantise_rows(
    x: torch.Tensor, module: Any | None = None, key: str = "dx"
) -> tuple[torch.Tensor, torch.Tensor]:
    """x[M,K] -> A operand of g.W: bytes [M,K/2], one scale per 16 values."""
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
    """x[M,C] -> pack of x^T: bytes [C,M/2]. Does NOT fold the shift (step() does, post-unscale)."""
    x = x.contiguous()
    m, c = x.shape
    if m % 16 or c % 64:
        raise ValueError(f"fp4 transposed pack needs M on 16 and C on 64, got {m}x{c}")
    if module is None:
        state = torch.ones((2,), dtype=torch.float32, device=x.device)
        rowmax = torch.zeros((c,), dtype=torch.int32, device=x.device)
    else:
        _seed(module, key, x, True)
        state, rowmax, _ = _state(module, key, c, x.device)
    mb4 = (m + 63) // 64
    out = (
        torch.zeros((c, mb4 * 32), dtype=torch.uint8, device=x.device)
        if m % 64
        else torch.empty((c, mb4 * 32), dtype=torch.uint8, device=x.device)
    )
    scale = torch.empty(
        (((c + 127) // 128) * mb4 * 512), dtype=torch.float8_e4m3fn, device=x.device
    )
    _pack_t_kernel[((m + 63) // 64, (c + 63) // 64)](
        x, out, scale, rowmax, state, m, c, 64, mb4, num_warps=4
    )
    return out.view(torch.float4_e2m1fn_x2), scale


def quantise_pair(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Both fp4 packings from one read, or None when shapes do not tile.

    Grid chunks along K at 256 columns (shared 16-row x 256-col tile keeps register
    pressure low and generalises to arbitrary K); each chunk carries its own row
    scale for the row pack, and the dw pack keeps the 16-row contraction scale.
    Caller contract: lowbit_mm._quantised falls back to quantise() elsewhere.
    """
    m, k = x.shape
    if m % 16 or k % 64:
        return None
    out = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    scale_bytes = ((m + 127) // 128) * (k // 64) * 512
    scale = (
        torch.zeros(scale_bytes, dtype=torch.float8_e4m3fn, device=x.device)
        if m % 128
        else torch.empty(scale_bytes, dtype=torch.float8_e4m3fn, device=x.device)
    )
    mb4 = (m + 63) // 64
    tout = (
        torch.zeros((k, mb4 * 32), dtype=torch.uint8, device=x.device)
        if m % 64
        else torch.empty((k, mb4 * 32), dtype=torch.uint8, device=x.device)
    )
    tscale = (
        torch.zeros(((k + 127) // 128) * mb4 * 512, dtype=torch.float8_e4m3fn, device=x.device)
        if m % 64
        else torch.empty(((k + 127) // 128) * mb4 * 512, dtype=torch.float8_e4m3fn, device=x.device)
    )
    kb4 = k // 64
    block = _pow2(k) if k <= 1024 else 256
    _quant_pair_kernel[((m + 15) // 16, (k + block - 1) // block)](
        x, out, scale, tout, tscale, k, block, kb4, block // 64, mb4, num_warps=4
    )
    return out.view(torch.float4_e2m1fn_x2), scale, tout.view(torch.float4_e2m1fn_x2), tscale


def _dot_scalar(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Deterministic fp32 scalar dot of same-shape tensors without fp32 copies."""
    m, n = x.shape
    if not (x.is_cuda and y.is_cuda):
        return torch.sum(x.float() * y.float(), dtype=torch.float32).reshape(1)
    xc, yc = x.contiguous(), y.contiguous()
    partial = torch.empty((m,), dtype=torch.float32, device=x.device)
    out = torch.empty((1,), dtype=torch.float32, device=x.device)
    block = min(_pow2(n), 1024)
    _dot_row_kernel[(m,)](xc, yc, partial, n, block, num_warps=4)
    rblock = min(_pow2(m), 1024)
    _reduce_sum_kernel[(1,)](partial, out, m, rblock, num_warps=4)
    return out


def dot_bf16(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """fp32 scalar dot of two same-shape bf16 tensors; deterministic, no fp32 copies."""
    return _dot_scalar(x, y)


def dot_fp32_bf16(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mixed fp32/bf16 dot (e.g. fp32 fp4-dw gradient against bf16 code)."""
    return _dot_scalar(x, y)


def dot_bf16_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-row fp32 dot of same-shape tensors reshaped to [rows, N]; CUDA fast path."""
    rows = x.shape[0]
    n = x.numel() // rows
    if not (x.is_cuda and y.is_cuda and x.is_contiguous() and y.is_contiguous()):
        return torch.sum(x.reshape(rows, n).float() * y.reshape(rows, n).float(), dim=1)
    out = torch.empty((rows,), dtype=torch.float32, device=x.device)
    block = min(_pow2(n), 1024)
    _dot_expert_kernel[(rows,)](x, y, out, n, block, num_warps=4)
    return out


def dot_bf16_rows_t(x: torch.Tensor, yt: torch.Tensor) -> torch.Tensor:
    """Per-row fp32 dot of X [rows, M, N] with YT [rows, N, M]; no transpose copy."""
    rows, m, n = x.shape
    if not (x.is_cuda and yt.is_cuda and x.is_contiguous() and yt.is_contiguous()):
        return torch.sum(x.float() * yt.float().transpose(-2, -1), dim=(-2, -1))
    out = torch.empty((rows,), dtype=torch.float32, device=x.device)
    _dot_expert_t_kernel[(rows,)](x, yt, out, m, n, 64, 64, num_warps=4)
    return out


def _tkey(x: torch.Tensor) -> tuple[int, int]:
    return (x.data_ptr(), x.numel())


def put_tpack(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> None:
    """Publish the dw pack of x (keyed by address+numel: aliases answer too).

    The storage weakref drops the entry when the forward tensor's storage dies, so
    checkpointed activations whose original graph is discarded do not retain stale
    packs, while saved-tensor aliases keep it alive until backward.
    """
    key = _tkey(x)
    token = object()

    def drop(_ref: Any, k: tuple[int, int] = key, tok: object = token) -> None:
        entry = _TPACKS.get(k)
        if entry is not None and entry[0] is tok:
            _TPACKS.pop(k, None)

    _TPACKS[key] = (token, x._version, weakref.ref(x.untyped_storage(), drop), codes, scales)


def take_tpack(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    entry = _TPACKS.get(_tkey(x))
    if entry is None or entry[1] != x._version or entry[2]() is None:
        return None
    return entry[3], entry[4]


def clear_tpacks() -> None:
    _TPACKS.clear()


def clear_shifts(model: Any) -> None:
    """Reset per-module row-shift state so the next gradient seeds it afresh.

    `lowbit_mm.prepare` runs this once per eager step; under `GraphStep` the
    same call happens inside capture, clearing the state before the captured
    backward. That backward calls `_seed`, whose amax reduction and shift kernel
    are recorded, so every replay reseeds from its own gradient just as eager
    does; the shift does not carry across steps in either path.
    """
    for module in model.modules():
        module.__dict__.pop("_fp4_shift", None)


def dw_armed() -> bool:
    from . import lowbit_mm

    return lowbit_mm.mode() == "fp4" and lowbit_mm.backward_mode() in ("dw", "both")


def step(module: Any | None, key: str, device: torch.device | None = None) -> None:
    """Fold this call's amax into the shift. Call AFTER unscale, never before."""
    if module is None:
        return
    state, rowmax, seeded = _state(module, key, 1, device)
    if seeded[0]:
        _step_shift_kernel[(1,)](rowmax, state, rowmax.numel(), 4096)


def unscale(t: torch.Tensor, module: Any | None, key: str) -> torch.Tensor:
    if module is not None:
        t.mul_(_state(module, key, 1, t.device)[0][1])
    return t


def weight_pack(t: torch.Tensor) -> torch.Tensor:
    """(N,K) ternary int8 -> [K,N/2] fp4 bytes packed down N, exact."""
    nib = ((t != 0).to(torch.uint8) << 1) | ((t < 0).to(torch.uint8) << 3)
    packed = (nib[0::2] | (nib[1::2] << 4)).t().contiguous()
    return packed.view(torch.float4_e2m1fn_x2)
