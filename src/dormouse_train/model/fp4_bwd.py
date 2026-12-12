"""Backward dx/dw in nvfp4, with the pow2 shift a gradient operand needs.

Gradients sit below the e4m3 floor (~2^-17 vs floor 2^-9): each operand is
scaled by an exact power of two (from the previous call's amax, device-resident
state on the module, no host read) and unscaled after the GEMM (`step` folds
the new shift AFTER `unscale` reads the old one). Scales stored are the
ceilinged (<=448), floored (>=2^-9) values codes were divided by.
Operand packing is along the contraction dim; B is column-major (done via .t()).
quantise_pair: one read writes both packings; K>1024 chunks at 1024 columns
(row scale per chunk above the ceiling, byte-identical below it).
"""

# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"

from __future__ import annotations

from typing import Any

import torch

__all__ = [
    "clear_tpacks",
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
_TPACKS: dict[tuple[int, int], tuple[int, torch.Tensor, torch.Tensor]] = {}


def _pow2(k: int) -> int:
    return 1 << max(0, (k - 1).bit_length())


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
        amax = tl.max(tl.abs(x))
        step = tl.maximum(amax * (1.0 / _CEIL), 1e-8)
        s8 = _ceiling(step).to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32), _FLOOR)
        code = _codes(x, sf)
        pair = tl.reshape(code, (BLOCK // 2, 2))
        lo, hi = tl.split(pair)
        half = K // 2
        tl.store(
            OUT + row * half + tl.arange(0, BLOCK // 2),
            lo | (hi << 4),
            mask=tl.arange(0, BLOCK // 2) < half,
        )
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
        """x[M,C] -> x^T pack [C,M/2] bytes, pairs down M, scales per 16 rows."""
        m0 = tl.program_id(0) * 64
        cols = tl.program_id(1) * BC + tl.arange(0, BC)
        keep = cols < C
        j = tl.arange(0, 32)
        rows = m0 + 2 * j
        s = tl.load(SHIFT)
        lo = (
            tl.load(X + rows[:, None] * C + cols[None, :], mask=keep[None, :], other=0.0).to(
                tl.float32
            )
            * s
        )
        hi = (
            tl.load(X + (rows + 1)[:, None] * C + cols[None, :], mask=keep[None, :], other=0.0).to(
                tl.float32
            )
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
            OUT + cols[:, None] * (M // 2) + (m0 // 2 + j)[None, :],
            tl.trans(cl | (ch << 4)),
            mask=keep[:, None],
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
        """16-row tile, one 1024-col chunk: row pack (down K) + dw pack (down M), one read."""
        m0 = tl.program_id(0) * 16
        rows = m0 + tl.arange(0, 16)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        keep = cols < K
        x = tl.load(X + rows[:, None] * K + cols[None, :], mask=keep[None, :], other=0.0)
        xf = x.to(tl.float32)
        absx = tl.abs(xf)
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
        tl.store(ROWMAX + off, tl.zeros((BLOCK,), tl.int32), mask=off < C)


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
            torch.tensor([0.0, 0.0], dtype=torch.float32, device=device),
            torch.zeros((c,), dtype=torch.int32, device=device),
            [False],
        )
        slots[key] = entry
    return entry


def _seed(module: Any, key: str, x: torch.Tensor, transpose: bool) -> None:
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
    return out.view(torch.float4_e2m1fn_x2), scale


def quantise_pair(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Both fp4 packings from one read, or None outside the window (f9c oracle form).

    None when M%64, K%128 fails, or K>1024 (16-row tile stops fitting in
    registers — restored guard; the chunked grid below then always has one
    chunk). Caller contract: lowbit_mm._quantised falls back to quantise()
    for the row pack and the dw backward repacks via quantise_transposed.
    """
    m, k = x.shape
    if m % 64 or k % 128 or k > 1024:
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
    _quant_pair_kernel[(m // 16, (k + 1023) // 1024)](
        x, out, scale, tout, tscale, k, 1024, kb4, 16, m // 64, num_warps=8
    )
    return out.view(torch.float4_e2m1fn_x2), scale, tout.view(torch.float4_e2m1fn_x2), tscale


def _tkey(x: torch.Tensor) -> tuple[int, int]:
    return (x.data_ptr(), x.numel())


def put_tpack(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> None:
    """Publish the dw pack of x (keyed by address+numel: aliases answer too)."""
    _TPACKS[_tkey(x)] = (x._version, codes, scales)


def take_tpack(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    entry = _TPACKS.get(_tkey(x))
    if entry is None or entry[0] != x._version:
        return None
    return entry[1], entry[2]


def clear_tpacks() -> None:
    _TPACKS.clear()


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
