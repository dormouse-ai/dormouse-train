"""Low-bit GEMM dispatch: nvfp4 forward (default) and the dw/dx backward.

Contract: this module only dispatches. `set_backward("dx"|"both")` arms fp4 dx via
scaled_mm; the module-owned dx pack keeps captured graph replays alive with the code
caches off (100-replay soak clean at 650M shapes). Dense bf16 backward is default.

NVFP4 semantics (NVIDIA blog, Jun 2025): E2M1 elements x E4M3 block scale, fp32
accumulation in the GEMM. `scale_a` is the per-row E4M3 scale in _scaled_mm's 128-tile
layout (codes divided by the ROUNDED, floored, ceilinged scale stored); the module's
learnable scale rides `scale_b`. Ternary weights are exact on the E2M1 grid, so only
activations quantise in the forward.
"""

# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"

from __future__ import annotations

import os
import weakref
from typing import Any, cast

import torch

__all__ = [
    "backward_mode",
    "enabled",
    "mode",
    "prepare",
    "set_backward",
    "set_min_bwd_elems",
    "set_mode",
    "set_stats",
    "set_tetraback",
    "stats",
    "ternary_linear",
    "tetraback",
]

_MODE = "off"
_BWD = "off"
#: TetraBack activation-scale gradient (backward-only, forward stays bit-identical).
_TETRABACK = os.environ.get("DORMOUSE_TETRABACK", "0") == "1"
_STATS: dict[str, int] = {}
_PACKS: dict[int, tuple[Any, int, torch.Tensor, torch.Tensor]] = {}
_PACK: tuple[Any, int, torch.Tensor, torch.Tensor] | None = None
_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_FLOOR = 0.001953125
_CEIL = 448.0
#: Shape-selective fp4 backward: only modules whose weight has at least this many
#: elements (in*out) take the fp4 dx/dw arms. Narrow projections (64/128/192/256 x
#: 1280) cost more in quantise/pack than the dense bf16 GEMM they would replace.
_BWD_MIN_ELEMS = int(os.environ.get("DORMOUSE_FP4_MIN_BWD", "1500000"))


def set_min_bwd_elems(value: int) -> None:
    """Set the fp4 backard weight-size threshold; 0 restores the shape-blind arm."""
    global _BWD_MIN_ELEMS
    _BWD_MIN_ELEMS = int(value)


def _large_bwd(n: int, k: int) -> bool:
    return n * k >= _BWD_MIN_ELEMS


def set_mode(value: str) -> None:
    global _MODE
    if value == "nvfp4":
        value = "fp4"
    if value not in ("off", "fp4"):
        raise ValueError(
            f"low-bit mm mode {value!r} is not off/nvfp4; the int8/fp8 arms live in "
            "sandbox/dormouse_sandbox/quant_variants.py"
        )
    _MODE = value


def mode() -> str:
    return _MODE


def enabled() -> bool:
    return _MODE != "off"


def set_backward(value: str) -> None:
    global _BWD
    if value == "nvfp4":
        value = "both"
    if value not in ("off", "dx", "dw", "both"):
        raise ValueError(f"low-bit backward {value!r} is not off/dx/dw/both")
    _BWD = value


def backward_mode() -> str:
    return _BWD


def _bwd_dx() -> bool:
    return _BWD in ("dx", "both")


def _bwd_dw() -> bool:
    return _BWD in ("dw", "both")


def set_tetraback(enabled_flag: bool) -> None:
    global _TETRABACK
    _TETRABACK = bool(enabled_flag)


def tetraback() -> bool:
    return _TETRABACK


def set_stats(enabled_flag: bool) -> None:
    _STATS.clear()
    _STATS["on"] = 1 if enabled_flag else 0


def stats() -> dict[str, int]:
    return dict(_STATS)


def take_stats() -> dict[str, int]:
    out = dict(_STATS)
    _STATS.clear()
    return out


def _bump(key: str) -> None:
    _STATS[key] = _STATS.get(key, 0) + 1


def _flops(key: str, value: int) -> None:
    _STATS[key] = _STATS.get(key, 0) + int(value)


def _pow2(k: int) -> int:
    return 1 << max(0, (k - 1).bit_length())


def _e2m1_codes(v: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """CPU twin of the Triton bucketing: idx into E2M1 levels + sign bit 3."""
    q = v / sf
    idx = torch.bucketize(q.abs(), torch.tensor(_BOUNDS, dtype=torch.float32, device=v.device))
    return idx.to(torch.uint8) | ((q < 0).to(torch.uint8) << 3)


def _e4m3_scale(amax: torch.Tensor) -> torch.Tensor:
    """E2M1-ceiling scale: clamp(amax/6, 1e-8, 448) rounded to e4m3, floored 2^-9."""
    step = (amax / 6.0).clamp_min(1e-8).clamp_max(_CEIL)
    return step.to(torch.float8_e4m3fn).to(torch.float32).clamp_min(_FLOOR)


def _quantise_cpu(x: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch twin of the Triton quantisers (same codes, scales, layouts) for CPU tensors."""
    m, k = x.shape
    xf = x.contiguous().float()
    if kind == "fp4":
        blocks = k // 16
        xb = xf.reshape(m, blocks, 16)
        sf = _e4m3_scale(xb.abs().amax(dim=2))  # [m, k/16]
        code = _e2m1_codes(xb, sf.unsqueeze(2)).reshape(m, k)
        out = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous()
        kb4 = k // 64
        total = ((m + 127) // 128) * kb4 * 512
        scale = torch.zeros(total, dtype=torch.float8_e4m3fn, device=x.device)
        r = torch.arange(m, device=x.device)
        base = (r // 128) * (kb4 * 512) + (r % 32) * 16 + ((r % 128) // 32) * 4
        idx = (
            base[:, None, None]
            + ((torch.arange(blocks, device=x.device) // 4) * 512)[None, :, None]
            + (torch.arange(blocks, device=x.device) % 4)[None, :, None]
        ).reshape(-1)
        scale.index_put_((idx,), sf.reshape(-1).to(torch.float8_e4m3fn))
        return out.view(torch.float4_e2m1fn_x2), scale
    raise ValueError(f"no quantiser for {kind!r}")


if True:  # kernels decorated at import; Triton is a hard dependency here
    import triton
    import triton.language as tl

    @triton.jit
    def _quant_fp4_kernel(
        X, OUT, SC, K: tl.constexpr, BLOCK: tl.constexpr, KB4: tl.constexpr, KB4P: tl.constexpr
    ):
        """Per-16-block e4m3 scale (ceil 448, floor 2^-9), e2m1 nibbles, tiled scale layout."""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        keep = cols < K
        x = tl.load(X + row * K + cols, mask=keep, other=0.0).to(tl.float32)
        xb = tl.reshape(x, (BLOCK // 16, 16))
        amax = tl.max(tl.abs(xb), 1)
        step = tl.maximum(amax * (1.0 / 6.0), 1e-8)
        s8 = tl.minimum(step, 448.0).to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32), 0.001953125)
        v = xb / sf[:, None]
        a = tl.abs(v)
        idx = (
            (a > 0.25).to(tl.int32)
            + (a > 0.75).to(tl.int32)
            + (a > 1.25).to(tl.int32)
            + (a > 1.75).to(tl.int32)
            + (a > 2.5).to(tl.int32)
            + (a > 3.5).to(tl.int32)
            + (a > 5.0).to(tl.int32)
        )
        code = idx.to(tl.uint8) | ((v < 0).to(tl.uint8) << 3)
        code = tl.reshape(code, (BLOCK,))
        pair = tl.reshape(code, (BLOCK // 2, 2))
        lo, hi = tl.split(pair)
        half = K // 2
        tl.store(
            OUT + row * half + tl.arange(0, BLOCK // 2),
            lo | (hi << 4),
            mask=tl.arange(0, BLOCK // 2) < half,
        )
        base = (row // 128) * (KB4 * 512) + (row % 32) * 16 + ((row % 128) // 32) * 4
        kg = tl.arange(0, KB4P)
        lane = tl.arange(0, 4)
        tl.store(
            SC + base + kg[:, None] * 512 + lane[None, :],
            tl.reshape(sf, (KB4P, 4)),
            mask=kg[:, None] < KB4,
        )

    @triton.jit
    def _tetraback_kernel(X, DX, K, CHUNK: tl.constexpr):
        """Add dL/dx through the per-16 activation scale: dot(dx, q) * sign / 6.

        Forward scale is E4M3(max(amax/6, 1e-8) clamped 448, floored 2^-9); the
        derivative treats it as max(amax/6, floor), nonzero only at the block's
        argmax element. q is reconstructed with the forward's own rounding so the
        block dot matches the forward code.
        """
        row = tl.program_id(0)
        part = tl.program_id(1)
        cols = part * CHUNK + tl.arange(0, CHUNK)
        keep = cols < K
        x = tl.load(X + row * K + cols, mask=keep, other=0.0).to(tl.float32)
        d = tl.load(DX + row * K + cols, mask=keep, other=0.0).to(tl.float32)
        xb = tl.reshape(x, (CHUNK // 16, 16))
        db = tl.reshape(d, (CHUNK // 16, 16))
        ax = tl.abs(xb)
        amax = tl.max(ax, 1)
        step = tl.maximum(amax * (1.0 / 6.0), 1e-8)
        s8 = tl.minimum(step, 448.0).to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32), 0.001953125)
        v = xb / sf[:, None]
        a = tl.abs(v)
        idx = (
            (a > 0.25).to(tl.int32)
            + (a > 0.75).to(tl.int32)
            + (a > 1.25).to(tl.int32)
            + (a > 1.75).to(tl.int32)
            + (a > 2.5).to(tl.int32)
            + (a > 3.5).to(tl.int32)
            + (a > 5.0).to(tl.int32)
        )
        lvl = tl.where(
            idx <= 4,
            idx.to(tl.float32) * 0.5,
            tl.where(idx == 5, 3.0, tl.where(idx == 6, 4.0, 6.0)),
        )
        q = tl.where(v < 0.0, -lvl, lvl)
        dot = tl.sum(db * q, 1)
        lane = tl.arange(0, 16)[None, :]
        arg = tl.min(tl.where(ax == amax[:, None], lane, 16), 1)
        onehot = lane == arg[:, None]
        xarg = tl.sum(tl.where(onehot, xb, 0.0), 1)
        sgn = tl.where(xarg > 0.0, 1.0, tl.where(xarg < 0.0, -1.0, 0.0))
        active = (amax > 0.01171875) & (amax <= 2688.0)
        scale_corr = tl.where(active, dot * sgn * (1.0 / 6.0), 0.0)
        correction = tl.where(onehot, scale_corr[:, None], 0.0)
        out = tl.reshape(db + correction, (CHUNK,))
        tl.store(DX + row * K + cols, out.to(DX.dtype.element_ty), mask=keep)

    @triton.jit
    def _fp4_ternary_gemv_kernel(
        X,
        W,
        SCALE,
        OUT,
        N,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """One-row fp4 activation quant + 2-bit ternary GEMV.

        Same math as `_quant_fp4` + `_scaled_mm` (e4m3 scales floored 2^-9).
        """
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        s = tl.maximum(tl.load(SCALE).to(tl.float32), 0.001953125)
        s = s.to(tl.float8e4nv).to(tl.float32)
        kp4: tl.constexpr = K // 4
        shifts = tl.arange(0, 4)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(X + kk, mask=kk < K, other=0.0).to(tl.float32)
            xb = tl.reshape(x, (BLOCK_K // 16, 16))
            amax = tl.max(tl.abs(xb), axis=1)
            step = tl.maximum(amax * (1.0 / 6.0), 1e-8)
            s8 = tl.minimum(step, 448.0).to(tl.float8e4nv)
            sf = tl.maximum(s8.to(tl.float32), 0.001953125)
            v = xb / sf[:, None]
            a = tl.abs(v)
            idx = (
                (a > 0.25).to(tl.int32)
                + (a > 0.75).to(tl.int32)
                + (a > 1.25).to(tl.int32)
                + (a > 1.75).to(tl.int32)
                + (a > 2.5).to(tl.int32)
                + (a > 3.5).to(tl.int32)
                + (a > 5.0).to(tl.int32)
            )
            lvl = tl.where(
                idx <= 4,
                idx.to(tl.float32) * 0.5,
                tl.where(idx == 5, 3.0, tl.where(idx == 6, 4.0, 6.0)),
            )
            sign = tl.where(v < 0.0, -1.0, 1.0)
            xq = tl.reshape(sign * lvl * sf[:, None], (BLOCK_K,))
            cols = k0 // 4 + tl.arange(0, BLOCK_K // 4)
            cmask = cols < kp4
            byte = tl.load(
                W + rows[:, None] * kp4 + cols[None, :],
                mask=rmask[:, None] & cmask[None, :],
                other=0,
            ).to(tl.int32)
            base = byte[:, :, None]
            b0 = (base >> (2 * shifts[None, None, :])) & 1
            b1 = (base >> (2 * shifts[None, None, :] + 1)) & 1
            t = tl.reshape((b0 - b1).to(tl.float32), (BLOCK_N, BLOCK_K))
            acc += tl.sum(t * xq[None, :], axis=1)
        tl.store(OUT + rows, (acc * s).to(OUT.dtype.element_ty), mask=rmask)

    @triton.jit
    def _fill_scale_kernel(OUT, W, N, BLOCK: tl.constexpr):
        """Fill scale_b tile with the device scalar (floored): no host read in a capture."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        w = tl.maximum(tl.load(W).to(tl.float32), 0.001953125)
        tl.store(OUT + offs, w, mask=offs < N)

    @triton.jit
    def _abs_sum_kernel(X, PART, N, STRIDE, BLOCK: tl.constexpr):
        """Deterministic abs-sum stencil for the prepare threshold (one partial per program)."""
        pid = tl.program_id(0)
        off = pid * BLOCK + tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK,), tl.float32)
        base = 0
        while base < N:
            idx = base + off
            keep = idx < N
            x = tl.load(X + idx, mask=keep, other=0.0).to(tl.float32)
            acc += tl.abs(x)
            base += STRIDE
        tl.store(PART + pid, tl.sum(acc, 0))

    @triton.jit
    def _prepare_ternary_kernel(
        SHADOW,
        PART,
        T,
        CODE,
        PACK,
        ROWS: tl.constexpr,
        K: tl.constexpr,
        P: tl.constexpr,
        BLOCK: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """One pass: absmean threshold -> int8 code, bf16 code and packed fp4 nibbles."""
        row = tl.program_id(0)
        poff = tl.arange(0, BLOCK_P)
        part = tl.load(PART + poff, mask=poff < P, other=0.0)
        mean = tl.sum(part, 0) / (ROWS * K)
        thr = tl.maximum(mean.to(tl.bfloat16).to(tl.float32), 1e-8)
        cols = tl.arange(0, BLOCK)
        keep = cols < K
        x = tl.load(SHADOW + row * K + cols, mask=keep, other=0.0).to(tl.float32)
        q = (x / thr).to(tl.bfloat16).to(tl.float32)
        pos = q > 0.5
        neg = q < -0.5
        ci = pos.to(tl.int32) - neg.to(tl.int32)
        tl.store(T + row * K + cols, ci.to(tl.int8), mask=keep)
        cv = pos.to(tl.float32) - neg.to(tl.float32)
        tl.store(CODE + row * K + cols, cv.to(tl.bfloat16), mask=keep)
        pair = tl.reshape(ci, (BLOCK // 2, 2))
        lo, hi = tl.split(pair)
        nlo = tl.where(lo > 0, 2, tl.where(lo < 0, 10, 0))
        nhi = tl.where(hi > 0, 2, tl.where(hi < 0, 10, 0))
        hc = tl.arange(0, BLOCK // 2)
        half = K // 2
        tl.store(
            PACK + row * half + hc,
            (nlo | (nhi << 4)).to(tl.uint8),
            mask=hc < half,
        )


def clear_quantised() -> None:
    global _PACK
    _PACKS.clear()
    _PACK = None


def _quantised(x: torch.Tensor, n: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantise an activation; dw-armed fp4 also writes the dw pack.

    Non-dw arms keep the per-live-activation weakref cache. With dw armed the
    forward also publishes the dw pack per activation, so the row-pack cache is
    reduced to one slot (shared gate/up inputs still hit) to keep the graph
    capture under the card limit.
    """
    global _PACK
    from . import fp4_bwd

    dw = x.requires_grad and fp4_bwd.dw_armed() and _large_bwd(n, x.shape[-1])
    if dw:
        entry = _PACK
        if entry is not None and entry[0]() is x and entry[1] == x._version:
            return entry[2], entry[3]
        flat = x.reshape(-1, x.shape[-1])
        pair = fp4_bwd.quantise_pair(flat)
        if pair is None:
            codes, scales = quantise(flat, "fp4")
            _bump("quantise_fp4")
        else:
            codes, scales, tcodes, tscales = pair
            fp4_bwd.put_tpack(x, tcodes, tscales)
            _bump("quantise_pair")
        _PACK = (weakref.ref(x), x._version, codes, scales)
        return codes, scales
    key = id(x)
    entry = _PACKS.get(key)
    if entry is not None and entry[0]() is x and entry[1] == x._version:
        return entry[2], entry[3]
    flat = x.reshape(-1, x.shape[-1])
    codes, scales = quantise(flat, "fp4")
    _bump("quantise_fp4")
    _PACKS[key] = (
        weakref.ref(x, lambda _ref, k=key: _PACKS.pop(k, None)),
        x._version,
        codes,
        scales,
    )
    return codes, scales


def _module_scale(module: Any, slot: str) -> torch.Tensor:
    if slot == "u":
        return cast(torch.Tensor, module.scale_u)
    if slot == "v":
        return cast(torch.Tensor, module.scale_v)
    return cast(torch.Tensor, module.scale)


def _tiled_weight_scale(
    shadow: torch.Tensor, scale: torch.Tensor, rows: int, kdim: int
) -> torch.Tensor:
    """Allocate the tiled e4m3 scale_b table and fill it with the module scalar."""
    total = ((rows + 127) // 128) * (kdim // 64) * 512
    table = torch.empty((total,), dtype=torch.float8_e4m3fn, device=shadow.device)
    _fill_scale_kernel[((total + 4095) // 4096,)](table, scale, total, BLOCK=4096)
    return table


def _weight_scale(
    module: Any,
    slot: str,
    shadow: torch.Tensor,
    scale: torch.Tensor,
    rows: int,
    kdim: int,
    tag: str = "sb",
) -> torch.Tensor:
    """Module scalar in the tiled e4m3 scale_b buffer, cached per weight version."""
    from . import quant

    return quant.cached_read(
        module,
        f"lowbit/{tag}/{slot}",
        (shadow, scale),
        lambda: _tiled_weight_scale(shadow, scale, rows, kdim),
    )


def _decode_pack_ternary(module: Any, slot: str, code: torch.Tensor) -> torch.Tensor:
    """Pack the int8 ternary code to 2-bit bytes once per weight version."""
    from . import packed as packed_mod

    cache = module.__dict__.setdefault("_decode_ternary_pack", {})
    entry = cache.get(slot)
    if entry is not None and entry[0] is code and entry[1] == code._version:
        return cast(torch.Tensor, entry[2])
    weight = packed_mod.pack_ternary(code)
    cache[slot] = (code, code._version, weight)
    return weight


def _fp4_ternary_gemv(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, n: int, k: int
) -> torch.Tensor:
    """One-row decode: fused fp4 activation quant + 2-bit ternary GEMV."""
    out = torch.empty(n, dtype=x.dtype, device=x.device)
    block_k = min(512, max(64, 1 << max(0, (k - 1).bit_length())))
    block_n = 8 if k >= 192 else 16
    grid = (triton.cdiv(n, block_n),)
    _fp4_ternary_gemv_kernel[grid](
        x.reshape(k).contiguous(),
        weight,
        scale,
        out,
        n,
        K=k,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=1,
    )
    return out.reshape(*x.shape[:-1], n)


def _tetraback_torch(x: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
    """Torch twin of `_tetraback_kernel`; returns dx plus the scale term."""
    k = x.shape[-1]
    if k % 16:
        raise ValueError(f"TetraBack needs k % 16 == 0, got {k}")
    m = x.numel() // k
    xb = x.reshape(m, k // 16, 16).float()
    db = dx.reshape(m, k // 16, 16).float()
    ax = xb.abs()
    amax = ax.amax(-1)
    step = (amax / 6.0).clamp_min(1e-8).clamp_max(448.0)
    sf = step.to(torch.float8_e4m3fn).float().clamp_min(0.001953125)
    v = xb / sf.unsqueeze(-1)
    a = v.abs()
    idx = torch.zeros_like(a, dtype=torch.long)
    for bound in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        idx += (a > bound).long()
    lvl = torch.where(
        idx <= 4,
        idx.float() * 0.5,
        torch.where(idx == 5, 3.0, torch.where(idx == 6, 4.0, 6.0)),
    )
    q = torch.where(v < 0.0, -lvl, lvl)
    dot = (db * q).sum(-1)
    arg = ax.argmax(-1, keepdim=True)
    lane = torch.arange(16, device=x.device).view(1, 1, 16)
    onehot = lane == arg
    xarg = (xb * onehot).sum(-1)
    sgn = torch.sign(xarg)
    active = (amax > 0.01171875) & (amax <= 2688.0)
    scale_corr = torch.where(active, dot * sgn * (1.0 / 6.0), 0.0)
    corr = onehot.float() * scale_corr.unsqueeze(-1)
    return (db + corr).reshape(dx.shape).to(dx.dtype)


def _tetraback_inplace(x: torch.Tensor, dx: torch.Tensor) -> None:
    """Add the activation-scale gradient contribution to `dx` in place."""
    k = x.shape[-1]
    if k % 16:
        raise ValueError(f"TetraBack needs k % 16 == 0, got {k}")
    m = x.numel() // k
    if x.is_cuda:
        block = 256
        _tetraback_kernel[(m, triton.cdiv(k, block))](x, dx, k, CHUNK=block, num_warps=4)
    else:
        dx.copy_(_tetraback_torch(x, dx))


def quantise(x: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    """x [M,K] -> (codes, scale) in kind's format. Triton on CUDA, torch twin on CPU."""
    m, k = x.shape
    if not x.is_cuda:
        return _quantise_cpu(x.reshape(-1, k), kind)
    xc = x.contiguous()
    block = _pow2(k)
    if kind == "fp4":
        out = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
        scale = torch.empty(
            ((m + 127) // 128) * (k // 64) * 512, dtype=torch.float8_e4m3fn, device=x.device
        )
        kb4 = k // 64
        _quant_fp4_kernel[(m,)](
            xc, out, scale, k, block, kb4, _pow2(kb4), num_warps=max(4, block // 256)
        )
        return out.view(torch.float4_e2m1fn_x2), scale
    raise ValueError(f"no quantiser for {kind!r}")


def weight_codes(t: torch.Tensor, kind: str) -> torch.Tensor:
    """Ternary int8 code -> _scaled_mm/_int_mm operand. Exact: {-1,0,+1} on every grid."""
    if kind == "fp4":
        #: E2M1 nibble = level index in bits 0-2, sign in bit 3. For a ternary code the
        #: index is 2 for |1| and the sign is 1 only for -1, so the int8 bit pattern
        #: carries both (a 1/0/255 byte is 1/0/1 in bits 0 and 7): one cast, no compares.
        u = t.to(torch.uint8)
        nib = ((u & 1) << 1) | ((u >> 7) << 3)
        return (nib[:, 0::2] | (nib[:, 1::2] << 4)).view(torch.float4_e2m1fn_x2)
    return t.contiguous()


def _store_read(module: Any, key: str, shadow: torch.Tensor, value: torch.Tensor) -> None:
    """Publish a prepared tensor in the same per-module cache cached_read uses."""
    from . import quant

    cache = module.__dict__.setdefault("_reads", {})
    cache[key] = (shadow, (shadow._version,), value, quant._step_gen)


def _fused_prepare_slot(
    shadow: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CUDA bf16 fast path: int8 code, bf16 code and fp4 nibbles in one shadow read."""
    rows, kdim = shadow.shape
    total = shadow.numel()
    block = _pow2(kdim)
    p = min(256, max(1, (total + 1023) // 1024))
    part = torch.empty((256,), dtype=torch.float32, device=shadow.device)
    t = torch.empty((rows, kdim), dtype=torch.int8, device=shadow.device)
    code = torch.empty((rows, kdim), dtype=torch.bfloat16, device=shadow.device)
    packed = torch.empty((rows, kdim // 2), dtype=torch.uint8, device=shadow.device)
    stride = p * 1024
    _abs_sum_kernel[(p,)](shadow, part, total, stride, BLOCK=1024, num_warps=4)
    _prepare_ternary_kernel[(rows,)](
        shadow,
        part,
        t,
        code,
        packed,
        rows,
        kdim,
        p,
        block,
        256,
        num_warps=max(4, block // 256),
    )
    return t, code, packed.view(torch.float4_e2m1fn_x2)


def prepare(model: Any) -> int:
    """Repack every low-bit weight once at step top (graph replay cache-hits the rest).

    Also clears fp4 backward shift state (eager: every step; captured: at capture,
    where the following `_seed` kernel is recorded and reseeds each replay).
    """
    clear_quantised()
    from . import fp4_bwd, lowbit, quant

    fp4_bwd.clear_tpacks()
    fp4_bwd.clear_shifts(model)
    quant.begin_step_code_cache()
    lowbit.refresh_int4(model)
    lowbit.refresh_nvfp4(model)
    if not enabled():
        return 0
    built = 0
    for module in model.modules():
        for slot, (shadow, transpose) in getattr(module, "_lowbit_slots", {}).items():
            fused = (
                _MODE == "fp4"
                and shadow.is_cuda
                and shadow.dtype == torch.bfloat16
                and not transpose
                and shadow.is_contiguous()
                and shadow.shape[0] > 0
                and shadow.shape[-1] >= 2
                and shadow.shape[-1] % 2 == 0
            )
            if fused:
                t, _code, packed = _fused_prepare_slot(shadow)
                _store_read(module, f"lowbit/t/{slot}", shadow, t)
                _store_read(module, f"lowbit/w/{_MODE}/{slot}", shadow, packed)
            else:
                t = _int8_codes(module, shadow, slot, transpose, force=True)
                _packed(module, shadow, t, _MODE, slot, force=True)
            if _MODE == "fp4":
                _weight_scale(
                    module, slot, shadow, _module_scale(module, slot), t.shape[0], t.shape[1]
                )
                if (
                    _bwd_dx()
                    and _large_bwd(t.shape[0], t.shape[1])
                    and t.shape[0] % 64 == 0
                    and t.shape[1] % 64 == 0
                ):
                    _dx_pair(module, shadow, t, slot, force=True)
            built += 1
    return built


class _LowBitLinear(torch.autograd.Function):
    """Forward low-bit; backward dense products (or fp4 dx/dw when armed) = STE grads.

    Deferred + dw_fp4 with dense dx: scale grad is NOT sum(dt*code) (cancellation
    on quantised dt); sum(x*(g@code)) is the same scalar by linearity and reuses
    the dense dx GEMM already computed (no extra dense identity GEMM).
    Both-fp4 (dx also fp4): scale grad is the forward-output identity
    output_dscale = sum(g*out)/scale_b; `out` carries the forward's per-16 E4M3
    activation quantisation, so this is an approximation (~1% error) of the dense
    identity sum(g*(x@code^T)). A 200-step gate passed (delta mean -0.011, no
    trend). Deferred without dw_fp4: scale_grads recomputes from shadow.grad.
    Else direct.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        shadow: torch.Tensor,
        scale: torch.Tensor,
        code: torch.Tensor,
        packed: torch.Tensor,
        weight_scale: torch.Tensor,
        kind: str,
        transpose: bool = False,
        dx_pack: torch.Tensor | None = None,
        dx_scale: torch.Tensor | None = None,
        module: Any | None = None,
        slot: str = "w",
    ) -> torch.Tensor:
        fast = (
            kind == "fp4"
            and not torch.is_grad_enabled()
            and module is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and x.numel() == x.shape[-1]
            and code.dtype == torch.int8
            and code.shape[1] == x.shape[-1]
            and code.shape[1] % 64 == 0
        )
        if fast:
            weight = _decode_pack_ternary(module, slot, code)
            out = _fp4_ternary_gemv(x, weight, scale, code.shape[0], code.shape[1])
        else:
            out = _matmul(x, packed, scale, weight_scale, code.shape[0])
        _bump("calls")
        _STATS["flops"] = _STATS.get("flops", 0) + 2 * x.numel() * code.shape[0]
        keep_out = (
            kind == "fp4"
            and dx_pack is not None
            and _bwd_dw()
            and module is not None
            and _large_bwd(code.shape[0], x.shape[-1])
            and code.shape[0] % 64 == 0
            and code.shape[1] % 64 == 0
        )
        if keep_out:
            ctx.save_for_backward(x, code, scale, out)
            ctx.weight_scale = weight_scale
        else:
            ctx.save_for_backward(x, code, scale)
        ctx.kind = kind
        ctx.transpose = transpose
        ctx.shadow_dtype = shadow.dtype
        ctx.dx_pack = dx_pack
        ctx.dx_scale = dx_scale
        ctx.module = module
        ctx.slot = slot
        _bump(kind)
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[Any, ...]:
        from . import fp4_bwd, quant

        quant.note_ste_backward()
        saved = ctx.saved_tensors
        x, code, scale = saved[:3]
        out_saved = saved[3] if len(saved) > 3 else None
        k = x.shape[-1]
        n = code.shape[0]
        g = grad.reshape(-1, n)
        xf = x.reshape(-1, k)
        fp4 = ctx.kind == "fp4"
        m = g.shape[0]
        padded = 0
        dx_fp4 = fp4 and ctx.dx_pack is not None
        dw_ok = fp4 and _bwd_dw() and _large_bwd(n, k) and n % 64 == 0 and k % 64 == 0
        align = 16 if (dx_fp4 or dw_ok) else 0
        if align and m % align:
            padded = align - m % align
            g = torch.cat((g, g.new_zeros((padded, g.shape[1]))))
            xf = torch.cat((xf, xf.new_zeros((padded, xf.shape[1]))))
            _bump("bwd_pad")
        dense_dx = not dx_fp4
        if not dense_dx:
            gp, gs = fp4_bwd.quantise_rows(g, ctx.module, "dx")
            dx = torch._scaled_mm(
                gp, ctx.dx_pack.t(), scale_a=gs, scale_b=ctx.dx_scale, out_dtype=grad.dtype
            )
            dx = fp4_bwd.unscale(dx, ctx.module, "dx")
            fp4_bwd.step(ctx.module, "dx")
            _bump("bwd_dx_fp4")
            _flops("flops_bwd_dx_fp4", 2 * g.shape[0] * n * k)
        else:
            #: Fold the module scale into the ternary code once (codes are
            #: {-1,0,+1}, so code*scale is exact in bf16) instead of materialising
            #: the full [m, k] dense dx and then multiplying it elementwise.
            code_s = code.to(g.dtype) * scale.to(g.dtype)
            dx = g @ code_s
            _bump("bwd_dx_dense")
            _flops("flops_bwd_dx_dense", 2 * g.shape[0] * n * k)
        dx = dx[:m].reshape(x.shape)
        dw_fp4 = False
        if dw_ok and g.shape[0] % 16 == 0:
            dw_fp4 = True
            gc, gs = fp4_bwd.quantise_transposed(g, ctx.module, "dwA")
            took = fp4_bwd.take_tpack(x)
            if took is None:
                xc, xs = fp4_bwd.quantise_transposed(xf)
                _bump("bwd_dw_pack")
            else:
                xc, xs = took
                _bump("bwd_dw_fused")
            dt = torch._scaled_mm(gc, xc.t(), scale_a=gs, scale_b=xs, out_dtype=torch.float32)
            dt = fp4_bwd.unscale(dt, ctx.module, "dwA")
            fp4_bwd.step(ctx.module, "dwA")
            _bump("bwd_dw_fp4")
            _flops("flops_bwd_dw_fp4", 2 * g.shape[0] * n * k)
        else:
            dt = g.t() @ xf.to(g.dtype)
            _bump("bwd_dw_dense")
            _flops("flops_bwd_dw_dense", 2 * g.shape[0] * n * k)

        def identity_dscale() -> torch.Tensor:
            """Exact scale grad without an extra GEMM when dense dx is available.

            sum(x * (g @ code)) == sum(g * (x @ code^T)) by linearity; the dense
            dx product `dg` is already computed above in dw-only mode. Product in
            fp32 so cancellation does not amplify bf16 element rounding (~1e-3 rel);
            the fused bf16 dot accumulates exact bf16 products in fp32 with no
            full-size fp32 casts or intermediates.
            """
            if dense_dx:
                dxf = dx.reshape(-1, k)
                scale_f = scale.to(torch.float32)
                if xf.is_cuda and dxf.is_cuda and xf.shape == dxf.shape:
                    return cast(
                        torch.Tensor, (fp4_bwd.dot_bf16(xf, dxf).reshape(()) / scale_f).reshape(())
                    )
                return cast(
                    torch.Tensor,
                    (
                        torch.sum(xf.to(torch.float32) * dxf.to(torch.float32), dtype=torch.float32)
                        / scale_f
                    ).reshape(()),
                )
            y = xf.to(g.dtype) @ code.to(g.dtype).t()
            if g.is_cuda and y.is_cuda and g.shape == y.shape:
                return fp4_bwd.dot_bf16(g, y).reshape(())
            return torch.sum(g * y, dtype=torch.float32)

        def cheap_dscale() -> torch.Tensor:
            if dt.is_cuda and code.is_cuda and dt.shape == code.shape:
                return fp4_bwd.dot_fp32_bf16(dt, code).reshape(())
            return torch.sum(dt * code.to(dt.dtype), dtype=torch.float32)

        def output_dscale() -> torch.Tensor | None:
            """Forward-output scale grad: sum(g * out) / scale_b.

            Equals sum(g * (x @ code^T)) only up to the forward's per-16 E4M3
            activation quantisation (~1% of the dense scale grad). Uses the
            already-computed forward output (no extra dense identity GEMM); a
            200-step gate passed (delta mean -0.011, no trend).
            """
            if out_saved is None:
                return None
            table = getattr(ctx, "weight_scale", None)
            if table is None:
                return None
            scale_b = table[:1].to(torch.float32).reshape(())
            rows = g[:m]
            y = out_saved[:m] if out_saved.shape[0] > m else out_saved
            if rows.shape != y.shape:
                return None
            if rows.is_cuda and y.is_cuda:
                return cast(
                    torch.Tensor,
                    (fp4_bwd.dot_bf16(rows, y).reshape(()) / scale_b).reshape(()),
                )
            return cast(
                torch.Tensor,
                (torch.sum(rows.float() * y.float(), dtype=torch.float32) / scale_b).reshape(()),
            )

        def both_dscale() -> torch.Tensor:
            out_value = output_dscale()
            return cheap_dscale() if out_value is None else out_value

        if quant.deferred():
            dscale = None
            if dw_fp4 and ctx.module is not None:
                value = identity_dscale() if dense_dx else both_dscale()
                quant.stash_dscale(
                    ctx.module,
                    getattr(ctx, "slot", "w"),
                    scale,
                    value.reshape(scale.shape),
                )
        elif dw_fp4:
            dscale = identity_dscale() if dense_dx else both_dscale()
        else:
            dscale = torch.sum(dt * code.to(dt.dtype), dtype=torch.float32)
        if _TETRABACK and fp4:
            #: Backward-only scale path: forward quantisation is untouched, and
            #: dscale is computed above from the unmodified STE dx.
            x_rows = xf[:m]
            if not x_rows.is_contiguous():
                x_rows = x_rows.contiguous()
            dx_rows = dx.reshape(-1, k)
            if not dx_rows.is_contiguous():
                dx_rows = dx_rows.contiguous()
                dx = dx_rows.reshape(x.shape)
            _tetraback_inplace(x_rows, dx_rows)
            _bump("tetraback")
        if ctx.transpose:
            dt = dt.t()
        return (
            dx,
            dt.to(ctx.shadow_dtype),
            None if dscale is None else dscale.to(scale.dtype).reshape(scale.shape),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _matmul(
    x: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    weight_scale: torch.Tensor,
    n: int,
) -> torch.Tensor:
    codes, blocked = _quantised(x, n)
    #: The custom Function returns the fresh 2D product; reshaping to the caller's
    #: leading dims happens outside it so autograd never sees a Function output view.
    return torch._scaled_mm(
        codes, packed.t(), scale_a=blocked, scale_b=weight_scale, out_dtype=x.dtype
    )


def _int8_codes(
    module: Any, shadow: torch.Tensor, slot: str, transpose: bool, force: bool = False
) -> torch.Tensor:
    from . import quant

    def build() -> torch.Tensor:
        t = quant.ternary_codes(shadow).to(torch.int8)
        return t.t().contiguous() if transpose else t

    return quant.cached_read(module, f"lowbit/t/{slot}", (shadow,), build, force)


def _dtype_codes(
    module: Any,
    shadow: torch.Tensor,
    t: torch.Tensor,
    dtype: torch.dtype,
    slot: str,
    force: bool = False,
) -> torch.Tensor:
    from . import quant

    return quant.cached_read(
        module, f"lowbit/c/{slot}/{dtype}", (shadow,), lambda: t.to(dtype), force
    )


def _packed(
    module: Any, shadow: torch.Tensor, t: torch.Tensor, kind: str, slot: str, force: bool = False
) -> torch.Tensor:
    from . import quant

    def build() -> torch.Tensor:
        return weight_codes(t, kind)

    return quant.cached_read(module, f"lowbit/w/{kind}/{slot}", (shadow,), build, force)


def _dx_pair(
    module: Any, shadow: torch.Tensor, t: torch.Tensor, slot: str, force: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """dx weight pack (down N) + tiled scalar, module-owned and cached.

    Owned by the module (not only ctx or the optional code cache) so a CUDA graph
    replay reads tensors that stay alive after capture even when `_code_cache`
    and `DORMOUSE_STEP_CODE_CACHE` are off. `prepare(force=True)` rebuilds them
    each step; under capture the rebuild kernels are recorded and overwrite the
    same module-owned addresses on every replay.
    """
    from . import fp4_bwd

    scale = _module_scale(module, slot)
    cache = module.__dict__.setdefault("_lowbit_dx", {})
    entry = cache.get(slot)
    if (
        force
        or entry is None
        or entry[0] is not shadow
        or entry[1] != shadow._version
        or entry[2] is not scale
        or entry[3] != scale._version
    ):
        pack = fp4_bwd.weight_pack(t)
        table = _tiled_weight_scale(shadow, scale, t.shape[1], t.shape[0])
        entry = (shadow, shadow._version, scale, scale._version, pack, table)
        cache[slot] = entry
    return cast(torch.Tensor, entry[4]), cast(torch.Tensor, entry[5])


def ternary_linear(
    module: Any,
    x: torch.Tensor,
    shadow: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    slot: str = "w",
    transpose: bool = False,
) -> torch.Tensor | None:
    """Low-bit projection or None (refusal = dense fallback, not an error).

    Dispatch contract: dx armed here when shapes tile at %64. `prepare`/`_dx_pair`
    keep the dx pack module-owned so CUDA graph capture/replay stays valid.
    """
    kind = _MODE
    if kind == "off" or not x.is_cuda or bias is not None:
        return None
    k = x.shape[-1]
    if k % 16 or shadow.shape[0] % 16 or (shadow.shape[0] < 128 and shadow.shape[0] % 64):
        return None
    if kind == "fp4" and k % 64:
        return None
    if not x.is_floating_point():
        return None
    module.__dict__.setdefault("_lowbit_slots", {})[slot] = (shadow, transpose)
    t = _int8_codes(module, shadow, slot, transpose)
    packed = _packed(module, shadow, t, kind, slot)
    code = t
    weight_scale = (
        _weight_scale(module, slot, shadow, scale, code.shape[0], k) if kind == "fp4" else packed
    )
    dx_pack = dx_scale = None
    if (
        kind == "fp4"
        and _bwd_dx()
        and _large_bwd(code.shape[0], k)
        and code.shape[0] % 64 == 0
        and k % 64 == 0
    ):
        dx_pack, dx_scale = _dx_pair(module, shadow, t, slot)
    out = cast(
        torch.Tensor,
        _LowBitLinear.apply(
            x,
            shadow,
            scale,
            code,
            packed,
            weight_scale,
            kind,
            transpose,
            dx_pack,
            dx_scale,
            module,
            slot,
        ),
    )
    return out.reshape(*x.shape[:-1], out.shape[-1])
