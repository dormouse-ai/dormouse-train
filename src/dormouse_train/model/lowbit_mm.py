"""Low-bit GEMM dispatch: nvfp4 forward (default), int8/fp8 tiers, dw/dx backward.

Contract (dx/dw vs CUDA graph lives in trainer/validate, NOT here): this module
only dispatches. `set_backward("dx"|"both")` arms fp4 dx via scaled_mm;
config/graph must refuse dx+graph at load (cuGraphLaunch segfault class).
dw-only under graph is the measured-safe arm. Dense bf16 backward is default.

NVFP4 semantics (NVIDIA blog, Jun 2025): E2M1 elements x E4M3 block scale,
x = x_q * s, fp32 accumulation in the GEMM. Here scale_a is the per-row E4M3
scale in _scaled_mm's 128-tile layout (codes divided by the ROUNDED, floored,
ceilinged scale actually stored); the module's learnable scale rides scale_b
(the second-level scalar). Ternary weights are exact on the E2M1 grid
(+1->2, 0->0, -1->10), so only activations quantise in the forward.
"""

# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"

from __future__ import annotations

import weakref
from typing import Any, cast

import torch

__all__ = [
    "backward_mode",
    "enabled",
    "mode",
    "prepare",
    "set_backward",
    "set_mode",
    "set_stats",
    "stats",
    "ternary_linear",
]

_MODE = "off"
_BWD = "off"
_STATS: dict[str, int] = {}
_PACKS: dict[int, tuple[Any, int, str, torch.Tensor, torch.Tensor]] = {}
_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_FLOOR = 0.001953125
_CEIL = 448.0


def set_mode(value: str) -> None:
    global _MODE
    if value == "nvfp4":
        value = "fp4"
    if value not in ("off", "int8", "fp8", "fp4"):
        raise ValueError(f"low-bit mm mode {value!r} is not off/nvfp4/int8/fp8")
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
        sf = _e4m3_scale(xf.abs().amax(dim=1))
        code = _e2m1_codes(xf, sf.unsqueeze(1))
        out = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous()
        kb4 = k // 64
        total = ((m + 127) // 128) * kb4 * 512
        scale = torch.zeros(total, dtype=torch.float8_e4m3fn, device=x.device)
        r = torch.arange(m, device=x.device)
        base = (r // 128) * (kb4 * 512) + (r % 32) * 16 + ((r % 128) // 32) * 4
        idx = (
            base.unsqueeze(1).unsqueeze(2)
            + (torch.arange(kb4, device=x.device) * 512).view(1, kb4, 1)
            + torch.arange(4, device=x.device).view(1, 1, 4)
        ).reshape(-1)
        scale.index_put_((idx,), sf.repeat_interleave(kb4 * 4).to(torch.float8_e4m3fn))
        return out.view(torch.float4_e2m1fn_x2), scale
    if kind == "int8":
        s = (xf.abs().amax(dim=1) / 127.0).clamp_min(1e-12)
        v = xf / s.unsqueeze(1)
        q = (torch.sign(v) * torch.floor(v.abs() + 0.5)).clamp(-127.0, 127.0)
        return q.to(torch.int8), s
    if kind == "fp8":
        s = (xf.abs().amax(dim=1) / 448.0).clamp_min(1e-12)
        return (xf / s.unsqueeze(1)).to(torch.float8_e4m3fn), s
    raise ValueError(f"no quantiser for {kind!r}")


if True:  # kernels decorated at import; Triton is a hard dependency here
    import triton
    import triton.language as tl

    @triton.jit
    def _quant_fp4_kernel(
        X, OUT, SC, K: tl.constexpr, BLOCK: tl.constexpr, KB4: tl.constexpr, KB4P: tl.constexpr
    ):
        """Per-row e4m3 scale (ceil 448, floor 2^-9), e2m1 nibbles, tiled scale layout."""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        keep = cols < K
        x = tl.load(X + row * K + cols, mask=keep, other=0.0).to(tl.float32)
        step = tl.maximum(tl.max(tl.abs(x)) * (1.0 / 6.0), 1e-8)
        s8 = tl.minimum(step, 448.0).to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32), 0.001953125)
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
        base = (row // 128) * (KB4 * 512) + (row % 32) * 16 + ((row % 128) // 32) * 4
        kg = tl.arange(0, KB4P)
        lane = tl.arange(0, 4)
        tl.store(
            SC + base + kg[:, None] * 512 + lane[None, :],
            sf + tl.zeros((KB4P, 4), tl.float32),
            mask=kg[:, None] < KB4,
        )

    @triton.jit
    def _quant_i8_kernel(X, OUT, SC, K: tl.constexpr, BLOCK: tl.constexpr):
        """Per-row int8 codes (round-half-away, clamp +-127) and fp32 scale."""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        keep = cols < K
        x = tl.load(X + row * K + cols, mask=keep, other=0.0).to(tl.float32)
        s = tl.maximum(tl.max(tl.abs(x)) * (1.0 / 127.0), 1e-12)
        v = x / s
        q = tl.where(v >= 0.0, tl.floor(v + 0.5), -tl.floor(-v + 0.5))
        q = tl.maximum(tl.minimum(q, 127.0), -127.0)
        tl.store(OUT + row * K + cols, q.to(tl.int8), mask=keep)
        tl.store(SC + row, s)

    @triton.jit
    def _quant_fp8_kernel(X, OUT, SC, K: tl.constexpr, BLOCK: tl.constexpr):
        """Per-row e4m3 codes and fp32 scale (amax/448)."""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        keep = cols < K
        x = tl.load(X + row * K + cols, mask=keep, other=0.0).to(tl.float32)
        s = tl.maximum(tl.max(tl.abs(x)) * (1.0 / 448.0), 1e-12)
        tl.store(OUT + row * K + cols, (x / s).to(tl.float8e4nv), mask=keep)
        tl.store(SC + row, s)

    @triton.jit
    def _fill_scale_kernel(OUT, W, N, BLOCK: tl.constexpr):
        """Fill scale_b tile with the device scalar (floored): no host read in a capture."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        w = tl.maximum(tl.load(W).to(tl.float32), 0.001953125)
        tl.store(OUT + offs, w, mask=offs < N)


def clear_quantised() -> None:
    _PACKS.clear()


def _quantised(x: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    """quantise once per live activation (weakref key); dw-armed fp4 also writes the dw pack."""
    key = id(x)
    entry = _PACKS.get(key)
    if entry is not None and entry[0]() is x and entry[1] == x._version and entry[2] == kind:
        return entry[3], entry[4]
    from . import fp4_bwd

    flat = x.reshape(-1, x.shape[-1])
    pair = None
    if kind == "fp4" and x.requires_grad and fp4_bwd.dw_armed():
        pair = fp4_bwd.quantise_pair(flat)
    if pair is None:
        codes, scales = quantise(flat, kind)
    else:
        codes, scales, tcodes, tscales = pair
        fp4_bwd.put_tpack(x, tcodes, tscales)
        _bump("quantise_pair")
    if pair is None:
        _bump(f"quantise_{kind}")
    _PACKS[key] = (
        weakref.ref(x, lambda _ref, k=key: _PACKS.pop(k, None)),
        x._version,
        kind,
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

    total = ((rows + 127) // 128) * (kdim // 64) * 512

    def build() -> torch.Tensor:
        table = torch.empty((total,), dtype=torch.float8_e4m3fn, device=shadow.device)
        _fill_scale_kernel[((total + 4095) // 4096,)](table, scale, total, BLOCK=4096)
        return table

    return quant.cached_read(module, f"lowbit/{tag}/{slot}", (shadow, scale), build)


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
    if kind == "int8":
        out = torch.empty((m, k), dtype=torch.int8, device=x.device)
        scale = torch.empty((m,), dtype=torch.float32, device=x.device)
        _quant_i8_kernel[(m,)](xc, out, scale, k, block, num_warps=max(4, block // 256))
        return out, scale
    if kind == "fp8":
        out = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
        scale = torch.empty((m,), dtype=torch.float32, device=x.device)
        _quant_fp8_kernel[(m,)](xc, out, scale, k, block, num_warps=max(4, block // 256))
        return out, scale
    raise ValueError(f"no quantiser for {kind!r}")


def weight_codes(t: torch.Tensor, kind: str) -> torch.Tensor:
    """Ternary int8 code -> _scaled_mm/_int_mm operand. Exact: {-1,0,+1} on every grid."""
    if kind == "fp4":
        nib = ((t != 0).to(torch.uint8) << 1) | ((t < 0).to(torch.uint8) << 3)
        return (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8).view(torch.float4_e2m1fn_x2)
    if kind == "fp8":
        return t.to(torch.float8_e4m3fn)
    return t.contiguous()


def prepare(model: Any) -> int:
    """Repack every low-bit weight once at step top (graph replay cache-hits the rest)."""
    clear_quantised()
    from . import fp4_bwd, quant

    fp4_bwd.clear_tpacks()
    if not enabled():
        return 0
    quant.begin_step_code_cache()
    built = 0
    for module in model.modules():
        for slot, (shadow, transpose) in getattr(module, "_lowbit_slots", {}).items():
            t = _int8_codes(module, shadow, slot, transpose, force=True)
            _packed(module, shadow, t, _MODE, slot, force=True)
            _dtype_codes(module, shadow, t, torch.bfloat16, slot, force=True)
            if _MODE == "fp4":
                _weight_scale(
                    module, slot, shadow, _module_scale(module, slot), t.shape[0], t.shape[1]
                )
                if _bwd_dx() and t.shape[0] % 64 == 0 and t.shape[1] % 64 == 0:
                    _dx_pair(module, shadow, t, slot, force=True)
            built += 1
    return built


class _LowBitLinear(torch.autograd.Function):
    """Forward low-bit; backward dense products (or fp4 dx/dw when armed) = STE grads.

    Deferred + dw_fp4: scale grad is NOT sum(dt*code) (cancellation on quantised
    dt); stashed dense identity sum(g*(x@code^T)) via quant.stash_dscale.
    Deferred without dw_fp4: scale_grads recomputes from shadow.grad. Else direct.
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
        out = _matmul(x, packed, scale, weight_scale, kind, code.shape[0])
        _bump("calls")
        _STATS["flops"] = _STATS.get("flops", 0) + 2 * x.numel() * code.shape[0]
        ctx.save_for_backward(x, code, scale)
        ctx.kind = kind
        ctx.transpose = transpose
        ctx.dx_pack = dx_pack
        ctx.dx_scale = dx_scale
        ctx.module = module
        ctx.slot = slot
        _bump(kind)
        if out._base is not None:
            out = out.clone()
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[Any, ...]:
        from . import fp4_bwd, quant

        quant.note_ste_backward()
        x, code, scale = ctx.saved_tensors
        k = x.shape[-1]
        n = code.shape[0]
        g = grad.reshape(-1, n)
        xf = x.reshape(-1, k)
        fp4 = ctx.kind == "fp4"
        m = g.shape[0]
        padded = 0
        if fp4 and (_bwd_dx() or _bwd_dw()) and m % 64:
            padded = 64 - m % 64
            g = torch.cat((g, g.new_zeros((padded, g.shape[1]))))
            xf = torch.cat((xf, xf.new_zeros((padded, xf.shape[1]))))
            _bump("bwd_pad")
        if fp4 and ctx.dx_pack is not None:
            gp, gs = fp4_bwd.quantise_rows(g, ctx.module, "dx")
            dx = torch._scaled_mm(
                gp, ctx.dx_pack.t(), scale_a=gs, scale_b=ctx.dx_scale, out_dtype=grad.dtype
            )
            dx = fp4_bwd.unscale(dx, ctx.module, "dx")
            fp4_bwd.step(ctx.module, "dx")
            _bump("bwd_dx_fp4")
            _flops("flops_bwd_dx_fp4", 2 * g.shape[0] * n * k)
        else:
            dx = (g @ code.to(g.dtype)) * scale.to(g.dtype)
            _bump("bwd_dx_dense")
            _flops("flops_bwd_dx_dense", 2 * g.shape[0] * n * k)
        dx = dx[:m].reshape(x.shape)
        dw_fp4 = False
        if fp4 and _bwd_dw() and n % 64 == 0 and k % 64 == 0 and g.shape[0] % 64 == 0:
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
        if quant.deferred():
            dscale = None
            if dw_fp4 and ctx.module is not None:
                quant.stash_dscale(
                    ctx.module,
                    getattr(ctx, "slot", "w"),
                    scale,
                    torch.sum(
                        g * (xf.to(g.dtype) @ code.to(g.dtype).t()), dtype=torch.float32
                    ).reshape(scale.shape),
                )
        elif dw_fp4:
            dscale = torch.sum(g * (xf.to(g.dtype) @ code.to(g.dtype).t()), dtype=torch.float32)
        else:
            dscale = torch.sum(dt * code.to(dt.dtype), dtype=torch.float32)
        if ctx.transpose:
            dt = dt.t()
        return (
            dx,
            dt.to(code.dtype),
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
    kind: str,
    n: int,
) -> torch.Tensor:
    if kind == "int8":
        codes, s = _quantised(x, "int8")
        acc = torch._int_mm(codes, packed)
        out = acc.to(x.dtype) * s.to(x.dtype).unsqueeze(-1)
        out = out * scale.to(x.dtype)
    elif kind == "fp8":
        codes, s = _quantised(x, "fp8")
        sb = torch.full((1, n), 1.0, dtype=torch.float32, device=x.device)
        sb.mul_(scale.float())
        out = torch._scaled_mm(
            codes, packed.t(), scale_a=s.unsqueeze(-1), scale_b=sb, out_dtype=x.dtype
        )
    else:
        codes, blocked = _quantised(x, "fp4")
        out = torch._scaled_mm(
            codes, packed.t(), scale_a=blocked, scale_b=weight_scale, out_dtype=x.dtype
        )
    return out.reshape(*x.shape[:-1], n)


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
        w = weight_codes(t, kind)
        return w.t().contiguous() if kind == "int8" else w

    return quant.cached_read(module, f"lowbit/w/{kind}/{slot}", (shadow,), build, force)


def _dx_pair(
    module: Any, shadow: torch.Tensor, t: torch.Tensor, slot: str, force: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """dx weight pack (down N) + tiled scalar, cached. Exact (ternary on e2m1)."""
    from . import fp4_bwd, quant

    pack = quant.cached_read(
        module, f"lowbit/dx/{slot}", (shadow,), lambda: fp4_bwd.weight_pack(t), force
    )
    return pack, _weight_scale(
        module, slot, shadow, _module_scale(module, slot), t.shape[1], t.shape[0], tag="sbdx"
    )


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

    Dispatch contract: dx armed here when shapes tile at %64; dx+graph refusal
    is enforced at config load (trainer/validate), never inside this dispatch.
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
    code = _dtype_codes(module, shadow, t, x.dtype, slot)
    weight_scale = (
        _weight_scale(module, slot, shadow, scale, code.shape[0], k) if kind == "fp4" else packed
    )
    dx_pack = dx_scale = None
    if kind == "fp4" and _bwd_dx() and code.shape[0] % 64 == 0 and k % 64 == 0:
        dx_pack, dx_scale = _dx_pair(module, shadow, t, slot)
    return cast(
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
