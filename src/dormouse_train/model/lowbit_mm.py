"""The hardware low-bit matmul: nvfp4, fp8 or int8 in the forward, bf16 in the backward.

`set_backward` optionally runs either of the backward's two products four-bit too;
`fp4_bwd` owns the two operand packs that costs, and the dense bf16 pair stays the
default.

WHY THE FORWARD IS THE TARGET. Every projection in this stack reads ternary weights, so
`functional.linear(x, scale·code)` runs a bf16 GEMM whose weight operand carries two bits
of information. On SM120 the tensor core can read a 4-bit operand at 4x the bf16 rate and
an 8-bit one at 2x, and `torch._scaled_mm` / `torch._int_mm` reach both without a custom
kernel. This module makes the forward use them; the backward stays bf16, which is what
keeps the gradient equal to the dense path's to within the quantiser's own error.

THE WEIGHT IS EXACT. A ternary code is one of `{-1, 0, +1}`, and every one of the three is
representable exactly in int8, in fp8 e4m3 and in nvfp4's e2m1 grid (as `2, 0, 10` with the
module's scalar in the GEMM's `scale_b`). So the weight operand contributes no error at
all; the only quantisation in the path is the activation's, one scale per 16 values.

THE ACTIVATION SCALE IS PER TOKEN, NOT PER TENSOR. A transformer activation is heavy
tailed, so one scale for the whole tile spends its range on the outlier channel and
quantises everything else to a couple of levels. One scale per row costs the epilogue
nothing: `_scaled_mm` applies it in the GEMM's own epilogue, so the dequant is not a
second pass over the output the way an int8 `_int_mm` plus a multiply would be.

WHY THE INT8 PATH IS NOT THE SHIPPED ONE. `torch._int_mm` returns int32 accumulators, and
turning those into bf16 at `scale` costs a full read and write of the output: measured
98 TFLOPS end to end against 604 for nvfp4 on the same shape. The 8-bit path is the one
that "must work" and it does; it is just not the fastest thing on this card.
"""

#: Triton's decorator and kernels are untyped by construction: py.typed stops at the
#: launch, and every kernel argument is a pointer or a constexpr.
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
    "register_fused_pack",
    "set_backward",
    "set_mode",
    "set_stats",
    "stats",
    "ternary_linear",
]

#: `off`, `int8`, `fp8` or `fp4`. Set once per process by the entry point that wants it.
_MODE = "off"

#: Which of the backward's two products run four-bit: `off`, `dx`, `dw` or `both`.
#: `dx` is `g·W`, the input gradient; `dw` is `gᵀ·x`, the weight gradient.
_BWD = "off"

#: Per-mode counters, so a run can prove the path was taken instead of assumed.
_STATS: dict[str, int] = {}


def set_mode(value: str) -> None:
    """Choose the forward's arithmetic; `off` is the dense bf16 read.

    `nvfp4` is the config's name for the e2m1 path; `fp4` is accepted because the
    measured reports and the early tooling use it.
    """
    global _MODE
    if value == "nvfp4":
        value = "fp4"
    if value not in ("off", "int8", "fp8", "fp4"):
        raise ValueError(f"low-bit mm mode {value!r} is not off/nvfp4/int8/fp8")
    _MODE = value


def mode() -> str:
    """Return the arithmetic in force, so a caller can key a cache on it."""
    return _MODE


def enabled() -> bool:
    """Whether the low-bit forward is on at all."""
    return _MODE != "off"


def set_backward(value: str) -> None:
    """Choose how much of the backward runs four-bit; `off` is the dense bf16 pair."""
    global _BWD
    if value == "nvfp4":
        value = "both"
    if value not in ("off", "dx", "dw", "both"):
        raise ValueError(f"low-bit backward {value!r} is not off/dx/dw/both")
    _BWD = value


def backward_mode() -> str:
    """Which backward products are four-bit, so a caller can name the arm."""
    return _BWD


def _bwd_dx() -> bool:
    return _BWD in ("dx", "both")


def _bwd_dw() -> bool:
    return _BWD in ("dw", "both")


def set_stats(enabled_flag: bool) -> None:
    """Reset the counters; a run reads them back with `stats()`."""
    _STATS.clear()
    _STATS["on"] = 1 if enabled_flag else 0


def stats() -> dict[str, int]:
    """Calls per path since the last reset: the proof that the branch ran."""
    return dict(_STATS)


def take_stats() -> dict[str, int]:
    """Return the counters and clear them, so a caller counts each step once."""
    out = dict(_STATS)
    _STATS.clear()
    return out


def _bump(key: str) -> None:
    _STATS[key] = _STATS.get(key, 0) + 1


def _flops(key: str, value: int) -> None:
    """Accumulate the 2MNK a GEMM path actually executed, measured at the call site."""
    _STATS[key] = _STATS.get(key, 0) + int(value)


if True:  # the kernels are decorated at import; Triton is a hard dependency here
    import triton
    import triton.language as tl

    @triton.jit
    def _quant_fp4_kernel(
        X, OUT, SC, K: tl.constexpr, BLOCK: tl.constexpr, KB4: tl.constexpr, KB4P: tl.constexpr
    ):
        """One row: per-token e4m3 scale, e2m1 nibbles, two per byte, low nibble first.

        The scale the GEMM will multiply by is `amax/6`, rounded to e4m3 here; the codes
        are then divided by that ROUNDED value. That matters: an e4m3 scale carries
        three mantissa bits, so quantising against the unrounded step and applying the
        rounded one would put a 3% systematic error on every row, larger than the
        four-bit quantiser's own noise.

        The weight's learnable scale is NOT folded in here. It travels in the GEMM's
        `scale_b` buffer instead, which is what lets two projections that read the same
        normalised activation share one set of codes.
        """
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        keep = cols < K
        x = tl.load(X + row * K + cols, mask=keep, other=0.0).to(tl.float32)
        step = tl.maximum(tl.max(tl.abs(x)) * (1.0 / 6.0), 1e-8)
        s8 = step.to(tl.float8e4nv)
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
        #: Write the scale straight into the 128x4-tiled layout the GEMM reads, so the
        #: per-token vector never has to be permuted on the host side per call.
        base = (row // 128) * (KB4 * 512) + (row % 32) * 16 + ((row % 128) // 32) * 4
        kg = tl.arange(0, KB4P)
        lane = tl.arange(0, 4)
        #: The CLAMPED scale, not the raw e4m3 rounding. When the row's amax/6 rounds
        #: down to zero in e4m3 (any row below 0.00586), the divisor was clamped to
        #: 2^-9 while the stored scale stayed 0, so the GEMM multiplied the whole row by
        #: zero. A test at `tests/test_lowbit_scale_floor.py` reproduces it.
        sf32 = sf
        tl.store(
            SC + base + kg[:, None] * 512 + lane[None, :],
            sf32 + tl.zeros((KB4P, 4), tl.float32),
            mask=kg[:, None] < KB4,
        )

    @triton.jit
    def _quant_i8_kernel(X, OUT, SC, K: tl.constexpr, BLOCK: tl.constexpr):
        """One row: per-token int8 codes and the fp32 scale they were divided by."""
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
        """One row: per-token e4m3 codes and the fp32 scale they were divided by."""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        keep = cols < K
        x = tl.load(X + row * K + cols, mask=keep, other=0.0).to(tl.float32)
        s = tl.maximum(tl.max(tl.abs(x)) * (1.0 / 448.0), 1e-12)
        tl.store(OUT + row * K + cols, (x / s).to(tl.float8e4nv), mask=keep)
        tl.store(SC + row, s)

    @triton.jit
    def _fill_scale_kernel(OUT, W, N, BLOCK: tl.constexpr):
        """Write one scalar into every entry of the GEMM's tiled `scale_b` buffer.

        The scalar is read on the device, so no host read sits inside a capture, and one
        launch replaces the `ones` + `mul_` + `to` chain a builder would pay per step.
        """
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        #: The same e4m3 floor the activation scale uses: a weight scale below it is
        #: already dead (its matrix would round to zero), and 0 is not a scale.
        w = tl.maximum(tl.load(W).to(tl.float32), 0.001953125)
        tl.store(OUT + offs, w, mask=offs < N)


#: The forward's quantised activations, keyed on the tensor the projections share. A
#: block's FFN runs `gate(x)` and `up(x)` on the same normalised tensor, so the second
#: projection reads the first one's codes instead of paying the quantiser again, and a
#: KDA block's `project`/`gate` share the other one. The key is the tensor's identity
#: and version, not its storage: a view rebuilt per call would never match. The entry
#: holds a weak reference, so the pack dies with the activation it describes and a
#: recycled address cannot serve stale codes; the cached payload is the fp4 codes plus
#: one e4m3 scale per 16 values, five eighths of a byte per element, not the bf16
#: activation the cache is keyed on.
_PACKS: dict[int, tuple[Any, int, str, torch.Tensor, torch.Tensor]] = {}


def clear_quantised() -> None:
    """Forget every quantised activation: the step that produced them is over."""
    _PACKS.clear()


def register_fused_pack(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> None:
    """Publish a producer fused pack (norm+quantise) under `_quantised`'s key for `x`.

    Same entry shape and weakref lifetime as the `_quantised` builders, so the first
    projection that reads `x` hits the pack the norm epilogue already wrote.
    """
    key = id(x)
    _PACKS[key] = (
        weakref.ref(x, lambda _ref, k=key: _PACKS.pop(k, None)),
        x._version,
        "fp4",
        codes,
        scales,
    )


def _quantised(x: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    """`quantise`, once per activation while the projections that read it are alive.

    With the dw arm armed, the one pass that packs the forward's A operand also
    writes the pack the backward's `gᵀ·x` reads, and publishes it for that backward.
    """
    key = id(x)
    entry = _PACKS.get(key)
    if entry is not None and entry[0]() is x and entry[1] == x._version and entry[2] == kind:
        return entry[3], entry[4]
    from . import fp4_bwd

    flat = x.reshape(-1, x.shape[-1])
    pair = None
    #: `x.requires_grad` and not `is_grad_enabled()`: the quantiser runs inside the
    #: projection's `Function.forward`, where grad mode is already off, but the
    #: activation still carries the flag that says a backward will read this pack.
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
    """The learnable scale that belongs to one of a module's ternary slots."""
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
    """The module's learnable scale, written into the tiled `scale_b` buffer the GEMM reads.

    A ternary code is exactly ±1, so the module's scalar is the whole of the weight's
    contribution: it multiplies every output element. Keeping it out of the activation's
    quantiser is what makes one set of codes reusable by the second projection that
    reads the same tensor. `scale_b` is e4m3 by the GEMM's contract, so the scalar is
    rounded to its grid here, once per weight version rather than once per call.
    """
    from . import quant

    total = ((rows + 127) // 128) * (kdim // 64) * 512

    def build() -> torch.Tensor:
        table = torch.empty((total,), dtype=torch.float8_e4m3fn, device=shadow.device)
        _fill_scale_kernel[((total + 4095) // 4096,)](table, scale, total, BLOCK=4096)
        return table

    return quant.cached_read(module, f"lowbit/{tag}/{slot}", (shadow, scale), build)


def _pow2(k: int) -> int:
    return 1 << max(0, (k - 1).bit_length())


def quantise(x: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    """`x [M, K]` fp/bf16 → (codes, per-token scale) in `kind`'s format.

    One Triton program per row: the amax reduction and the rounding both happen in the
    tile's registers, so the activation is read once and never written in fp32.
    """
    m, k = x.shape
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
    """A `(N, K)` ternary int8 code → the operand `_scaled_mm`/`_int_mm` reads.

    A ternary code is exactly `1.0`, `0.0` or `-1.0`, and e2m1, e4m3 and int8 all hold
    those three values exactly, so the weight operand contributes no error. What is
    left of the module's learnable scale travels in `scale_b`, which is why one packed
    activation can serve two projections with different scales.
    """
    if kind == "fp4":
        #: `+1 -> 2 (0010)`, `-1 -> 10 (1010)`, `0 -> 0`, built arithmetically: the masked
        #: assigns this replaces were two boolean index_puts over the whole matrix.
        nib = ((t != 0).to(torch.uint8) << 1) | ((t < 0).to(torch.uint8) << 3)
        return (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8).view(torch.float4_e2m1fn_x2)
    if kind == "fp8":
        return t.to(torch.float8_e4m3fn)
    return t.contiguous()


def prepare(model: Any) -> int:
    """Repack every low-bit weight once, at the top of the step; return how many.

    A CUDA graph replays kernels, so the default path rebuilds each weight's code on
    every call: 277 calls a step against 7 distinct matrices. This runs the same
    builders once per replay instead, at the top of the captured step, and leaves the
    per-call path a cache hit. Eager runs already cache per weight version, so this
    returns without doing anything there.
    """

    clear_quantised()
    from . import fp4_bwd, quant

    fp4_bwd.clear_tpacks()
    if not enabled():
        return 0
    #: One generation per step: the `force` builds below stamp it, and the per-call
    #: builders hit it instead of rebuilding at every projection (see `quant._step_cache`).
    quant.begin_step_code_cache()
    built = 0
    for module in model.modules():
        for slot, (shadow, transpose) in getattr(module, "_lowbit_slots", {}).items():
            t = _int8_codes(module, shadow, slot, transpose, force=True)
            _packed(module, shadow, t, _MODE, slot, force=True)
            #: The backward reads the code as a bf16 operand; casting it once per step
            #: here is one launch per weight instead of one per projection call (364 a
            #: step at seq 512), and the graph records the one.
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
    """Forward in `kind`'s arithmetic, backward in the dense bf16 the shadow expects.

    The gradient is the dense path's: `dx = g·W` and `dW = gᵀ·x` are the same products
    autograd would have built for `functional.linear`, so quantisation touches the
    forward value only, and the shadow and the scale receive exactly the gradients a
    straight-through estimator defines for them.

    With `_BWD` set, either product runs as a four-bit `_scaled_mm` instead: `dx` reads
    the weight's row-pair pack (exact, ternary), `dW` quantises both of its activation
    operands down the sequence axis. `dW`'s output is fp32, which is where the STE
    gradient is formed; `dx` keeps the module's scalar in `scale_b`.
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
        """Run the projection through the tensor core at `kind`'s width."""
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
        #: `torch._scaled_mm` can hand back a view of its output buffer, and autograd
        #: forbids a custom Function returning a view that a caller later writes in place
        #: ("Output 0 of _LowBitLinear is a view and is being modified inplace"). The dense
        #: branch returns a fresh product, so only the view needs a copy.
        if out._base is not None:
            out = out.clone()
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[Any, ...]:
        """`g·W` for the input and `gᵀ·x` for the weight, dense or four-bit."""
        from . import fp4_bwd, quant

        quant.note_ste_backward()
        x, code, scale = ctx.saved_tensors
        k = x.shape[-1]
        n = code.shape[0]
        g = grad.reshape(-1, n)
        xf = x.reshape(-1, k)
        fp4 = ctx.kind == "fp4"
        #: A ragged window leaves M off 64 (648 = 8x81 on the SFT shapes) and both fp4
        #: packs need it. Zero rows add nothing to either product, so pad the pair, run
        #: the same GEMM, and slice the padding back off. The aligned arm pads nothing.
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
        #: A padded window keeps the fp4 dw arm: `g`/`xf` already carry the zero rows
        #: (added above for dx), and zero rows contribute nothing to `gᵀ·x`, so the
        #: product is the dense one on the real rows. The pack cannot take the
        #: producer's tpack (the padded copy is a new tensor), so it repacks.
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
        #: When the dw arm ran four-bit, `sum(dt * code)` amplifies dt's quantiser
        #: error by cancellation (the dense sum is a small residual of large
        #: cancelling terms; measured rel. err. up to 38x on scalar scales at init,
        #: sign flips included), so the scale gradient reads a dense `dt` instead:
        #: one extra GEMM in dw mode, the same size as the `x @ code^T` identity it
        #: replaces. The identity is exact in real arithmetic but its bf16
        #: intermediate (`g * (x @ code^T)`, rounded elementwise) rounds
        #: independently of the reference `sum(dt * code)`: both deviate from the
        #: fp64 sum by their own bf16 GEMM rounding, which on a small-|sum| draw
        #: is a double-digit relative error (measured: exact 2577.46, identity
        #: -147, dense route +347). Recomputing `dt` densely and summing
        #: `dt * code` is the reference computation itself, bit for bit. Under
        #: `deferred_scale()` that sum is stashed per (module, slot) for
        #: `quant.scale_grads` to consume, gated on exactly `dw_fp4` above: fp4
        #: forward, dw/both backward, widths on 64 (the padded rows included).
        if quant.deferred():
            dscale = None
            if dw_fp4 and ctx.module is not None:
                dense_dt = g.t() @ xf.to(g.dtype)
                quant.stash_dscale(
                    ctx.module,
                    getattr(ctx, "slot", "w"),
                    scale,
                    torch.sum(dense_dt * code.to(dense_dt.dtype), dtype=torch.float32).reshape(
                        scale.shape
                    ),
                )
        elif dw_fp4:
            dense_dt = g.t() @ xf.to(g.dtype)
            dscale = torch.sum(dense_dt * code.to(dense_dt.dtype), dtype=torch.float32)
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
    """`x @ (scale·w)ᵀ` with `w` in `kind`'s format, in one tensor-core call plus epilogue."""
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
            codes,
            packed.t(),
            scale_a=blocked,
            scale_b=weight_scale,
            out_dtype=x.dtype,
        )
    return out.reshape(*x.shape[:-1], n)


def _int8_codes(
    module: Any, shadow: torch.Tensor, slot: str, transpose: bool, force: bool = False
) -> torch.Tensor:
    """`(N, K)` ternary code as int8 `{-1, 0, +1}`, cached per weight version.

    `transpose` is for the factorised FFN, whose parameters are stored `(in, rank)` and
    `(rank, out)`: the GEMM wants `(out, in)`, and paying the transpose once per weight
    version is cheaper than paying it on every token.
    """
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
    """The ternary code as the backward's bf16 operand, cached per weight version.

    The backward reads `code` twice (for `dx` and for the scale's gradient), and the
    cast from int8 is weight-sized: paying it per projection call was 364 launches a
    step at seq 512, one of the three largest sources of extra work in the arm.
    """
    from . import quant

    return quant.cached_read(
        module, f"lowbit/c/{slot}/{dtype}", (shadow,), lambda: t.to(dtype), force
    )


def _packed(
    module: Any,
    shadow: torch.Tensor,
    t: torch.Tensor,
    kind: str,
    slot: str,
    force: bool = False,
) -> torch.Tensor:
    """The weight operand in `kind`'s format, cached per weight version."""
    from . import quant

    def build() -> torch.Tensor:
        w = weight_codes(t, kind)
        return w.t().contiguous() if kind == "int8" else w

    return quant.cached_read(module, f"lowbit/w/{kind}/{slot}", (shadow,), build, force)


def _dx_pair(
    module: Any, shadow: torch.Tensor, t: torch.Tensor, slot: str, force: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """The dx weight operand and its tiled scalar, cached per weight version.

    `_packed` packs the weight down K because the forward contracts over K; `dx = g·W`
    contracts over N, so the byte holds two adjacent output rows instead. Both are
    exact: the code is ternary and the scalar rides in `scale_b`.
    """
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
    """The projection in the hardware's width, or `None` when this call cannot use it.

    Refused for a bias (the model's big matrices have none), for a width the tensor core
    cannot tile, and off the card. A refusal is a fall back to the dense read, not an
    error: the arm is an optimisation and a shape it cannot serve is not a bug in it.
    """
    kind = _MODE
    if kind == "off" or not x.is_cuda or bias is not None:
        return None
    k = x.shape[-1]
    if k % 16 or shadow.shape[0] % 16 or (shadow.shape[0] < 128 and shadow.shape[0] % 64):
        return None
    #: The fp4 scale buffer is tiled as one 4-scale group per 64 columns; a narrower K
    #: would allocate an empty `_scaled_mm` scale and fail inside the GEMM.
    if kind == "fp4" and k % 64:
        return None
    if x.dtype not in (torch.bfloat16, torch.float16):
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
