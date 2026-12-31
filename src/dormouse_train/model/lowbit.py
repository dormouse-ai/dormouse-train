"""FP4 (E2M1, group-32) weight arm: a format around ternary.

Shadows stay fp32/bf16 for the optimizer; forwards read codes only. E2M1 levels
0,.5,1,1.5,2,3,4,6 (sign in bit 3), the grid NVIDIA's NVFP4 blog lists. The binary arm
(no shipped config can select it) lives in sandbox/dormouse_sandbox/quant_variants.py.
"""

# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional

from . import packed
from .quant import cached_read, note_ste_backward

__all__ = [
    "E2M1_LEVELS",
    "INT4_GROUP",
    "NVFP4_FLOOR",
    "NVFP4_GROUP",
    "NativeInt4Linear",
    "NativeNvfp4Linear",
    "dequant_int4_into",
    "dequant_nvfp4_into",
    "int4_quantized",
    "native_int4ize",
    "native_nvfp4ize",
    "nvfp4_quantized",
    "refresh_int4",
    "refresh_nvfp4",
]

INT4_GROUP = 32
NVFP4_GROUP = 16
NVFP4_FLOOR = 0.001953125
E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_BF16_EPS = float(torch.tensor(1e-8, dtype=torch.bfloat16).item())
_INT4_BLOCK_ROWS = 16
_NVFP4_BLOCK_ROWS = 32

if True:  # Triton is a hard dependency (CUDA fast path; CPU/fp32 stays torch)
    import triton
    import triton.language as tl

    @triton.jit
    def _int4_dequant_kernel(
        SHADOW,
        LEVELS,
        OUT,
        N_GROUPS,
        EPS,
        BLOCK_ROWS: tl.constexpr,
    ):
        """bf16 group-32 E2M1 quant: amax/6 scale, argmin distance, sign*level*scale."""
        pid = tl.program_id(0)
        g = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        mask = g < N_GROUPS
        offs = g[:, None] * 32 + tl.arange(0, 32)[None, :]
        x = tl.load(SHADOW + offs, mask=mask[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        s = (amax / 6.0).to(tl.bfloat16).to(tl.float32)
        s = tl.where(s < EPS, EPS, s)
        n = (x / s[:, None]).to(tl.bfloat16).to(tl.float32)
        a = tl.abs(n)
        best = tl.zeros((BLOCK_ROWS, 32), dtype=tl.float32)
        best_d = tl.full((BLOCK_ROWS, 32), 3.4028234663852886e38, dtype=tl.float32)
        for i in tl.static_range(0, 8):
            lv = tl.load(LEVELS + i).to(tl.float32)
            d = tl.abs((a - lv).to(tl.bfloat16).to(tl.float32))
            take = d < best_d
            best_d = tl.where(take, d, best_d)
            best = tl.where(take, lv, best)
        sign = tl.where(x > 0.0, 1.0, tl.where(x < 0.0, -1.0, 0.0))
        out = ((sign * best) * s[:, None]).to(tl.bfloat16)
        tl.store(OUT + offs, out, mask=mask[:, None])


def _int4_ready(shadow: torch.Tensor, levels: torch.Tensor) -> bool:
    """CUDA bf16 fast-path check: same dtype as the bf16 training weights."""
    return (
        shadow.is_cuda
        and shadow.dtype == torch.bfloat16
        and shadow.is_contiguous()
        and shadow.numel() > 0
        and shadow.numel() % INT4_GROUP == 0
        and levels.is_cuda
        and levels.dtype == torch.bfloat16
        and levels.is_contiguous()
        and levels.numel() == len(E2M1_LEVELS)
    )


def _int4_launch(shadow: torch.Tensor, levels: torch.Tensor, out: torch.Tensor) -> None:
    groups = shadow.numel() // INT4_GROUP
    grid = ((groups + _INT4_BLOCK_ROWS - 1) // _INT4_BLOCK_ROWS,)
    _int4_dequant_kernel[grid](
        shadow, levels, out, groups, _BF16_EPS, BLOCK_ROWS=_INT4_BLOCK_ROWS, num_warps=4
    )


def dequant_int4_into(shadow: torch.Tensor, levels: torch.Tensor, out: torch.Tensor) -> bool:
    """Write the bf16 E2M1 read into `out`; False when the fast path does not apply."""
    if not (
        _int4_ready(shadow, levels)
        and out.is_cuda
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
        and out.shape == shadow.shape
    ):
        return False
    _int4_launch(shadow, levels, out)
    return True


if True:  # NVFP4 weight kernel beside the group-32 one; same E2M1 grid, E4M3 per-16 scale

    @triton.jit
    def _nvfp4_dequant_kernel(
        SHADOW,
        OUT,
        N_GROUPS,
        BLOCK_ROWS: tl.constexpr,
    ):
        """bf16 per-16 E2M1 quant: e4m3(amax/6) scale floored 2^-9, nearest level."""
        pid = tl.program_id(0)
        g = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        mask = g < N_GROUPS
        offs = g[:, None] * 16 + tl.arange(0, 16)[None, :]
        x = tl.load(SHADOW + offs, mask=mask[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        step = tl.maximum(tl.div_rn(amax, 6.0), 1e-8)
        s8 = tl.minimum(step, 448.0).to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32), 0.001953125)
        v = tl.div_rn(x, sf[:, None])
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
        out = (sign * lvl * sf[:, None]).to(tl.bfloat16)
        tl.store(OUT + offs, out, mask=mask[:, None])


def _nvfp4_ready(shadow: torch.Tensor) -> bool:
    """CUDA bf16 fast-path check for per-16 NVFP4 weights."""
    return (
        shadow.is_cuda
        and shadow.dtype == torch.bfloat16
        and shadow.is_contiguous()
        and shadow.numel() > 0
        and shadow.numel() % NVFP4_GROUP == 0
    )


def _nvfp4_launch(shadow: torch.Tensor, out: torch.Tensor) -> None:
    groups = shadow.numel() // NVFP4_GROUP
    grid = ((groups + _NVFP4_BLOCK_ROWS - 1) // _NVFP4_BLOCK_ROWS,)
    _nvfp4_dequant_kernel[grid](shadow, out, groups, BLOCK_ROWS=_NVFP4_BLOCK_ROWS, num_warps=4)


def dequant_nvfp4_into(shadow: torch.Tensor, out: torch.Tensor) -> bool:
    """Write the bf16 per-16 E4M3-scale E2M1 read into `out`; False when no fast path."""
    if not (
        _nvfp4_ready(shadow)
        and out.is_cuda
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
        and out.shape == shadow.shape
    ):
        return False
    _nvfp4_launch(shadow, out)
    return True


def _nvfp4_code(shadow: torch.Tensor) -> torch.Tensor:
    """E2M1(w/s)*s per 16-group with E4M3(amax/6) floored 2^-9; no autograd."""
    shape = shadow.shape
    if shadow.numel() % NVFP4_GROUP:
        raise ValueError(
            f"NVFP4 groups of {NVFP4_GROUP} need a multiple of {NVFP4_GROUP} weights, "
            f"got {shadow.numel()}"
        )
    if _nvfp4_ready(shadow):
        out = torch.empty_like(shadow)
        _nvfp4_launch(shadow, out)
        return out
    with torch.no_grad():
        rows = shadow.detach().float().reshape(-1, NVFP4_GROUP)
        amax = rows.abs().amax(dim=1, keepdim=True)
        step = (amax / 6.0).clamp(min=1e-8, max=448.0)
        sf = step.to(torch.float8_e4m3fn).to(torch.float32).clamp_min(NVFP4_FLOOR)
        q = rows / sf
        a = q.abs()
        idx = torch.zeros_like(a, dtype=torch.long)
        for bound in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
            idx += (a > bound).long()
        levels = torch.tensor(E2M1_LEVELS, dtype=torch.float32, device=shadow.device)
        lvl = levels[idx]
        out = (torch.sign(q) * lvl * sf).to(shadow.dtype).reshape(shape)
    return out


def _int4_code(shadow: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """E2M1(w/s)*s per 32-group (s=amax/6), the four-bit read without autograd."""
    shape = shadow.shape
    if shadow.numel() % INT4_GROUP:
        raise ValueError(
            f"FP4 groups of {INT4_GROUP} need a multiple of {INT4_GROUP} weights, "
            f"got {shadow.numel()}"
        )
    if _int4_ready(shadow, levels):
        out = torch.empty_like(shadow)
        _int4_launch(shadow, levels, out)
        return out
    with torch.no_grad():
        rows = shadow.reshape(-1, INT4_GROUP)
        scale = (rows.detach().abs().amax(dim=1, keepdim=True) / 6.0).clamp_min(1e-8)
        normalised = rows / scale
        index = (normalised.detach().abs().unsqueeze(-1) - levels.view(1, 1, -1)).abs().argmin(-1)
        code = torch.gather(levels.expand(rows.shape[0], INT4_GROUP, -1), 2, index.unsqueeze(-1))
        signed = torch.sign(rows) * code.squeeze(-1)
        return (signed * scale).reshape(shape)


class _Int4STE(torch.autograd.Function):
    """Forward E2M1(w/s)*s per 32-group (s=amax/6); STE to shadow."""

    @staticmethod
    def forward(shadow: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
        return _int4_code(shadow, levels)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        pass

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        note_ste_backward()
        return grad, None


class _Nvfp4STE(torch.autograd.Function):
    """Forward E2M1(w/s)*s per 16-group with E4M3 scale; STE to shadow."""

    @staticmethod
    def forward(shadow: torch.Tensor) -> torch.Tensor:
        return _nvfp4_code(shadow)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        pass

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor]:
        note_ste_backward()
        return (grad,)


class _Int4CachedSTE(torch.autograd.Function):
    """Read a cached E2M1 code; STE sends the gradient to the shadow unchanged."""

    @staticmethod
    def forward(shadow: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
        return code

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        pass

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        note_ste_backward()
        return grad, None


def int4_quantized(shadow: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    return cast("torch.Tensor", _Int4STE.apply(shadow, levels))


def nvfp4_quantized(shadow: torch.Tensor) -> torch.Tensor:
    return cast("torch.Tensor", _Nvfp4STE.apply(shadow))


def _int4_cached(module: nn.Module, shadow: torch.Tensor) -> torch.Tensor:
    """Cached bf16 E2M1 code per weight version (rebuilt in prepare / on a new step)."""
    return cached_read(
        module,
        "int4/code/weight",
        (shadow,),
        lambda: _int4_code(shadow, cast(torch.Tensor, module.levels)),
    )


def _nvfp4_cached(module: nn.Module, shadow: torch.Tensor) -> torch.Tensor:
    """Cached bf16 per-16 E4M3-scale E2M1 read per weight version."""
    return cached_read(module, "nvfp4/code/weight", (shadow,), lambda: _nvfp4_code(shadow))


def _int4_build_into(
    module: nn.Module, shadow: torch.Tensor, existing: torch.Tensor | None
) -> torch.Tensor:
    levels = cast(torch.Tensor, module.levels)
    if existing is not None and dequant_int4_into(shadow, levels, existing):
        return existing
    return _int4_code(shadow, levels)


def _nvfp4_build_into(
    module: nn.Module, shadow: torch.Tensor, existing: torch.Tensor | None
) -> torch.Tensor:
    if existing is not None and dequant_nvfp4_into(shadow, existing):
        return existing
    return _nvfp4_code(shadow)


def refresh_int4(model: nn.Module) -> int:
    """Rebuild every NativeInt4Linear code in place for this step / graph replay."""
    built = 0
    for module in model.modules():
        if isinstance(module, NativeInt4Linear):
            shadow = module.weight
            entry = module.__dict__.get("_reads", {}).get("int4/code/weight")
            existing: torch.Tensor | None = None
            if (
                entry is not None
                and entry[0] is shadow
                and isinstance(entry[2], torch.Tensor)
                and entry[2].shape == shadow.shape
                and entry[2].dtype == shadow.dtype
                and entry[2].device == shadow.device
            ):
                existing = entry[2]
            cached_read(
                module,
                "int4/code/weight",
                (shadow,),
                lambda m=module, s=shadow, e=existing: _int4_build_into(m, s, e),
                force=True,
            )
            built += 1
    return built


def refresh_nvfp4(model: nn.Module) -> int:
    """Rebuild every NativeNvfp4Linear code in place for this step / graph replay."""
    built = 0
    for module in model.modules():
        if isinstance(module, NativeNvfp4Linear):
            shadow = module.weight
            entry = module.__dict__.get("_reads", {}).get("nvfp4/code/weight")
            existing: torch.Tensor | None = None
            if (
                entry is not None
                and entry[0] is shadow
                and isinstance(entry[2], torch.Tensor)
                and entry[2].shape == shadow.shape
                and entry[2].dtype == shadow.dtype
                and entry[2].device == shadow.device
            ):
                existing = entry[2]
            cached_read(
                module,
                "nvfp4/code/weight",
                (shadow,),
                lambda m=module, s=shadow, e=existing: _nvfp4_build_into(m, s, e),
                force=True,
            )
            built += 1
    return built


class NativeInt4Linear(nn.Linear):
    """FP4 group-32 weights. state_dict: weight only (levels buffer non-persistent)."""

    levels: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.register_buffer(
            "levels", torch.tensor(E2M1_LEVELS, dtype=self.weight.dtype), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if packed.enabled_for(x):
            code, scales = packed.int4_codes(self, "weight", self.weight)
            return packed.int4_matmul(x, code, scales)
        cached = _int4_cached(self, self.weight)
        code = _Int4CachedSTE.apply(self.weight, cached) if torch.is_grad_enabled() else cached
        return functional.linear(x, code if code.dtype == x.dtype else code.to(x.dtype), self.bias)


class NativeNvfp4Linear(nn.Linear):
    """NVFP4 per-16 E4M3-scale weights. state_dict: weight only."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cached = _nvfp4_cached(self, self.weight)
        code = _Int4CachedSTE.apply(self.weight, cached) if torch.is_grad_enabled() else cached
        return functional.linear(x, code if code.dtype == x.dtype else code.to(x.dtype), self.bias)


def native_int4ize(model: nn.Module) -> int:
    swapped = 0
    for module in model.modules():
        if type(module) is nn.Linear:
            module.__class__ = NativeInt4Linear
            module.register_buffer(
                "levels", torch.tensor(E2M1_LEVELS, dtype=module.weight.dtype), persistent=False
            )
            swapped += 1
    return swapped


def native_nvfp4ize(model: nn.Module) -> int:
    swapped = 0
    for module in model.modules():
        if type(module) is nn.Linear:
            module.__class__ = NativeNvfp4Linear
            swapped += 1
    return swapped
