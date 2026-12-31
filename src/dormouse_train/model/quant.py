"""Ternary weights from step zero: learnable scale, STE backward, deferred scale grads.

Forward reads `scale * {-1,0,+1}`, never the fp32 shadow. Absmean threshold is BitNet
b1.58's (arXiv:2402.17764 eq. 1-3). STE passes grad to the shadow unchanged and sums it
to scale; deferred mode computes scale grads once in `scale_grads`, where `stash_dscale`
carries the dense-identity grad an fp4 dw backward measured.
"""

from __future__ import annotations

import os
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional

from . import lowbit_mm, packed, scalars

__all__ = [
    "NativeTernaryLinear",
    "begin_step_code_cache",
    "cached_ternarized",
    "current_width",
    "deferred_scale",
    "native_ternarize",
    "note_ste_backward",
    "prepare",
    "refresh_scales",
    "scale_for_rms",
    "scale_grads",
    "set_code_cache",
    "set_step_code_cache",
    "set_width",
    "stash_dscale",
    "step_code_cache_enabled",
    "take_ste_backward",
    "ternarized",
    "ternary_codes",
    "width_quantized",
]

_ste_backward = 0
_code_cache = True
_deferred = False
_width = 2
#: Per-step reuse cache. ON by default: graph prepare records every rebuild, so the
#: cached tensors are refreshed inside each replay before any read. Off only when
#: explicitly disabled (DORMOUSE_STEP_CODE_CACHE=0) for an A/B profile.
_step_cache = os.environ.get("DORMOUSE_STEP_CODE_CACHE", "1") != "0"
_step_gen = 0


def set_width(bits: int) -> None:
    global _width
    if bits not in (2, 3, 4):
        raise ValueError(f"weight width {bits} is not 2, 3 or 4")
    _width = bits


def current_width() -> int:
    return _width


def _threshold(shadow: torch.Tensor) -> torch.Tensor:
    return shadow.detach().abs().mean().clamp_min(scalars.scalar(1e-8, shadow))


def set_threshold_mode(mode: str) -> None:
    """Only absmean remains; the gaussian 0.612-sigma rule is a sandbox variant."""
    if mode != "absmean":
        raise ValueError(
            f"threshold mode {mode!r} is not absmean; gaussian lives in "
            "sandbox/dormouse_sandbox/quant_variants.py"
        )


def threshold_mode() -> str:
    return "absmean"


def scale_for_rms(shadow: torch.Tensor) -> torch.Tensor:
    """Scale whose ternary read has the shadow's RMS (init rule, dense variance kept)."""
    with torch.no_grad():
        t = (shadow / _threshold(shadow)).round().clamp(-1, 1)
        code_rms = t.square().mean().sqrt().clamp_min(scalars.scalar(1e-8, shadow))
        return (shadow.square().mean().sqrt() / code_rms).reshape(()).clone()


def _sum_to_shape(value: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Sum `value` down to broadcast `shape`: `()` sums all, `[E,1,1]` sums per expert."""
    if not shape:
        return value.sum()
    offset = value.ndim - len(shape)
    dims = list(range(offset)) + [offset + i for i, dim in enumerate(shape) if dim == 1]
    if dims:
        value = value.sum(dim=dims, keepdim=True)
    return value.reshape(shape)


class _TernarySTE(torch.autograd.Function):
    """Forward `scale*code`; STE to shadow, real grad to scale (unless deferred)."""

    @staticmethod
    def forward(shadow: torch.Tensor, scale: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
        return scale * code

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        ctx.scale_shape = tuple(inputs[1].shape)
        if not _deferred:
            ctx.save_for_backward(inputs[2])

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, None]:
        global _ste_backward
        _ste_backward += 1
        if _deferred:
            return grad, None, None
        (code,) = ctx.saved_tensors
        return grad, _sum_to_shape(grad * code, getattr(ctx, "scale_shape", ())), None


def ternary_codes(shadow: torch.Tensor) -> torch.Tensor:
    """Detached code in {-1,0,+1} as int8: absmean RoundClip (BitNet b1.58).

    The three codes are exact integers, so int8 is the same value as the fp32 read at
    a quarter of the bytes; the cache holds one code per weight for the whole step and
    the STE saves it for the backward, so the dtype is a peak-memory decision.
    """
    code = shadow.detach() / _threshold(shadow)
    code.round_()
    code.clamp_(scalars.scalar(-1.0, shadow), scalars.scalar(1.0, shadow))
    return code.to(torch.int8)


def ternarized(shadow: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return cast("torch.Tensor", _TernarySTE.apply(shadow, scale, ternary_codes(shadow)))


class _WidthSTE(torch.autograd.Function):
    @staticmethod
    def forward(shadow: torch.Tensor, code: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        return code * step

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        pass

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        note_ste_backward()
        return grad, None, None


def _uniform_codes(shadow: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    qmax = (1 << (bits - 1)) - 1
    rows = shadow.detach().reshape(-1, shadow.shape[-1])
    step = rows.abs().mean(dim=1, keepdim=True).clamp_min(scalars.scalar(1e-8, shadow)) / qmax
    code = (rows / step).round().clamp(-qmax, qmax)
    return code.reshape(shadow.shape), step.reshape(*shadow.shape[:-1], 1)


def width_quantized(shadow: torch.Tensor, bits: int) -> torch.Tensor:
    """3/4-bit read: per-row absmean-step uniform code, STE to shadow. 2-bit is ternarized."""
    if bits == 2:
        raise ValueError("width_quantized is the 3- and 4-bit read; two bits is ternarized")
    code, step = _uniform_codes(shadow, bits)
    return cast("torch.Tensor", _WidthSTE.apply(shadow, code, step))


def refresh_scales(model: nn.Module) -> int:
    count = 0
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, NativeTernaryLinear):
                module.scale.copy_(scale_for_rms(module.weight))
                count += 1
    return count


def set_code_cache(enabled: bool) -> None:
    global _code_cache
    _code_cache = bool(enabled)


def set_step_code_cache(enabled: bool) -> None:
    global _step_cache
    _step_cache = bool(enabled)


def step_code_cache_enabled() -> bool:
    return _step_cache


def begin_step_code_cache() -> None:
    global _step_gen
    _step_gen += 1


def cached_read(
    module: nn.Module, slot: str, deps: tuple[torch.Tensor, ...], build: Any, force: bool = False
) -> torch.Tensor:
    """`build()` once per (tensor identity, _version stamps); miss rebuilds."""
    cache = cast(dict[str, tuple[Any, ...]], module.__dict__.setdefault("_reads", {}))
    entry = cache.get(slot)
    if force:
        entry = None
    stamps = tuple(tensor._version for tensor in deps)
    if (
        entry is not None
        and entry[0] is deps[0]
        and entry[1] == stamps
        and (_code_cache or (_step_cache and entry[3] == _step_gen))
    ):
        return cast(torch.Tensor, entry[2])
    if not _code_cache and not force and not _step_cache:
        return cast(torch.Tensor, build())
    value = build()
    if (
        not torch.is_grad_enabled()
        and entry is not None
        and entry[0] is deps[0]
        and isinstance(entry[2], torch.Tensor)
        and isinstance(value, torch.Tensor)
        and entry[2].shape == value.shape
        and entry[2].dtype == value.dtype
        and entry[2].device == value.device
        and entry[2].is_contiguous()
    ):
        #: Eval rebuilds on a version bump; keep the captured tensor address alive
        #: for a live CUDA graph by writing the fresh value into it in place.
        with torch.no_grad():
            entry[2].copy_(value)
        cache[slot] = (deps[0], stamps, entry[2], _step_gen)
        return entry[2]
    cache[slot] = (deps[0], stamps, value, _step_gen)
    return cast(torch.Tensor, value)


def _register(
    module: nn.Module,
    slot: str,
    shadow: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    module.__dict__.setdefault("_code_slots", {})[slot] = (shadow, scale)


def cached_ternarized(
    module: nn.Module, slot: str, shadow: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """ternarized() with one code per weight version reused across uses (_codes entries)."""
    if not _code_cache:
        return ternarized(shadow, scale)
    cache = cast(
        dict[str, tuple[torch.Tensor, int, torch.Tensor]],
        module.__dict__.setdefault("_codes", {}),
    )
    _register(module, slot, shadow, scale)
    entry = cache.get(slot)
    if entry is not None and entry[0] is shadow and entry[1] == shadow._version:
        code = entry[2]
    else:
        code = ternary_codes(shadow)
        cache[slot] = (shadow, shadow._version, code)
    if torch.is_grad_enabled():
        return cast("torch.Tensor", _TernarySTE.apply(shadow, scale, code))
    return cached_read(module, slot + "/read", (shadow, scale), lambda: scale * code)


def prepare(model: nn.Module) -> int:
    """Re-code every registered weight once (graph capture needs the kernels inside).

    Step-cache hooks (`_step_prepare`) refresh module-owned code buffers even when the
    full-weight `_code_cache` is off (body-only graph: the rebuild kernels are recorded
    in the graph and overwrite the same tensors before each replay's forward).
    """
    built = 0
    if _step_cache:
        for module in model.modules():
            hook = module.__dict__.get("_step_prepare")
            if callable(hook):
                built += int(hook())
    if not _code_cache:
        return built
    for module in model.modules():
        for slot, (shadow, _scale) in getattr(module, "_code_slots", {}).items():
            cache = cast(
                dict[str, tuple[torch.Tensor, int, torch.Tensor]],
                module.__dict__.setdefault("_codes", {}),
            )
            entry = cache.get(slot)
            if (
                not shadow.requires_grad
                and entry is not None
                and entry[0] is shadow
                and entry[1] == shadow._version
            ):
                continue
            cache[slot] = (shadow, shadow._version, ternary_codes(shadow))
            built += 1
    return built


def note_ste_backward() -> None:
    global _ste_backward
    _ste_backward += 1


class deferred_scale:
    """Defer scale grads to scale_grads() after the backward (same total, 2 launches)."""

    def __enter__(self) -> None:
        global _deferred
        _deferred = True

    def __exit__(self, *exc: object) -> None:
        global _deferred
        _deferred = False


def deferred() -> bool:
    return _deferred


def stash_dscale(module: nn.Module, slot: str, scale: torch.Tensor, value: torch.Tensor) -> None:
    """Accumulate a dense-identity scale grad for scale_grads() to consume.

    fp4 dw backward: `sum(dt*code)` on quantised dt amplifies error by cancellation,
    so the caller passes `sum(g*(x@code^T))`. Keyed by `scale.data_ptr()` (the held
    tensor keeps it alive): slot names disagree across callers and must not split one
    scale's accumulation. Contributions to one ptr merge, consumed once by scale_grads.
    """
    stash = cast(dict[int, list[Any]], module.__dict__.setdefault("_dscale_stash", {}))
    held = stash.get(scale.data_ptr())
    if held is None:
        held = [scale, torch.zeros_like(scale, dtype=torch.float32)]
        stash[scale.data_ptr()] = held
    held[1].add_(value.to(torch.float32))


def _lowbit_typed_code(
    module: nn.Module, slot: str, shadow: torch.Tensor, grad: torch.Tensor
) -> torch.Tensor | None:
    """The forward's cached typed code for this slot, if present and usable."""
    if not grad.is_contiguous():
        return None
    # NativeTernaryLinear registers slot "weight" but lowbit_mm calls it "w".
    lowbit_slot = "w" if slot == "weight" else slot
    entry = module.__dict__.get("_reads", {}).get(f"lowbit/c/{lowbit_slot}/{grad.dtype}")
    if (
        entry is not None
        and len(entry) >= 4
        and entry[0] is shadow
        and entry[1] == (shadow._version,)
        and (_code_cache or (_step_cache and entry[3] == _step_gen))
        and entry[2].dtype == grad.dtype
        and entry[2].shape == grad.shape
        and entry[2].is_contiguous()
    ):
        return cast(torch.Tensor, entry[2])
    return None


def _lowbit_int8_code(
    module: nn.Module, slot: str, shadow: torch.Tensor, grad: torch.Tensor
) -> torch.Tensor | None:
    """The prepared int8 ternary code for this slot (same values, half the bytes)."""
    if not grad.is_contiguous():
        return None
    lowbit_slot = "w" if slot == "weight" else slot
    entry = module.__dict__.get("_reads", {}).get(f"lowbit/t/{lowbit_slot}")
    if (
        entry is not None
        and len(entry) >= 4
        and entry[0] is shadow
        and entry[1] == (shadow._version,)
        and (_code_cache or (_step_cache and entry[3] == _step_gen))
        and entry[2].dtype == torch.int8
        and entry[2].shape == grad.shape
        and entry[2].is_contiguous()
    ):
        return cast(torch.Tensor, entry[2])
    return None


def scale_grads(model: nn.Module) -> int:
    """Set scale grads once: stash if present, else (grad*code) summed to scale shape.

    Consume-once: `shadow.grad is None` skips (stash retained, scale.grad untouched);
    the first grad-present slot with a stash consumes it (deleted, never re-read);
    without a stash it recomputes from grad*code; tied slots sharing one scale ptr
    consume it once, so a later tied slot cannot overwrite the merged grad.
    """
    count = 0
    with torch.no_grad():
        for module in model.modules():
            seen_ptrs: set[int] = set()
            for slot, (shadow, scale) in getattr(module, "_code_slots", {}).items():
                if shadow.grad is None:
                    continue
                ptr = scale.data_ptr()
                if ptr in seen_ptrs:
                    continue
                seen_ptrs.add(ptr)
                stash_map = module.__dict__.get("_dscale_stash", {})
                held = stash_map.pop(ptr, None)
                if held is not None:
                    scale.grad = held[1].clone().to(scale.dtype)
                else:
                    grad = shadow.grad
                    scalar = tuple(scale.shape) == ()
                    bf16_cuda = scalar and grad.is_cuda and grad.dtype == torch.bfloat16
                    fused_code = (
                        _lowbit_int8_code(module, slot, shadow, grad) if bf16_cuda else None
                    )
                    if bf16_cuda and fused_code is None:
                        fused_code = _lowbit_typed_code(module, slot, shadow, grad)
                    if fused_code is not None:
                        from . import fp4_bwd

                        dot = fp4_bwd._dot_scalar(grad, fused_code).reshape(())
                        scale.grad = dot.to(torch.bfloat16)
                    else:
                        entry = module.__dict__.get("_codes", {}).get(slot)
                        fresh = (
                            entry is not None and entry[0] is shadow and entry[1] == shadow._version
                        )
                        code = entry[2] if fresh else ternary_codes(shadow)
                        typed = _lowbit_typed_code(module, slot, shadow, grad) if scalar else None
                        if scalar and typed is not None:
                            scale.grad = torch.dot(grad.reshape(-1), typed.reshape(-1))
                        else:
                            scale.grad = _sum_to_shape(grad * code, tuple(scale.shape))
                count += 1
    return count


def take_ste_backward() -> int:
    global _ste_backward
    seen = _ste_backward
    _ste_backward = 0
    return seen


class NativeTernaryLinear(nn.Linear):
    """nn.Linear reading scale*code, never the shadow. state_dict: weight, scale."""

    scale: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        with torch.no_grad():
            self.scale = nn.Parameter(scale_for_rms(self.weight))
        _register(self, "weight", self.weight, self.scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _width != 2:
            wide = width_quantized(self.weight, _width)
            read = wide if wide.dtype == x.dtype else wide.to(x.dtype)
            return functional.linear(x, read, self.bias)
        if packed.enabled_for(x):
            return packed.ternary_matmul(
                x, packed.ternary_codes(self, "weight", self.weight), self.scale
            )
        low = lowbit_mm.ternary_linear(self, x, self.weight, self.scale, self.bias)
        if low is not None:
            return low
        code = cached_ternarized(self, "weight", self.weight, self.scale)
        return functional.linear(x, code if code.dtype == x.dtype else code.to(x.dtype), self.bias)


def native_ternarize(model: nn.Module) -> int:
    """Class-swap plain nn.Linear to NativeTernaryLinear (draw/checkpoint kept); count."""
    swapped = 0
    for module in model.modules():
        if type(module) is nn.Linear:
            module.__class__ = NativeTernaryLinear
            with torch.no_grad():
                module.scale = nn.Parameter(scale_for_rms(module.weight))
            _register(module, "weight", module.weight, module.scale)
            swapped += 1
    return swapped
