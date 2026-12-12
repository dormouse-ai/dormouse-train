"""Binary and FP4 (E2M1, group-32) weight arms: formats around ternary.

Shadows stay fp32/bf16 for the optimizer; forwards read codes only. E2M1 levels
0,.5,1,1.5,2,3,4,6 (sign in bit 3) — the spec grid NVIDIA's NVFP4 blog lists.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional

from . import packed
from .quant import cached_read, note_ste_backward, scale_for_rms

__all__ = [
    "E2M1_LEVELS",
    "INT4_GROUP",
    "NativeBinaryLinear",
    "NativeInt4Linear",
    "binarize",
    "int4_quantized",
    "native_binarize",
    "native_int4ize",
]

INT4_GROUP = 32
E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


class _BinarySTE(torch.autograd.Function):
    @staticmethod
    def forward(shadow: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return torch.sign(shadow) * scale

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        ctx.save_for_backward(torch.sign(inputs[0]))

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        note_ste_backward()
        (codes,) = ctx.saved_tensors
        return grad, (grad * codes).sum()


def binarize(shadow: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return cast("torch.Tensor", _BinarySTE.apply(shadow, scale))


class NativeBinaryLinear(nn.Linear):
    """sign(w)*scale read. state_dict: weight, scale."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return functional.linear(x, binarize(self.weight, self.scale), self.bias)


def native_binarize(model: nn.Module) -> int:
    swapped = 0
    for module in model.modules():
        if type(module) is nn.Linear:
            module.__class__ = NativeBinaryLinear
            with torch.no_grad():
                module.scale = nn.Parameter(scale_for_rms(module.weight))
            swapped += 1
    return swapped


class _Int4STE(torch.autograd.Function):
    """Forward E2M1(w/s)*s per 32-group (s=amax/6); STE to shadow."""

    @staticmethod
    def forward(shadow: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
        shape = shadow.shape
        if shadow.numel() % INT4_GROUP:
            raise ValueError(
                f"FP4 groups of {INT4_GROUP} need a multiple of {INT4_GROUP} weights, "
                f"got {shadow.numel()}"
            )
        rows = shadow.reshape(-1, INT4_GROUP)
        scale = (rows.detach().abs().amax(dim=1, keepdim=True) / 6.0).clamp_min(1e-8)
        normalised = rows / scale
        index = (normalised.detach().abs().unsqueeze(-1) - levels.view(1, 1, -1)).abs().argmin(-1)
        code = torch.gather(levels.expand(rows.shape[0], INT4_GROUP, -1), 2, index.unsqueeze(-1))
        signed = torch.sign(rows) * code.squeeze(-1)
        return (signed * scale).reshape(shape)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        ctx.save_for_backward(output.detach())

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        note_ste_backward()
        return grad, None


def int4_quantized(shadow: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    return cast("torch.Tensor", _Int4STE.apply(shadow, levels))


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
        if torch.is_grad_enabled():
            code = int4_quantized(self.weight, self.levels)
        else:
            code = cached_read(
                self, "weight", (self.weight,), lambda: int4_quantized(self.weight, self.levels)
            )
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
