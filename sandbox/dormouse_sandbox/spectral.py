"""Spectral normalisation of the looped blocks: the precondition for an infinite loop.

A pass `f(h) = h + g(h)` has Jacobian `I + J_g`; repetition converges only while the
spectral radius is below one. The bound cannot be a learned gate (it grows by the
inverse factor), so after every optimizer step each 2-D weight in the looped blocks
is rescaled until its largest singular value is at most `target`.

THE ATTENTION PROJECTIONS ARE NOT BOUNDED. A cap on `q`,`k`,`v`,`o` caps how far the
softmax can move from uniform, which is the one thing attention exists to do: the
first 500-step production checkpoint held attention at entropy 5.534 against a
uniform 5.545, and swapping half the prompt moved the loss by 0.0 nats. The bound
keeps the FFN factors (the loop's write) and every other block matrix — the KDA
decay, beta and output gate included; only the read/write projections are free.

The per-matrix loop synchronised 8 times per matrix: 52.5 ms of a 197 ms step at 22
matrices. `SpectrumBound` runs them as one zero-padded batch, which leaves every
singular value unchanged.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn

__all__ = ["SpectrumBound", "spectral_norm"]


def spectral_norm(weight: torch.Tensor, iters: int = 8) -> float:
    """Largest singular value of a 2-D tensor by power iteration on `W^T W`."""
    if weight.dim() != 2 or iters <= 0:
        return 0.0
    with torch.no_grad():
        vector = torch.randn(weight.shape[1], 1, device=weight.device, dtype=weight.dtype)
        vector = vector / (vector.norm() + 1e-12)
        for _ in range(iters):
            vector = weight.transpose(0, 1) @ (weight @ vector)
            norm = vector.norm()
            vector = vector / (norm + 1e-12)
    return float(norm.sqrt())


class SpectrumBound:
    """Rescale the looped blocks after every optimizer step so the chain stays contractive.

    THE MATRIX MEASURED IS THE ONE THE FORWARD READS. A quantised projection reads
    `scale · code(shadow)`, and a ternary code is invariant under a uniform rescale of
    the shadow (`round(f·w / mean|f·w|) == round(w / mean|w|)`). Capping `weight` alone
    therefore left every read exactly where it was: on `weight_qat=ternary_native` the
    bound was inert, at 0 change to the function. A factorised projection reads
    `(scale_u · code_u) @ (scale_v · code_v)`; its factors are not `nn.Linear`, so the
    FFN, most of the loop's parameters, was never collected. Both enter the same
    projection now, through the tensor the forward multiplies.
    """

    def __init__(self, blocks: Any, target: float = 0.95) -> None:
        """Keep the matrices to normalise and the per-matrix cap they must respect."""
        if not (0.0 < target <= 1.0):
            raise ValueError(f"spectral target must be in (0, 1], got {target}")
        collected = [module for block in blocks for module in _bound_modules(block)]
        self.modules: list[nn.Linear] = [
            module
            for module in collected
            if isinstance(module, nn.Linear) and module.weight.dim() == 2
        ]
        #: A factor pair is one projection: capping each factor's read at `target` bounds
        #: the product by `target²`, so the looped FFN contracts too.
        self.factors: list[tuple[Any, str]] = [
            (module, slot) for module in collected if _factor_module(module) for slot in ("u", "v")
        ]
        if not self.modules and not self.factors:
            raise ValueError("no linear layers in the looped blocks to bound")
        self.target = target
        #: One padded batch per read shape: a per-matrix loop issued about 900 aten calls
        #: per step, and one common shape would size the FFN factors at the full product.
        self._buffers: dict[tuple[tuple[int, int], int], tuple[torch.Tensor, torch.Tensor]] = {}
        first_module: Any = self.modules[0] if self.modules else self.factors[0][0]
        first_slot: str | None = None if self.modules else self.factors[0][1]
        self._reference = (
            getattr(first_module, first_slot) if first_slot is not None else first_module.weight
        )

    def _shape(self, module: Any, slot: str | None) -> tuple[int, int]:
        """Return the shape of the matrix this forward actually reads."""
        tensor = getattr(module, slot) if slot is not None else module.weight
        return int(tensor.shape[0]), int(tensor.shape[1])

    @staticmethod
    def _read(module: Any, slot: str | None) -> torch.Tensor:
        """The matrix the forward multiplies, detached, never the ternary shadow."""
        from dormouse_train.model import quant

        if slot is not None:
            shadow: torch.Tensor = getattr(module, slot)
            if getattr(module, "bits", 0) == 4:
                from dormouse_train.model.tsct import quantize_int4

                return cast(torch.Tensor, quantize_int4(shadow).detach())
            scale = getattr(module, "scale_" + slot, None)
            if scale is None:
                return shadow.detach()
            return cast(torch.Tensor, (quant.ternary_codes(shadow) * scale).detach())
        if isinstance(module, quant.NativeTernaryLinear):
            return (quant.ternary_codes(module.weight) * module.scale).detach()
        return cast(torch.Tensor, module.weight.detach())

    @staticmethod
    def _rescale(module: Any, slot: str | None, factor: torch.Tensor) -> None:
        """Shrink the read by `factor`; a factor pair takes the square root on each side."""
        if slot is not None:
            root = factor.sqrt()
            getattr(module, slot).mul_(root)
            scale = getattr(module, "scale_" + slot, None)
            if scale is not None:
                scale.mul_(root)
            return
        module.weight.mul_(factor)
        #: The ternary read is `scale · code`; without touching the scale the cap would
        #: rescale only the shadow and the forward would not move.
        scale = getattr(module, "scale", None)
        if scale is not None:
            scale.mul_(factor)

    def _padded(self, shape: tuple[int, int], count: int) -> tuple[torch.Tensor, torch.Tensor]:
        """One zero-padded batch and start vectors for `count` reads of `shape`."""
        key = (shape, count)
        cached = self._buffers.get(key)
        if cached is None:
            rows, cols = shape
            cached = (
                self._reference.new_zeros((count, rows, cols)),
                self._reference.new_zeros((count, cols, 1)),
            )
            self._buffers[key] = cached
        return cached

    def step(self) -> int:
        """Project every looped matrix back inside the bound; return how many moved."""
        aim = self.target * 0.95
        groups: dict[tuple[int, int], list[tuple[Any, str | None]]] = {}
        for module in self.modules:
            groups.setdefault(self._shape(module, None), []).append((module, None))
        for module, factor_slot in self.factors:
            groups.setdefault(self._shape(module, factor_slot), []).append((module, factor_slot))
        touched = 0
        with torch.no_grad():
            for shape, members in groups.items():
                padded, starts = self._padded(shape, len(members))
                for index, (module, member_slot) in enumerate(members):
                    padded[index, : shape[0], : shape[1]].copy_(self._read(module, member_slot))
                    #: The same draws, in the scalar path's order: only the batching differs.
                    vector = torch.randn(
                        shape[1], 1, device=self._reference.device, dtype=self._reference.dtype
                    )
                    starts[index, : shape[1]].copy_(vector / (vector.norm() + 1e-12))
                for _ in range(20):
                    starts = torch.bmm(padded, starts)
                    starts = torch.bmm(padded.transpose(1, 2), starts)
                    norm = starts.norm(dim=(1, 2), keepdim=True)
                    starts = starts / (norm + 1e-12)
                norms = norm.sqrt().reshape(-1)
                hot = norms > aim
                #: Scaling by one is exact, so the branch is arithmetic: an `if` would sync.
                factor = torch.where(hot, aim / norms, torch.ones_like(norms))
                for (module, member_slot), member_scale in zip(members, factor, strict=True):
                    self._rescale(module, member_slot, member_scale)
                touched += int(hot.sum())
        return touched


def _bound_modules(block: Any) -> list[Any]:
    """Every submodule of `block` except the attention read/write projections.

    A cap on q/k/v/o is what kept the softmax uniform: the measured entropy held at
    5.534 against 5.545 for a uniform distribution, and a prompt swap moved the loss
    by 0.0 nats. Those four stay free; the decay, beta and gate matrices of the block
    stay inside the bound, as do the FFN factors.
    """
    return [
        module
        for name, module in block.named_modules()
        if name.rsplit(".", 1)[-1] not in _ATTENTION_READS
    ]


#: Leaf names of the attention read and write projections, GQA and KDA alike.
_ATTENTION_READS = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "q_lat",
        "q_up",
        "kv_lat",
        "kv_up",
        "qkv",
        "proj",
        "r_proj",
    }
)


def _factor_module(module: nn.Module) -> bool:
    """Whether `module` stores a projection as two rank-`r` factors."""
    from ..model import tsct

    return isinstance(module, tsct.FactorLinear)
