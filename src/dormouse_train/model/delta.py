"""Delta experts: capacity from routing, paid in a few megabytes instead of a few hundred.

A dense layer stores every fact in the same weights, so the facts interfere: the Hopfield
bound puts a dense memory at roughly 0.14 patterns per parameter. A mixture of full experts
avoids that by giving each expert its own weights, but at our budget it is the wrong trade:
8 full experts give each one 2.4 tokens per parameter, which is an undertrained expert, not
a specialist.

A delta expert is the cheap version. Every expert is a low-rank correction on the *same*
base weights:

    y = base(x) + sum_{i in top-k} g_i * (u_i v_i x)

With `rank=32` on a 576/2304 model an expert costs about 180k parameters, so 32 of them are
1.5% of the base in bytes at 2 bits, and each one still sees 300+ tokens per parameter. The
router decides per token; a load-balancing term keeps it from collapsing onto one expert.

This is the interference lever, not a parameter lever: the base stays small, the routing
keeps different data out of the same weights, and the capacity per byte rises.
"""

from __future__ import annotations

import torch
from torch import nn

from . import lowbit, quant
from .hbit import quantize_int4
from .quant import _register, cached_read, cached_ternarized

__all__ = ["DeltaExperts", "load_balance_loss"]


def _expert_codes(shadow: torch.Tensor) -> torch.Tensor:
    """Per-expert ternary code: each expert slice gets its own detached threshold.

    The stacked `[E, ...]` shadow is `E` separate factor matrices, so the boundary
    is the mean magnitude (or the Gaussian boundary) of that expert alone, never
    the stack's: one global threshold would zero a small expert and saturate a
    large one. The result is `{-1, 0, +1}` in the expert's own slice.
    """
    detached = shadow.detach()
    dims = tuple(range(1, detached.ndim))
    if quant.threshold_mode() == "gaussian":
        sigma = detached.std(dim=dims, keepdim=True).clamp_min(1e-8)
        return torch.sign(detached) * (detached.abs() > 0.6120 * sigma).to(detached.dtype)
    threshold = detached.abs().mean(dim=dims, keepdim=True).clamp_min(1e-8)
    return (detached / threshold).round().clamp(-1, 1)


def _expert_scale(shadow: torch.Tensor) -> torch.Tensor:
    """Per-expert learnable scale `[E, 1, 1]` sized so each expert's read keeps its RMS."""
    with torch.no_grad():
        dims = tuple(range(1, shadow.ndim))
        code = _expert_codes(shadow)
        code_rms = code.square().mean(dim=dims, keepdim=True).sqrt().clamp_min(1e-8)
        return (shadow.detach().square().mean(dim=dims, keepdim=True).sqrt() / code_rms).clone()


class DeltaExperts(nn.Module):
    """A router plus `experts` low-rank corrections, added to a hidden state."""

    down_scale: torch.Tensor
    up_scale: torch.Tensor

    def __init__(
        self,
        d_model: int,
        experts: int,
        rank: int = 32,
        top_k: int = 1,
        *,
        weight_qat: str = "none",
        factor_bits: int = 2,
    ) -> None:
        """Build the router and the per-expert factor pair; the branches start at zero.

        `weight_qat` brings the module under the same contract as a `Block`: the
        router swaps to the arm's linear and the factors read at `factor_bits`
        (per-expert ternary scales at 2 bits, per-row INT4 at 4). `down`/`up`
        keep their keys in every arm; only the scales are new parameters.
        """
        super().__init__()
        if top_k > experts:
            raise ValueError(f"top_k={top_k} exceeds experts={experts}")
        self.experts = experts
        self.rank = rank
        self.top_k = top_k
        self.router = nn.Linear(d_model, experts, bias=False)
        self.down = nn.Parameter(torch.zeros(experts, d_model, rank))
        self.up = nn.Parameter(torch.zeros(experts, rank, d_model))
        with torch.no_grad():
            self.down.normal_(std=0.02)
            self.up.normal_(std=0.02 / (rank**0.5))
        #: Stored bits per factor element in the forward read; 0 is the dense read.
        self.factor_bits = 0
        if weight_qat == "ternary_native":
            quant.native_ternarize(self.router)
            if factor_bits == 2:
                with torch.no_grad():
                    self.down_scale = nn.Parameter(_expert_scale(self.down))
                    self.up_scale = nn.Parameter(_expert_scale(self.up))
                _register(self, "down", self.down, self.down_scale, codes_fn=_expert_codes)
                _register(self, "up", self.up, self.up_scale, codes_fn=_expert_codes)
                self.factor_bits = 2
            elif factor_bits == 4:
                self.factor_bits = 4
            else:
                raise ValueError(f"delta factor_bits={factor_bits} has no read, use 2 or 4")
        elif weight_qat == "int4_native":
            lowbit.native_int4ize(self.router)
            self.factor_bits = 4

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`[b, s, d]` → the correction, the router probabilities and the chosen indices."""
        logits = self.router(hidden)
        probabilities = torch.softmax(logits, dim=-1)
        weights, chosen = probabilities.topk(self.top_k, dim=-1)
        if self.factor_bits == 2:
            down_read = cached_ternarized(self, "down", self.down, self.down_scale)
            up_read = cached_ternarized(self, "up", self.up, self.up_scale)
        elif self.factor_bits == 4:
            if torch.is_grad_enabled():
                down_read, up_read = quantize_int4(self.down), quantize_int4(self.up)
            else:
                down_read = cached_read(
                    self, "down", (self.down,), lambda: quantize_int4(self.down)
                )
                up_read = cached_read(self, "up", (self.up,), lambda: quantize_int4(self.up))
        else:
            down_read, up_read = self.down, self.up
        correction = hidden.new_zeros(hidden.shape)
        for slot in range(self.top_k):
            index = chosen[..., slot]
            combine = weights[..., slot].unsqueeze(-1)
            low = torch.einsum("bsd,edr->bse r", hidden, down_read).reshape(
                hidden.shape[0], hidden.shape[1], self.experts, self.rank
            )
            picked = low.gather(2, index.reshape(*index.shape, 1, 1).expand(-1, -1, 1, self.rank))
            out = torch.einsum("bsr,erd->bsd", picked.squeeze(2), up_read)
            correction = correction + combine * out
        return correction, probabilities, chosen


def load_balance_loss(probabilities: torch.Tensor) -> torch.Tensor:
    """Switch-style balance term: uniform usage has the lowest loss, one-hot the highest."""
    usage = probabilities.mean(dim=(0, 1))
    uniform = torch.full_like(usage, 1.0 / usage.numel())
    return ((usage - uniform) ** 2).sum() * usage.numel()
