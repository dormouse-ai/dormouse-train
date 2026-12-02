"""One decoder layer: RMSNorm → GQA, then RMSNorm → SwiGLU, both pre-norm.

    x = x + attn(norm1(x))
    x = x + ffn(norm2(x))

PRE-NORM. Each sublayer reads a normalised copy and writes its raw output into the
stream, so the residual path from the token table to the head is untouched. The
gradient of an 18-layer stack therefore has no norm chain to shrink through.

RMSNorm (Zhang & Sennrich 2019 eq. 4): `y = x · rsqrt(mean(x²) + ε) · g`. One ε for
every norm in the stack, 1e-6: small enough that a collapsed stream still reads as
collapsed, large enough that `rsqrt` never divides by zero.

SwiGLU (Shazeer 2020): `down(silu(gate(x)) · up(x))`; three bias-free projections.

INITIALISATION. Projections draw `N(0, 0.02²)`; the two projections that write the
residual (`attn.o_proj`, `mlp.down`) draw `N(0, (0.02/√(2L))²)` so 18 additions of
unit-RMS deltas land near 1.5x var(x₀) instead of growing with depth.
"""

from __future__ import annotations

from typing import cast

import torch
from dormouse_core.counters import Counters
from torch import nn
from torch.nn import functional as F

from ..config import ModelConfig
from .gqa import GQA

__all__ = ["Block", "RMSNorm", "SwiGLU"]

#: Three classes, declared because a block is defined by its two halves.
__concepts__ = ("RMSNorm", "SwiGLU", "Block")

#: One ε for every norm in the stack.
EPS = 1e-6

#: Std of the atom projections.
INIT_STD = 0.02


class RMSNorm(nn.Module):
    """`x · rsqrt(mean(x²) + ε) · g`, with a learnable gain initialised to 1."""

    def __init__(self, d_model: int, eps: float = EPS) -> None:
        """Build the gain."""
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise the last axis in fp32, returning the input's dtype."""
        xf = x.to(torch.float32)
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
        return y.to(x.dtype)


class SwiGLU(nn.Module):
    """`down(silu(gate(x)) · up(x))`: the parameter-neutral dense FFN."""

    def __init__(self, d_model: int, d_ffn: int, *, write_std: float = INIT_STD) -> None:
        """Build gate, up and down; `down` is a residual write."""
        super().__init__()
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.gate = nn.Linear(d_model, d_ffn, bias=False)
        self.up = nn.Linear(d_model, d_ffn, bias=False)
        self.down = nn.Linear(d_ffn, d_model, bias=False)
        nn.init.normal_(self.gate.weight, std=INIT_STD)
        nn.init.normal_(self.up.weight, std=INIT_STD)
        nn.init.normal_(self.down.weight, std=write_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`x [batch, seq, d_model]` → the FFN write, same shape."""
        return cast(torch.Tensor, self.down(F.silu(self.gate(x)) * self.up(x)))


class Block(nn.Module):
    """`x + attn(norm1(x))`, then `x + ffn(norm2(x))`."""

    def __init__(self, config: ModelConfig) -> None:
        """Build both pre-norms and both sublayers from the same config."""
        super().__init__()
        write_std = INIT_STD / (2.0 * config.layers) ** 0.5
        self.norm1 = RMSNorm(config.d_model)
        self.attn = GQA(
            config.d_model,
            config.n_heads,
            config.n_kv_heads,
            config.head_dim,
            max_seq=config.seq_len,
            write_std=write_std,
        )
        self.norm2 = RMSNorm(config.d_model)
        self.mlp = SwiGLU(config.d_model, config.d_ffn, write_std=write_std)

    def forward(self, x: torch.Tensor, counters: Counters | None = None) -> torch.Tensor:
        """`x [batch, seq, d_model]` in, the residual stream out, same shape."""
        x = x + self.attn(self.norm1(x), counters)
        return cast(torch.Tensor, x + self.mlp(self.norm2(x)))
