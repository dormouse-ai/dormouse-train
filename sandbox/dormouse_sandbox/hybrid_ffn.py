"""Dense path plus a gated memory read: `g ⊙ memory(x) + (1 - g) ⊙ base(x)`.

    g = sigmoid(W_g x)                       one dimension per channel
    base(x) = SwiGLU(x) or MoE(x)            the computed path
    memory(x) = GLU(read of four rows)       the looked-up path

The gate is initialised at zero logits, so `g = 0.5` on the first step and the memory
branch receives gradient immediately. A gate that closes later is a learned decision,
not an initialisation artefact; the quartiles in the journal and the probe report it.

`BASE` carries the whole computed path, which is why the SM arm is exactly S plus one
gated read: `base` is the MoE, and the memory is what the gate adds or removes.
"""

from __future__ import annotations

from typing import cast

import torch
from dormouse_core.counters import Counters
from torch import nn

from dormouse_sandbox.memory_ffn import MemoryFFN

__all__ = ["HybridFFN", "gate_stats"]

#: Histogram bins over [0, 1]; 100 gives a 1% quantile grid, finer than the 0.1 test.
GATE_BINS = 100


def _quantile(hist: torch.Tensor, count: float, q: float) -> float:
    """Approximate quantile from a [0, 1] histogram, at the bin centre."""
    if count <= 0:
        return float("nan")
    cdf = torch.cumsum(hist / count, dim=0)
    index = int(
        torch.searchsorted(cdf, torch.tensor(q, dtype=cdf.dtype, device=cdf.device)).clamp(
            0, len(hist) - 1
        )
    )
    return (index + 0.5) / len(hist)


def gate_stats(hist: torch.Tensor, count: float) -> dict[str, float]:
    """Median, quartiles and mean of one gate histogram."""
    if count <= 0:
        return {
            "count": 0.0,
            "mean": float("nan"),
            "q25": float("nan"),
            "median": float("nan"),
            "q75": float("nan"),
        }
    centres = (torch.arange(len(hist), dtype=torch.float64, device=hist.device) + 0.5) / len(hist)
    probability = hist.to(torch.float64) / count
    return {
        "count": float(count),
        "mean": float((probability * centres).sum()),
        "q25": _quantile(hist, count, 0.25),
        "median": _quantile(hist, count, 0.5),
        "q75": _quantile(hist, count, 0.75),
    }


class HybridFFN(nn.Module):
    """A computed FFN and a gathered memory read mixed by a per-channel gate."""

    base: nn.Module
    memory: MemoryFFN
    gate: nn.Linear
    gate_hist: torch.Tensor
    gate_token_hist: torch.Tensor
    gate_count: float
    gate_token_count: float

    def __init__(self, base: nn.Module, memory: MemoryFFN, d_model: int) -> None:
        """Wrap an already-built `base` and a memory reader; the gate starts at 0.5."""
        super().__init__()
        self.base = base
        self.memory = memory
        self.gate = nn.Linear(d_model, d_model, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.register_buffer("gate_hist", torch.zeros(GATE_BINS), persistent=False)
        self.register_buffer("gate_token_hist", torch.zeros(GATE_BINS), persistent=False)
        self.gate_count = 0.0
        self.gate_token_count = 0.0
        self.track_gate = True

    def reset_gate(self) -> None:
        """Clear the gate histograms before a probe."""
        self.gate_hist.zero_()
        self.gate_token_hist.zero_()
        self.gate_count = 0.0
        self.gate_token_count = 0.0

    def forward(self, x: torch.Tensor, counters: Counters | None = None) -> torch.Tensor:
        """`x [..., d_model]` → the gated mix of the read and the computed path."""
        g = torch.sigmoid(self.gate(x))
        computed = cast(torch.Tensor, self.base(x, counters))
        out = g * self.memory(x, counters) + (1.0 - g) * computed
        if self.track_gate:
            with torch.no_grad():
                values = g.detach().to(torch.float32)
                self.gate_hist.add_(torch.histc(values, bins=GATE_BINS, min=0.0, max=1.0))
                self.gate_count += values.numel()
                per_token = values.mean(dim=-1)
                self.gate_token_hist.add_(torch.histc(per_token, bins=GATE_BINS, min=0.0, max=1.0))
                self.gate_token_count += per_token.numel()
        return cast(torch.Tensor, out)
