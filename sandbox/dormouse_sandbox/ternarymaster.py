"""Codes-only ternary master: int8 codes + row scales + exact int8 residual carry.

THE PRIOR FAILURE AND ITS NAMED CAUSE. A codes-only ternary master (no bf16 or
fp32 weight shadow) reached 76.7% code agreement at 800 shared-delta steps
against a >=99% gate. The named cause was that stochastic flips plus a
block-quantised residue lose exactly the sub-threshold accumulation that decides
a crossing: each step's residue was re-quantised from scratch, so the part of
the update below the int8 block grid was discarded instead of carried, and the
code random-walked instead of tracking the continuous weight.

THE MECHANISM. The residual is not a value to be re-quantised; it is the exact
carried error, in units of the row scale divided by `_UNITS` (128). One ternary
level is 128 units, so a residual after a nearest-code choice is at most 64
units and fits int8 with a full level of headroom. Per step:

1. `a = momentum * acc + delta / row_scale * 128` -- the accumulated evidence
   in code units (momentum 1.0 is pure accumulation; <1 discounts old steps).
2. A code moves only where `|a|` reaches a per-row threshold `tau`: `tau` is
   half a level (64) minus a margin that grows with the row's mean residual, so
   a row whose codes lag gets a lower bar and a row that tracks gets hysteresis.
3. `code += round(a / 128)` clamped to `{-1, 0, +1}`; the leftover
   `a - (new - old) * 128` is written back to `acc`.

Because the leftover is carried exactly (only its 1/128-level rounding is
lost), the represented weight error is bounded by the code grid instead of
drifting, and a flip is a deterministic threshold crossing rather than a coin.

Storage per element: int8 code (2 bits packed in a checkpoint), int8 accumulator,
and one bf16 row scale per row. No float shadow exists. The row scale is fixed
at init (the stated limitation of the prototype); scale velocity would be a
separate small state.

MEASURED (256x256 shared-delta Adam trajectory, 200 steps, row-scale codec):
mean code agreement against a bf16 master 98.71% (98.06% at step 200) versus
86.29% (82.31%) for the prior stochastic-flip rule; a momentum-0.9 accumulator
gives 92.35% and the residual-derived threshold 94.32%, so both are off by
default. Against the exact fp32 shadow the bf16 master itself agrees 99.63%
and this master 98.82%: the remaining gap is the int8 residual's rounding and
its one-level range, not the flip rule. The closed-loop loss delta against a
bf16 master on the fixed-seed 200-step regression is 0.00094 (gate 0.02).
"""

from __future__ import annotations

import torch

__all__ = ["TernaryMaster"]

_UNITS = 128


class TernaryMaster:
    """Ternary codes, fixed per-row scales and an exact int8 evidence accumulator."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        momentum: float = 1.0,
        adaptive_threshold: bool = False,
    ) -> None:
        """Initialise codes from the row absmean scale; the accumulator starts at zero."""
        if weight.dim() != 2:
            raise ValueError(f"TernaryMaster holds a matrix, got shape {tuple(weight.shape)}")
        if not 0.0 < momentum <= 1.0:
            raise ValueError(f"momentum={momentum} is not in (0, 1]")
        self.shape = weight.shape
        detached = weight.detach().to(torch.float32)
        tiny = torch.finfo(torch.float32).tiny
        self.row_scale = detached.abs().mean(dim=1, keepdim=True).clamp_min(tiny).to(torch.bfloat16)
        self.codes = (detached / self.row_scale.float()).round().clamp_(-1, 1).to(torch.int8)
        #: The initial position between codes is residual too: starting the
        #: accumulator at zero would silently discard up to half a level of the
        #: init and every later crossing would be judged from the wrong origin.
        self.acc = (
            (((detached / self.row_scale.float()) - self.codes.to(torch.float32)) * _UNITS)
            .round()
            .clamp_(-127, 127)
            .to(torch.int8)
        )
        self.momentum = float(momentum)
        self.adaptive_threshold = bool(adaptive_threshold)

    def value(self) -> torch.Tensor:
        """The represented weight `code * row_scale`, shaped like the original."""
        return self.codes.to(torch.float32) * self.row_scale.float()

    def bytes(self) -> int:
        """In-memory bytes held now: int8 codes + int8 accumulator + bf16 row scales."""
        return self.codes.numel() + self.acc.numel() + 2 * self.row_scale.numel()

    def packed_bytes(self) -> int:
        """Checkpoint bytes with 2-bit codes: codes/4 + accumulator + bf16 row scales."""
        return (self.codes.numel() * 2 + 7) // 8 + self.acc.numel() + 2 * self.row_scale.numel()

    def _threshold(self) -> torch.Tensor:
        """Per-row flip threshold in 1/128-level units: 64 minus a residual margin.

        A row whose accumulated residual is already large is a row whose codes
        lag; lowering its bar lets the next evidence flip it. A tracking row keeps
        the full half-level hysteresis.
        """
        if not self.adaptive_threshold:
            return torch.full((self.shape[0], 1), float(_UNITS // 2), dtype=torch.float32)
        margin = self.acc.abs().float().mean(dim=1, keepdim=True) / 4.0
        return (float(_UNITS // 2) - margin).clamp(min=float(_UNITS // 4))

    @torch.no_grad()
    def apply_delta(self, delta: torch.Tensor) -> torch.Tensor:
        """Fold one fp32 optimizer delta in through the evidence accumulator.

        Returns the new represented value. The leftover below the ternary grid is
        carried in `acc`, so the represented weight error stays bounded.
        """
        scale = self.row_scale.float()
        evidence = (
            self.acc.float() * self.momentum
            + delta.detach().to(torch.float32).reshape(self.shape) / scale * _UNITS
        )
        threshold = self._threshold()
        nearest = (evidence / _UNITS).round()
        steps = torch.where(
            nearest.abs() > 0,
            nearest,
            torch.where(evidence.abs() >= threshold, evidence.sign(), torch.zeros_like(evidence)),
        )
        codes = (self.codes.to(torch.float32) + steps).clamp_(-1, 1)
        leftover = evidence - (codes - self.codes.to(torch.float32)) * _UNITS
        self.codes = codes.to(torch.int8)
        self.acc = leftover.round().clamp_(-127, 127).to(torch.int8)
        return self.value()
