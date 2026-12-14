"""Per-parameter gradient cap at `multiple` x each parameter's own EMA of max|g|.

One factor <= 1 per parameter (direction untouched), seeded by the first step's
peak. The average reads `min(peak, ceiling)`, so a spike cannot disarm its own
ceiling. State is device tensors only: no host reads, so the clip can sit inside a
captured CUDA graph. First call only measures; a zero peak re-seeds on the first
nonzero one.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

__all__ = ["PerParamClip"]

_EPS = 1e-30  # floor so a zero-average parameter cannot divide by zero


def _as_int(value: object) -> int:
    """A counter saved by an older payload may be absent; anything else must be an int."""
    return value if isinstance(value, int) else 0


class PerParamClip:
    """Cap each gradient at `multiple` x its running max|g| (one-pole over clipped peaks).

    One 0-d reference buffer per parameter; `seeded` says whether it holds a measured
    peak (an unseeded parameter only measures on its first call).
    """

    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        *,
        multiple: float,
        decay: float = 0.99,
    ) -> None:
        if multiple <= 0.0:
            raise ValueError(f"multiple={multiple} scales every gradient to zero")
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay={decay} is not in [0, 1)")
        self.parameters = [parameter for parameter in parameters if parameter.requires_grad]
        self.multiple = float(multiple)
        self.decay = float(decay)
        device = self.parameters[0].device if self.parameters else torch.device("cpu")
        self.reference = [
            torch.zeros((), dtype=parameter.dtype, device=device) for parameter in self.parameters
        ]
        self.seeded = [False] * len(self.parameters)
        self.scaled = torch.zeros(
            (), dtype=torch.int32, device=device
        )  # device counters: no hot-path sync
        self.calls = torch.zeros((), dtype=torch.int32, device=device)
        self.worst = torch.ones((), dtype=torch.float32, device=device)  # smallest factor last step

    @property
    def average(self) -> list[torch.Tensor | None]:
        """The reference per parameter, `None` where the first step has not landed."""
        return [
            reference if seeded else None
            for reference, seeded in zip(self.reference, self.seeded, strict=True)
        ]

    def __call__(self) -> torch.Tensor:
        """Scale every gradient in place; return the smallest factor applied (1 = none)."""
        self.calls += 1
        self.worst.fill_(1.0)
        for index, parameter in enumerate(self.parameters):
            grad = parameter.grad
            if grad is None:
                continue
            reference = self.reference[index]
            peak = grad.detach().abs().amax()
            if not self.seeded[index]:
                reference.copy_(peak)
                self.seeded[index] = True
                continue
            empty = reference <= 0  # zero first peak: re-seed from first nonzero peak (device-side)
            ceiling = torch.where(empty, peak, reference) * self.multiple
            factor = torch.clamp(ceiling / peak.clamp_min(_EPS), max=1.0)
            self.scaled += (factor < 1.0).to(torch.int32)
            self.worst.copy_(torch.minimum(self.worst, factor))
            updated = torch.lerp(reference, torch.minimum(peak, ceiling), 1.0 - self.decay)
            reference.copy_(torch.where(empty, peak, updated))  # clipped part only
            grad.mul_(factor.to(grad.dtype)).nan_to_num_(0.0)  # inf*0=nan must not propagate
        return self.worst

    def capture(self) -> dict[str, Any]:
        """The buffers a CUDA graph's undo has to restore, by identity."""
        return {
            "scaled": self.scaled,
            "calls": self.calls,
            "worst": self.worst,
            "reference": self.reference,
        }

    def state(self) -> dict[str, object]:
        """The averages and counters, for a checkpoint that must keep its ceilings."""
        return {
            "multiple": self.multiple,
            "decay": self.decay,
            "average": [None if value is None else value.cpu() for value in self.average],
            "scaled": int(self.scaled),  # cumulative across resume
            "calls": int(self.calls),
        }

    def load_state(self, values: dict[str, object]) -> None:
        """Restore averages written by `state()`."""
        averages = values.get("average")
        if not isinstance(averages, list) or len(averages) != len(self.parameters):
            raise ValueError("gradient clip state does not match this model's parameters")
        for index, value in enumerate(averages):
            if value is None:
                self.seeded[index] = False
            else:
                assert isinstance(value, torch.Tensor)
                self.reference[index].copy_(value)
                self.seeded[index] = True
        self.scaled.fill_(_as_int(values.get("scaled")))
        self.calls.fill_(_as_int(values.get("calls")))
