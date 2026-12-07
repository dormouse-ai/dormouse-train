"""A per-parameter cap on the gradient, sized from each parameter's own recent scale.

WHY NOT THE GLOBAL NORM. `clip_grad_norm_` measures one norm over 102 parameters, so a
single parameter that spikes six orders above every other one sets the scale for all of
them: the step either shrinks to nothing or the spike walks through. The 1.36e33 that
appears on `blocks.0.attn.beta.scale` under four-bit saved activations is that case, and
the global clip at 1.0 cannot see it as anything but a huge norm.

WHAT THIS DOES. Each parameter keeps an exponential average of its own `max|g|` from the
previous steps. The step's gradient is scaled by one factor ≤ 1 so that its own maximum
lands on `multiple` times that average. Direction is untouched: every element of that
parameter's gradient is multiplied by the same number, which is what makes this a clip
rather than a projection.

WHY A MULTIPLE OF THE AVERAGE. A fixed ceiling per parameter would have to be measured
per checkpoint and would be wrong after the loss drops. The average tracks the training
regime, and `multiple` is the only knob: the ratio of what a healthy step looks like to
what a typical step looks like.

THE AVERAGE IGNORES THE PART IT CLIPS. Feeding the raw peak back would let one spike
raise the average by a factor of `1/decay` of the spike in a single step, which disarms
the ceiling exactly when it is needed. The update reads `min(peak, ceiling)`, so a spike
moves the reference by at most one percent of the ceiling per step.

GPU-ONLY STATE, NO HOST READS. The averages are tensors on the parameter's device and
every operation is elementwise or a reduction, so the clip can sit inside a captured
CUDA graph and costs one kernel per parameter.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

__all__ = ["PerParamClip"]

#: Floor for the scale division, so a parameter whose average is exactly zero (an
#: untouched embedding row, a frozen scale) cannot divide by it.
_EPS = 1e-30


def _as_int(value: object) -> int:
    """A counter saved by an older payload may be absent; anything else must be an int."""
    return value if isinstance(value, int) else 0


class PerParamClip:
    """Cap each parameter's gradient at `multiple` times its own running maximum.

    The average is a one-pole filter over the step's `min(max|g|, ceiling)`: `decay`
    close to one means a single spike barely moves the reference, which is what lets the
    next spike be caught at the same ceiling.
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
        #: One scalar per parameter, created on the first step from that step's own
        #: maximum. `None` means "no reference yet", which is also the only step where
        #: nothing is clipped.
        self.average: list[torch.Tensor | None] = [None] * len(self.parameters)
        #: Diagnostic counters, kept on the device so the hot path never synchronises.
        self.scaled = torch.zeros((), dtype=torch.int32, device=device)
        self.calls = torch.zeros((), dtype=torch.int32, device=device)
        #: The smallest factor the last step applied, `1` when nothing was clipped.
        self.worst = torch.ones((), dtype=torch.float32, device=device)

    def __call__(self) -> torch.Tensor:
        """Scale every gradient in place; return the smallest factor applied (1 = none)."""
        self.calls += 1
        self.worst.fill_(1.0)
        for index, parameter in enumerate(self.parameters):
            grad = parameter.grad
            if grad is None:
                continue
            peak = grad.detach().abs().amax()
            reference = self.average[index]
            if reference is None:
                self.average[index] = peak.clone()
                continue
            ceiling = reference * self.multiple
            factor = torch.clamp(ceiling / peak.clamp_min(_EPS), max=1.0)
            self.scaled += (factor < 1.0).to(torch.int32)
            self.worst = torch.minimum(self.worst, factor)
            #: `lerp_` reads the clipped part only, so the reference cannot chase a spike.
            reference.lerp_(torch.minimum(peak, ceiling), 1.0 - self.decay)
            #: `inf * 0` is `nan`, and a `nan` element multiplies through its whole row.
            #: Clearing after the scale is what makes the cap able to bound an overflow
            #: instead of only shrinking a large but finite gradient.
            grad.mul_(factor.to(grad.dtype)).nan_to_num_(0.0)
        return self.worst

    def state(self) -> dict[str, object]:
        """The averages and counters, for a checkpoint that must keep its ceilings."""
        return {
            "multiple": self.multiple,
            "decay": self.decay,
            "average": [None if value is None else value.cpu() for value in self.average],
            #: Cumulative over the run, so the journal's per-eval count keeps climbing
            #: across a resume instead of restarting at zero.
            "scaled": int(self.scaled),
            "calls": int(self.calls),
        }

    def load_state(self, values: dict[str, object]) -> None:
        """Restore averages written by `state()`."""
        averages = values.get("average")
        if not isinstance(averages, list) or len(averages) != len(self.average):
            raise ValueError("gradient clip state does not match this model's parameters")
        self.average = [
            None if value is None else value.to(self.parameters[index].device)
            for index, value in enumerate(averages)
        ]
        self.scaled.fill_(_as_int(values.get("scaled")))
        self.calls.fill_(_as_int(values.get("calls")))
