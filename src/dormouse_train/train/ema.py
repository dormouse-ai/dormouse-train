"""Exponential weight averaging: the checkpoint the save writes beside the newest one.

The average of the last ~800 steps measured 0.0183 BPB better than the newest checkpoint
after re-encoding; one decaying average is the same operation without keeping eight
files. `decay` is per step, updates start after `weight_average_start`, and the first
update copies rather than mixing with a zero initial state. Only floating tensors are
averaged; integer bookkeeping is copied, and byte buffers are not in the state.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

__all__ = ["WeightAverage"]


class WeightAverage:
    """A decaying average of a model's state, used for eval and the save."""

    def __init__(self, model: nn.Module, *, decay: float, start: float) -> None:
        """Snapshot the current weights; `start` is the run fraction before updates."""
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"weight_average={decay} is not in [0, 1)")
        if not 0.0 <= start <= 1.0:
            raise ValueError(f"weight_average_start={start} is not in [0, 1]")
        self.decay = float(decay)
        self.start = float(start)
        self.updates = 0
        self.average: dict[str, torch.Tensor] = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }

    def update(self, model: nn.Module, *, progress: float) -> bool:
        """Fold the current weights in once `progress` passes the start; return whether it did.

        The first update is a copy: an average seeded with the initialisation would spend
        the whole run forgetting it.
        """
        if progress < self.start:
            return False
        first = self.updates == 0
        for name, value in model.state_dict().items():
            stored = self.average.get(name)
            if not torch.is_tensor(value):
                continue
            if first or stored is None:
                self.average[name] = value.detach().clone()
            elif stored.shape != value.shape:
                #: A reallocated buffer (the key store rebuilds its cells when the
                #: sequence length changes) must be rebound rather than copied into.
                self.average[name] = value.detach().clone()
            elif value.is_floating_point():
                stored.mul_(self.decay).add_(value, alpha=1.0 - self.decay)
            else:
                stored.copy_(value)
        self.updates += 1
        return True

    def state(self) -> dict[str, Any]:
        """The averages as plain tensors, for a checkpoint payload."""
        return {
            "decay": self.decay,
            "start": self.start,
            "updates": self.updates,
            "model": {name: value for name, value in self.average.items()},
        }

    def load_state(self, values: dict[str, Any]) -> None:
        """Restore averages written by `state()`."""
        model = values.get("model")
        if not isinstance(model, dict) or set(model) != set(self.average):
            raise ValueError("weight-average state does not match this model's state")
        for name, value in model.items():
            self.average[name].copy_(value)
        self.updates = int(values.get("updates", 0))

    def copy_to(self, model: nn.Module) -> None:
        """Write the averages into `model`; the caller owns restoring the live weights."""
        model.load_state_dict(self.average)
