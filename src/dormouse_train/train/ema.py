"""Exponential weight averaging: the checkpoint the save writes beside the newest one.

The measured recipe is the exponential average of the last eight hundred steps, and it
is 0.0183 BPB better than the newest checkpoint after re-encoding. One decaying average
over the run is the same operation without keeping eight files: `decay` is per step, the
average starts after `weight_average_start`, and the first update copies the weights
rather than mixing them with a zero initial state.

The average lives on the parameter device and is updated in place after the optimizer.
On CUDA that is one Triton kernel per dtype over a descriptor table, so the step's cost
is the traffic and not one launch per tensor; elsewhere the per-tensor torch loop runs.
Only floating tensors are averaged: integer bookkeeping is copied from the newest step,
byte buffers are not in the state at all, so they are never walked.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from . import paramtail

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
        live = model.state_dict()
        self.average: dict[str, torch.Tensor] = {}
        self._live: dict[str, torch.Tensor] = {}
        #: One flat buffer per dtype: the kernel writes a row per parameter into it, and
        #: `self.average` holds a view of the row under the parameter's own shape.
        groups: dict[torch.dtype, list[tuple[str, torch.Tensor]]] = {}
        for name, value in live.items():
            if torch.is_tensor(value) and value.is_floating_point():
                groups.setdefault(value.dtype, []).append((name, value))
                self._live[name] = value
            else:
                self.average[name] = value.detach().clone()
        self._tables: dict[torch.dtype, paramtail.Table] = {}
        #: Entries the kernel does not walk: integer bookkeeping (copied) and any floating
        #: dtype no kernel knows (averaged here, per tensor).
        self._plain: list[str] = []
        for name, value in live.items():
            if not (torch.is_tensor(value) and value.is_floating_point()):
                self._plain.append(name)
        for dtype, items in groups.items():
            device = items[0][1].device
            flat = torch.empty(sum(value.numel() for _, value in items), dtype=dtype, device=device)
            offset = 0
            for name, value in items:
                self.average[name] = flat[offset : offset + value.numel()].view(value.shape)
                self.average[name].copy_(value)
                offset += value.numel()
            tables, _ = paramtail.dtype_tables([value for _, value in items], device=device)
            for table in tables.values():
                rows = [
                    (
                        items[index][1].numel(),
                        items[index][1].data_ptr(),
                        self.average[items[index][0]].data_ptr(),
                    )
                    for index in table.slots
                ]
                paramtail.write_rows(table, rows)
            self._tables.update(tables)
        self._fused = (
            self._device().type == "cuda"
            and paramtail.available()
            and bool(self._tables)
            and all(table.code >= 0 for table in self._tables.values())
            and all(value.is_contiguous() for value in self._live.values())
        )

    def _device(self) -> torch.device:
        """The device the averaged tensors live on, or CPU when there are none.

        `_fused` used to read a loop variable that only existed when at least one floating
        dtype group was built, which raised on a model with none and picked the last
        group's device rather than the model's.
        """
        for value in self._live.values():
            return value.device
        return torch.device("cpu")

    def update(self, model: nn.Module, *, progress: float) -> bool:
        """Fold the current weights in once `progress` passes the start; return whether it did.

        The first update is a copy, not `decay * average + (1 - decay) * weights`: an
        average seeded with the initialisation would spend the whole run forgetting it.
        """
        if progress < self.start:
            return False
        first = self.updates == 0
        if self._fused:
            for table in self._tables.values():
                paramtail.average_step(table, first=first, decay=self.decay, alpha=1.0 - self.decay)
            #: `_plain` names are the non-float entries (an int64 write cursor, an
            #: integer counter). They are never in `_live`, which holds only the tensors
            #: the kernel averages, so reading them from there raised a KeyError on the
            #: first update of any model that carries one. They are copied, not averaged.
            current = model.state_dict()
            for name in self._plain:
                value = current.get(name)
                if not torch.is_tensor(value):
                    continue
                if self.average[name].shape == value.shape:
                    self.average[name].copy_(value)
                else:
                    self.average[name] = value.detach().clone()
        elif first:
            for name, value in model.state_dict().items():
                if torch.is_tensor(value) and value.is_floating_point():
                    self.average[name].copy_(value)
                else:
                    self.average[name] = value.detach().clone()
        else:
            for name, value in model.state_dict().items():
                stored = self.average.get(name)
                if stored is None or not torch.is_tensor(value):
                    continue
                if stored.shape != value.shape:
                    #: A reallocated buffer (the key store rebuilds its cells when the
                    #: sequence length changes) must be rebound rather than copied into,
                    #: which raised instead of tracking the new shape.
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
            #: In place: a resumed run has to keep writing the flat buffer the kernel
            #: walks, and rebinding the dict entry would leave the kernel on the old one.
            self.average[name].copy_(value)
        self.updates = int(values.get("updates", 0))

    def copy_to(self, model: nn.Module) -> None:
        """Write the averages into `model`; the caller owns restoring the live weights."""
        model.load_state_dict(self.average)
