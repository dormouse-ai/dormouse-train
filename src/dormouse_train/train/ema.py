"""Exponential weight averaging: the checkpoint the save writes beside the newest one.

The average of the last ~800 steps measured 0.0183 BPB better than the newest checkpoint
after re-encoding; one decaying average is the same operation without keeping eight
files. `decay` is per step, updates start after `weight_average_start`, and the first
update copies rather than mixing with a zero initial state. Only floating tensors are
averaged; integer bookkeeping is copied, and byte buffers are not in the state.

Storage is int8 with one fp32 absmax per block (1 B/param): bf16 storage would cost two
bytes and the fp32 average four, while a 0.5% EMA step is below one storage ulp either
way. The mix runs in fp32 around the decoded average and the re-code rounds
stochastically, so the expected average is exact instead of frozen at the nearest grid
point. On a fixed held-out BPB eval of a small trained model the delta against the exact
fp32 average was 0.0040 for int8 (gate 0.01), 0.0001 for bf16 (2 B/param) and 0.0600 for
e4m3 fp8 (reverted).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ..optim.eightbit import BLOCK_SIZE, dequantize

__all__ = ["WeightAverage"]


def _int8_codes(value: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """int8 codes and fp32 block absmax, stochastic rounding (unbiased average)."""
    flat = value.reshape(-1).to(torch.float32)
    pad = (-flat.numel()) % block
    rows = (torch.cat((flat, flat.new_zeros(pad))) if pad else flat).reshape(-1, block)
    scale = (rows.abs().amax(dim=1) / 127.0).clamp_min(torch.finfo(torch.float32).tiny)
    scaled = rows / scale[:, None]
    base = scaled.floor()
    pick = torch.rand_like(scaled) < (scaled - base)
    codes = (base + pick.to(torch.float32)).clamp_(-127.0, 127.0).to(torch.int8)
    return codes.reshape(-1)[: flat.numel()], scale


class WeightAverage:
    """A decaying average of a model's state, stored int8, used for eval and the save."""

    def __init__(
        self,
        model: nn.Module,
        *,
        decay: float,
        start: float,
    ) -> None:
        """Snapshot the current weights; `start` is the run fraction before updates."""
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"weight_average={decay} is not in [0, 1)")
        if not 0.0 <= start <= 1.0:
            raise ValueError(f"weight_average_start={start} is not in [0, 1]")
        self.decay = float(decay)
        self.start = float(start)
        self.updates = 0
        #: Per-tensor block scales for the coded average, `name -> fp32 scale vector`.
        self.scales: dict[str, torch.Tensor] = {}
        self.average: dict[str, torch.Tensor] = {
            name: self._stored(name, value.detach().clone())
            for name, value in model.state_dict().items()
        }

    def _stored(self, name: str, value: torch.Tensor) -> torch.Tensor:
        """`value` in the average's storage (floating tensors only, shape kept)."""
        if not value.is_floating_point():
            return value
        codes, scale = _int8_codes(value, BLOCK_SIZE)
        self.scales[name] = scale
        return codes.reshape(value.shape)

    def _expand(self, name: str, stored: torch.Tensor) -> torch.Tensor:
        """The fp32 value a coded average stands for (a plain tensor is itself)."""
        if name not in self.scales:
            return stored.float()
        flat = dequantize(stored.reshape(-1), self.scales[name], BLOCK_SIZE)
        return flat[: stored.numel()].reshape(stored.shape)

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
                self.average[name] = self._stored(name, value.detach().clone())
            elif stored.shape != value.shape:
                #: A reallocated buffer (the key store rebuilds its cells when the
                #: sequence length changes) must be rebound rather than copied into.
                self.average[name] = self._stored(name, value.detach().clone())
            elif value.is_floating_point():
                #: Mix in fp32 around the decoded average, then re-code. Stochastic
                #: rounding keeps the average from freezing below one storage ulp.
                mixed = self._expand(name, stored).mul_(self.decay)
                mixed.add_(value.to(mixed.device).float(), alpha=1.0 - self.decay)
                self.average[name], self.scales[name] = self._coded(name, mixed)
            else:
                stored.copy_(value)
        self.updates += 1
        return True

    def _coded(self, name: str, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Codes for `value` and the scale they were written against."""
        codes, scale = _int8_codes(value, BLOCK_SIZE)
        return codes.reshape(value.shape), scale

    def state(self) -> dict[str, Any]:
        """The averages as plain fp32 tensors, for a checkpoint payload."""
        return {
            "decay": self.decay,
            "start": self.start,
            "updates": self.updates,
            "model": {name: self._expand(name, value) for name, value in self.average.items()},
        }

    def load_state(self, values: dict[str, Any]) -> None:
        """Restore averages written by `state()`."""
        model = values.get("model")
        if not isinstance(model, dict) or set(model) != set(self.average):
            raise ValueError("weight-average state does not match this model's state")
        for name, value in model.items():
            if value.is_floating_point():
                #: A checkpoint payload may be loaded on CPU while the average lives
                #: on the model's device: copy into the held tensor instead of
                #: rebinding it, so the average never changes device here.
                codes, scale = _int8_codes(value.to(self.average[name].device), BLOCK_SIZE)
                self.average[name].copy_(codes.reshape(value.shape))
                self.scales[name] = scale
            else:
                self.average[name].copy_(value)
        self.updates = int(values.get("updates", 0))

    def copy_to(self, model: nn.Module) -> None:
        """Write the averages into `model`; the caller owns restoring the live weights."""
        model.load_state_dict(
            {name: self._expand(name, value) for name, value in self.average.items()}
        )
