"""Per-parameter gradient cap at `multiple` x each parameter's own EMA of max|g|.

One factor <=1 per parameter (direction untouched), seeded by the first step's peak.
The average reads `min(peak, ceiling)`, so a spike cannot disarm its own ceiling.
State is device tensors (descriptor tables via `paramtail`); no host reads in the hot
path, so the clip sits inside a captured CUDA graph. Baseline (pre-redesign) semantics:
first call only measures, `nan_to_num_` after scaling, zero-peak re-seeds on first
nonzero peak. Clip-reporting/redesign fields are separate dirty-tree work, not here.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from . import paramtail

__all__ = ["PerParamClip"]

_EPS = 1e-30  # floor so a zero-average parameter cannot divide by zero


def _as_int(value: object) -> int:
    """A counter saved by an older payload may be absent; anything else must be an int."""
    return value if isinstance(value, int) else 0


class PerParamClip:
    """Cap each gradient at `multiple` x its running max|g| (one-pole over clipped peaks).

    Reference lives in one flat buffer per dtype; `seeded` is the device-side
    `average[index] is None` (an unseeded parameter only measures).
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
        self.tables, self._slots = paramtail.dtype_tables(self.parameters, device=device)
        for table in self.tables.values():
            rows = len(table.slots)
            table.ref = torch.zeros(rows, dtype=table.dtype, device=device)
            table.seeded = torch.zeros(rows, dtype=torch.int32, device=device)
            table.factors = torch.zeros(rows, dtype=table.dtype, device=device)
            table.block_max = torch.zeros(
                len(table.param_of_block), dtype=torch.float32, device=device
            )
        self.scaled = torch.zeros(
            (), dtype=torch.int32, device=device
        )  # device counters: no hot-path sync
        self.calls = torch.zeros((), dtype=torch.int32, device=device)
        self.worst = torch.ones((), dtype=torch.float32, device=device)  # smallest factor last step
        self.worst_bits = torch.full((), paramtail.ONE_BITS, dtype=torch.int32, device=device)
        self._grad_ptrs: list[int] | None = None
        self._seeded_host = [False] * len(self.parameters)  # host copy for the capturable loop path
        self._fused = (
            device.type == "cuda"
            and paramtail.available()
            and all(parameter.is_contiguous() for parameter in self.parameters)
            and all(table.code >= 0 for table in self.tables.values())
        )

    def _table_row(self, index: int) -> tuple[Any, int] | None:
        slot = self._slots[index]
        if slot is None:
            return None
        table = self.tables[slot[0]]
        assert table.ref is not None and table.seeded is not None
        return table, slot[1]

    @property
    def average(self) -> list[torch.Tensor | None]:
        """The reference per parameter, `None` where the first step has not landed."""
        out: list[torch.Tensor | None] = []
        for index in range(len(self.parameters)):
            got = self._table_row(index)
            if got is None:
                out.append(None)
                continue
            table, row = got
            seeded = bool(table.seeded[row]) if self._fused else self._seeded_host[index]
            out.append(table.ref[row] if seeded else None)
        return out

    def __call__(self) -> torch.Tensor:
        """Scale every gradient in place; return the smallest factor applied (1 = none)."""
        self.calls += 1
        if self._fused and self._publish():
            self.worst_bits.fill_(paramtail.ONE_BITS)
            for table in self.tables.values():
                assert table.ref is not None
                assert table.seeded is not None
                paramtail.clip_step(
                    table,
                    table.ref,
                    table.seeded,
                    self.scaled,
                    self.worst_bits,
                    self.multiple,
                    1.0 - self.decay,
                )
            self.worst.copy_(self.worst_bits.view(torch.float32))
            return self.worst
        return self._loop()

    def _publish(self) -> bool:
        """Point the table at this step's gradients; False when they cannot be walked.

        Addresses are compared with last step's (the allocator's set changes); a
        grad-less parameter gets address zero and the kernel skips it.
        """
        grads = [parameter.grad for parameter in self.parameters]
        if any(grad is not None and not grad.is_contiguous() for grad in grads):
            return False
        pointers = [0 if grad is None else grad.data_ptr() for grad in grads]
        if pointers == self._grad_ptrs:
            return True
        for table in self.tables.values():
            rows = [(0, 0, 0)] * len(table.slots)
            for row, index in enumerate(table.slots):
                grad = grads[index]
                if grad is not None and grad.dtype == table.dtype:
                    rows[row] = (grad.numel(), grad.data_ptr(), 0)
            paramtail.write_rows(table, rows)
        self._grad_ptrs = pointers
        return True

    def _loop(self) -> torch.Tensor:
        """The per-tensor reference path: one torch expression per parameter."""
        self.worst.fill_(1.0)
        for index, parameter in enumerate(self.parameters):
            grad = parameter.grad
            if grad is None:
                continue
            got = self._table_row(index)
            assert got is not None, "a parameter that requires grad is floating"
            table, row = got
            reference = table.ref[row]
            peak = grad.detach().abs().amax()
            if not self._seeded_host[index]:
                reference.copy_(peak)
                table.seeded[row].fill_(1)
                self._seeded_host[index] = True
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
        state: dict[str, Any] = {
            "scaled": self.scaled,
            "calls": self.calls,
            "worst": self.worst,
            "worst_bits": self.worst_bits,
        }
        seen: set[int] = set()
        for index in range(len(self.parameters)):
            got = self._table_row(index)
            if got is None:
                continue
            table, _row = got
            if id(table) in seen:
                continue
            seen.add(id(table))
            state[str(table.dtype)] = {"ref": table.ref, "seeded": table.seeded}
        return state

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
            got = self._table_row(index)
            if got is None:
                assert value is None, "a parameter that requires grad is floating"
                continue
            table, row = got
            if value is None:
                table.seeded[row] = 0
                self._seeded_host[index] = False
            else:
                assert isinstance(value, torch.Tensor)
                table.ref[row].copy_(value)
                table.seeded[row] = 1
                self._seeded_host[index] = True
        self.scaled.fill_(_as_int(values.get("scaled")))
        self.calls.fill_(_as_int(values.get("calls")))
        self._grad_ptrs = None
