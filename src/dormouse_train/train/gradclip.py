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
the ceiling exactly when it is needed. The update reads `min(peak, ceiling)` at the
single base rate `1-decay` for every move. The step bounds are arithmetic, not extra
code: the target never exceeds the ceiling, so at the default multiple 4.0 one step
moves the reference up at most 3% (inside the 1.30x growth cap), down at most 1%
(the 0.99x decay floor, for any multiple), and the reference - a convex combination
of its old value and a target at most this step's peak - never exceeds the largest
peak seen. A faster rate on clipped steps was tried and removed: the paired probe
in `research/CLIP-REDESIGN.md` section 7 measured harm from burst release.

GPU-ONLY STATE, NO HOST READS. The averages are tensors on the parameter's device and
every operation is elementwise or a reduction, so the clip can sit inside a captured
CUDA graph. On CUDA the whole pass is one Triton kernel per dtype over a descriptor
table, so the cost is the traffic and not 1,100 launches; the per-tensor loop below is
the CPU path and the reference the kernel is checked against.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from . import paramtail

__all__ = ["PerParamClip"]

#: Floor for the scale division, so a parameter whose average is exactly zero (an
#: untouched embedding row, a frozen scale) cannot divide by it.
_EPS = 1e-30


def _group_of(name: str) -> str:
    """Journal group for a parameter name, by dot segment (boundary reporting only)."""
    parts = name.split(".")
    if "embed" in parts:
        return "embedding"
    if any(part in ("attn", "attention") for part in parts):
        return "attn"
    if any(part in ("mlp", "ffn") for part in parts):
        return "mlp"
    if "norm" in parts or (parts[-1:] == ["scale"] and "beta" in parts):
        return "norm_scale"
    return "other"


def _as_int(value: object) -> int:
    """A counter saved by an older payload may be absent; anything else must be an int."""
    return value if isinstance(value, int) else 0


class PerParamClip:
    """Cap each parameter's gradient at `multiple` times its own running maximum.

    The average is a one-pole filter over the step's `min(max|g|, ceiling)`: `decay`
    close to one means a single spike barely moves the reference, which is what lets the
    next spike be caught at the same ceiling.

    The reference lives in one flat buffer per dtype, so the fused kernel is one launch
    for every bf16 parameter and one for every fp32 one. `seeded` is the device side of
    the old `average[index] is None`: a parameter with no reference yet only measures.
    """

    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        *,
        multiple: float,
        decay: float = 0.99,
        names: Iterable[str] | None = None,
    ) -> None:
        if multiple <= 0.0:
            raise ValueError(f"multiple={multiple} scales every gradient to zero")
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay={decay} is not in [0, 1)")
        given = list(parameters)
        given_names = list(names) if names is not None else None
        if given_names is not None and len(given_names) != len(given):
            raise ValueError("gradient clip names do not match its parameters")
        keep = [index for index, parameter in enumerate(given) if parameter.requires_grad]
        self.parameters = [given[index] for index in keep]
        self.names = (
            [given_names[index] for index in keep]
            if given_names is not None
            else [f"parameter_{index}" for index in range(len(self.parameters))]
        )
        self.multiple = float(multiple)
        self.decay = float(decay)
        device = self.parameters[0].device if self.parameters else torch.device("cpu")
        #: One scalar per parameter, created on the first step from that step's own
        #: maximum. `seeded` is that state on the device, where the kernel can read it.
        self.tables, self._slots = paramtail.dtype_tables(self.parameters, device=device)
        for table in self.tables.values():
            rows = len(table.slots)
            table.ref = torch.zeros(rows, dtype=table.dtype, device=device)
            table.seeded = torch.zeros(rows, dtype=torch.int32, device=device)
            table.factors = torch.zeros(rows, dtype=table.dtype, device=device)
            table.block_max = torch.zeros(
                len(table.param_of_block), dtype=torch.float32, device=device
            )
            #: Transient window reporting (reset at every snapshot): how many steps
            #: clipped this row, and the smallest factor it applied in the window.
            table.clip_count = torch.zeros(rows, dtype=torch.int16, device=device)
            table.clip_min_bits = torch.full(
                (rows,), paramtail.ONE_BITS, dtype=torch.int32, device=device
            )
        #: Diagnostic counters, kept on the device so the hot path never synchronises.
        self.scaled = torch.zeros((), dtype=torch.int32, device=device)
        self.calls = torch.zeros((), dtype=torch.int32, device=device)
        #: The smallest factor the last step applied, `1` when nothing was clipped.
        self.worst = torch.ones((), dtype=torch.float32, device=device)
        #: `worst` as a float bit pattern: the kernel's running minimum is an integer one.
        self.worst_bits = torch.full((), paramtail.ONE_BITS, dtype=torch.int32, device=device)
        #: Steps since the last `snapshot_window()`; device-side so a captured
        #: replay counts too, and read only at an eval boundary.
        self.window_steps = torch.zeros((), dtype=torch.int32, device=device)
        self._grad_ptrs: list[int] | None = None
        #: The loop path's copy of `seeded`, on the host: `bool(seeded[row])` is a device
        #: read, and the loop has to stay capturable into a CUDA graph as the old code was.
        self._seeded_host = [False] * len(self.parameters)
        self._fused = (
            device.type == "cuda"
            and paramtail.available()
            and all(parameter.is_contiguous() for parameter in self.parameters)
            and all(table.code >= 0 for table in self.tables.values())
        )

    @property
    def average(self) -> list[torch.Tensor | None]:
        """The reference per parameter, `None` where the first step has not landed."""
        out: list[torch.Tensor | None] = []
        for index in range(len(self.parameters)):
            slot = self._slots[index]
            if slot is None:
                out.append(None)
                continue
            table = self.tables[slot[0]]
            assert table.ref is not None and table.seeded is not None
            #: The loop path keeps its copy on the host: a captured graph cannot run the
            #: `fill_` that would tell it a reference exists after the capture restored
            #: the device flags to zero.
            seeded = bool(table.seeded[slot[1]]) if self._fused else self._seeded_host[index]
            out.append(table.ref[slot[1]] if seeded else None)
        return out

    def __call__(self) -> torch.Tensor:
        """Scale every gradient in place; return the smallest factor applied (1 = none)."""
        self.calls += 1
        self.window_steps += 1
        if self._fused and self._publish():
            self.worst_bits.fill_(paramtail.ONE_BITS)
            for table in self.tables.values():
                assert table.ref is not None
                assert table.seeded is not None
                assert table.clip_count is not None and table.clip_min_bits is not None
                paramtail.clip_step(
                    table,
                    table.ref,
                    table.seeded,
                    self.scaled,
                    self.worst_bits,
                    self.multiple,
                    1.0 - self.decay,
                    table.clip_count,
                    table.clip_min_bits,
                )
            self.worst.copy_(self.worst_bits.view(torch.float32))
            return self.worst
        return self._loop()

    def _publish(self) -> bool:
        """Point the table at this step's gradients; False when they cannot be walked.

        One address per parameter, compared against the last step's: autograd allocates
        the gradients it accumulates into, so the set changes when the allocator hands
        back different memory. A parameter with no gradient gets address zero and the
        kernel skips it, which is the old `grad is None: continue`.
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
            slot = self._slots[index]
            assert slot is not None, "a parameter that requires grad is floating"
            table = self.tables[slot[0]]
            assert table.ref is not None and table.seeded is not None
            row = slot[1]
            reference = table.ref[row]
            seeded = table.seeded[row]
            peak = grad.detach().abs().amax()
            #: The scrubbed peak: a non-finite peak (inf/nan element) reads as 0, the
            #: `nan_to_num_` production's pre-scrub does to the gradient itself. The
            #: reference only ever reads this, so one bad step can seed or move it to
            #: nan/inf and zero every later gradient for the parameter (audit 2026-12-15
            #: case1/case2). The factor below still reads the RAW peak, so an inf/nan
            #: step keeps its old zeroed gradient and counters; only the reference
            #: update and the seeding step change.
            clean = torch.nan_to_num(peak, nan=0.0, posinf=0.0, neginf=0.0)
            if not self._seeded_host[index]:
                reference.copy_(clean)
                seeded.fill_(1)
                self._seeded_host[index] = True
                #: `continue` used to return the gradient untouched, unlike the fused
                #: arm whose scale kernel scrubs. Scrub it identically now.
                grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                continue
            #: A parameter whose first gradient is exactly zero (a low-rank factor whose
            #: partner is still zero at step 0) would otherwise keep a zero ceiling and
            #: multiply every later gradient by zero: the adapter's `down` stayed at its
            #: initial draw for 500 steps for exactly this reason. Re-seed from the first
            #: nonzero peak; the compare stays on the device so a graph can capture it.
            empty = reference <= 0
            ceiling = torch.where(empty, peak, reference) * self.multiple
            factor = torch.clamp(ceiling / peak.clamp_min(_EPS), max=1.0)
            clipped = factor < 1.0
            self.scaled += clipped.to(torch.int32)
            self.worst.copy_(torch.minimum(self.worst, factor))
            assert table.clip_count is not None and table.clip_min_bits is not None
            table.clip_count[row] += clipped.to(torch.int16)
            table.clip_min_bits[row] = torch.minimum(
                table.clip_min_bits[row], factor.to(torch.float32).view(torch.int32)
            )
            #: `lerp_` reads the clipped part only, so the reference cannot chase a spike.
            #: One base rate for every move: with the target capped at the ceiling,
            #: an upward step gains at most `(1-decay)*(multiple-1)` of the reference
            #: and a downward step loses at most `1-decay` of it (see module docstring).
            #: `torch.minimum` propagates a NaN operand and the ceiling itself is
            #: inf/nan when `peak` is and the reference is empty, so the target is
            #: built from the scrubbed peak and scrubbed again: a non-finite peak
            #: moves the reference toward 0 (then the `empty` re-seed below refills
            #: it from the next finite step) instead of poisoning it permanently.
            #: A merely overflowing finite ceiling still reads as the peak.
            target = torch.nan_to_num(
                torch.minimum(clean, ceiling), nan=0.0, posinf=0.0, neginf=0.0
            )
            reference.lerp_(target, 1.0 - self.decay)
            reference.copy_(torch.where(empty, clean, reference))
            #: `inf * 0` is `nan`, and a `nan` element multiplies through its whole row.
            #: Clearing after the scale is what makes the cap able to bound an overflow
            #: instead of only shrinking a large but finite gradient.
            grad.mul_(factor.to(grad.dtype)).nan_to_num_(0.0)
        return self.worst

    def capture(self) -> dict[str, Any]:
        """The buffers a CUDA graph's undo has to restore, by identity."""
        state: dict[str, Any] = {
            "scaled": self.scaled,
            "calls": self.calls,
            "worst": self.worst,
            "worst_bits": self.worst_bits,
            "window_steps": self.window_steps,
        }
        for name, table in self.tables.items():
            state[str(name)] = {
                "ref": table.ref,
                "seeded": table.seeded,
                "clip_count": table.clip_count,
                "clip_min_bits": table.clip_min_bits,
            }
        return state

    def snapshot_window(self) -> dict[str, Any]:
        """Copy and zero the window accumulators; called only at an eval boundary.

        Returns the steps since the last snapshot, the clipped fraction of
        (rows x steps), the 8 most-clipped rows as `[name, shape, count,
        min_factor]`, and per-group clipped param-step totals. Transient
        state: it is not checkpointed and a restore resets it, so the first
        post-resume window covers only post-resume steps.
        """
        steps = int(self.window_steps)
        groups = {"embedding": 0, "attn": 0, "mlp": 0, "norm_scale": 0, "other": 0}
        entries: list[tuple[str, list[int], int, float]] = []
        rows = 0
        for table in self.tables.values():
            if table.clip_count is None or table.clip_min_bits is None:
                continue
            counts = table.clip_count.detach().clone()
            mins = table.clip_min_bits.detach().clone()
            table.clip_count.zero_()
            table.clip_min_bits.fill_(paramtail.ONE_BITS)
            count_list = counts.tolist()
            min_list = mins.view(torch.float32).tolist()
            for row, index in enumerate(table.slots):
                rows += 1
                count = int(count_list[row])
                groups[_group_of(self.names[index])] += count
                if count > 0:
                    entries.append(
                        (
                            self.names[index],
                            list(self.parameters[index].shape),
                            count,
                            round(float(min_list[row]), 6),
                        )
                    )
        self.window_steps.zero_()
        entries.sort(key=lambda entry: entry[2], reverse=True)
        clipped = sum(groups.values())
        return {
            "steps": steps,
            "frac": clipped / (rows * steps) if rows and steps else 0.0,
            "top8": [[name, shape, count, factor] for name, shape, count, factor in entries[:8]],
            "groups": groups,
        }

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
        if not isinstance(averages, list) or len(averages) != len(self.parameters):
            raise ValueError("gradient clip state does not match this model's parameters")
        for index, value in enumerate(averages):
            slot = self._slots[index]
            if slot is None:
                assert value is None, "a parameter that requires grad is floating"
                continue
            table = self.tables[slot[0]]
            assert table.ref is not None and table.seeded is not None
            if value is None:
                table.seeded[slot[1]] = 0
                self._seeded_host[index] = False
            else:
                assert isinstance(value, torch.Tensor)
                table.ref[slot[1]].copy_(value)
                table.seeded[slot[1]] = 1
                self._seeded_host[index] = True
        self.scaled.fill_(_as_int(values.get("scaled")))
        self.calls.fill_(_as_int(values.get("calls")))
        #: Window accumulators are transient: a restore starts a fresh window.
        self.window_steps.zero_()
        for table in self.tables.values():
            if table.clip_count is not None:
                table.clip_count.zero_()
            if table.clip_min_bits is not None:
                table.clip_min_bits.fill_(paramtail.ONE_BITS)
        self._grad_ptrs = None
