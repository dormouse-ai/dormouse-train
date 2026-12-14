"""A learned compute budget: one hard execution gate per block and per extra pass.

Every number in this stack is hand-set: three blocks, six passes, which attention
kind. This module moves those choices into the loss. Each gate is a scalar
probability read from the window's mean state. Below 0.5 the slot is not called at
all, so the saving is a skipped GEMM, not a mask. The objective charges

    beta * expected_cost,   expected_cost in [0, 1] = fraction of the hand-set
    stack's FLOPs the gates leave alive

FLOPs are per-token counts, so the charge is already marginal per token and does
not grow with the batch. Block 0 is the stem and is not gated: the cheapest stack
this can reach is one block by one pass, never the empty model.

A gate at one is bit-for-bit the ungated forward, because the executed slot enters
as `h + m * (slot(h) - h)`. The straight-through term `m = 1 + p - p.detach()`
carries the task gradient into the gate while the slot is on, so the gate is paid
for by the loss it saves, not only by the cost it incurs. A gate at zero has no
task path left; switching off is a prune, not a reversible blend. That is
deliberate: the report asks what the model switches off, and a gate that can
reopen would hide a collapse rather than show it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from dormouse_core.counters import Counters
from torch import nn

from dormouse_train.config import ModelConfig

__all__ = ["SelfCost", "block_flops"]

#: sigmoid(3) = 0.95: every slot starts on, and the task loss has room to hold it.
GATE_INIT = 3.0
#: HBM traffic charged as the roofline FLOPs it displaces at 4 FLOP/byte.
MEM_FLOP_PER_BYTE = 4.0


def block_flops(config: ModelConfig, kind: str, seq: int) -> float:
    """Nominal forward FLOPs per token for one block, plus its KV traffic.

    The FFN and the projections dominate, so the accounting uses the configured
    widths rather than a profiler: two FLOPs per weight per token. GQA adds the
    sequence-wide QK and AV products and its KV cache read; KDA has a recurrent
    state and pays for the decay and write projections instead. The numbers are
    compared across arms of the same run, where every constant cancels.
    """
    d = config.d_model
    d_attn = config.n_heads * config.head_dim
    ffn = 6.0 * d * config.d_ffn
    if kind == "kda":
        #: q, k, v, out at full width, plus the decay and write maps.
        attn = 8.0 * d * d + 4.0 * d * d
        return ffn + attn
    kv_width = config.n_kv_heads * config.head_dim
    proj = 2.0 * d * d_attn + 4.0 * d * kv_width + 2.0 * d * d_attn
    core = 4.0 * seq * d_attn
    kv_bytes = 2.0 * kv_width * seq * 2.0
    return ffn + proj + core + kv_bytes * MEM_FLOP_PER_BYTE


class SelfCost(nn.Module):
    """The gates, the FLOP accounting and the penalty, in one place."""

    def __init__(
        self, config: ModelConfig, kinds: Sequence[str], blocks: Sequence[nn.Module] | None = None
    ) -> None:
        """Build one gate per gated block and per extra pass; block 0 is the stem."""
        super().__init__()
        if config.loop_passes < 2:
            raise ValueError("self_cost needs loop_passes >= 2: there is no pass to choose")
        if len(kinds) < 2:
            raise ValueError("self_cost needs at least two blocks: block 0 is the ungated stem")
        self.beta = float(config.self_cost)
        self.w_param = float(config.self_cost_param_weight)
        self.w_loop = float(config.self_cost_loop_weight)
        self.form = str(config.self_cost_form)
        if self.form not in ("log", "linear"):
            raise ValueError(f"self_cost_form={self.form!r} is not log or linear")
        self.passes = int(config.loop_passes)
        self.layers = len(kinds)
        self.loop_start = min(round(config.loop_start_frac * self.layers), self.layers - 1)
        self.loop_end = max(self.loop_start + 1, round(config.loop_end_frac * self.layers))
        self.loop_end = min(self.loop_end, self.layers)
        slots = (self.layers - 1) + (self.passes - 1)
        #: One scalar per slot. A Linear head reading the pooled state was tried first and
        #: its 768 weights ran away: Adam takes a full-rate step per coordinate, so the
        #: dot product moved the logit by 0.1 per step and the stack pruned itself within
        #: 60 steps. Architecture is a per-window decision, not a per-state one, and one
        #: parameter per slot is the whole decision.
        self.logits = nn.Parameter(torch.full((slots,), GATE_INIT))
        self.flops = [block_flops(config, kind, config.seq_len) for kind in kinds]
        #: Permanent weights per block: charged once by the parameter term, never per pass.
        self.params = [
            sum(parameter.numel() for parameter in block.parameters()) if blocks else 0
            for block in (blocks or [None] * self.layers)  # type: ignore[list-item]
        ]
        self.reference = sum(
            self.flops[i] * (1 + (self.loop_start <= i < self.loop_end) * (self.passes - 1))
            for i in range(self.layers)
        )
        self.window_flops = sum(
            self.flops[i] for i in range(self.layers) if self.loop_start <= i < self.loop_end
        )
        self.reference_cost = (
            self.w_param * sum(self.params) + self.w_loop * self.passes * self.window_flops
        )
        if self.form == "linear" and self.reference_cost <= 0.0:
            raise ValueError("self_cost linear reference is zero: at least one term must be on")
        #: Filled by the forward; the loss reads them and the journal reports them.
        self._block_p: dict[int, torch.Tensor] = {}
        self._pass_p: list[torch.Tensor] = []
        self._block_on: dict[int, bool] = {}
        self._pass_on: list[bool] = []
        self._block_mask: dict[int, torch.Tensor] = {}
        self.last_penalty = 0.0
        self.last_cost = 0.0
        #: Measured anchors. The reference is the E0 configuration; the current value is
        #: re-read at every eval, so a structural delete would move the ratio. Until the
        #: trainer sets them, both ratios are one and the charge is the FLOPs term alone.
        self.mem_ref = 1.0
        self.mem_now = 1.0
        self.mem_anchored = False
        self.file_ref = 1.0
        self.file_now = 1.0
        self._ref_expected: float | None = None
        self._ref_expected = self._initial_expected()

    # ---------------------------------------------------------------- forward
    def begin_forward(self) -> None:
        """Drop the last forward's decisions; one call at the top of `_hidden`."""
        self._block_p = {}
        self._pass_p = []
        self._block_on = {}
        self._pass_on = []
        self._block_mask = {}

    def _probability(self, head: int) -> torch.Tensor:
        """`[1]` sigmoid gate for one slot, in fp32."""
        return torch.sigmoid(self.logits[head]).reshape(1)

    def block_gate(
        self, index: int, h: torch.Tensor, counters: Counters | None = None
    ) -> tuple[torch.Tensor | float, bool]:
        """The straight-through mask for block `index` and whether to run it."""
        p = self._probability(index - 1)
        self._block_p[index] = p
        on = float(p.detach()) >= 0.5
        self._block_on[index] = on
        if counters is not None:
            counters.count("selfcost_gate")
            counters.count("selfcost_block_on", int(on))
        if not on:
            return 0.0, False
        mask = (1.0 + p - p.detach()).to(h.dtype)
        self._block_mask[index] = mask
        return mask, True

    def pass_gate(
        self, pass_index: int, h: torch.Tensor, counters: Counters | None = None
    ) -> tuple[torch.Tensor | float, bool]:
        """The straight-through mask for extra pass `pass_index` and whether to run it."""
        p = self._probability(self.layers - 1 + pass_index)
        self._pass_p.append(p)
        on = float(p.detach()) >= 0.5
        self._pass_on.append(on)
        if counters is not None:
            counters.count("selfcost_gate")
            counters.count("selfcost_pass_on", int(on))
        if not on:
            return 0.0, False
        return (1.0 + p - p.detach()).to(h.dtype), True

    def block_executed(self, index: int) -> bool:
        """Whether block `index` survived the first traversal's hard decision."""
        return self._block_on.get(index, True)

    def block_mask(self, index: int) -> torch.Tensor:
        """The straight-through mask the first traversal built for block `index`."""
        return self._block_mask[index]

    # ------------------------------------------------------------ accounting
    def expected(self) -> torch.Tensor:
        """Expected per-token FLOPs: block gates, each multiplied by the pass gates."""
        passes = torch.stack(self._pass_p).sum() if self._pass_p else torch.zeros(())
        #: A tensor zero on the gates' device, so the float constants below stay tensors.
        first = passes * 0.0 + self.flops[0]
        window = passes * 0.0 + self.flops[0]
        for index in range(1, self.layers):
            alive = self._block_p[index] * self.flops[index]
            first = first + alive
            if self.loop_start <= index < self.loop_end:
                window = window + alive
        return ((first + passes * window) / self.reference).reshape(())

    def _linear_terms(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expected (parameters, window FLOPs, total passes) from the soft gates."""
        extra = torch.stack(self._pass_p).sum() if self._pass_p else torch.zeros(())
        total = extra * 0.0 + (1.0 + extra)
        params = extra * 0.0 + float(self.params[0])
        window = extra * 0.0 + (float(self.flops[0]) if self.loop_start == 0 else 0.0)
        for index in range(1, self.layers):
            p = self._block_p[index]
            params = params + p * self.params[index]
            if self.loop_start <= index < self.loop_end:
                window = window + p * self.flops[index]
        return params, window, total

    def expected_cost(self) -> torch.Tensor:
        """`w_param * params + w_loop * passes * flops_per_pass`, zero at the reference.

        `params` is charged once, so a pass that reuses existing weights does not
        repeat it. `flops_per_pass` is one traversal of the looped window. Dividing by
        the reference and subtracting one puts the full stack at exactly zero, so the
        charge is the signed distance from the reference, not a fraction of it.
        """
        params, window, passes = self._linear_terms()
        raw = self.w_param * params + self.w_loop * passes * window
        return (raw / self.reference_cost - 1.0).reshape(())

    def executed(self) -> float:
        """Executed fraction of the reference FLOPs, from the hard masks."""
        extra = sum(self._pass_on)
        first = self.flops[0]
        window = self.flops[0]
        for index in range(1, self.layers):
            if not self._block_on.get(index, False):
                continue
            first += self.flops[index]
            if self.loop_start <= index < self.loop_end:
                window += self.flops[index]
        return (first + extra * window) / self.reference

    def set_cost(
        self,
        *,
        mem_mb: float | None = None,
        file_mb: float | None = None,
        reference: bool = False,
    ) -> None:
        """Record a measured memory or file anchor, or the current value at an eval.

        The reference is the plain-loss configuration (E0), so at E0 every ratio is one
        and the objective is exactly the loss. Memory is training peak, file is the
        quantised artifact; both are measured by the trainer, never read from config.
        """
        if mem_mb is not None:
            value = max(float(mem_mb), 1e-9)
            if reference:
                self.mem_ref = value
                self.mem_now = value
                self.mem_anchored = True
            else:
                self.mem_now = value
        if file_mb is not None:
            value = max(float(file_mb), 1e-9)
            if reference:
                self.file_ref = value
                self.file_now = value
            else:
                self.file_now = value

    def _initial_expected(self) -> float:
        """The soft expected FLOPs fraction at the gate init, fixed for the whole run.

        Computing it analytically instead of latching the first forward keeps the
        reference identical across a resume: a run that reloads weights at step 2,000
        must not silently renormalise the charge to the gates it has already learned.
        """
        p = float(torch.sigmoid(torch.tensor(GATE_INIT)))
        first = self.flops[0]
        window = self.flops[0]
        for index in range(1, self.layers):
            alive = p * self.flops[index]
            first += alive
            if self.loop_start <= index < self.loop_end:
                window += alive
        passes = (self.passes - 1) * p
        return (first + passes * window) / self.reference

    def log_cost(self) -> torch.Tensor:
        """`log cost` with three dimensionless ratios, one third of the log each.

        The FLOPs ratio is the expected fraction the gates leave alive, normalised by
        the same expectation at the reference. Memory and file are measured scalars, so
        their terms are constants within a run; they keep the reported objective honest
        even when the only live structural axis is execution.
        """
        expected = self.expected()
        flops = expected / max(float(self._ref_expected or 1.0), 1e-9)
        return (
            torch.log(flops.clamp_min(1e-9))
            + math.log(max(self.mem_now, 1e-9) / self.mem_ref)
            + math.log(max(self.file_now, 1e-9) / self.file_ref)
        ) / 3.0

    def penalty(self) -> torch.Tensor:
        """`beta * cost`, a scalar added to the per-token loss."""
        cost = self.expected_cost() if self.form == "linear" else self.log_cost()
        value = self.beta * cost
        self.last_penalty = float(value.detach())
        self.last_cost = float(cost.detach())
        return value

    def summary(self) -> dict[str, object]:
        """The journal's view: gates by slot, expected and executed FLOP shares."""
        blocks = [1.0] + [round(float(self._block_p[i].detach()), 4) for i in range(1, self.layers)]
        passes = [round(float(p.detach()), 4) for p in self._pass_p]
        executed = self.executed()
        expected = float(self.expected().detach())
        out: dict[str, object] = {
            "beta": self.beta,
            "form": self.form,
            "param_weight": self.w_param,
            "loop_weight": self.w_loop,
            "block_p": blocks,
            "pass_p": passes,
            "block_on": [True] + [self._block_on.get(i, False) for i in range(1, self.layers)],
            "pass_on": list(self._pass_on),
            "expected_frac": round(expected, 4),
            "executed_frac": round(executed, 4),
            "log_cost": round(self.last_cost, 6),
            "cost_ratio": round(math.exp(self.last_cost), 6),
            "mem_ratio": round(self.mem_now / self.mem_ref, 6),
            "file_ratio": round(self.file_now / self.file_ref, 6),
            "gflops_per_token": round(executed * self.reference / 1e9, 4),
            "ref_gflops_per_token": round(self.reference / 1e9, 4),
        }
        if self.form == "linear":
            params, window, total = (float(value.detach()) for value in self._linear_terms())
            raw = self.w_param * params + self.w_loop * total * window
            out.update(
                {
                    "passes": round(total, 4),
                    "passes_executed": 1 + sum(self._pass_on),
                    "params": round(params, 1),
                    "params_executed": self.params[0]
                    + sum(
                        self.params[i]
                        for i in range(1, self.layers)
                        if self._block_on.get(i, False)
                    ),
                    "params_reference": sum(self.params),
                    "cost": round(float(self.expected_cost().detach()), 4),
                    "cost_raw": round(raw, 1),
                    "cost_reference": round(self.reference_cost, 1),
                    "param_frac": round(self.w_param * params / self.reference_cost, 4),
                    "loop_frac": round(self.w_loop * total * window / self.reference_cost, 4),
                }
            )
        return out
