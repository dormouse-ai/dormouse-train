"""Per-token write gates for the middle-layer loop.

The loop runs the block window `[loop_start, loop_end)` an extra `loop_passes - 1`
times, each pass writing through a gate measured from the stream it is about to
change:

    beta_p(h) = clamp(sigmoid(W_p h + b_p + exposure), 0.05, 1)
    h        = h + beta_p (window(h) - h)

The floor keeps the write on the gradient's path. `exposure` is a non-parameter bias
the trainer moves from `loop_bias_start` to `loop_bias_end`. `score()` is the
unclamped probability; `forward()` is the clamped value the residual uses.
"""

from __future__ import annotations

import os
from typing import Any, cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn
from torch.utils.checkpoint import checkpoint

from . import fused

__all__ = ["GATE_CEIL", "GATE_FLOOR", "LoopGates"]

__concepts__ = ("LoopGates",)

GATE_FLOOR = 0.05
GATE_CEIL = 1.0

#: Width of the two-stream exchange's q/k/v; 64 keeps the coupling at ~0.2M numbers.
EXCHANGE_RANK = 64


class LoopGates(nn.Module):
    """One scalar write gate per token and extra pass, plus the curriculum bias."""

    #: Declared for the type checker: `register_buffer` returns nothing.
    exposure: torch.Tensor

    def __init__(self, d_model: int, passes: int) -> None:
        """Build `passes - 1` gates; weights start neutral and exposure starts closed."""
        super().__init__()
        if d_model < 1:
            raise LoudError(
                f"LoopGates(d_model={d_model})",
                "the gate reads the residual width, which must be positive",
            )
        if passes < 2:
            raise LoudError(
                f"LoopGates(passes={passes})",
                "a loop has at least one extra pass; 1 is the flat stack and builds no gate",
            )
        self.passes = passes
        self.gates = nn.ModuleList(nn.Linear(d_model, 1, bias=True) for _ in range(passes - 1))
        for gate in self.gates:
            linear = cast(nn.Linear, gate)
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)
        self.register_buffer("exposure", torch.zeros(()))

    def set_exposure(self, bias: float) -> None:
        """Set the non-parameter logit bias the curriculum moves over the run."""
        self.exposure.fill_(bias)

    def score(self, h: torch.Tensor, pass_index: int) -> torch.Tensor:
        """`[batch, seq, 1]` unclamped write probability for one extra pass."""
        if not 0 <= pass_index < len(self.gates):
            raise LoudError(
                f"pass_index={pass_index} outside {len(self.gates)} gates",
                "one gate per extra pass",
            )
        return torch.sigmoid(self.gates[pass_index](h) + self.exposure)

    def forward(self, h: torch.Tensor, pass_index: int) -> torch.Tensor:
        """`[batch, seq, 1]` write fraction in `[GATE_FLOOR, GATE_CEIL]`."""
        return self.score(h, pass_index).clamp(GATE_FLOOR, GATE_CEIL)

    def extra_repr(self) -> str:
        """Print the pass count, the clamp and the current exposure."""
        return (
            f"passes={self.passes}, floor={GATE_FLOOR}, ceil={GATE_CEIL}, "
            f"exposure={float(self.exposure):.2f}"
        )


def pass_stream(
    model: Any,
    stream: torch.Tensor,
    counters: Counters | None,
    pass_index: int,
    *,
    carries: list[torch.Tensor | None] | None = None,
    checkpoint_blocks: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor | None] | None]:
    """One traversal of the looped window; the block map every pass form runs.

    `carries` is the scan's per-block recurrent state. When it is a list the blocks
    run through `Block.run`, the KDA state crosses the pass, and every block is
    checkpointed so a slice keeps one input instead of every activation. When it is
    None the pass runs the loop's configured form. The *policy* of a pass (gate
    blend, halting, anchor) belongs to the caller; this is only what a pass
    does to the input it is handed, so the scan and the loop cannot drift apart.
    """
    start, end = model.loop_start, model.loop_end
    window = list(model.blocks[start:end])
    out = stream
    new_carries: list[torch.Tensor | None] | None = None
    if carries is not None:
        new_carries = list(carries)
    for offset, block in enumerate(window):
        if carries is not None:
            assert new_carries is not None
            state0 = carries[offset]
            if checkpoint_blocks and torch.is_grad_enabled():
                if counters is not None:
                    counters.count("ckpt_blocks")
                outcome = checkpoint(block.run, out, counters, state0, use_reentrant=False)
            else:
                outcome = block.run(out, counters, state0)
            out, new_carries[offset] = cast(tuple[torch.Tensor, torch.Tensor | None], outcome)
            if counters is not None and state0 is not None:
                #: The state crossed the seam: a scan whose carry was always None would
                #: be a short-window model with extra steps.
                counters.count("scan_carry")
        elif checkpoint_blocks and torch.is_grad_enabled():
            out = cast(torch.Tensor, checkpoint(block, out, counters, use_reentrant=False))
        else:
            out = block(out, counters)
    return out, new_carries


def run_loop(
    model: Any,
    h: torch.Tensor,
    counters: Counters | None,
    on_pass: Any,
) -> torch.Tensor:
    """Run the middle window `loop_passes - 1` extra times, gate-blended."""
    gates = model.loop_gates
    assert gates is not None
    for pass_index in range(model.loop_passes - 1):
        score = gates.score(h, pass_index)
        beta = score.clamp(GATE_FLOOR, 1.0)
        if counters is not None:
            counters.count("loop_fwd")
            if beta.requires_grad:

                def _bwd(grad: torch.Tensor, c: Counters = counters) -> torch.Tensor:
                    c.count("loop_bwd")
                    return grad

                # torch 2.15 ships `Tensor.register_hook` without annotations.
                beta.register_hook(_bwd)
        start = h
        #: In the outer segment's replay every block is checkpointed again: without it the
        #: replay rebuilds all blocks' saved tensors at once, and the segment saves forward
        #: memory without lowering the backward peak. `fp4` is here for the same reason as
        #: `fp8`: its outer store is one tensor, the peak is the replay.
        block_ckpt = (
            model.grad_checkpoint
            and torch.is_grad_enabled()
            and os.environ.get("DORMOUSE_LOOP_CHECKPOINT", "") in ("full", "fp8", "fp4")
        )

        def _run_pass(
            state: torch.Tensor,
            pass_index: int = pass_index,
            block_ckpt: bool = block_ckpt,
        ) -> torch.Tensor:
            """One traversal of the looped window from the state handed to the pass.

            `pass_index` is bound as a default: a checkpoint recomputes this function
            during backward, after the enclosing loop has moved the variable on. The
            overall index is one higher: the first traversal is pass 0.
            """
            out, _ = pass_stream(
                model,
                state,
                counters,
                pass_index + 1,
                checkpoint_blocks=block_ckpt,
            )
            return out

        #: A captured graph and the loop's recompute are separate paths; this switch is
        #: for a shared card where the uncaptured passes would not fit. The recompute is
        #: exact, so BPB is unchanged and only wall time moves. `full`, `fp8` and `fp4`
        #: replay these pass checkpoints from inside the one segment checkpoint, so the
        #: replay holds one pass input per pass, not every block's activations.
        mode = os.environ.get("DORMOUSE_LOOP_CHECKPOINT", "")
        loop_ckpt = (
            model.grad_checkpoint
            and torch.is_grad_enabled()
            and mode in ("1", "full", "fp8", "fp4")
        )
        if loop_ckpt and mode == "fp8":
            stored = start.to(torch.float8_e4m3fn)
            inner = checkpoint(
                lambda state, dtype=start.dtype: _run_pass(state.to(dtype)),
                stored,
                use_reentrant=False,
            )
        elif loop_ckpt:
            inner = checkpoint(_run_pass, start, use_reentrant=False)
        else:
            inner = _run_pass(start)
        h = fused.residual_scale(h, inner - h, beta, counters)
        if not torch.is_grad_enabled():
            #: Eval-only: the running max the journal and the pass-curve probe read. Never
            #: read under grad, where the host sync would break a captured step.
            value = float(h.detach().abs().max())
            if value > model.state_absmax:
                model.state_absmax = value
        if on_pass is not None:
            on_pass(pass_index, h, None)
    return h
