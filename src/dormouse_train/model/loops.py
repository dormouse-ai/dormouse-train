"""Per-token write gates for the middle-layer loop.

The loop runs the block window `[loop_start, loop_end)` an extra `loop_passes - 1`
times. Each pass writes through a gate measured from the stream it is about to
change:

    beta_p(h) = clamp(sigmoid(W_p h + b_p + exposure), 0.05, 1)
    h        = h + beta_p (window(h) - h)

The floor keeps the write on the gradient's path even when the gate wants to close:
a gate clamped to zero never learns that closing cost it anything. `exposure` is a
non-parameter bias the trainer moves from `loop_bias_start` to `loop_bias_end` over
the run, so the model starts near one pass and grows into the extra work instead of
seeing a fully open loop at step 0.

`score()` is the unclamped probability. Adaptive inference compares it with a
threshold and stops when the pass would write almost nothing; `forward()` is the
clamped value the residual actually uses.
"""

from __future__ import annotations

from typing import cast

import torch
from dormouse_core.errors import LoudError
from torch import nn

__all__ = ["GATE_CEIL", "GATE_FLOOR", "LoopGates"]

GATE_FLOOR = 0.05
GATE_CEIL = 1.0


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
