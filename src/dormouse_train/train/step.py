"""One optimizer step in one place: zero, forward, backward, clip, step.

The order is the contract:

    zero_grad → forward + chunked CE → backward → global-norm clip → step

CLIP IS NOT OPTIONAL. `clip_grad_norm_` returns the norm it measured before scaling;
that value is logged every step, so a spike is visible in `run.jsonl` and not only as
a loss bump three steps later.

BF16 AUTOCAST IS A CUDA PATH. Ampere and later run bf16 matmuls; CPU has no fast
bf16 kernel here, so CPU runs fp32 unchanged. `enabled` carries the decision, the
dtype is passed unconditionally so the two paths cannot drift in structure.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError

from ..model.model import DormouseModel

__all__ = ["StepResult", "train_step"]


@dataclass(frozen=True)
class StepResult:
    """What one step did: the loss it saw, the norm it clipped at, the tokens it read."""

    loss: float
    grad_norm: float
    tokens: int


def train_step(
    model: DormouseModel,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    clip: float,
    counters: Counters | None = None,
) -> StepResult:
    """Take one optimizer step on `x`/`y [batch, seq]` and report loss, norm, tokens."""
    if clip <= 0.0:
        raise LoudError(
            f"clip={clip} scales every gradient to zero",
            "use the loss-unit ceiling (1.0 in this recipe) or math.inf for none",
        )
    device = x.device
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        loss = model.loss(x, y, counters=counters)
    loss.backward()  # type: ignore[no-untyped-call]
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    optimizer.step()
    tokens = int(x.numel())
    if counters is not None:
        counters.count("fwd", tokens)
        counters.count("bwd", tokens)
        counters.count("clip")
    return StepResult(loss=float(loss.detach()), grad_norm=float(norm), tokens=tokens)
