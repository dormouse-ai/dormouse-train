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

from ..model import hbit
from ..model.model import DormouseModel
from ..model.quant import take_ste_backward
from ..optim.eightbit import take_8bit_steps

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
    mask: torch.Tensor | None = None,
    counters: Counters | None = None,
) -> StepResult:
    """One optimizer step on `x`/`y [batch, seq] or [accum, batch, seq].

    A 3-D input is gradient accumulation. With no mask every micro-batch contributes
    `1/accum`, so the summed gradient is the mean over every token. With a mask each
    micro-batch's loss is already a mean over its own supervised tokens, so it
    contributes `mass / total_mass`: that is the gradient of one masked mean over all
    of them, not the mean of the micro-batch means.
    """
    if clip <= 0.0:
        raise LoudError(
            f"clip={clip} scales every gradient to zero",
            "use the loss-unit ceiling (1.0 in this recipe) or math.inf for none",
        )
    if x.ndim == 2:
        x = x.unsqueeze(0)
        y = y.unsqueeze(0)
        if mask is not None:
            mask = mask.unsqueeze(0)
    if x.ndim != 3:
        raise LoudError(
            f"train_step got x of shape {tuple(x.shape)}",
            "pass [batch, seq] or [accum, batch, seq]",
        )
    accum = x.shape[0]
    device = x.device
    masses = None if mask is None else mask.reshape(accum, -1).to(torch.float32).sum(dim=1)
    total_mass = 0.0 if masses is None else float(masses.sum())
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device=device)
    for micro in range(accum):
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            loss = model.loss(
                x[micro],
                y[micro],
                mask=None if mask is None else mask[micro],
                counters=counters,
            )
        #: `share` is the micro-batch's fraction of the step's supervised tokens, so the
        #: summed gradient is that of one masked mean over the whole step. No mask means
        #: equal masses, and `1/accum` is the old behaviour unchanged.
        share = 1.0 / accum if masses is None else float(masses[micro]) / total_mass
        (loss * share).backward()  # type: ignore[no-untyped-call]
        loss_sum += loss.detach() if masses is None else loss.detach() * share
    if counters is not None:
        #: The STE backward is the proof that the ternary forward was trained, not a
        #: dense read under a ternary name. Read after backward, where it is produced.
        counters.count("ternary_ste_bwd", take_ste_backward())
    #: A non-finite loss would poison every moment in one step; the eager path skips the
    #: update and says so, instead of training on NaN until the next checkpoint.
    if counters is not None:
        counters.count("hbit_act", hbit.take_rotations())
        counters.count("nan_check")
    finite = bool(torch.isfinite(loss_sum))
    if finite:
        #: A finite loss with an infinite gradient is still a bad batch: bf16 overflow in the
        #: backward leaves the loss intact and every weight poisoned.
        for parameter in model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                finite = False
                break
    if not finite:
        optimizer.zero_grad(set_to_none=False)
        if counters is not None:
            counters.count("nan_guard")
        return StepResult(loss=float("nan"), grad_norm=float("nan"), tokens=int(x.numel()))
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    optimizer.step()
    tokens = int(x.numel())
    if counters is not None:
        counters.count("eightbit_steps", take_8bit_steps())
        counters.count("optim_steps")
        counters.count("fwd", tokens)
        counters.count("bwd", tokens)
        counters.count("clip")
        if mask is not None:
            counters.count("sft_tokens", int(mask.sum()))
    recorded = float(loss_sum / accum) if masses is None else float(loss_sum)
    return StepResult(loss=recorded, grad_norm=float(norm), tokens=tokens)
