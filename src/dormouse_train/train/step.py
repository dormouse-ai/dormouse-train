"""One optimizer step in one place: zero, forward, backward, clip, step.

The order is the contract:

    zero_grad → forward + chunked CE → backward → per-parameter cap → global-norm clip → step

CLIP IS NOT OPTIONAL. `clip_grad_norm_` returns the norm it measured before scaling;
that value is logged every step, so a spike is visible in `run.jsonl` and not only as a
loss bump three steps later.

THE PER-PARAMETER CAP IS OPTIONAL AND GOES FIRST. A global norm cannot separate one
parameter's six-order spike from the other 101 parameters' gradients; `gradclip`
scales each parameter against its own recent maximum, and the global norm still runs
afterwards on what is left.

BF16 AUTOCAST IS A CUDA PATH. Ampere and later run bf16 matmuls; CPU has no fast
bf16 kernel here, so CPU runs fp32 unchanged. `enabled` carries the decision, the
dtype is passed unconditionally so the two paths cannot drift in structure.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError

from ..model import hbit, lowbit_mm, quant
from ..model.model import DormouseModel
from ..model.quant import take_ste_backward
from ..optim.eightbit import take_8bit_steps
from .gradclip import PerParamClip

__all__ = ["StepResult", "train_step"]

#: The finite check is per parameter, not per step: a sparse MoE changes the set of
#: parameters that receive a gradient, so there is no fixed total to stack into.
#:
#: STEP-RESULT CONTRACT. `loss` and `grad_norm` are 0-d DEVICE tensors, never host
#: floats: reading them is the caller's boundary job (the trainer reads once
#: per eval boundary). `bad_steps` is a 0-d int64 device tensor, 1 when this
#: step's loss or any gradient was non-finite; the caller sums it on device
#: and reads the total at the same boundary to report `nan_guard`.
#: Semantics change (Phase 1): a non-finite step zeroes its gradients on
#: device and still steps the optimizer (the captured graph's arithmetic
#: scrub), so moments decay on zero gradients instead of freezing with the
#: update skipped. Finite steps are bitwise unchanged (identity scrub).


def _grads_finite(grads: list[torch.Tensor]) -> torch.Tensor:
    """Return one bool scalar: every gradient element finite.

    The check runs one parameter at a time and keeps only the 0-d reductions. A
    full-size bool mask per parameter or one stacked buffer would cost a byte per
    gradient element (1.7 GiB at this model), which is exactly the margin the
    optimizer needs for its fp32 decode. The per-parameter mask is transient and the
    largest one is a single expert matrix.
    """
    if not grads:
        return torch.ones((), dtype=torch.bool, device="cpu")
    flags = torch.stack([torch.isfinite(grad).all() for grad in grads])
    return flags.all()


@dataclass(frozen=True)
class StepResult:
    """What one step did. `loss`/`grad_norm`/`bad_steps` stay on device (see module note)."""

    loss: torch.Tensor
    grad_norm: torch.Tensor
    tokens: int
    bad_steps: torch.Tensor


def train_step(
    model: DormouseModel,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    clip: float,
    mask: torch.Tensor | None = None,
    counters: Counters | None = None,
    sync_checks: bool = False,
    param_clip: PerParamClip | None = None,
) -> StepResult:
    """One optimizer step on `x`/`y [batch, seq] or [accum, batch, seq].

    A 3-D input is gradient accumulation. With no mask every micro-batch contributes
    `1/accum`, so the summed gradient is the mean over every token. With a mask each
    micro-batch's loss is already a mean over its own supervised tokens, so it
    contributes `mass / total_mass`: that is the gradient of one masked mean over all
    of them, not the mean of the micro-batch means.

    `sync_checks=True` is the pre-fix arm the graph bench compares against: one host
    read per parameter before the clip. It is never the default and changes no result.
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
    if masses is not None and total_mass == 0.0:
        #: `share = mass / total_mass` below would divide by zero (the trainer's
        #: redraw guarantees make this unreachable in a run; the public API must
        #: still refuse cleanly, before any forward or backward runs).
        raise LoudError(
            "train_step got a mask with no supervised tokens",
            "pass a mask selecting at least one token, or mask=None for an unmasked step",
        )
    model.train()
    optimizer.zero_grad(set_to_none=True)
    #: One repack of every low-bit weight per step, so a captured graph records the
    #: packing kernels once instead of once per projection call.
    built = quant.prepare(model) + lowbit_mm.prepare(model)
    if counters is not None:
        counters.count("code_builds", built)
    loss_sum = torch.zeros((), device=device)
    with quant.deferred_scale():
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
        #: One pass over the 42 ternarised weights, after every use has accumulated.
        quant.scale_grads(model)
    if counters is not None:
        #: The STE backward is the proof that the ternary forward was trained, not a
        #: dense read under a ternary name. Read after backward, where it is produced.
        counters.count("ternary_ste_bwd", take_ste_backward())
    #: A non-finite loss would poison every moment in one step; the eager path skips the
    #: update and says so, instead of training on NaN until the next checkpoint.
    if counters is not None:
        counters.count("hbit_act", hbit.take_rotations())
        counters.count("nan_check")
    #: ONE HOST READ, NOT ONE PER PARAMETER. `if not torch.isfinite(g).all()` inside a loop
    #: over the parameters is a device sync each: 102 of them on the 3x12 flagship, and a
    #: step whose wall time never falls with the window. The per-parameter tests stack on
    #: the device and the stack is read once: the same decision from the same values.
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if sync_checks:
        #: The bench arm only: one host read per parameter, counted by
        #: tests/test_step_syncs.py. Its decision feeds the same device mask
        #: the default path computes, so the loss agrees either way.
        finite_host = bool(torch.isfinite(loss_sum))
        if finite_host:
            for parameter in model.parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    finite_host = False
                    break
        finite_mask = torch.full(
            (), 1.0 if finite_host else 0.0, dtype=torch.float32, device=loss_sum.device
        )
    else:
        grad_ok = (
            _grads_finite(grads)
            if grads
            else torch.ones((), dtype=torch.bool, device=loss_sum.device)
        )
        finite_mask = (torch.isfinite(loss_sum) & grad_ok).to(torch.float32)
    bad_steps = (finite_mask == 0.0).to(torch.int64)
    #: DEVICE-SIDE GUARD (the captured graph's scrub): decide the mask BEFORE
    #: `nan_to_num_` would make every gradient finite and hide a bad batch,
    #: then zero non-finite gradients and scale by 1-or-0. No host read, no
    #: branch on a device value; a bad step steps on zero gradients (see the
    #: module note for the semantics change vs the old skip-the-update arm).
    for grad in grads:
        torch.nan_to_num_(grad, nan=0.0, posinf=0.0, neginf=0.0)
        grad.mul_(finite_mask.to(grad.dtype))
    if param_clip is not None:
        param_clip()
        if counters is not None:
            counters.count("param_clip")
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
    recorded = (loss_sum / accum).detach() if masses is None else loss_sum.detach()
    return StepResult(loss=recorded, grad_norm=norm.detach(), tokens=tokens, bad_steps=bad_steps)
