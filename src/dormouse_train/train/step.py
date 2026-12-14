"""The eager optimizer step: zero, forward, backward, scrub, cap, clip, step.

Order is the contract: cap BEFORE the finite mask (a seeded cap rescues an
inf gradient per parameter), scrub, then global-norm clip. Non-finite
semantics match the captured graph: bad iff the loss or any post-cap grad is
non-finite, and a bad step still steps on zeroed grads. Results stay on
device; the only host reads are the SFT-mask mass total and the bench's
sync_checks arm. World=1 is the plain path; the distributed arm scrubs
before the mean and MIN-reduces the verdict.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError

from ..model import hbit, lowbit_mm, quant
from ..model.model import DormouseModel
from ..model.quant import take_ste_backward
from ..optim.eightbit import take_8bit_steps
from .dist import GradSync
from .gradclip import PerParamClip

__all__ = ["StepResult", "train_step"]


def _grads_finite(grads: list[torch.Tensor]) -> torch.Tensor:
    """One device bool scalar: every gradient element finite.

    One multi-tensor kernel (the AMP foreach check) instead of an
    isfinite+all+stack per parameter, so the check costs no launch per
    parameter and no host read. `inv_scale=1` is an exact identity scale;
    only `found_inf` is consumed, and a non-finite grad stays non-finite
    for the scrub that follows.
    """
    device = grads[0].device if grads else torch.device("cpu")
    found_inf = torch.zeros((), dtype=torch.float32, device=device)
    if grads:
        torch._amp_foreach_non_finite_check_and_unscale_(
            grads, found_inf, torch.ones((), dtype=torch.float32, device=device)
        )
    return found_inf == 0


def _scrub(grads: list[torch.Tensor], mask: torch.Tensor) -> None:
    """Zero non-finite gradients, then scale by the finite mask, in place.

    Scrub first: `0 * nan` is still nan, so the mask multiply alone would
    let a NaN through. On a finite step both ops are identities.
    """
    for grad in grads:
        torch.nan_to_num_(grad, nan=0.0, posinf=0.0, neginf=0.0)
        grad.mul_(mask.to(grad.dtype))


@dataclass(frozen=True)
class StepResult:
    """One step's outcome, still on device: loss, clipped norm, bad flag, tokens."""

    loss: torch.Tensor
    grad_norm: torch.Tensor
    tokens: int
    bad_steps: torch.Tensor = field(default_factory=lambda: torch.zeros((), dtype=torch.int64))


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
    dist: GradSync | None = None,
) -> StepResult:
    """One optimizer step on `x`/`y`, shaped `[batch, seq]` or `[accum, batch, seq]`.

    A 3-D input is gradient accumulation: each micro-batch contributes
    `1/accum`, or its share of the supervised mass when a mask is passed.
    `sync_checks=True` is the bench arm (one host read per parameter).
    """
    if math.isnan(clip):
        raise LoudError(
            f"clip={clip} is NaN and would poison every scrubbed gradient",
            "use the loss-unit ceiling (1.0 in this recipe) or math.inf for none",
        )
    if clip <= 0.0:
        raise LoudError(
            f"clip={clip} scales every gradient to zero",
            "use the loss-unit ceiling (1.0 in this recipe) or math.inf for none",
        )
    if sync_checks and dist is not None and dist.enabled:
        raise LoudError(
            "sync_checks is the bench's per-parameter host-read arm and cannot run distributed",
            "drop sync_checks at world>1; the device finite mask is the production path",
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
    # SFT-mask conditional only: ONE host mass read per step; per-micro shares
    # are device divisions by that total. The same read feeds sft_tokens.
    masses = None if mask is None else mask.reshape(accum, -1).to(torch.float32).sum(dim=1)
    total_mass = 0.0
    if masses is not None:
        total_mass = float(masses.sum())
        if total_mass == 0.0:
            raise LoudError(
                "train_step got an all-zero mask: no supervised tokens",
                "pass a mask with at least one True, or mask=None",
            )
        # Per-micro emptiness, reusing the stream the total just synchronised:
        # ONE tiny D2H copy of `accum` scalars, refused here before any
        # backward, with the micro index.
        for micro, mass in enumerate(float(value) for value in masses.cpu()):
            if mass == 0.0:
                raise LoudError(
                    f"train_step micro-batch {micro} selects no supervised tokens (empty mask)",
                    "pass a mask with at least one True per micro-batch, or drop the micro",
                )

    model.train()
    optimizer.zero_grad(set_to_none=True)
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
            if masses is None:
                share = 1.0 / accum
                (loss * share).backward()  # type: ignore[no-untyped-call]
                loss_sum += loss.detach()
            else:
                share_t = masses[micro] / total_mass
                (loss * share_t).backward()  # type: ignore[no-untyped-call]
                loss_sum += loss.detach() * share_t
        quant.scale_grads(model)

    if counters is not None:
        counters.count("ternary_ste_bwd", take_ste_backward())
        counters.count("hbit_act", hbit.take_rotations())
        counters.count("nan_check")

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    syncing = dist is not None and dist.enabled
    local_ok: torch.Tensor | None = None
    if syncing:
        #: Flag-first (dist.py): the verdict is captured before the scrub
        #: destroys the evidence and before the cap rescues a parameter; the
        #: scrub runs before the mean so one rank's NaN cannot poison it.
        assert dist is not None
        local_ok = torch.isfinite(loss_sum) & _grads_finite(grads)
        for grad in grads:
            torch.nan_to_num_(grad, nan=0.0, posinf=0.0, neginf=0.0)
        dist.sync_()
    # F1 Option A: cap FIRST, so the mask below sees a rescued step; an
    # unseeded (first-step) cap only measures.
    if param_clip is not None:
        param_clip()
        if counters is not None:
            counters.count("param_clip")
    if sync_checks:
        # Bench arm only: the host decision, fed into the same device mask
        # the default path computes, so both arms record the same loss.
        finite_host = bool(torch.isfinite(loss_sum))
        if finite_host:
            for grad in grads:
                if not torch.isfinite(grad).all():
                    finite_host = False
                    break
        finite_mask = torch.full(
            (), 1.0 if finite_host else 0.0, dtype=loss_sum.dtype, device=device
        )
    elif syncing:
        assert dist is not None and local_ok is not None
        #: Rank-uniform decision: any rank's bad verdict zeroes the step everywhere.
        finite_mask = (local_ok & dist.sync_min_flag(local_ok)).to(loss_sum.dtype)
    else:
        # One multi-tensor check: a 0-d verdict on device, not a bool mask
        # per parameter (the optimizer's fp32 margin).
        grad_ok = _grads_finite(grads) if grads else torch.ones((), dtype=torch.bool, device=device)
        finite_mask = (torch.isfinite(loss_sum) & grad_ok).to(loss_sum.dtype)
    bad_steps = (finite_mask == 0.0).to(torch.int64)

    _scrub(grads, finite_mask)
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
            counters.count("sft_tokens", int(total_mass))

    recorded = (loss_sum / accum).detach() if masses is None else loss_sum.detach()
    return StepResult(
        loss=recorded,
        grad_norm=norm.detach(),
        tokens=tokens,
        bad_steps=bad_steps,
    )
