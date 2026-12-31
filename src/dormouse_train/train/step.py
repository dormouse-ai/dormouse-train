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
from typing import Any

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError

from ..model import hbit, lowbit_mm, quant
from ..model.model import DormouseModel
from ..model.quant import take_ste_backward
from ..optim.eightbit import take_8bit_steps
from .dist import GradSync
from .gradclip import _BLOCK as _GRAD_BLOCK
from .gradclip import PerParamClip, _scale_clip_kernel, scrub_grads

__all__ = ["StepResult", "train_step"]


def _group_grads(grads: list[torch.Tensor]) -> list[list[torch.Tensor]]:
    """Split gradients by (device, dtype) so foreach kernels see uniform lists."""
    groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for grad in grads:
        groups.setdefault((grad.device, grad.dtype), []).append(grad)
    return list(groups.values())


def _grads_finite(grads: list[torch.Tensor]) -> torch.Tensor:
    """One bool scalar: every gradient element finite, via foreach inf-norms.

    An inf-norm (amax of absolute values) is finite iff every element is finite;
    it never allocates a full-size bool mask and has bf16 foreach support.
    """
    if not grads:
        return torch.ones((), dtype=torch.bool, device="cpu")
    ok: torch.Tensor | None = None
    for group in _group_grads(grads):
        finite = torch.stack(torch._foreach_norm(group, float("inf"))).isfinite().all()
        ok = finite if ok is None else ok & finite
    assert ok is not None
    return ok


def _scrub_nan_to_num_(grads: list[torch.Tensor], _mask: torch.Tensor) -> None:
    """Zero non-finite gradients in place; one Triton launch per dtype group."""
    scrub_grads(grads, check=False)


def _scrub(grads: list[torch.Tensor], mask: torch.Tensor) -> None:
    """Zero non-finite gradients in place; the finite mask folds into `_clip_grads_`.

    Scrub first: `0 * nan` is still nan, so the mask factor alone would let a
    NaN through. On a finite step the scrub is an identity.
    """
    _scrub_nan_to_num_(grads, mask)


def _clip_grads_(
    grads: list[torch.Tensor],
    clip: float,
    mask: torch.Tensor,
    norms: list[torch.Tensor] | None = None,
    scale_parts: list[Any] | None = None,
    coef_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Global-norm clip with the finite mask folded into the coefficient (one pass).

    When `coef_out` is given, the scaling is deferred: `coef_out` receives the global
    coefficient and the grads stay raw for a consumer (the 8-bit update) that applies
    factor and coef while reading them, skipping a full pass over every gradient.
    """
    if not grads:
        return torch.tensor(0.0)
    groups = _group_grads(grads)
    if norms is None:
        norms = []
        for group in groups:
            norms.extend(torch._foreach_norm(group, 2.0))
    first_device = grads[0].device
    total_norm = torch.linalg.vector_norm(
        torch.stack([norm.to(first_device) for norm in norms]), 2.0
    )
    scaled_mask = mask.to(total_norm.dtype)
    coef = torch.clamp(clip / (total_norm + 1e-6), max=1.0) * scaled_mask
    if coef_out is not None and scale_parts is not None:
        coef_out.copy_(coef.detach().to(torch.float32).reshape(()))
    elif scale_parts is not None:
        coef_1 = coef.detach().contiguous().reshape(1)
        for is_f32, factors, (ptrs, lens, starts, total) in scale_parts:
            _scale_clip_kernel[(total,)](
                ptrs,
                lens,
                starts,
                factors.detach().contiguous().view(-1),
                coef_1,
                len(factors),
                _GRAD_BLOCK,
                IS_F32=is_f32,
                num_warps=4,
            )
    else:
        for group in groups:
            torch._foreach_mul_(group, coef.to(group[0].device))
    return torch.where(scaled_mask != 0, total_norm, torch.zeros_like(total_norm))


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
        local_ok = torch.isfinite(loss_sum) & scrub_grads(grads)
        dist.sync_()
    # F1 Option A: cap FIRST, so the mask below sees a rescued step; an
    # unseeded (first-step) cap only measures.
    if param_clip is not None:
        param_clip()
        if counters is not None:
            counters.count("param_clip")
    tail = None if param_clip is None else param_clip.take_tail(grads)
    norms: list[torch.Tensor] | None = None
    scale_parts: list[Any] | None = None
    scrubbed = False
    if sync_checks:
        # Bench arm only: the host decision, fed into the same device mask
        # the default path computes, so both arms record the same loss.
        finite_host = bool(torch.isfinite(loss_sum))
        if finite_host and tail is not None:
            finite_host = bool(tail[0])
        if finite_host and tail is None:
            for grad in grads:
                if not torch.isfinite(grad).all():
                    finite_host = False
                    break
        finite_mask = torch.full(
            (), 1.0 if finite_host else 0.0, dtype=loss_sum.dtype, device=device
        )
    elif syncing:
        assert dist is not None
        if tail is not None:
            local_ok = torch.isfinite(loss_sum) & tail[0]
        else:
            assert local_ok is not None
        #: Rank-uniform decision: any rank's bad verdict zeroes the step everywhere.
        finite_mask = (local_ok & dist.sync_min_flag(local_ok)).to(loss_sum.dtype)
    else:
        # Stack only 0-d flags: a full bool mask per parameter would eat the
        # optimizer's fp32 margin. The finite check and the scrub are one pass.
        if tail is not None:
            grad_ok, norms, scale_parts = tail
        else:
            grad_ok = (
                scrub_grads(grads) if grads else torch.ones((), dtype=torch.bool, device=device)
            )
        finite_mask = (torch.isfinite(loss_sum) & grad_ok).to(loss_sum.dtype)
        scrubbed = True
    bad_steps = (finite_mask == 0.0).to(torch.int64)

    if not scrubbed:
        _scrub(grads, finite_mask)
    norm = _clip_grads_(grads, clip, finite_mask, norms, scale_parts)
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
