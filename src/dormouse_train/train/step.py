"""The eager optimizer step: zero, forward, backward, scrub, cap, clip, step.

Order is the contract: zero, forward/backward, per-parameter cap, finite
mask + scrub, global-norm clip, step. The cap runs BEFORE the mask is
decided (F1 Option A, deliberate): a seeded cap maps an inf gradient to
zero for that parameter only (`mul_(factor).nan_to_num_(0.0)`), so an
inf-grad step with a seeded clip is rescued and steps, while a non-finite
LOSS still fails the mask and zeroes the whole step. BF16 autocast is
CUDA-only; CPU stays fp32.

RESULTS STAY ON DEVICE. `StepResult.loss`/`grad_norm` are 0-d tensors and
`bad_steps` is a 0-d int64 tensor (1 when this step's loss or any gradient
was non-finite). Nothing on this path reads a device value on the host:
the caller sums `bad_steps` on device and performs ONE stacked device-to-host
read at an eval boundary to learn loss, norm and the nan_guard delta.
The two documented exceptions are not the production path: `sync_checks`
(the bench arm, one host read per parameter by design) and the SFT-mask
mass total read (only when a mask is passed; shares are device divisions).

NON-FINITE SEMANTICS (unified with the captured graph, F1/F2): after the
cap, the finite mask is decided on device BEFORE any scrubbing: bad iff
the loss is non-finite OR any (post-cap) gradient is non-finite -- one
definition for both arms, carried by `StepResult.bad_steps`. Non-finite
gradients are zeroed with `nan_to_num_`, then every gradient is scaled by
the 1-or-0 mask. A bad step therefore still steps the optimizer on zero
gradients: moments decay on zeros instead of freezing with the update
skipped (the old host-branch behaviour), and the step's counters
(optim/fwd/bwd/clip) still run. Finite steps are bitwise unchanged,
because the scrub is the identity there. What must never happen is a
non-finite value reaching a parameter or a moment. Note the graph arm's
result tensors alias its static buffers (see graph.py); the eager tensors
here are fresh.

DISTRIBUTED ARM (`dist` passed, world>1): the order is the one dist.py
documents -- capture the local finite verdict (pre-scrub, pre-cap), scrub
locally, allreduce-mean the flat grad buffer, cap, then MIN-reduce the
verdict so inf/NaN on ANY rank zeroes the whole step on every rank. The
mask decisions stay on device; the pre-sync scrub is what keeps one
rank's NaN out of every rank's mean. World=1 (`dist=None`) is the old
path, bit for bit.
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
    """One bool scalar: every gradient element finite, via 0-d per-parameter flags.

    Restored from 81b3dbf^, where the M1 zero-sync rewrite inlined this into
    train_step and dropped the name test_lsh_ffn.py pins. No module state:
    a stacked flag tensor is built fresh per call, so a changing grad set
    (sparse MoE) accumulates nothing.
    """
    if not grads:
        return torch.ones((), dtype=torch.bool, device="cpu")
    return torch.stack([torch.isfinite(grad).all() for grad in grads]).all()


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
    """One step's outcome, still on device: loss, clipped norm, bad flag, tokens.

    `bad_steps` defaults to a zero device tensor so the three-field
    construction used before this field existed keeps working.
    """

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

    A 3-D input is gradient accumulation. Without a mask each micro-batch
    contributes `1/accum`; with a mask each contributes its share of the
    supervised mass, so the summed gradient is that of one masked mean over
    the whole step. `sync_checks=True` is the bench arm the graph comparison
    runs against: one host read per parameter, same loss, never the default.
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
    # SFT-mask conditional only (see module docstring): ONE host mass read
    # per step (the total, kept loud on an all-zero mask); per-micro shares
    # are device divisions by that total, never per-micro host reads. The
    # same read feeds the sft_tokens counter below (exact: token counts fit
    # fp32 integers), replacing a second int(mask.sum()) read.
    masses = None if mask is None else mask.reshape(accum, -1).to(torch.float32).sum(dim=1)
    total_mass = 0.0
    if masses is not None:
        total_mass = float(masses.sum())
        if total_mass == 0.0:
            raise LoudError(
                "train_step got an all-zero mask: no supervised tokens",
                "pass a mask with at least one True, or mask=None",
            )
        # Per-micro emptiness, read off the stream the total above just
        # synchronised: ONE tiny D2H copy of `accum` scalars (masked path
        # only, no new synchronisation point). Refused HERE, before any
        # backward, with the micro index -- not inside model.loss after
        # earlier micros already accumulated. Per-micro supervised counts
        # stay boundary-only: sft_tokens below counts total_mass once, and
        # model.loss already reads float(supervised) per micro on this
        # path (outside this file); counting each micro here too would
        # double-count the same tokens.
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
        #: Flag-first order (dist.py docstring): the verdict is captured before
        #: the scrub destroys the inf/NaN evidence and before the cap rescues a
        #: parameter; the scrub itself runs before the mean so one rank's NaN
        #: cannot poison every rank's average.
        assert dist is not None
        local_ok = torch.isfinite(loss_sum) & _grads_finite(grads)
        for grad in grads:
            torch.nan_to_num_(grad, nan=0.0, posinf=0.0, neginf=0.0)
        dist.sync_()
    # F1 Option A: cap FIRST. A seeded cap zeroes an inf/NaN gradient for
    # that parameter only, so the mask below sees the rescued step; an
    # unseeded (first-step) cap only measures, so a first-step inf still
    # fails the mask. The loss term in the mask still zeroes loss-bad steps.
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
        # Stack only 0-d flags: a full bool mask per parameter would cost a
        # byte per gradient element and eat the optimizer's fp32 margin.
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
