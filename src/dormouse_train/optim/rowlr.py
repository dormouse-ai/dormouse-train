"""A learning rate for the appended token-table rows, applied to their update only.

A grown table starts its five new rows at exactly zero, and a zero row inherits the stop
token's mass from nothing. 2607.15232 measures that fresh rows want a *higher* peak rate
than the body, and every published post-tokenizer-change run (2608.03494, 2610.15373)
uses 1e-5 or more, while a continuation body runs at 4e-6. At the body's rate the rows
would barely move in 45,400 exposures each, and the run would end with `<|end|>` at
1/32,773 of the mass: thirteen hours that cannot learn to stop.

The rows cannot be their own parameter group - `embed.a` is one tensor and torch groups
are whole tensors - and they cannot live in a wrapper optimizer, because the graph path
asserts the optimizer is `AdamW8Bit`. So `AdamW8Bit` itself carries three attributes and
rescales the update after it is applied: stash the five rows, step, multiply the delta by
`row_lr / body_lr`, write it back. That is a per-row learning rate for AdamW exactly (the
moments depend on the gradient, not the rate), apart from weight decay, whose share on a
zero row is nil.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from dormouse_core.errors import LoudError
from torch import nn
from torch.optim import Optimizer

__all__ = ["GROWN_VOCAB", "checkpoint_rows", "configure", "restore", "scale_rows"]


#: Rows from here up were appended to a 32,768-row table and start at zero.
GROWN_VOCAB = 32768


def configure(optimizer: Optimizer, model: nn.Module, row_lr: float) -> None:
    """Give `optimizer` the grown rows' rate; refuse it on a table that has no grown rows."""
    if not row_lr:
        return
    opt = cast(Any, optimizer)
    table = getattr(getattr(model, "embed", None), "a", None)
    if table is None:
        raise SystemExit("train.row_lr needs a factored table (model.embed.a); this model has none")
    rows = int(table.shape[0])
    if rows <= GROWN_VOCAB:
        raise SystemExit(
            f"train.row_lr={row_lr} with a {rows}-row table: rows {GROWN_VOCAB}+ do not exist, "
            "so the rate would apply to the trained vocabulary. Grow the table first"
        )
    #: The cap is the median trained row's norm, measured once. 2608.03494 is explicit that
    #: the output-row scale is the sensitive knob and that over-calibrated rows inflate the
    #: logits: without a cap the new rows grow monotonically, logits reach the hundreds and
    #: the run diverges (measured: rows_l2 3746, heldout 191.5 bpb at step 200, row_lr 1e-3).
    with torch.no_grad():
        cap = float(table.detach()[:GROWN_VOCAB].float().norm(dim=1).median())
    opt.row_lr = float(row_lr)
    opt.row_table = table
    opt.row_from = GROWN_VOCAB
    opt.row_cap = cap
    opt.row_median = cap
    opt.row_saved = False


def restore(
    optimizer: Optimizer, model: nn.Module, *, allow_drift: bool = False
) -> dict[str, float] | None:
    """Keep the checkpoint's clamp; refuse a recomputed median that moves it over 1%.

    `configure` measures the cap from whatever table is loaded when it is called, and
    the optimizer's state is loaded afterwards. Recomputing from the resumed weights
    would train the continuation under a different clamp than the interrupted run, so
    the stored value wins; a median that moved more than 1% is a refusal, not a
    silent recalibration, unless `allow_drift` names it.
    """
    opt = cast(Any, optimizer)
    table = getattr(getattr(model, "embed", None), "a", None)
    if table is None or not getattr(opt, "row_lr", 0.0):
        return None
    row_from = int(getattr(opt, "row_from", GROWN_VOCAB))
    with torch.no_grad():
        median = float(table.detach()[:row_from].float().norm(dim=1).median())
    saved = float(getattr(opt, "row_cap", median))
    saved_median = float(getattr(opt, "row_median", saved))
    if not getattr(opt, "row_saved", False):
        #: A fresh build or a `--reset-optimizer` resume holds no stored clamp.
        opt.row_cap = median
        opt.row_median = median
        return {"saved": median, "recomputed": median, "accepted": True}
    change = abs(median - saved) / abs(saved) if saved else (0.0 if median == 0 else 1.0)
    if change > 0.01:
        named = (
            f"row cap would change {change:.2%} on resume: saved {saved:.6g}, "
            f"recomputed {median:.6g}"
        )
        if not allow_drift:
            raise LoudError(
                named,
                "resume with the table the checkpoint held, or pass "
                "--allow-row-cap-drift to keep the saved clamp anyway",
            )
        print(f"checkpoint: {named}; keeping the saved clamp")
    opt.row_cap = saved
    opt.row_median = saved_median
    return {"saved": saved, "recomputed": median, "change": change, "accepted": True}


def checkpoint_rows(table: torch.Tensor, row_from: int) -> torch.Tensor | None:
    """The grown rows before a step, in fp32; None when the table has no gradient."""
    if table.grad is None:
        return None
    with torch.no_grad():
        return table.detach()[row_from:].float().clone()


def scale_rows(
    table: torch.Tensor, row_from: int, before: torch.Tensor | None, scale: float, cap: float
) -> None:
    """Rewrite the grown rows as `before + (after - before) * scale`, clamped to `cap`."""
    if before is None or scale == 1.0:
        return
    with torch.no_grad():
        after = table.detach()[row_from:].float()
        rows = before + (after - before) * scale
        #: One cap for the block, not per row: a row must not outgrow a trained row's norm,
        #: which is what keeps the new ids' logits in the range the head already uses.
        norm = rows.norm()
        limit = cap * rows.shape[0] ** 0.5
        if float(norm) > limit:
            rows = rows * (limit / norm)
        table.data[row_from:] = rows.to(table.dtype)


def body_rate(optimizer: Any) -> float:
    """The rate the schedule currently has on the body, which the row rate is relative to."""
    return float(optimizer.param_groups[0]["lr"])
