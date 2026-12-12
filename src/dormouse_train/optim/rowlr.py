"""Per-row learning rate for the grown token-table rows (`embed.a[GROWN_VOCAB:]`).

Rows cannot be their own param group (embed.a is one tensor) and the graph path asserts
the optimizer is AdamW8Bit, so AdamW8Bit carries row_* attrs and rescales the applied
update: stash rows, step, write back `before + (after-before)*row_lr/body_lr`, block-capped
at the median trained row norm. Moments depend on grads, not rates, so this is exact
apart from weight decay (nil on zero rows). Attr names are the on-disk resume contract.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from dormouse_core.errors import LoudError
from torch import nn
from torch.optim import Optimizer

__all__ = ["GROWN_VOCAB", "checkpoint_rows", "configure", "restore", "scale_rows"]

GROWN_VOCAB = 32768  # rows from here up were appended and start at zero


def _table(model: nn.Module) -> torch.Tensor | None:
    return getattr(getattr(model, "embed", None), "a", None)


def _median(table: torch.Tensor, rows: int) -> float:
    with torch.no_grad():
        return float(table.detach()[:rows].float().norm(dim=1).median())


def configure(optimizer: Optimizer, model: nn.Module, row_lr: float) -> None:
    """Give `optimizer` the grown rows' rate; refuse it on a table that has no grown rows."""
    if not row_lr:
        return
    table = _table(model)
    if table is None:
        raise SystemExit("train.row_lr needs a factored table (model.embed.a); this model has none")
    rows = int(table.shape[0])
    if rows <= GROWN_VOCAB:
        raise SystemExit(
            f"train.row_lr={row_lr} with a {rows}-row table: rows {GROWN_VOCAB}+ do not exist, "
            "so the rate would apply to the trained vocabulary. Grow the table first"
        )
    cap = _median(table, GROWN_VOCAB)  # measured once: median trained row norm
    opt = cast(Any, optimizer)
    opt.row_lr, opt.row_table, opt.row_from = float(row_lr), table, GROWN_VOCAB
    opt.row_cap = opt.row_median = cap
    opt.row_saved = False


def restore(
    optimizer: Optimizer, model: nn.Module, *, allow_drift: bool = False
) -> dict[str, float] | None:
    """Keep the checkpoint's clamp; refuse a recomputed median moved >1% unless allow_drift."""
    opt = cast(Any, optimizer)
    table = _table(model)
    if table is None or not getattr(opt, "row_lr", 0.0):
        return None
    row_from = int(getattr(opt, "row_from", GROWN_VOCAB))
    median = _median(table, row_from)
    if not getattr(opt, "row_saved", False):  # fresh build / --reset-optimizer: no stored clamp
        opt.row_cap = opt.row_median = median
        return {"saved": median, "recomputed": median, "accepted": True}
    saved = float(getattr(opt, "row_cap", median))
    saved_median = float(getattr(opt, "row_median", saved))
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
    opt.row_cap, opt.row_median = saved, saved_median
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
    """Rewrite grown rows as `before + (after-before)*scale`, block-clamped to `cap`."""
    if before is None or scale == 1.0:
        return
    with torch.no_grad():
        rows = before + (table.detach()[row_from:].float() - before) * scale
        norm = rows.norm()
        limit = cap * rows.shape[0] ** 0.5  # one cap for the block, not per row
        if float(norm) > limit:
            rows = rows * (limit / norm)
        table.data[row_from:] = rows.to(table.dtype)


def body_rate(optimizer: Any) -> float:
    """The rate the schedule currently has on the body, which the row rate is relative to."""
    return float(optimizer.param_groups[0]["lr"])
