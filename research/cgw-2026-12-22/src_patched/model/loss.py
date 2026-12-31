"""Chunked cross-entropy: one logits chunk alive at a time, optional token mask.

Shared by the pretrain loss (every target) and the SFT loss (assistant targets only), so
the two cannot drift in chunking or reduction. `weights` is the per-target mask after
`.to(torch.float32)`; a mask that selects nothing is refused before the division, because
a zero denominator would make the loss NaN and the run silent.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

__all__ = ["LOSS_CHUNK", "chunked_loss", "chunked_slice_loss"]

#: Tokens per cross-entropy chunk. Measured on the production head (8192 rows, vocab
#: 32 768, d_model 768, rank 128, fwd+bwd, RTX 5060 Ti, fused CE): 2048 = 634 MiB /
#: 35.9 ms, 1024 = 378 / 41.9, 512 = 249 / 77.5, 256 = 201 / 66.7 (the 128-row run
#: compiled on first use and is not a timing). Eager CE at 2048 is 938 MiB / 46.9 ms.
#: Every smaller chunk costs more than 3% ms for its peak saving, so 2048 stays; a
#: CPU-only analysis had pointed at 512 and the GPU table contradicted it.
LOSS_CHUNK = 2048


def chunked_slice_loss(
    head: nn.Module,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    width: int,
    weights: torch.Tensor | None = None,
    chunk: int = LOSS_CHUNK,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Whole-window mean CE and one mean per `width`-row slice, from one head pass.

    The scan's per-pass supervision scores contiguous slices of the same stream the main
    loss scores, so the head runs once for both instead of twice over the window. The
    slice means are the main term's own terms: with equal slices the whole mean is their
    mean, and with `weights` each slice is divided by its own supervised mass, which is
    what a per-slice `chunked_loss` call did.
    """
    rows = hidden.shape[0]
    if width < 1 or rows % width:
        raise LoudError(
            f"a slice of {width} rows does not tile the {rows} scored rows",
            "score whole slices, or use chunked_loss when the window has a remainder",
        )
    slices = rows // width
    sums = [hidden.new_zeros((), dtype=torch.float32) for _ in range(slices)]
    masses = [0.0] * slices
    total = hidden.new_zeros((), dtype=torch.float32)
    total_mass = 0.0
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        logits = cast(torch.Tensor, head(hidden[start:stop]))
        per_token = F.cross_entropy(logits, targets[start:stop], reduction="none")
        if weights is not None:
            per_token = per_token * weights[start:stop]
            total_mass += float(weights[start:stop].sum())
        total = total + per_token.sum()
        for index in range(start // width, (stop - 1) // width + 1):
            low = max(index * width, start) - start
            high = min((index + 1) * width, stop) - start
            sums[index] = sums[index] + per_token[low:high].sum()
            if weights is not None:
                masses[index] += float(weights[start + low : start + high].sum())
    if weights is None:
        return total / rows, [part / width for part in sums]
    if total_mass <= 0.0:
        raise LoudError(
            "the assistant mask selects no targets",
            "the batch carries no assistant turn; check the SFT stream and the role ids",
        )
    for index, mass in enumerate(masses):
        if mass <= 0.0:
            raise LoudError(
                f"scored slice {index} has no supervised target",
                "a pass with no assistant token cannot carry a loss; widen the turns "
                "or score whole slices only",
            )
    return total / total_mass, [part / mass for part, mass in zip(sums, masses, strict=True)]


@lru_cache(maxsize=1)
def _fused_ce() -> Callable[..., torch.Tensor]:
    """The shipped Triton CE.

    CUDA-only by structure: the caller never asks for it on a CPU tensor, so a CPU
    install does not import Triton at all. On a CUDA box a missing kernel is a
    configuration error, not a reason to train the slow path without saying so.
    """
    try:
        from .ce_fused import fused_ce
    except Exception as error:
        raise LoudError(
            "the fused CE kernel is not importable on a CUDA tensor",
            f"import failed with {error!r}; install the kernels extra (Triton), or run on CPU",
        ) from error
    return fused_ce


def _chunk_sum(
    head: nn.Module,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor | None,
    counters: Counters | None,
    graph_safe: bool = False,
) -> torch.Tensor:
    """One chunk's summed CE; a checkpoint recomputes its logits in the backward."""
    logits = cast(torch.Tensor, head(hidden))
    if logits.is_cuda and logits.dtype == torch.float32 and not (weights is not None and graph_safe):
        fused = _fused_ce()
        if counters is not None:
            #: One per launch: a checkpoint's recompute launches it a second time.
            counters.count("loss_ce_fused")
        if weights is None:
            #: `fused` returns a mean; `_chunk_sum` sums so chunked_loss can divide once.
            return fused(logits, targets, None) * logits.shape[0]
        mass = weights.sum()
        if float(mass) <= 0.0:
            #: The eager path's weighted sum of an empty mask is exactly zero; the
            #: fused mean has no denominator, so say the zero and let the caller
            #: decide whether the whole loss is empty (chunked_loss raises then).
            return logits.new_zeros((), dtype=torch.float32)
        return fused(logits, targets, weights) * mass
    if weights is None:
        return F.cross_entropy(logits, targets, reduction="sum")
    return (F.cross_entropy(logits, targets, reduction="none") * weights).sum()


def _chunk_excess(
    head: nn.Module,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    h_rows: torch.Tensor,
    counters: Counters | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One chunk of CGW excess-weight CE: r = relu(detach(ce) - H), sum(r*ce), sum(r).

    r is detached, so the gradient is sum(r * d ce) / sum(r): the per-batch weights
    w = r / mean(r) (mean weight 1) applied to CE, recomputed from the current model's
    per-token CE at every step instead of a stale 500-step snapshot. No host reads.
    """
    logits = cast(torch.Tensor, head(hidden))
    ce = F.cross_entropy(logits, targets, reduction="none")
    r = torch.relu(ce.detach() - h_rows)
    return (r * ce).sum(), r.sum()


def chunked_loss(
    head: nn.Module,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    chunk: int = LOSS_CHUNK,
    counters: Counters | None = None,
    fixed_mass: float | None = None,
    cgw_h: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean cross-entropy of `targets` under `head(hidden)`, summed in chunks.

    With `weights`, the mean is over the weighted targets instead of every token.
    `counters`, when given, records `loss_ce_fused` once per fused kernel launch; a
    CPU chunk never launches it, so its counter stays absent.

    THE LOGITS OF EVERY CHUNK WOULD OTHERWISE STAY ALIVE UNTIL THE BACKWARD. Autograd
    keeps each chunk's `[chunk, vocab]` fp32 logits, so the loss is O(tokens x vocab):
    32 chunks at 64k tokens is 16 GiB and 512 chunks at 1M is 128 GiB, and no window
    wider than ~48k fits whatever the loop does. A checkpoint keeps the hidden slice and
    recomputes one chunk's logits in the backward, so the loss is O(tokens) memory and
    one extra head pass. Same matmul on the same values: the result is bit-identical.
    """
    total = hidden.new_zeros((), dtype=torch.float32)
    replay = torch.is_grad_enabled() and hidden.requires_grad
    if cgw_h is not None:
        if weights is not None or fixed_mass is not None:
            raise LoudError(
                "cgw_h cannot be combined with weights/fixed_mass",
                "pass either CGW excess H rows or CGW variance weights",
            )
        den = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, hidden.shape[0], chunk):
            piece = hidden[start : start + chunk]
            target = targets[start : start + chunk]
            h_piece = cgw_h[start : start + chunk]
            if replay:
                n_k, d_k = checkpoint(
                    _chunk_excess, head, piece, target, h_piece, counters, use_reentrant=False
                )
            else:
                n_k, d_k = _chunk_excess(head, piece, target, h_piece, counters)
            total = total + n_k
            den = den + d_k.detach()
        return total / den.clamp_min(1e-12)
    graph_safe = fixed_mass is not None
    for start in range(0, hidden.shape[0], chunk):
        piece = hidden[start : start + chunk]
        target = targets[start : start + chunk]
        weight = None if weights is None else weights[start : start + chunk]
        if replay:
            total = total + checkpoint(
                _chunk_sum,
                head,
                piece,
                target,
                weight,
                counters,
                graph_safe,
                use_reentrant=False,
            )
        else:
            total = total + _chunk_sum(head, piece, target, weight, counters, graph_safe)
    if fixed_mass is not None:
        return total / fixed_mass
    if weights is None:
        return total / hidden.shape[0]
    supervised = weights.sum()
    if float(supervised) <= 0.0:
        raise LoudError(
            "the assistant mask selects no targets",
            "the batch carries no assistant turn; check the SFT stream and the role ids",
        )
    return total / supervised
