"""Chunked cross-entropy: one logits chunk alive at a time, optional token mask.

Shared by the pretrain loss (every target) and the SFT loss (assistant targets only),
so the two paths cannot drift in chunking or reduction. `weights` is the per-target
mask after `.to(torch.float32)`; a mask that selects nothing is refused before the
division, because a zero denominator would make the loss NaN and the run silent.
"""

from __future__ import annotations

# mypy: disable-error-code="untyped-decorator,no-untyped-def"
from typing import Any, cast

import torch
from dormouse_core.errors import LoudError
from torch import nn
from torch.utils.checkpoint import checkpoint

__all__ = ["LOSS_CHUNK", "chunk_ce", "chunked_loss", "chunked_slice_loss"]

#: Tokens per cross-entropy chunk: 256 MiB of fp32 logits at vocab 32 768.
LOSS_CHUNK = 2048


#: The fused chunk CE kernels, built on first CUDA use (the CPU path is torch ops below).
_CE_KERNELS: tuple[Any, Any] | None = None


def _ce_kernels() -> tuple[Any, Any]:
    """The streaming logsumexp kernels: one program per row, vocab in blocks, fp32 accumulators.

    Forward walks the row once with an online max/sum and never materialises an fp32
    `[row, vocab]` tensor; backward replays the row against the saved logsumexp and
    writes the bf16 gradient block by block. The logits the head GEMM wrote stay the
    only `[tokens, vocab]` tensor alive, at their own dtype.
    """
    global _CE_KERNELS
    if _CE_KERNELS is not None:
        return _CE_KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def _ce_fwd(LOGITS, TGT, CE, LSE, VOCAB: tl.constexpr, BLOCKV: tl.constexpr):
        row = tl.program_id(0)
        base = LOGITS + row * VOCAB
        m = tl.zeros((), tl.float32) - float("inf")
        s = tl.zeros((), tl.float32)
        for v0 in range(0, VOCAB, BLOCKV):
            cols = v0 + tl.arange(0, BLOCKV)
            x = tl.load(base + cols, mask=cols < VOCAB, other=float("-inf")).to(tl.float32)
            block_m = tl.max(x, axis=0)
            new_m = tl.maximum(m, block_m)
            s = s * tl.exp(m - new_m) + tl.sum(tl.exp(x - new_m), axis=0)
            m = new_m
        lse = m + tl.log(s)
        tgt = tl.load(TGT + row)
        tl.store(CE + row, lse - tl.load(base + tgt).to(tl.float32))
        tl.store(LSE + row, lse)

    @triton.jit
    def _ce_bwd(LOGITS, TGT, LSE, GCE, GOUT, VOCAB: tl.constexpr, BLOCKV: tl.constexpr):
        row = tl.program_id(0)
        base = LOGITS + row * VOCAB
        lse = tl.load(LSE + row)
        g = tl.load(GCE + row)
        tgt = tl.load(TGT + row)
        for v0 in range(0, VOCAB, BLOCKV):
            cols = v0 + tl.arange(0, BLOCKV)
            x = tl.load(base + cols, mask=cols < VOCAB, other=0.0).to(tl.float32)
            grad = (tl.exp(x - lse) - (cols == tgt).to(tl.float32)) * g
            tl.store(
                GOUT + row * VOCAB + cols,
                grad.to(GOUT.dtype.element_ty),
                mask=cols < VOCAB,
            )

    _CE_KERNELS = (_ce_fwd, _ce_bwd)
    return _CE_KERNELS


class _ChunkCE(torch.autograd.Function):
    """Per-token cross-entropy over a logits chunk: `logsumexp(logits) - logits[target]`.

    The same values `F.cross_entropy(reduction="none")` returns, without the fp32
    cast of the whole chunk the ATen path materialises. Forward and backward run in
    fp32 registers over blocks of the row; only the bf16 logits and the row-sized
    logsumexp persist. CPU (and any non-CUDA logits) take the torch formulation of
    the same algebra inside this one Function.
    """

    @staticmethod
    def forward(ctx: object, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ctx.kernel = False  # type: ignore[attr-defined]
        if logits.is_cuda:
            fwd_k, _bwd_k = _ce_kernels()
            rows, vocab = logits.shape
            ce = torch.empty((rows,), dtype=torch.float32, device=logits.device)
            lse = torch.empty((rows,), dtype=torch.float32, device=logits.device)
            fwd_k[(rows,)](logits, targets, ce, lse, vocab, 1024, num_warps=8)
            ctx.save_for_backward(logits, targets, lse)  # type: ignore[attr-defined]
            ctx.kernel = True  # type: ignore[attr-defined]
            return ce
        ctx.save_for_backward(logits, targets)  # type: ignore[attr-defined]
        picked = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
        return torch.logsumexp(logits.float(), dim=-1) - picked.float()

    @staticmethod
    def backward(ctx: object, grad_ce: torch.Tensor) -> tuple[torch.Tensor, None]:
        if ctx.kernel:  # type: ignore[attr-defined]
            logits, targets, lse = ctx.saved_tensors  # type: ignore[attr-defined]
            _fwd_k, bwd_k = _ce_kernels()
            gout = torch.empty_like(logits)
            rows, vocab = logits.shape
            #: `grad_ce` arrives expanded (stride 0) from a sum reduction; the kernel
            #: indexes it by row, so materialise it contiguous first.
            bwd_k[(rows,)](
                logits, targets, lse, grad_ce.contiguous(), gout, vocab, 1024, num_warps=8
            )
            return gout, None
        logits, targets = ctx.saved_tensors  # type: ignore[attr-defined]
        probs = torch.softmax(logits.float(), dim=-1)
        probs.scatter_add_(1, targets.unsqueeze(1), -torch.ones_like(probs[:, :1]))
        return (probs * grad_ce.float().unsqueeze(1)).to(logits.dtype), None


def chunk_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-token CE `[rows]` fp32 from `[rows, vocab]` logits of any float dtype."""
    if not logits.is_contiguous():
        logits = logits.contiguous()
    if not targets.is_contiguous():
        targets = targets.contiguous()
    return cast(torch.Tensor, _ChunkCE.apply(logits, targets))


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
        per_token = chunk_ce(logits, targets[start:stop])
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


def _chunk_sum(
    head: nn.Module,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor | None,
) -> torch.Tensor:
    """One chunk's summed CE; a checkpoint recomputes its logits in the backward."""
    logits = cast(torch.Tensor, head(hidden))
    per_token = chunk_ce(logits, targets)
    if weights is None:
        return per_token.sum()
    return (per_token * weights).sum()


def chunked_loss(
    head: nn.Module,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    chunk: int = LOSS_CHUNK,
) -> torch.Tensor:
    """Mean cross-entropy of `targets` under `head(hidden)`, summed in chunks.

    With `weights`, the mean is over the weighted targets instead of every token.

    THE LOGITS OF EVERY CHUNK WOULD OTHERWISE STAY ALIVE UNTIL THE BACKWARD. Autograd
    keeps each chunk's `[chunk, vocab]` fp32 logits, so the loss is O(tokens x vocab):
    32 chunks at 64k tokens is 16 GiB and 512 chunks at 1M is 128 GiB, and no window
    wider than ~48k fits whatever the loop does. A checkpoint keeps the hidden slice and
    recomputes one chunk's logits in the backward, so the loss is O(tokens) memory and
    one extra head pass. Same matmul on the same values: the result is bit-identical.
    """
    total = hidden.new_zeros((), dtype=torch.float32)
    replay = torch.is_grad_enabled() and hidden.requires_grad
    for start in range(0, hidden.shape[0], chunk):
        piece = hidden[start : start + chunk]
        target = targets[start : start + chunk]
        weight = None if weights is None else weights[start : start + chunk]
        if replay:
            total = total + checkpoint(_chunk_sum, head, piece, target, weight, use_reentrant=False)
        else:
            total = total + _chunk_sum(head, piece, target, weight)
    if weights is None:
        return total / hidden.shape[0]
    supervised = weights.sum()
    if float(supervised) <= 0.0:
        raise LoudError(
            "the assistant mask selects no targets",
            "the batch carries no assistant turn; check the SFT stream and the role ids",
        )
    return total / supervised
