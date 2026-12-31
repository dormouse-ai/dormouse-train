"""Fused cross-entropy over a logits chunk, in Triton.

The forward reads each row of logits exactly once: it folds every vocab tile into a
running (max, sum) pair and captures the target logit when the tile holds it, so no
``[chunk, vocab]`` exp or log-softmax buffer is ever materialised. The backward rebuilds
the softmax from the saved logsumexp and writes ``(softmax - onehot) * scale`` in one
pass. A per-row scale carries the upstream gradient, the optional supervision weight,
and the mean's denominator, so the weighted epilogue stays in the kernel.

The logits themselves are the only ``[chunk, vocab]`` tensor alive, which is the same
buffer the head GEMM already produced; the eager path additionally keeps
``F.log_softmax``'s output of the same size.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

__all__ = ["fused_ce"]

#: Elements per vocab tile. 1024 fp32 lanes is one 4 KiB row segment per iteration.
BLOCK_V = 1024


@triton.jit  # type: ignore[untyped-decorator]
def _ce_fwd_kernel(  # type: ignore[no-untyped-def]
    logits,
    lse,
    rows,
    vocab,
    stride_m,
    BLOCK: tl.constexpr,
):
    """One program per row: running max/sum over vocab tiles, then ``lse``."""
    row = tl.program_id(0)
    if row >= rows:
        return
    top = -float("inf")
    total = 0.0
    for start in range(0, vocab, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        keep = cols < vocab
        x = tl.load(logits + row * stride_m + cols, mask=keep, other=-float("inf")).to(tl.float32)
        tile_max = tl.max(x, 0)
        new_max = tl.maximum(top, tile_max)
        total = total * tl.exp(top - new_max) + tl.sum(tl.exp(x - new_max), 0)
        top = new_max
    tl.store(lse + row, top + tl.log(total))


@triton.jit  # type: ignore[untyped-decorator]
def _ce_bwd_kernel(  # type: ignore[no-untyped-def]
    logits,
    targets,
    lse,
    scales,
    dlogits,
    rows,
    vocab,
    stride_m,
    BLOCK: tl.constexpr,
):
    """One program per row: ``(exp(x - lse) - onehot(target)) * scale`` per tile."""
    row = tl.program_id(0)
    if row >= rows:
        return
    target = tl.load(targets + row)
    top = tl.load(lse + row)
    scale = tl.load(scales + row)
    for start in range(0, vocab, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        keep = cols < vocab
        x = tl.load(logits + row * stride_m + cols, mask=keep, other=-float("inf")).to(tl.float32)
        p = tl.exp(x - top)
        p = tl.where(cols == target, p - 1.0, p)
        tl.store(dlogits + row * stride_m + cols, p * scale, mask=keep)


class _FusedCE(torch.autograd.Function):
    """``mean CE`` (or weighted mean) with a single-pass logsumexp forward."""

    @staticmethod
    def forward(
        ctx: Any,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor | None,
    ) -> torch.Tensor:
        rows, vocab = logits.shape
        lse = torch.empty(rows, device=logits.device, dtype=torch.float32)
        _ce_fwd_kernel[(rows,)](logits, lse, rows, vocab, logits.stride(0), BLOCK=BLOCK_V)
        #: The target logit is one element per row; gathering it costs a [rows] read.
        picked = logits.gather(1, targets[:, None]).squeeze(1).to(torch.float32)
        per_row = lse - picked
        mass = float(rows)
        if weights is not None:
            mass = float(weights.sum())
            per_row = per_row * weights
        ctx.save_for_backward(logits, targets, weights, lse)
        ctx.mass = mass
        ctx.rows = rows
        return per_row.sum() / mass

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        logits, targets, weights, lse = ctx.saved_tensors
        rows = ctx.rows
        scale = grad.float() / ctx.mass
        if weights is not None:
            scales = (weights * scale).to(torch.float32)
        else:
            scales = torch.ones(rows, device=logits.device, dtype=torch.float32) * scale
        dlogits = torch.empty_like(logits)
        _ce_bwd_kernel[(rows,)](
            logits,
            targets,
            lse,
            scales,
            dlogits,
            rows,
            logits.shape[1],
            logits.stride(0),
            BLOCK=BLOCK_V,
        )
        return dlogits, None, None


def fused_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean cross-entropy of ``targets`` under ``logits [rows, vocab]``, one pass."""
    if logits.dtype not in (torch.float32, torch.bfloat16) or logits.stride(-1) != 1:
        raise ValueError(f"fused_ce needs contiguous fp32/bf16 logits, got {logits.dtype}")
    loss: torch.Tensor = _FusedCE.apply(logits, targets, weights)
    return loss


#: GEMM+CE tiles: 32 rows, 64 vocab columns, one masked K dot (K <= MAX_K).
BM = 32
BN = 64
#: The backward keeps dU [BM, K] and dW [BN, K] in registers, so K is bounded.
MAX_K = 256


@triton.jit  # type: ignore[untyped-decorator]
def _linear_ce_fwd_kernel(  # type: ignore[no-untyped-def]
    u,
    w,
    part_max,
    part_sum,
    rows,
    vocab,
    kdim,
    stride_u,
    stride_w,
    ntiles,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """One program per [BM, BN] logits tile: GEMM in registers, per-tile max/sum out."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rid = pid_m * BM + tl.arange(0, BM)
    cid = pid_n * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    rkeep = rid < rows
    ckeep = cid < vocab
    kkeep = ks < kdim
    a = tl.load(
        u + rid[:, None] * stride_u + ks[None, :], mask=rkeep[:, None] & kkeep[None, :], other=0.0
    )
    b = tl.load(
        w + cid[:, None] * stride_w + ks[None, :], mask=ckeep[:, None] & kkeep[None, :], other=0.0
    )
    logits = tl.dot(a, tl.trans(b), input_precision="ieee")
    logits = tl.where(rkeep[:, None] & ckeep[None, :], logits, -float("inf"))
    tile_max = tl.max(logits, 1)
    tile_sum = tl.sum(tl.exp(logits - tile_max[:, None]), 1)
    tl.store(part_max + rid * ntiles + pid_n, tile_max, mask=rkeep)
    tl.store(part_sum + rid * ntiles + pid_n, tile_sum, mask=rkeep)


@triton.jit  # type: ignore[untyped-decorator]
def _linear_ce_du_kernel(  # type: ignore[no-untyped-def]
    u,
    w,
    targets,
    lse,
    scales,
    du,
    rows,
    vocab,
    kdim,
    stride_u,
    stride_w,
    stride_du,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """dU = sum over vocab tiles of (softmax - onehot) * scale @ W, no atomics."""
    pid_m = tl.program_id(0)
    rid = pid_m * BM + tl.arange(0, BM)
    ks = tl.arange(0, BK)
    rkeep = rid < rows
    kkeep = ks < kdim
    a = tl.load(
        u + rid[:, None] * stride_u + ks[None, :], mask=rkeep[:, None] & kkeep[None, :], other=0.0
    )
    top = tl.load(lse + rid, mask=rkeep, other=0.0)
    scale = tl.load(scales + rid, mask=rkeep, other=0.0)
    target = tl.load(targets + rid, mask=rkeep, other=-1)
    acc = tl.zeros((BM, BK), tl.float32)
    for start in range(0, vocab, BN):
        cid = start + tl.arange(0, BN)
        ckeep = cid < vocab
        b = tl.load(
            w + cid[:, None] * stride_w + ks[None, :],
            mask=ckeep[:, None] & kkeep[None, :],
            other=0.0,
        )
        logits = tl.dot(a, tl.trans(b), input_precision="ieee")
        p = tl.exp(logits - top[:, None])
        p = tl.where(cid[None, :] == target[:, None], p - 1.0, p)
        p = tl.where(rkeep[:, None] & ckeep[None, :], p * scale[:, None], 0.0)
        acc += tl.dot(p, b, input_precision="ieee")
    tl.store(du + rid[:, None] * stride_du + ks[None, :], acc, mask=rkeep[:, None] & kkeep[None, :])


@triton.jit  # type: ignore[untyped-decorator]
def _linear_ce_dw_kernel(  # type: ignore[no-untyped-def]
    u,
    w,
    targets,
    lse,
    scales,
    dw,
    rows,
    vocab,
    kdim,
    stride_u,
    stride_w,
    stride_dw,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """dW = sum over row blocks of (softmax - onehot)^T * scale @ U, no atomics."""
    pid_n = tl.program_id(0)
    cid = pid_n * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    ckeep = cid < vocab
    kkeep = ks < kdim
    b = tl.load(
        w + cid[:, None] * stride_w + ks[None, :], mask=ckeep[:, None] & kkeep[None, :], other=0.0
    )
    acc = tl.zeros((BN, BK), tl.float32)
    for start in range(0, rows, BM):
        rid = start + tl.arange(0, BM)
        rkeep = rid < rows
        a = tl.load(
            u + rid[:, None] * stride_u + ks[None, :],
            mask=rkeep[:, None] & kkeep[None, :],
            other=0.0,
        )
        top = tl.load(lse + rid, mask=rkeep, other=0.0)
        scale = tl.load(scales + rid, mask=rkeep, other=0.0)
        target = tl.load(targets + rid, mask=rkeep, other=-1)
        logits = tl.dot(a, tl.trans(b), input_precision="ieee")
        p = tl.exp(logits - top[:, None])
        p = tl.where(cid[None, :] == target[:, None], p - 1.0, p)
        p = tl.where(rkeep[:, None] & ckeep[None, :], p * scale[:, None], 0.0)
        acc += tl.dot(tl.trans(p), a, input_precision="ieee")
    tl.store(dw + cid[:, None] * stride_dw + ks[None, :], acc, mask=ckeep[:, None] & kkeep[None, :])


class _LinearCE(torch.autograd.Function):
    """CE of ``U @ W.T`` with the logits never written to memory."""

    @staticmethod
    def forward(
        ctx: Any,
        u: torch.Tensor,
        w: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor | None,
    ) -> torch.Tensor:
        rows, kdim = u.shape
        vocab = w.shape[0]
        ntiles = triton.cdiv(vocab, BN)
        part_max = torch.empty(rows, ntiles, device=u.device, dtype=torch.float32)
        part_sum = torch.empty(rows, ntiles, device=u.device, dtype=torch.float32)
        _linear_ce_fwd_kernel[(triton.cdiv(rows, BM), ntiles)](
            u,
            w,
            part_max,
            part_sum,
            rows,
            vocab,
            kdim,
            u.stride(0),
            w.stride(0),
            ntiles,
            BM=BM,
            BN=BN,
            BK=triton.next_power_of_2(kdim),
        )
        top = part_max.max(1).values
        lse = top + torch.log((part_sum * torch.exp(part_max - top[:, None])).sum(1))
        picked = (u * w[targets]).sum(1)
        per_row = lse - picked
        mass = float(rows)
        if weights is not None:
            mass = float(weights.sum())
            per_row = per_row * weights
        ctx.save_for_backward(u, w, targets, lse, weights)
        ctx.mass = mass
        return per_row.sum() / mass

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        u, w, targets, lse, weights = ctx.saved_tensors
        rows = u.shape[0]
        scale = grad / ctx.mass
        if weights is not None:
            scales = (weights * scale).to(torch.float32)
        else:
            scales = torch.full((rows,), float(scale), device=u.device, dtype=torch.float32)
        du = torch.empty_like(u)
        dw = torch.empty_like(w)
        bk = triton.next_power_of_2(u.shape[1])
        _linear_ce_du_kernel[(triton.cdiv(rows, BM),)](
            u,
            w,
            targets,
            lse,
            scales,
            du,
            rows,
            w.shape[0],
            u.shape[1],
            u.stride(0),
            w.stride(0),
            du.stride(0),
            BM=BM,
            BN=BN,
            BK=bk,
        )
        _linear_ce_dw_kernel[(triton.cdiv(w.shape[0], BN),)](
            u,
            w,
            targets,
            lse,
            scales,
            dw,
            rows,
            w.shape[0],
            u.shape[1],
            u.stride(0),
            w.stride(0),
            dw.stride(0),
            BM=BM,
            BN=BN,
            BK=bk,
        )
        return du, dw, None, None


def linear_ce(
    u: torch.Tensor,
    w: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean CE of ``targets`` under ``u @ w.T`` with the softmax epilogue in the GEMM.

    ``u [rows, K]`` and ``w [vocab, K]`` fp32; the logits tile never leaves registers.
    K <= 256 keeps the backward's dU/dW accumulators register-resident.
    """
    if u.dtype != torch.float32 or w.dtype != torch.float32:
        raise ValueError("linear_ce needs fp32 operands")
    if u.stride(-1) != 1 or w.stride(-1) != 1:
        raise ValueError("linear_ce needs contiguous last dims")
    kdim = u.shape[1]
    if w.shape[1] != kdim:
        raise ValueError(f"K mismatch: u {u.shape} vs w {w.shape}")
    if not 16 <= kdim <= MAX_K:
        raise ValueError(f"linear_ce supports 16 <= K <= {MAX_K}, got {kdim}")
    loss: torch.Tensor = _LinearCE.apply(u, w, targets, weights)
    return loss
