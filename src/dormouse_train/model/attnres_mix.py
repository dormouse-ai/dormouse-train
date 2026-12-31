"""Fused AttnRes depth mix: norm, score, softmax and weighted sum in one Triton op.

`loops._MixNorm` + `loops._mix` stack the C candidates in an fp32 buffer, normalise
it in place, score with q, softmax and sum. This op reads the candidates in their own
dtype instead and does the same fp32 arithmetic in two register passes per token:
forward reads the raw rows for the RMS and q-dot stats, then again for the weighted
sum; backward reads grad and rows for the per-candidate dots, then again for grad_x
and grad_q. Only three fp32 stats per (token, candidate) survive for backward, not
the C x [...] x D fp32 stack. No atomics: rows are independent and fixed-order.
"""

from __future__ import annotations

import os
from typing import Any, cast

import torch

__all__ = ["eligible", "mix", "mix_norm", "mix_norm_eligible", "residual_add"]

_EPS = 1e-6
_MAX_C = 5
_BLOCK_D = 256
_WARPS = 4
_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_HAS_TRITON = True
_TWO_PASS = os.getenv("DORMOUSE_ATNRES_TWOPASS", "0").strip().lower() in {"1", "on", "true", "yes"}
_ACC_ON = os.getenv("DORMOUSE_ATNRES_ACC", "1").strip().lower() not in {
    "0",
    "off",
    "false",
    "no",
}
try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - the CUDA build ships Triton
    _HAS_TRITON = False


class SharedCandidate:
    """A depth candidate reused by every mix; gradients accumulate in one buffer.

    The mix kernels write their candidate gradient into `acc` in place instead of
    returning fresh tensors the autograd engine then adds one by one. The first
    forward consumer is the last backward consumer (the graph is a chain), so it
    hands the completed buffer back; later consumers return None.
    """

    __slots__ = ("acc", "claimed", "tensor")

    def __init__(self, x: torch.Tensor, *, zero: bool = True) -> None:
        self.tensor = x
        self.acc: torch.Tensor | None = torch.zeros_like(x) if zero else None
        self.claimed = False


def shared(x: torch.Tensor, *, zero: bool = True) -> SharedCandidate:
    """Wrap one depth candidate for fused gradient accumulation.

    `zero=False` leaves the buffer lazy: a residual add overwrites it before the
    first backward consumer reads it, so no zero-fill is needed.
    """
    return SharedCandidate(x, zero=zero)


def unwrap(candidates: list[Any]) -> list[torch.Tensor]:
    """Raw tensors behind any SharedCandidate entries (identity for plain ones)."""
    return [c.tensor if isinstance(c, SharedCandidate) else c for c in candidates]


def can_accumulate(x: torch.Tensor) -> bool:
    """Whether the fused one-pass mix can accumulate this candidate's gradient."""
    return (
        _HAS_TRITON
        and _ACC_ON
        and not _TWO_PASS
        and x.is_cuda
        and x.dtype in _FLOAT_DTYPES
        and x.ndim >= 1
        and 64 <= x.shape[-1] <= 2048
    )


if _HAS_TRITON:

    @triton.jit  # type: ignore[untyped-decorator]
    def _mix_fwd_kernel(  # type: ignore[no-untyped-def]
        X0,
        X1,
        X2,
        X3,
        X4,
        OUT,
        Q,
        ALPHA,
        NORM,
        DOT,
        D,
        scale,
        inv_d,
        C: tl.constexpr,
        BD: tl.constexpr,
    ):
        """One program per token: fp32 RMS stats, softmax over C, weighted sum."""
        row = tl.program_id(0)
        base = row * D
        offs = tl.arange(0, BD)
        s0 = 0.0
        t0 = 0.0
        s1 = 0.0
        t1 = 0.0
        s2 = 0.0
        t2 = 0.0
        s3 = 0.0
        t3 = 0.0
        s4 = 0.0
        t4 = 0.0
        for start in range(0, D, BD):
            i = start + offs
            mask = i < D
            qv = tl.load(Q + i, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(X0 + base + i, mask=mask, other=0.0).to(tl.float32)
            s0 += tl.sum(x * x)
            t0 += tl.sum(x * qv)
            if C > 1:
                x = tl.load(X1 + base + i, mask=mask, other=0.0).to(tl.float32)
                s1 += tl.sum(x * x)
                t1 += tl.sum(x * qv)
            if C > 2:
                x = tl.load(X2 + base + i, mask=mask, other=0.0).to(tl.float32)
                s2 += tl.sum(x * x)
                t2 += tl.sum(x * qv)
            if C > 3:
                x = tl.load(X3 + base + i, mask=mask, other=0.0).to(tl.float32)
                s3 += tl.sum(x * x)
                t3 += tl.sum(x * qv)
            if C > 4:
                x = tl.load(X4 + base + i, mask=mask, other=0.0).to(tl.float32)
                s4 += tl.sum(x * x)
                t4 += tl.sum(x * qv)
        n0 = 1.0 / tl.sqrt(s0 * inv_d + 1e-6)
        sc0 = n0 * t0 * scale
        mx = sc0
        if C > 1:
            n1 = 1.0 / tl.sqrt(s1 * inv_d + 1e-6)
            sc1 = n1 * t1 * scale
            mx = tl.maximum(mx, sc1)
        if C > 2:
            n2 = 1.0 / tl.sqrt(s2 * inv_d + 1e-6)
            sc2 = n2 * t2 * scale
            mx = tl.maximum(mx, sc2)
        if C > 3:
            n3 = 1.0 / tl.sqrt(s3 * inv_d + 1e-6)
            sc3 = n3 * t3 * scale
            mx = tl.maximum(mx, sc3)
        if C > 4:
            n4 = 1.0 / tl.sqrt(s4 * inv_d + 1e-6)
            sc4 = n4 * t4 * scale
            mx = tl.maximum(mx, sc4)
        e0 = tl.exp(sc0 - mx)
        total = e0
        if C > 1:
            e1 = tl.exp(sc1 - mx)
            total += e1
        if C > 2:
            e2 = tl.exp(sc2 - mx)
            total += e2
        if C > 3:
            e3 = tl.exp(sc3 - mx)
            total += e3
        if C > 4:
            e4 = tl.exp(sc4 - mx)
            total += e4
        inv = 1.0 / total
        a0 = e0 * inv
        b0 = a0 * n0
        if C > 1:
            a1 = e1 * inv
            b1 = a1 * n1
        if C > 2:
            a2 = e2 * inv
            b2 = a2 * n2
        if C > 3:
            a3 = e3 * inv
            b3 = a3 * n3
        if C > 4:
            a4 = e4 * inv
            b4 = a4 * n4
        k = row * C
        tl.store(ALPHA + k, a0)
        tl.store(NORM + k, n0)
        tl.store(DOT + k, t0)
        if C > 1:
            tl.store(ALPHA + k + 1, a1)
            tl.store(NORM + k + 1, n1)
            tl.store(DOT + k + 1, t1)
        if C > 2:
            tl.store(ALPHA + k + 2, a2)
            tl.store(NORM + k + 2, n2)
            tl.store(DOT + k + 2, t2)
        if C > 3:
            tl.store(ALPHA + k + 3, a3)
            tl.store(NORM + k + 3, n3)
            tl.store(DOT + k + 3, t3)
        if C > 4:
            tl.store(ALPHA + k + 4, a4)
            tl.store(NORM + k + 4, n4)
            tl.store(DOT + k + 4, t4)
        for start in range(0, D, BD):
            i = start + offs
            mask = i < D
            acc = tl.load(X0 + base + i, mask=mask, other=0.0).to(tl.float32) * b0
            if C > 1:
                acc += tl.load(X1 + base + i, mask=mask, other=0.0).to(tl.float32) * b1
            if C > 2:
                acc += tl.load(X2 + base + i, mask=mask, other=0.0).to(tl.float32) * b2
            if C > 3:
                acc += tl.load(X3 + base + i, mask=mask, other=0.0).to(tl.float32) * b3
            if C > 4:
                acc += tl.load(X4 + base + i, mask=mask, other=0.0).to(tl.float32) * b4
            tl.store(OUT + base + i, acc.to(OUT.dtype.element_ty), mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _mix_bwd_kernel(  # type: ignore[no-untyped-def]
        X0,
        X1,
        X2,
        X3,
        X4,
        G,
        Q,
        ALPHA,
        NORM,
        DOT,
        GX0,
        GX1,
        GX2,
        GX3,
        GX4,
        GQ,
        D,
        scale,
        inv_d,
        C: tl.constexpr,
        BD: tl.constexpr,
    ):
        """One program per token: closed-form softmax + RMSNorm backward into grad_x/q."""
        row = tl.program_id(0)
        base = row * D
        offs = tl.arange(0, BD)
        k = row * C
        a0 = tl.load(ALPHA + k)
        n0 = tl.load(NORM + k)
        d0 = tl.load(DOT + k)
        a1 = 0.0
        n1 = 0.0
        d1 = 0.0
        a2 = 0.0
        n2 = 0.0
        d2 = 0.0
        a3 = 0.0
        n3 = 0.0
        d3 = 0.0
        a4 = 0.0
        n4 = 0.0
        d4 = 0.0
        if C > 1:
            a1 = tl.load(ALPHA + k + 1)
            n1 = tl.load(NORM + k + 1)
            d1 = tl.load(DOT + k + 1)
        if C > 2:
            a2 = tl.load(ALPHA + k + 2)
            n2 = tl.load(NORM + k + 2)
            d2 = tl.load(DOT + k + 2)
        if C > 3:
            a3 = tl.load(ALPHA + k + 3)
            n3 = tl.load(NORM + k + 3)
            d3 = tl.load(DOT + k + 3)
        if C > 4:
            a4 = tl.load(ALPHA + k + 4)
            n4 = tl.load(NORM + k + 4)
            d4 = tl.load(DOT + k + 4)
        db0 = 0.0
        db1 = 0.0
        db2 = 0.0
        db3 = 0.0
        db4 = 0.0
        for start in range(0, D, BD):
            i = start + offs
            mask = i < D
            g = tl.load(G + base + i, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(X0 + base + i, mask=mask, other=0.0).to(tl.float32)
            db0 += tl.sum(g * x)
            if C > 1:
                x = tl.load(X1 + base + i, mask=mask, other=0.0).to(tl.float32)
                db1 += tl.sum(g * x)
            if C > 2:
                x = tl.load(X2 + base + i, mask=mask, other=0.0).to(tl.float32)
                db2 += tl.sum(g * x)
            if C > 3:
                x = tl.load(X3 + base + i, mask=mask, other=0.0).to(tl.float32)
                db3 += tl.sum(g * x)
            if C > 4:
                x = tl.load(X4 + base + i, mask=mask, other=0.0).to(tl.float32)
                db4 += tl.sum(g * x)
        da0 = db0 * n0
        sa = a0 * da0
        if C > 1:
            da1 = db1 * n1
            sa += a1 * da1
        if C > 2:
            da2 = db2 * n2
            sa += a2 * da2
        if C > 3:
            da3 = db3 * n3
            sa += a3 * da3
        if C > 4:
            da4 = db4 * n4
            sa += a4 * da4
        ds0 = scale * a0 * (da0 - sa)
        dd0 = ds0 * n0
        gm0 = -(a0 * db0 + ds0 * d0) * n0 * n0 * n0 * inv_d
        b0 = a0 * n0
        dd1 = 0.0
        gm1 = 0.0
        b1 = 0.0
        if C > 1:
            ds1 = scale * a1 * (da1 - sa)
            dd1 = ds1 * n1
            gm1 = -(a1 * db1 + ds1 * d1) * n1 * n1 * n1 * inv_d
            b1 = a1 * n1
        dd2 = 0.0
        gm2 = 0.0
        b2 = 0.0
        if C > 2:
            ds2 = scale * a2 * (da2 - sa)
            dd2 = ds2 * n2
            gm2 = -(a2 * db2 + ds2 * d2) * n2 * n2 * n2 * inv_d
            b2 = a2 * n2
        dd3 = 0.0
        gm3 = 0.0
        b3 = 0.0
        if C > 3:
            ds3 = scale * a3 * (da3 - sa)
            dd3 = ds3 * n3
            gm3 = -(a3 * db3 + ds3 * d3) * n3 * n3 * n3 * inv_d
            b3 = a3 * n3
        dd4 = 0.0
        gm4 = 0.0
        b4 = 0.0
        if C > 4:
            ds4 = scale * a4 * (da4 - sa)
            dd4 = ds4 * n4
            gm4 = -(a4 * db4 + ds4 * d4) * n4 * n4 * n4 * inv_d
            b4 = a4 * n4
        for start in range(0, D, BD):
            i = start + offs
            mask = i < D
            g = tl.load(G + base + i, mask=mask, other=0.0).to(tl.float32)
            qv = tl.load(Q + i, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(X0 + base + i, mask=mask, other=0.0).to(tl.float32)
            tl.store(
                GX0 + base + i,
                (b0 * g + dd0 * qv + gm0 * x).to(GX0.dtype.element_ty),
                mask=mask,
            )
            gq = dd0 * x
            if C > 1:
                x = tl.load(X1 + base + i, mask=mask, other=0.0).to(tl.float32)
                tl.store(
                    GX1 + base + i,
                    (b1 * g + dd1 * qv + gm1 * x).to(GX1.dtype.element_ty),
                    mask=mask,
                )
                gq += dd1 * x
            if C > 2:
                x = tl.load(X2 + base + i, mask=mask, other=0.0).to(tl.float32)
                tl.store(
                    GX2 + base + i,
                    (b2 * g + dd2 * qv + gm2 * x).to(GX2.dtype.element_ty),
                    mask=mask,
                )
                gq += dd2 * x
            if C > 3:
                x = tl.load(X3 + base + i, mask=mask, other=0.0).to(tl.float32)
                tl.store(
                    GX3 + base + i,
                    (b3 * g + dd3 * qv + gm3 * x).to(GX3.dtype.element_ty),
                    mask=mask,
                )
                gq += dd3 * x
            if C > 4:
                x = tl.load(X4 + base + i, mask=mask, other=0.0).to(tl.float32)
                tl.store(
                    GX4 + base + i,
                    (b4 * g + dd4 * qv + gm4 * x).to(GX4.dtype.element_ty),
                    mask=mask,
                )
                gq += dd4 * x
            tl.store(GQ + base + i, gq.to(GQ.dtype.element_ty), mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _mix_fwd_1p_kernel(  # type: ignore[no-untyped-def]
        X0,
        X1,
        X2,
        X3,
        X4,
        OUT,
        Q,
        ALPHA,
        NORM,
        DOT,
        D,
        scale,
        inv_d,
        C: tl.constexpr,
        BD: tl.constexpr,
    ):
        """One-pass register-cached depth mix: every candidate is read once."""
        row = tl.program_id(0)
        offs = tl.arange(0, BD)
        mask = offs < D
        m = row * D + offs
        q = tl.load(Q + offs, mask=mask, other=0.0).to(tl.float32)
        x0 = tl.load(X0 + m, mask=mask, other=0.0).to(tl.float32)
        s0 = tl.sum(x0 * x0)
        t0 = tl.sum(x0 * q)
        if C > 1:
            x1 = tl.load(X1 + m, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.sum(x1 * x1)
            t1 = tl.sum(x1 * q)
        if C > 2:
            x2 = tl.load(X2 + m, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.sum(x2 * x2)
            t2 = tl.sum(x2 * q)
        if C > 3:
            x3 = tl.load(X3 + m, mask=mask, other=0.0).to(tl.float32)
            s3 = tl.sum(x3 * x3)
            t3 = tl.sum(x3 * q)
        if C > 4:
            x4 = tl.load(X4 + m, mask=mask, other=0.0).to(tl.float32)
            s4 = tl.sum(x4 * x4)
            t4 = tl.sum(x4 * q)
        n0 = 1.0 / tl.sqrt(s0 * inv_d + 1e-6)
        sc0 = n0 * t0 * scale
        mx = sc0
        if C > 1:
            n1 = 1.0 / tl.sqrt(s1 * inv_d + 1e-6)
            sc1 = n1 * t1 * scale
            mx = tl.maximum(mx, sc1)
        if C > 2:
            n2 = 1.0 / tl.sqrt(s2 * inv_d + 1e-6)
            sc2 = n2 * t2 * scale
            mx = tl.maximum(mx, sc2)
        if C > 3:
            n3 = 1.0 / tl.sqrt(s3 * inv_d + 1e-6)
            sc3 = n3 * t3 * scale
            mx = tl.maximum(mx, sc3)
        if C > 4:
            n4 = 1.0 / tl.sqrt(s4 * inv_d + 1e-6)
            sc4 = n4 * t4 * scale
            mx = tl.maximum(mx, sc4)
        e0 = tl.exp(sc0 - mx)
        total = e0
        if C > 1:
            e1 = tl.exp(sc1 - mx)
            total += e1
        if C > 2:
            e2 = tl.exp(sc2 - mx)
            total += e2
        if C > 3:
            e3 = tl.exp(sc3 - mx)
            total += e3
        if C > 4:
            e4 = tl.exp(sc4 - mx)
            total += e4
        inv = 1.0 / total
        a0 = e0 * inv
        b0 = a0 * n0
        if C > 1:
            a1 = e1 * inv
            b1 = a1 * n1
        if C > 2:
            a2 = e2 * inv
            b2 = a2 * n2
        if C > 3:
            a3 = e3 * inv
            b3 = a3 * n3
        if C > 4:
            a4 = e4 * inv
            b4 = a4 * n4
        k = row * C
        tl.store(ALPHA + k, a0)
        tl.store(NORM + k, n0)
        tl.store(DOT + k, t0)
        if C > 1:
            tl.store(ALPHA + k + 1, a1)
            tl.store(NORM + k + 1, n1)
            tl.store(DOT + k + 1, t1)
        if C > 2:
            tl.store(ALPHA + k + 2, a2)
            tl.store(NORM + k + 2, n2)
            tl.store(DOT + k + 2, t2)
        if C > 3:
            tl.store(ALPHA + k + 3, a3)
            tl.store(NORM + k + 3, n3)
            tl.store(DOT + k + 3, t3)
        if C > 4:
            tl.store(ALPHA + k + 4, a4)
            tl.store(NORM + k + 4, n4)
            tl.store(DOT + k + 4, t4)
        acc = x0 * b0
        if C > 1:
            acc += x1 * b1
        if C > 2:
            acc += x2 * b2
        if C > 3:
            acc += x3 * b3
        if C > 4:
            acc += x4 * b4
        tl.store(OUT + m, acc.to(OUT.dtype.element_ty), mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _mix_bwd_1p_kernel(  # type: ignore[no-untyped-def]
        X0,
        X1,
        X2,
        X3,
        X4,
        G,
        Q,
        ALPHA,
        NORM,
        DOT,
        GX0,
        GX1,
        GX2,
        GX3,
        GX4,
        GQP,
        D,
        scale,
        inv_d,
        C: tl.constexpr,
        BD: tl.constexpr,
        R: tl.constexpr,
        ACC: tl.constexpr,
    ):
        """One-pass backward; each program sums `R` rows of gq into one partial."""
        pid = tl.program_id(0)
        offs = tl.arange(0, BD)
        mask = offs < D
        gq = tl.zeros((BD,), dtype=tl.float32)
        for r in range(R):
            row = pid * R + r
            base = row * D
            m = base + offs
            k = row * C
            a0 = tl.load(ALPHA + k)
            n0 = tl.load(NORM + k)
            d0 = tl.load(DOT + k)
            a1 = 0.0
            n1 = 0.0
            d1 = 0.0
            a2 = 0.0
            n2 = 0.0
            d2 = 0.0
            a3 = 0.0
            n3 = 0.0
            d3 = 0.0
            a4 = 0.0
            n4 = 0.0
            d4 = 0.0
            if C > 1:
                a1 = tl.load(ALPHA + k + 1)
                n1 = tl.load(NORM + k + 1)
                d1 = tl.load(DOT + k + 1)
            if C > 2:
                a2 = tl.load(ALPHA + k + 2)
                n2 = tl.load(NORM + k + 2)
                d2 = tl.load(DOT + k + 2)
            if C > 3:
                a3 = tl.load(ALPHA + k + 3)
                n3 = tl.load(NORM + k + 3)
                d3 = tl.load(DOT + k + 3)
            if C > 4:
                a4 = tl.load(ALPHA + k + 4)
                n4 = tl.load(NORM + k + 4)
                d4 = tl.load(DOT + k + 4)
            g = tl.load(G + m, mask=mask, other=0.0).to(tl.float32)
            qv = tl.load(Q + offs, mask=mask, other=0.0).to(tl.float32)
            x0 = tl.load(X0 + m, mask=mask, other=0.0).to(tl.float32)
            db0 = tl.sum(g * x0)
            if C > 1:
                x1 = tl.load(X1 + m, mask=mask, other=0.0).to(tl.float32)
                db1 = tl.sum(g * x1)
            if C > 2:
                x2 = tl.load(X2 + m, mask=mask, other=0.0).to(tl.float32)
                db2 = tl.sum(g * x2)
            if C > 3:
                x3 = tl.load(X3 + m, mask=mask, other=0.0).to(tl.float32)
                db3 = tl.sum(g * x3)
            if C > 4:
                x4 = tl.load(X4 + m, mask=mask, other=0.0).to(tl.float32)
                db4 = tl.sum(g * x4)
            da0 = db0 * n0
            sa = a0 * da0
            if C > 1:
                da1 = db1 * n1
                sa += a1 * da1
            if C > 2:
                da2 = db2 * n2
                sa += a2 * da2
            if C > 3:
                da3 = db3 * n3
                sa += a3 * da3
            if C > 4:
                da4 = db4 * n4
                sa += a4 * da4
            ds0 = scale * a0 * (da0 - sa)
            dd0 = ds0 * n0
            gm0 = -(a0 * db0 + ds0 * d0) * n0 * n0 * n0 * inv_d
            b0 = a0 * n0
            if C > 1:
                ds1 = scale * a1 * (da1 - sa)
                dd1 = ds1 * n1
                gm1 = -(a1 * db1 + ds1 * d1) * n1 * n1 * n1 * inv_d
                b1 = a1 * n1
            if C > 2:
                ds2 = scale * a2 * (da2 - sa)
                dd2 = ds2 * n2
                gm2 = -(a2 * db2 + ds2 * d2) * n2 * n2 * n2 * inv_d
                b2 = a2 * n2
            if C > 3:
                ds3 = scale * a3 * (da3 - sa)
                dd3 = ds3 * n3
                gm3 = -(a3 * db3 + ds3 * d3) * n3 * n3 * n3 * inv_d
                b3 = a3 * n3
            if C > 4:
                ds4 = scale * a4 * (da4 - sa)
                dd4 = ds4 * n4
                gm4 = -(a4 * db4 + ds4 * d4) * n4 * n4 * n4 * inv_d
                b4 = a4 * n4
            val0 = b0 * g + dd0 * qv + gm0 * x0
            if ACC & 1:
                val0 = val0.to(tl.bfloat16).to(tl.float32) + tl.load(
                    GX0 + m, mask=mask, other=0.0
                ).to(tl.float32)
            tl.store(GX0 + m, val0.to(GX0.dtype.element_ty), mask=mask)
            gq += dd0 * x0
            if C > 1:
                val1 = b1 * g + dd1 * qv + gm1 * x1
                if ACC & 2:
                    val1 = val1.to(tl.bfloat16).to(tl.float32) + tl.load(
                        GX1 + m, mask=mask, other=0.0
                    ).to(tl.float32)
                tl.store(GX1 + m, val1.to(GX1.dtype.element_ty), mask=mask)
                gq += dd1 * x1
            if C > 2:
                val2 = b2 * g + dd2 * qv + gm2 * x2
                if ACC & 4:
                    val2 = val2.to(tl.bfloat16).to(tl.float32) + tl.load(
                        GX2 + m, mask=mask, other=0.0
                    ).to(tl.float32)
                tl.store(GX2 + m, val2.to(GX2.dtype.element_ty), mask=mask)
                gq += dd2 * x2
            if C > 3:
                val3 = b3 * g + dd3 * qv + gm3 * x3
                if ACC & 8:
                    val3 = val3.to(tl.bfloat16).to(tl.float32) + tl.load(
                        GX3 + m, mask=mask, other=0.0
                    ).to(tl.float32)
                tl.store(GX3 + m, val3.to(GX3.dtype.element_ty), mask=mask)
                gq += dd3 * x3
            if C > 4:
                val4 = b4 * g + dd4 * qv + gm4 * x4
                if ACC & 16:
                    val4 = val4.to(tl.bfloat16).to(tl.float32) + tl.load(
                        GX4 + m, mask=mask, other=0.0
                    ).to(tl.float32)
                tl.store(GX4 + m, val4.to(GX4.dtype.element_ty), mask=mask)
                gq += dd4 * x4
        tl.store(GQP + pid * D + offs, gq, mask=mask)


def eligible(q: torch.Tensor, candidates: list[Any]) -> bool:
    """Whether the Triton op supports this call; otherwise the torch path runs."""
    candidates = unwrap(candidates)
    if not _HAS_TRITON or not candidates or len(candidates) > _MAX_C:
        return False
    first = candidates[0]
    if not first.is_cuda or first.ndim < 1 or first.shape[-1] < 1:
        return False
    if q.device != first.device or q.numel() != first.shape[-1] or q.dtype not in _FLOAT_DTYPES:
        return False
    return all(
        c.device == first.device and c.shape == first.shape and c.dtype in _FLOAT_DTYPES
        for c in candidates
    )


class _MixFn(torch.autograd.Function):
    """Autograd wrapper around the fused forward/backward pair."""

    @staticmethod
    def forward(ctx: Any, q: torch.Tensor, *args: Any) -> torch.Tensor:
        slots = cast(tuple[SharedCandidate | None, ...], args[-1])
        xs = args[:-1]
        first_flags = []
        for slot in slots:
            if slot is None:
                first_flags.append(False)
            else:
                first_flags.append(not slot.claimed)
                slot.claimed = True
        ctx.slots = slots
        ctx.first_flags = tuple(first_flags)
        first = xs[0]
        width = first.shape[-1]
        rows = first.numel() // width
        count = len(xs)
        xs = tuple(x.contiguous() for x in xs)
        qc = q.contiguous().reshape(-1)
        out = torch.empty(first.shape, dtype=first.dtype, device=first.device)
        stats = torch.empty((3, rows, count), dtype=torch.float32, device=first.device)
        padded = xs + (xs[0],) * (_MAX_C - count)
        one_pass = (not _TWO_PASS) and 64 <= width <= 2048
        ctx.one_pass = one_pass
        if one_pass:
            _mix_fwd_1p_kernel[(rows,)](
                *(x.reshape(-1) for x in padded),
                out.reshape(-1),
                qc,
                stats[0],
                stats[1],
                stats[2],
                width,
                1.0 / (width**0.5),
                1.0 / width,
                C=count,
                BD=1 << (width - 1).bit_length(),
                num_warps=4,
            )
        else:
            _mix_fwd_kernel[(rows,)](
                *(x.reshape(-1) for x in padded),
                out.reshape(-1),
                qc,
                stats[0],
                stats[1],
                stats[2],
                width,
                1.0 / (width**0.5),
                1.0 / width,
                C=count,
                BD=_BLOCK_D,
                num_warps=_WARPS,
            )
        ctx.save_for_backward(*xs, q, stats[0], stats[1], stats[2])
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        saved = ctx.saved_tensors
        count = len(saved) - 4
        xs = saved[:count]
        q = saved[count]
        alpha, norm, dot = saved[count + 1 :]
        slots = cast(tuple[SharedCandidate | None, ...], getattr(ctx, "slots", ()))
        first_flags = cast(tuple[bool, ...], getattr(ctx, "first_flags", ()))
        first = xs[0]
        width = first.shape[-1]
        rows = first.numel() // width
        g = grad_out.contiguous().reshape(-1)
        acc_mask = 0
        gxs_list: list[torch.Tensor] = []
        for index, (x, slot) in enumerate(zip(xs, slots, strict=False)):
            if slot is not None:
                if slot.acc is None:
                    slot.acc = torch.zeros_like(x)
                gxs_list.append(slot.acc)
                acc_mask |= 1 << index
            else:
                gxs_list.append(torch.empty_like(x))
        gxs = tuple(gxs_list)
        #: q is shared over tokens so its grad sums over the batch (deterministic,
        #: no atomics). The one-pass kernel reduces `R` rows per partial first;
        #: the two-pass fallback keeps one fp32 row per token.
        padded_x = xs + (xs[0],) * (_MAX_C - count)
        padded_gx = gxs + (gxs[0],) * (_MAX_C - count)
        if getattr(ctx, "one_pass", False):
            r = 8 if rows >= 8 and rows % 8 == 0 else 1
            gq_part = torch.empty((rows // r, width), dtype=torch.float32, device=first.device)
            _mix_bwd_1p_kernel[(rows // r,)](
                *(x.reshape(-1) for x in padded_x),
                g,
                q.contiguous().reshape(-1),
                alpha,
                norm,
                dot,
                *(gx.reshape(-1) for gx in padded_gx),
                gq_part.reshape(-1),
                width,
                1.0 / (width**0.5),
                1.0 / width,
                C=count,
                BD=1 << (width - 1).bit_length(),
                R=r,
                ACC=acc_mask,
                num_warps=4,
            )
            gq = gq_part.sum(dim=0).to(q.dtype)
            out_grads = tuple(
                gxs[index] if slots[index] is None or first_flags[index] else None
                for index in range(count)
            )
            return (gq, *out_grads, None)
        if acc_mask:
            raise RuntimeError("accumulated candidate gradients need the one-pass mix")
        gq_rows = torch.empty((rows, width), dtype=torch.float32, device=first.device)
        _mix_bwd_kernel[(rows,)](
            *(x.reshape(-1) for x in padded_x),
            g,
            q.contiguous().reshape(-1),
            alpha,
            norm,
            dot,
            *(gx.reshape(-1) for gx in padded_gx),
            gq_rows.reshape(-1),
            width,
            1.0 / (width**0.5),
            1.0 / width,
            C=count,
            BD=_BLOCK_D,
            num_warps=_WARPS,
        )
        gq = gq_rows.sum(dim=0).to(q.dtype)
        return (gq, *gxs, None)


def mix(q: torch.Tensor, candidates: list[Any]) -> torch.Tensor:
    """`sum_j alpha_j vhat_j`, `alpha = softmax(q^T vhat_j / sqrt(d))` on CUDA."""
    raw = unwrap(candidates)
    slots = tuple(c if isinstance(c, SharedCandidate) else None for c in candidates)
    return cast(torch.Tensor, _MixFn.apply(q, *raw, slots))


# ---------------------------------------------------------------------------
# Fused depth mix + RMSNorm (one launch forward, one launch backward)
# ---------------------------------------------------------------------------

_ADD_ON = os.getenv("DORMOUSE_ATNRES_ADD", "1").strip().lower() not in {
    "0",
    "off",
    "false",
    "no",
}
_NORM_ON = os.getenv("DORMOUSE_ATNRES_NORM", "1").strip().lower() not in {
    "0",
    "off",
    "false",
    "no",
}


if _HAS_TRITON:

    @triton.jit  # type: ignore[untyped-decorator]
    def _mix_norm_fwd_kernel(  # type: ignore[no-untyped-def]
        X0,
        X1,
        X2,
        X3,
        X4,
        OUT,
        Q,
        W,
        ALPHA,
        NORM,
        DOT,
        D: tl.constexpr,
        eps,
        scale,
        inv_d,
        C: tl.constexpr,
        BD: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        """One-pass depth mix, then gain RMSNorm of the bf16-rounded mix output."""
        row = tl.program_id(0)
        offs = tl.arange(0, BD)
        mask = offs < D
        m = row * D + offs
        q = tl.load(Q + offs, mask=mask, other=0.0).to(tl.float32)
        x0 = tl.load(X0 + m, mask=mask, other=0.0).to(tl.float32)
        s0 = tl.sum(x0 * x0)
        t0 = tl.sum(x0 * q)
        if C > 1:
            x1 = tl.load(X1 + m, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.sum(x1 * x1)
            t1 = tl.sum(x1 * q)
        if C > 2:
            x2 = tl.load(X2 + m, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.sum(x2 * x2)
            t2 = tl.sum(x2 * q)
        if C > 3:
            x3 = tl.load(X3 + m, mask=mask, other=0.0).to(tl.float32)
            s3 = tl.sum(x3 * x3)
            t3 = tl.sum(x3 * q)
        if C > 4:
            x4 = tl.load(X4 + m, mask=mask, other=0.0).to(tl.float32)
            s4 = tl.sum(x4 * x4)
            t4 = tl.sum(x4 * q)
        n0 = 1.0 / tl.sqrt(s0 * inv_d + 1e-6)
        sc0 = n0 * t0 * scale
        mx = sc0
        if C > 1:
            n1 = 1.0 / tl.sqrt(s1 * inv_d + 1e-6)
            sc1 = n1 * t1 * scale
            mx = tl.maximum(mx, sc1)
        if C > 2:
            n2 = 1.0 / tl.sqrt(s2 * inv_d + 1e-6)
            sc2 = n2 * t2 * scale
            mx = tl.maximum(mx, sc2)
        if C > 3:
            n3 = 1.0 / tl.sqrt(s3 * inv_d + 1e-6)
            sc3 = n3 * t3 * scale
            mx = tl.maximum(mx, sc3)
        if C > 4:
            n4 = 1.0 / tl.sqrt(s4 * inv_d + 1e-6)
            sc4 = n4 * t4 * scale
            mx = tl.maximum(mx, sc4)
        e0 = tl.exp(sc0 - mx)
        total = e0
        if C > 1:
            e1 = tl.exp(sc1 - mx)
            total += e1
        if C > 2:
            e2 = tl.exp(sc2 - mx)
            total += e2
        if C > 3:
            e3 = tl.exp(sc3 - mx)
            total += e3
        if C > 4:
            e4 = tl.exp(sc4 - mx)
            total += e4
        inv = 1.0 / total
        a0 = e0 * inv
        b0 = a0 * n0
        if C > 1:
            a1 = e1 * inv
            b1 = a1 * n1
        if C > 2:
            a2 = e2 * inv
            b2 = a2 * n2
        if C > 3:
            a3 = e3 * inv
            b3 = a3 * n3
        if C > 4:
            a4 = e4 * inv
            b4 = a4 * n4
        k = row * C
        tl.store(ALPHA + k, a0)
        tl.store(NORM + k, n0)
        tl.store(DOT + k, t0)
        if C > 1:
            tl.store(ALPHA + k + 1, a1)
            tl.store(NORM + k + 1, n1)
            tl.store(DOT + k + 1, t1)
        if C > 2:
            tl.store(ALPHA + k + 2, a2)
            tl.store(NORM + k + 2, n2)
            tl.store(DOT + k + 2, t2)
        if C > 3:
            tl.store(ALPHA + k + 3, a3)
            tl.store(NORM + k + 3, n3)
            tl.store(DOT + k + 3, t3)
        if C > 4:
            tl.store(ALPHA + k + 4, a4)
            tl.store(NORM + k + 4, n4)
            tl.store(DOT + k + 4, t4)
        acc = x0 * b0
        if C > 1:
            acc += x1 * b1
        if C > 2:
            acc += x2 * b2
        if C > 3:
            acc += x3 * b3
        if C > 4:
            acc += x4 * b4
        z = acc.to(tl.bfloat16).to(tl.float32) if OUT_BF16 else acc.to(tl.float32)
        var = tl.sum(z * z, 0) / D
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        normed = z * tl.rsqrt(var + eps) * w
        tl.store(OUT + m, normed.to(OUT.dtype.element_ty), mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _mix_norm_bwd_kernel(  # type: ignore[no-untyped-def]
        X0,
        X1,
        X2,
        X3,
        X4,
        DY,
        Q,
        W,
        ALPHA,
        NORM,
        DOT,
        GX0,
        GX1,
        GX2,
        GX3,
        GX4,
        GQP,
        DWP,
        D: tl.constexpr,
        eps,
        scale,
        inv_d,
        C: tl.constexpr,
        BD: tl.constexpr,
        R: tl.constexpr,
        ACC: tl.constexpr,
        BF16: tl.constexpr,
    ):
        """RMSNorm adjoint then mix adjoint, row by row; 2*R rows per program.

        The first and last R rows form the same two groups the two kernels used,
        so `GQP` keeps the old R-row partial layout and `DWP` the old 2R-row
        weight-partial layout: gradients stay bitwise equal to the unfused pair.
        """
        pid = tl.program_id(0)
        offs = tl.arange(0, BD)
        mask = offs < D
        qv = tl.load(Q + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        dw = tl.zeros((BD,), dtype=tl.float32)
        for half in range(2):
            gq = tl.zeros((BD,), dtype=tl.float32)
            for r in range(R):
                row = pid * (2 * R) + half * R + r
                base = row * D
                m = base + offs
                k = row * C
                a0 = tl.load(ALPHA + k)
                n0 = tl.load(NORM + k)
                d0 = tl.load(DOT + k)
                a1 = 0.0
                n1 = 0.0
                d1 = 0.0
                a2 = 0.0
                n2 = 0.0
                d2 = 0.0
                a3 = 0.0
                n3 = 0.0
                d3 = 0.0
                a4 = 0.0
                n4 = 0.0
                d4 = 0.0
                if C > 1:
                    a1 = tl.load(ALPHA + k + 1)
                    n1 = tl.load(NORM + k + 1)
                    d1 = tl.load(DOT + k + 1)
                if C > 2:
                    a2 = tl.load(ALPHA + k + 2)
                    n2 = tl.load(NORM + k + 2)
                    d2 = tl.load(DOT + k + 2)
                if C > 3:
                    a3 = tl.load(ALPHA + k + 3)
                    n3 = tl.load(NORM + k + 3)
                    d3 = tl.load(DOT + k + 3)
                if C > 4:
                    a4 = tl.load(ALPHA + k + 4)
                    n4 = tl.load(NORM + k + 4)
                    d4 = tl.load(DOT + k + 4)
                x0 = tl.load(X0 + m, mask=mask, other=0.0).to(tl.float32)
                if C > 1:
                    x1 = tl.load(X1 + m, mask=mask, other=0.0).to(tl.float32)
                if C > 2:
                    x2 = tl.load(X2 + m, mask=mask, other=0.0).to(tl.float32)
                if C > 3:
                    x3 = tl.load(X3 + m, mask=mask, other=0.0).to(tl.float32)
                if C > 4:
                    x4 = tl.load(X4 + m, mask=mask, other=0.0).to(tl.float32)
                b0 = a0 * n0
                acc_z = x0 * b0
                if C > 1:
                    b1 = a1 * n1
                    acc_z += x1 * b1
                if C > 2:
                    b2 = a2 * n2
                    acc_z += x2 * b2
                if C > 3:
                    b3 = a3 * n3
                    acc_z += x3 * b3
                if C > 4:
                    b4 = a4 * n4
                    acc_z += x4 * b4
                z = acc_z.to(tl.bfloat16).to(tl.float32) if BF16 else acc_z.to(tl.float32)
                dy = tl.load(DY + m, mask=mask, other=0.0).to(tl.float32)
                s = tl.rsqrt(tl.sum(z * z, 0) / D + eps)
                av = tl.sum(dy * z * w, 0)
                dz = dy * s * w - (s * s * s / D) * z * av
                g = dz.to(tl.bfloat16).to(tl.float32) if BF16 else dz
                dw += dy * z * s
                db0 = tl.sum(g * x0)
                if C > 1:
                    db1 = tl.sum(g * x1)
                if C > 2:
                    db2 = tl.sum(g * x2)
                if C > 3:
                    db3 = tl.sum(g * x3)
                if C > 4:
                    db4 = tl.sum(g * x4)
                da0 = db0 * n0
                sa = a0 * da0
                if C > 1:
                    da1 = db1 * n1
                    sa += a1 * da1
                if C > 2:
                    da2 = db2 * n2
                    sa += a2 * da2
                if C > 3:
                    da3 = db3 * n3
                    sa += a3 * da3
                if C > 4:
                    da4 = db4 * n4
                    sa += a4 * da4
                ds0 = scale * a0 * (da0 - sa)
                dd0 = ds0 * n0
                gm0 = -(a0 * db0 + ds0 * d0) * n0 * n0 * n0 * inv_d
                b0 = a0 * n0
                if C > 1:
                    ds1 = scale * a1 * (da1 - sa)
                    dd1 = ds1 * n1
                    gm1 = -(a1 * db1 + ds1 * d1) * n1 * n1 * n1 * inv_d
                    b1 = a1 * n1
                if C > 2:
                    ds2 = scale * a2 * (da2 - sa)
                    dd2 = ds2 * n2
                    gm2 = -(a2 * db2 + ds2 * d2) * n2 * n2 * n2 * inv_d
                    b2 = a2 * n2
                if C > 3:
                    ds3 = scale * a3 * (da3 - sa)
                    dd3 = ds3 * n3
                    gm3 = -(a3 * db3 + ds3 * d3) * n3 * n3 * n3 * inv_d
                    b3 = a3 * n3
                if C > 4:
                    ds4 = scale * a4 * (da4 - sa)
                    dd4 = ds4 * n4
                    gm4 = -(a4 * db4 + ds4 * d4) * n4 * n4 * n4 * inv_d
                    b4 = a4 * n4
                val0 = b0 * g + dd0 * qv + gm0 * x0
                if ACC & 1:
                    val0 = val0.to(tl.bfloat16).to(tl.float32) + tl.load(
                        GX0 + m, mask=mask, other=0.0
                    ).to(tl.float32)
                tl.store(GX0 + m, val0.to(GX0.dtype.element_ty), mask=mask)
                gq += dd0 * x0
                if C > 1:
                    val1 = b1 * g + dd1 * qv + gm1 * x1
                    if ACC & 2:
                        val1 = val1.to(tl.bfloat16).to(tl.float32) + tl.load(
                            GX1 + m, mask=mask, other=0.0
                        ).to(tl.float32)
                    tl.store(GX1 + m, val1.to(GX1.dtype.element_ty), mask=mask)
                    gq += dd1 * x1
                if C > 2:
                    val2 = b2 * g + dd2 * qv + gm2 * x2
                    if ACC & 4:
                        val2 = val2.to(tl.bfloat16).to(tl.float32) + tl.load(
                            GX2 + m, mask=mask, other=0.0
                        ).to(tl.float32)
                    tl.store(GX2 + m, val2.to(GX2.dtype.element_ty), mask=mask)
                    gq += dd2 * x2
                if C > 3:
                    val3 = b3 * g + dd3 * qv + gm3 * x3
                    if ACC & 8:
                        val3 = val3.to(tl.bfloat16).to(tl.float32) + tl.load(
                            GX3 + m, mask=mask, other=0.0
                        ).to(tl.float32)
                    tl.store(GX3 + m, val3.to(GX3.dtype.element_ty), mask=mask)
                    gq += dd3 * x3
                if C > 4:
                    val4 = b4 * g + dd4 * qv + gm4 * x4
                    if ACC & 16:
                        val4 = val4.to(tl.bfloat16).to(tl.float32) + tl.load(
                            GX4 + m, mask=mask, other=0.0
                        ).to(tl.float32)
                    tl.store(GX4 + m, val4.to(GX4.dtype.element_ty), mask=mask)
                    gq += dd4 * x4
            tl.store(GQP + (pid * 2 + half) * D + offs, gq, mask=mask)
        tl.store(DWP + pid * D + offs, dw, mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _add_cast_kernel(  # type: ignore[no-untyped-def]
        RUN,
        OUT,
        RES,
        n,
        BLOCK: tl.constexpr,
        RUN_BF16: tl.constexpr,
    ):
        """`run + out.to(run.dtype)` in one pass; fp32 opmath, one rounding."""
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = off < n
        r = tl.load(RUN + off, mask=mask, other=0.0)
        o = tl.load(OUT + off, mask=mask, other=0.0)
        if RUN_BF16:
            o_cast = o.to(tl.bfloat16).to(tl.float32)
            val = r.to(tl.float32) + o_cast
            tl.store(RES + off, val.to(tl.bfloat16), mask=mask)
        else:
            val = r.to(tl.float32) + o.to(tl.float32)
            tl.store(RES + off, val, mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _bwd_add_cast_kernel(  # type: ignore[no-untyped-def]
        G,
        ACC,
        GOUT,
        n,
        BLOCK: tl.constexpr,
        RUN_BF16: tl.constexpr,
        OUT_BF16: tl.constexpr,
        WRITE_ACC: tl.constexpr,
        WRITE_OUT: tl.constexpr,
    ):
        """Gradient of the fused add: write the bf16 accumulator and the cast grad."""
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = off < n
        g = tl.load(G + off, mask=mask, other=0.0).to(tl.float32)
        if WRITE_ACC:
            if RUN_BF16:
                tl.store(ACC + off, g.to(tl.bfloat16), mask=mask)
            else:
                tl.store(ACC + off, g, mask=mask)
        if WRITE_OUT:
            if OUT_BF16:
                tl.store(GOUT + off, g.to(tl.bfloat16), mask=mask)
            else:
                tl.store(GOUT + off, g, mask=mask)


def mix_norm_eligible(
    q: torch.Tensor, candidates: list[Any], weight: torch.Tensor, eps: float
) -> bool:
    """Whether the fused depth mix + gain RMSNorm Triton op applies."""
    if not _NORM_ON or not eligible(q, candidates):
        return False
    raw = unwrap(candidates)
    if not raw or len(raw) > _MAX_C:
        return False
    first = raw[0]
    width = first.shape[-1]
    if width < 64 or width > 2048:
        return False
    if first.dtype not in (torch.bfloat16, torch.float32):
        return False
    if weight.device != first.device or weight.ndim != 1 or weight.shape[0] != width:
        return False
    if weight.dtype not in (torch.bfloat16, torch.float32):
        return False
    rows = first.numel() // width
    return rows >= 16 and rows % 16 == 0


class _MixNormFn(torch.autograd.Function):
    """Autograd wrapper around the fused mix+norm forward/backward pair."""

    @staticmethod
    def forward(ctx: Any, q: torch.Tensor, *args: Any) -> torch.Tensor:
        xs = args[:-4]
        weight = cast(torch.Tensor, args[-4])
        eps = float(args[-3])
        counters = args[-2]
        slots = cast(tuple[SharedCandidate | None, ...], args[-1])
        first_flags: list[bool] = []
        for slot in slots:
            if slot is None:
                first_flags.append(False)
            else:
                first_flags.append(not slot.claimed)
                slot.claimed = True
        ctx.slots = slots
        ctx.first_flags = tuple(first_flags)
        ctx.eps = eps
        ctx.counters = counters
        first = xs[0]
        width = first.shape[-1]
        rows = first.numel() // width
        count = len(xs)
        xs = tuple(x.contiguous() for x in xs)
        qc = q.contiguous().reshape(-1)
        wc = weight.contiguous().reshape(-1)
        out = torch.empty(first.shape, dtype=first.dtype, device=first.device)
        stats = torch.empty((3, rows, count), dtype=torch.float32, device=first.device)
        padded = xs + (xs[0],) * (_MAX_C - count)
        _mix_norm_fwd_kernel[(rows,)](
            *(x.reshape(-1) for x in padded),
            out.reshape(-1),
            qc,
            wc,
            stats[0],
            stats[1],
            stats[2],
            width,
            eps,
            1.0 / (width**0.5),
            1.0 / width,
            C=count,
            BD=1 << (width - 1).bit_length(),
            OUT_BF16=first.dtype == torch.bfloat16,
            num_warps=4,
        )
        if counters is not None:
            counters.count("fused_norm_fwd", rows)
        ctx.save_for_backward(*xs, q, weight, stats[0], stats[1], stats[2])
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        saved = ctx.saved_tensors
        count = len(saved) - 5
        xs = saved[:count]
        q = saved[count]
        weight = saved[count + 1]
        alpha, norm, dot = saved[count + 2 :]
        slots = cast(tuple[SharedCandidate | None, ...], ctx.slots)
        first_flags = cast(tuple[bool, ...], ctx.first_flags)
        first = xs[0]
        width = first.shape[-1]
        rows = first.numel() // width
        g = grad_out.contiguous()
        acc_mask = 0
        gxs_list: list[torch.Tensor] = []
        for index, (x, slot) in enumerate(zip(xs, slots, strict=False)):
            if slot is not None:
                if slot.acc is None:
                    slot.acc = torch.zeros_like(x)
                gxs_list.append(slot.acc)
                acc_mask |= 1 << index
            else:
                gxs_list.append(torch.empty_like(x))
        padded_x = xs + (xs[0],) * (_MAX_C - count)
        padded_gx = tuple(gxs_list) + (gxs_list[0],) * (_MAX_C - count)
        gq_part = torch.empty((rows // 8, width), dtype=torch.float32, device=first.device)
        dw_part = torch.empty((rows // 16, width), dtype=torch.float32, device=first.device)
        _mix_norm_bwd_kernel[(rows // 16,)](
            *(x.reshape(-1) for x in padded_x),
            g.reshape(-1),
            q.contiguous().reshape(-1),
            weight.contiguous().reshape(-1),
            alpha,
            norm,
            dot,
            *(gx.reshape(-1) for gx in padded_gx),
            gq_part.reshape(-1),
            dw_part.reshape(-1),
            width,
            ctx.eps,
            1.0 / (width**0.5),
            1.0 / width,
            C=count,
            BD=1 << (width - 1).bit_length(),
            R=8,
            ACC=acc_mask,
            BF16=first.dtype == torch.bfloat16,
            num_warps=4,
        )
        gq = gq_part.sum(dim=0).to(q.dtype)
        dweight = dw_part.sum(dim=0).to(weight.dtype)
        out_grads = tuple(
            gxs_list[index] if slots[index] is None or first_flags[index] else None
            for index in range(count)
        )
        if ctx.counters is not None:
            ctx.counters.count("fused_norm_bwd", rows)
        return (gq, *out_grads, dweight, None, None, None)


def mix_norm(
    q: torch.Tensor,
    candidates: list[Any],
    weight: torch.Tensor,
    eps: float = 1e-6,
    counters: Any | None = None,
) -> torch.Tensor:
    """Fused `rmsnorm(mix(q, candidates), weight, eps)` on CUDA."""
    raw = unwrap(candidates)
    slots = tuple(c if isinstance(c, SharedCandidate) else None for c in candidates)
    return cast(torch.Tensor, _MixNormFn.apply(q, *raw, weight, float(eps), counters, slots))


class _ResidualAddFn(torch.autograd.Function):
    """Fused `running + out.to(running.dtype)` with shared running accumulation."""

    @staticmethod
    def forward(ctx: Any, running: torch.Tensor, out: torch.Tensor, slot: Any) -> torch.Tensor:
        same_dtype = running.dtype == out.dtype
        ctx.have_acc = slot is not None and bool(slot.claimed)
        ctx.same_dtype = same_dtype
        ctx.slot = slot
        ctx.run_dtype = running.dtype
        ctx.out_dtype = out.dtype
        if same_dtype:
            result = running + out
        else:
            n = running.numel()
            result = torch.empty_like(running)
            _add_cast_kernel[(triton.cdiv(n, 2048),)](
                running.reshape(-1),
                out.reshape(-1),
                result.reshape(-1),
                n,
                BLOCK=2048,
                RUN_BF16=running.dtype == torch.bfloat16,
                num_warps=4,
            )
            if ctx.have_acc:
                if slot.acc is None:
                    slot.acc = torch.empty_like(running)
                ctx.save_for_backward(slot.acc)
        return result

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        g = grad_out.contiguous()
        run_dtype = ctx.run_dtype
        out_dtype = ctx.out_dtype
        run_requires = ctx.needs_input_grad[0]
        out_requires = ctx.needs_input_grad[1]
        if ctx.have_acc and ctx.same_dtype:
            slot = ctx.slot
            if g.is_contiguous():
                slot.acc = g
            else:
                if slot.acc is None:
                    slot.acc = torch.empty_like(slot.tensor)
                slot.acc.copy_(g)
            return (None, g if out_requires else None, None)
        if ctx.have_acc:
            (acc,) = ctx.saved_tensors
            n = g.numel()
            gout_f = torch.empty(g.shape, dtype=out_dtype, device=g.device) if out_requires else g
            _bwd_add_cast_kernel[(triton.cdiv(n, 2048),)](
                g.reshape(-1),
                acc.reshape(-1),
                gout_f.reshape(-1),
                n,
                BLOCK=2048,
                RUN_BF16=run_dtype == torch.bfloat16,
                OUT_BF16=out_dtype != torch.float32,
                WRITE_ACC=True,
                WRITE_OUT=bool(out_requires),
                num_warps=4,
            )
            return (None, gout_f if out_requires else None, None)
        g_run = g.to(run_dtype) if g.dtype != run_dtype else g
        gout2: torch.Tensor | None
        if out_requires and out_dtype != run_dtype:
            gout2 = g.to(out_dtype)
        else:
            gout2 = g if out_requires else None
        return (g_run if run_requires else None, gout2, None)


def residual_add(running: Any, out: torch.Tensor) -> torch.Tensor:
    """`running + out.to(running.dtype)`, fusing the cast and the add when CUDA."""
    slot = running if isinstance(running, SharedCandidate) else None
    run = running.tensor if slot is not None else running
    if (
        _ADD_ON
        and _HAS_TRITON
        and run.is_cuda
        and out.is_cuda
        and run.shape == out.shape
        and run.is_contiguous()
        and out.is_contiguous()
        and run.dtype in (torch.bfloat16, torch.float32)
        and out.dtype in (torch.bfloat16, torch.float32)
        and (slot is not None or run.dtype != out.dtype)
    ):
        return cast(torch.Tensor, _ResidualAddFn.apply(run, out, slot))
    if slot is not None and slot.claimed and slot.acc is None:
        slot.acc = torch.zeros_like(run)
    return cast(torch.Tensor, run + out.to(run.dtype))
