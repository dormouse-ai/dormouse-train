"""Mixture of full SwiGLU experts, top-k routed, plus one always-on shared expert.

    y = shared(x) + Σ_{i ∈ top-k} w_i · expert_i(x)

The router is the one learned softmax here and addresses 16 experts, not the 10^7-row
memory table (that address is computed, see the sandbox memory FFN). Top-k weights are
the softmax over the selected logits, renormalised to one. An auxiliary-loss-free
balancing bias moves by a fixed step toward a uniform load; it is a buffer, not a
parameter, and is absent from the state dict.

With `sg_top1=True` (SG-Top1/Top2) the gate is the raw bias-free `sigmoid(s_j)` of
each chosen logit, never renormalised; `top_k=1` picks the best biased logit and
`top_k=2` picks the two best. The router reads a token-axis-centred, LayerNorm-ed
input so the shared hidden direction cannot collapse top-k selection. The selection
bias only picks the experts and is set by Quantile Balancing (Kimi K3 eq. 14):
`b_j <- -quantile_{1-k/E}(s_{:,j} - alpha)` centred to zero mean, where `alpha` is
the (k+1)-th largest biased score per token (the boundary just outside top-k); it
is applied at the next forward from the previous batch's margins and frozen in
eval. With `aux_alpha > 0` it also publishes a Switch-style load-balance auxiliary
`alpha * E * sum_i f_i P_i` (`last_aux`), where `f_i` is the chosen-assignment
fraction (counts / (tokens * top_k)) and `P_i` the mean raw
With `latent > 0` the routed path is K3's Stable LatentMoE (arXiv:2607.24653 eq. 11):
    z = W_down x,  u = sum_{i in top-k} p_i E_i(z),  y = shared(x) + W_up RMSNorm(u)
The shared expert stays full-width; the routed experts run in the compact latent
width, and the router still reads `x` (d_model). The routed aggregation is
normalised by an RMSNorm before the up-projection. The same SG-Top1/QB controller
selects the expert and supplies the raw sigmoid gate. `latent=0` is the default
path, unchanged.
"""

# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"

from __future__ import annotations

import math
import os
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn.functional as F
from dormouse_core.counters import Counters
from torch import nn

from .name_seed import paired_normal_, seeded_init

__all__ = ["MoEFFN"]

if True:  # Triton is a hard dependency (CUDA kernels only; CPU path stays torch)
    import triton
    import triton.language as tl

    @triton.jit
    def _prefix_ln_fwd_kernel(
        X,
        CUM,
        MU,
        Y,
        MEAN,
        RSTD,
        S,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        """Causal prefix-centered LayerNorm (no affine): one program per token."""
        pid = tl.program_id(0)
        row = pid // S
        t = pid - row * S
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
        if t == 0:
            pref = tl.load(MU + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            pref = tl.load(CUM + (pid - 1) * D + offs, mask=mask, other=0.0)
            pref = pref / t
        c = x - pref
        mean = tl.sum(c, axis=0) / D
        d = c - mean
        var = tl.sum(d * d, axis=0) / D
        rstd = 1.0 / tl.sqrt(var + EPS)
        tl.store(Y + pid * D + offs, d * rstd, mask=mask)
        tl.store(MEAN + pid, mean)
        tl.store(RSTD + pid, rstd)

    @triton.jit
    def _prefix_ln_bwd_kernel(
        X,
        CUM,
        MU,
        DY,
        MEAN,
        RSTD,
        DX,
        S,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ) -> None:
        """Backward of causal prefix-centered LayerNorm."""
        pid = tl.program_id(0)
        row = pid // S
        t = pid - row * S
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
        if t == 0:
            pref = tl.load(MU + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            pref = tl.load(CUM + (pid - 1) * D + offs, mask=mask, other=0.0)
            pref = pref / t
        c = x - pref
        mean = tl.load(MEAN + pid)
        rstd = tl.load(RSTD + pid)
        xhat = (c - mean) * rstd
        dy = tl.load(DY + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.sum(dy, axis=0) / D
        m2 = tl.sum(dy * xhat, axis=0) / D
        dx = (dy - m1 - xhat * m2) * rstd
        if OUT_BF16:
            tl.store(DX + pid * D + offs, dx.to(tl.bfloat16), mask=mask)
        else:
            tl.store(DX + pid * D + offs, dx, mask=mask)

    @triton.jit
    def _prefix_center_kernel(
        X,
        MU,
        OUT,
        ROWSUM,
        S,
        D,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        OUT_BF16: tl.constexpr,
        HAS_SUM: tl.constexpr,
    ) -> None:
        """Causal prefix-mean centering: OUT[b,t,d] = X[b,t,d] - mean(X[b,<t,d])."""
        b = tl.program_id(0)
        db = tl.program_id(1)
        d_offs = db * BLOCK_D + tl.arange(0, BLOCK_D)
        dmask = d_offs < D
        x_base = b * S * D
        x0 = tl.load(X + x_base + d_offs, mask=dmask, other=0.0).to(tl.float32)
        mu = tl.load(MU + d_offs, mask=dmask, other=0.0).to(tl.float32)
        c0 = x0 - mu
        if OUT_BF16:
            tl.store(OUT + x_base + d_offs, c0.to(tl.bfloat16), mask=dmask)
        else:
            tl.store(OUT + x_base + d_offs, c0, mask=dmask)
        carry = x0
        for t0 in range(1, S, BLOCK_T):
            toffs = t0 + tl.arange(0, BLOCK_T)
            tmask = toffs < S
            mask = tmask[:, None] & dmask[None, :]
            offs = x_base + toffs[:, None] * D + d_offs[None, :]
            x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
            inc = tl.cumsum(x, axis=0)
            pref = (carry[None, :] + inc - x) / toffs[:, None].to(tl.float32)
            c = x - pref
            if OUT_BF16:
                tl.store(OUT + offs, c.to(tl.bfloat16), mask=mask)
            else:
                tl.store(OUT + offs, c, mask=mask)
            carry += tl.sum(x, axis=0)
        if HAS_SUM:
            tl.store(ROWSUM + b * D + d_offs, carry, mask=dmask)

    @triton.jit
    def _prefix_ln_stats_kernel(
        C,
        Y,
        RSTD,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ) -> None:
        """LayerNorm over pre-centred rows; keeps the old masked-lane variance."""
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        c = tl.load(C + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(c, axis=0) / D
        d = c - mean
        var = tl.sum(d * d, axis=0) / D
        rstd = 1.0 / tl.sqrt(var + EPS)
        if OUT_BF16:
            tl.store(Y + pid * D + offs, (d * rstd).to(tl.bfloat16), mask=mask)
        else:
            tl.store(Y + pid * D + offs, d * rstd, mask=mask)
        tl.store(RSTD + pid, rstd)

    @triton.jit
    def _prefix_ln_bwd2_kernel(
        XHAT,
        DY,
        RSTD,
        DX,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ) -> None:
        """Backward of the pre-centred LayerNorm from its saved normalised output."""
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        xhat = tl.load(XHAT + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + pid)
        dy = tl.load(DY + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.sum(dy, axis=0) / D
        m2 = tl.sum(dy * xhat, axis=0) / D
        dx = (dy - m1 - xhat * m2) * rstd
        if OUT_BF16:
            tl.store(DX + pid * D + offs, dx.to(tl.bfloat16), mask=mask)
        else:
            tl.store(DX + pid * D + offs, dx, mask=mask)

    @triton.jit
    def _router_fwd_kernel(
        X,
        W,
        OUT,
        M,
        K,
        N,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_X: tl.constexpr,
    ) -> None:
        """Router logits OUT[m,n] = sum_k bf16(X[m,k]) * W[n,k] in fp32."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        m = pid_m * BM + tl.arange(0, BM)
        n = pid_n * BN + tl.arange(0, BN)
        mmask = m < M
        nmask = n < N
        acc = tl.zeros((BM, BN), tl.float32)
        for k0 in range(0, K, BK):
            k = k0 + tl.arange(0, BK)
            kmask = k < K
            xf = tl.load(
                X + m[:, None] * K + k[None, :],
                mask=mmask[:, None] & kmask[None, :],
                other=0.0,
            )
            xh = xf.to(tl.bfloat16)
            w = tl.load(
                W + n[:, None] * K + k[None, :],
                mask=nmask[:, None] & kmask[None, :],
                other=0.0,
            )
            wt = tl.trans(w)
            acc = tl.dot(xh, wt, acc)
            if SPLIT_X:
                xl = (xf - xh.to(tl.float32)).to(tl.bfloat16)
                acc = tl.dot(xl, wt, acc)
        tl.store(
            OUT + m[:, None] * N + n[None, :],
            acc,
            mask=mmask[:, None] & nmask[None, :],
        )

    @triton.jit
    def _router_gemv_kernel(
        X,
        W,
        OUT,
        M,
        K,
        N,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_X: tl.constexpr,
    ) -> None:
        """Small-M router GEMV: one program per expert, weights read once."""
        n = tl.program_id(0)
        m = tl.arange(0, BLOCK_M)
        mmask = m < M
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            kmask = k < K
            w = tl.load(W + n * K + k, mask=kmask, other=0.0).to(tl.float32)
            x = tl.load(
                X + m[:, None] * K + k[None, :],
                mask=mmask[:, None] & kmask[None, :],
                other=0.0,
            )
            xh = x.to(tl.bfloat16)
            acc += tl.sum(xh.to(tl.float32) * w[None, :], axis=1)
            if SPLIT_X:
                xl = (x.to(tl.float32) - xh.to(tl.float32)).to(tl.bfloat16)
                acc += tl.sum(xl.to(tl.float32) * w[None, :], axis=1)
        tl.store(OUT + m * N + n, acc, mask=mmask)

    @triton.jit
    def _router_decode_norm_kernel(
        X,
        MU,
        TOTAL,
        COUNT,
        OUT,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
        BF16_CAST: tl.constexpr,
        EPS: tl.constexpr,
    ) -> None:
        """One-token router prefix centre + layernorm + prefix-state update."""
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        x = tl.load(X + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        mu = tl.load(MU + offs, mask=mask, other=0.0).to(tl.float32)
        total = tl.load(TOTAL + row * D + offs, mask=mask, other=0.0)
        cnt = tl.load(COUNT + row)
        prefix = tl.where(cnt > 0.0, total / tl.maximum(cnt, 1.0), mu)
        c = x - prefix
        if BF16_CAST:
            c = c.to(tl.bfloat16).to(tl.float32)
        mean = tl.sum(tl.where(mask, c, 0.0), axis=0) / D
        d = tl.where(mask, c - mean, 0.0)
        var = tl.sum(d * d, axis=0) / D
        rstd = 1.0 / tl.sqrt(var + EPS)
        y = (c - mean) * rstd
        tl.store(OUT + row * D + offs, y, mask=mask)
        tl.store(TOTAL + row * D + offs, total + x, mask=mask)
        tl.store(COUNT + row, cnt + 1.0)

    @triton.jit
    def _router_bwd_x_kernel(
        G,
        W,
        DX,
        M,
        K,
        N,
        BM: tl.constexpr,
        BK: tl.constexpr,
        BN: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ) -> None:
        """Router input grad DX[m,k] = sum_n bf16(G[m,n]) * W[n,k] in fp32."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        m = pid_m * BM + tl.arange(0, BM)
        k = pid_k * BK + tl.arange(0, BK)
        mmask = m < M
        kmask = k < K
        acc = tl.zeros((BM, BK), tl.float32)
        for n0 in range(0, N, BN):
            n = n0 + tl.arange(0, BN)
            nmask = n < N
            gf = tl.load(
                G + m[:, None] * N + n[None, :],
                mask=mmask[:, None] & nmask[None, :],
                other=0.0,
            )
            gh = gf.to(tl.bfloat16)
            gl = (gf - gh.to(tl.float32)).to(tl.bfloat16)
            w = tl.load(
                W + n[:, None] * K + k[None, :],
                mask=nmask[:, None] & kmask[None, :],
                other=0.0,
            )
            acc = tl.dot(gh, w, acc)
            acc = tl.dot(gl, w, acc)
        if OUT_BF16:
            tl.store(
                DX + m[:, None] * K + k[None, :],
                acc.to(tl.bfloat16),
                mask=mmask[:, None] & kmask[None, :],
            )
        else:
            tl.store(
                DX + m[:, None] * K + k[None, :],
                acc,
                mask=mmask[:, None] & kmask[None, :],
            )

    @triton.jit
    def _router_bwd_w_kernel(
        G,
        X,
        PART,
        M,
        K,
        N,
        S,
        BN: tl.constexpr,
        BK: tl.constexpr,
        BM: tl.constexpr,
        SPLIT_X: tl.constexpr,
    ) -> None:
        """Partial router weight grad per M split: PART[s,n,k] in fp32."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        split = tl.program_id(2)
        chunk = (M + S - 1) // S
        m_lo = split * chunk
        m_hi = tl.minimum(m_lo + chunk, M)
        n = pid_n * BN + tl.arange(0, BN)
        k = pid_k * BK + tl.arange(0, BK)
        nmask = n < N
        kmask = k < K
        acc = tl.zeros((BN, BK), tl.float32)
        for m0 in range(m_lo, m_hi, BM):
            m = m0 + tl.arange(0, BM)
            mmask = m < M
            gf = tl.load(
                G + m[:, None] * N + n[None, :],
                mask=mmask[:, None] & nmask[None, :],
                other=0.0,
            )
            gh = gf.to(tl.bfloat16)
            gl = (gf - gh.to(tl.float32)).to(tl.bfloat16)
            xf = tl.load(
                X + m[:, None] * K + k[None, :],
                mask=mmask[:, None] & kmask[None, :],
                other=0.0,
            )
            xh = xf.to(tl.bfloat16)
            gt = tl.trans(gh)
            acc = tl.dot(gt, xh, acc)
            if SPLIT_X:
                xl = (xf - xh.to(tl.float32)).to(tl.bfloat16)
                acc = tl.dot(gt, xl, acc)
            acc = tl.dot(tl.trans(gl), xh, acc)
        tl.store(
            PART + split * N * K + n[:, None] * K + k[None, :],
            acc,
            mask=nmask[:, None] & kmask[None, :],
        )

    @triton.jit
    def _router_bwd_w_reduce_kernel(
        PART,
        DW,
        N,
        K,
        S,
        BLOCK: tl.constexpr,
    ) -> None:
        """Sum the S fp32 partial router grads and store bf16 DW."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N * K
        acc = tl.zeros((BLOCK,), tl.float32)
        for s in range(0, S):
            acc += tl.load(PART + s * N * K + offs, mask=mask, other=0.0)
        tl.store(DW + offs, acc.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _router_pick_margins_kernel(
        LOGITS,
        BIAS,
        CHOSEN,
        MARGINS,
        E,
        TEMP: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ) -> None:
        """Top-1 router choice and per-token margin row in one pass.

        Matches `scaled = logits [/ temp]`, `argmax(scaled + bias)` with the first
        index on ties and `cutoff = second largest(scaled + bias)`; writes
        `chosen` [M,1] int64 and `margins[m,e] = scaled[m,e] - cutoff[m]`.
        """
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_E)
        mask = offs < E
        raw = tl.load(LOGITS + row * E + offs, mask=mask, other=0.0).to(tl.float32)
        scaled = raw if TEMP == 1.0 else raw / TEMP
        bias = tl.load(BIAS + offs, mask=mask, other=0.0).to(tl.float32)
        biased = tl.where(mask, scaled + bias, -3.4028234663852886e38)
        top = tl.max(biased, axis=0)
        idx = tl.min(tl.where(mask & (biased == top), offs, BLOCK_E))
        second = tl.max(tl.where(mask & (offs != idx), biased, -3.4028234663852886e38))
        tl.store(CHOSEN + row, idx.to(tl.int64))
        tl.store(MARGINS + row * E + offs, scaled - second, mask=mask)

    @triton.jit
    def _select_order_key(
        ROWS,
        base,
        N,
        rank,
        BLOCK: tl.constexpr,
    ):
        """Radix-select one order statistic of a contiguous fp32 row (sortable keys)."""
        prefix = tl.cast(0, tl.uint32)
        sign_bit = tl.cast(0x80000000, tl.uint32)
        r = rank
        bins = tl.arange(0, 256)
        for si in tl.static_range(0, 4):
            shift = 24 - 8 * si
            hist = tl.zeros((256,), dtype=tl.int32)
            for b0 in range(0, N, BLOCK):
                idx = b0 + tl.arange(0, BLOCK)
                mask = idx < N
                f = tl.load(ROWS + base + idx, mask=mask, other=0.0).to(tl.float32)
                bits = f.to(tl.uint32, bitcast=True)
                key = tl.where((bits >> 31) != 0, ~bits, bits ^ sign_bit)
                if shift < 24:  # noqa: SIM108
                    hi = (key >> (shift + 8)) == (prefix >> (shift + 8))
                else:
                    hi = mask
                byte = ((key >> shift) & 0xFF).to(tl.int32)
                hist += tl.histogram(byte, 256, mask=mask & hi)
            cum = tl.cumsum(hist, axis=0)
            bucket = tl.min(tl.where(cum > r, bins, 256))
            before = tl.sum(tl.where(bins < bucket, hist, 0), axis=0)
            r -= before
            prefix = prefix | (bucket.to(tl.uint32) << shift)
        return prefix

    @triton.jit
    def _column_kth_pair_kernel(
        ROWS,
        OUT,
        N,
        K_LO,
        K_HI,
        FRAC,
        BLOCK: tl.constexpr,
    ) -> None:
        """Interpolated column quantile: both bracketing order statistics in one program."""
        col = tl.program_id(0)
        sign_bit = tl.cast(0x80000000, tl.uint32)
        base = col * N
        k_lo = _select_order_key(ROWS, base, N, K_LO, BLOCK)
        k_hi = _select_order_key(ROWS, base, N, K_HI, BLOCK)
        lo_bits = tl.where((k_lo & sign_bit) != 0, k_lo ^ sign_bit, ~k_lo)
        hi_bits = tl.where((k_hi & sign_bit) != 0, k_hi ^ sign_bit, ~k_hi)
        v_lo = lo_bits.to(tl.float32, bitcast=True)
        v_hi = hi_bits.to(tl.float32, bitcast=True)
        tl.store(OUT + col, v_lo + (v_hi - v_lo) * FRAC)

    @triton.jit
    def _transpose_copy3d_kernel(
        X,
        Y,
        M: tl.constexpr,
        N: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ) -> None:
        """Y[row,m,n] = X[row,n,m] for a transposed-contiguous X."""
        row = tl.program_id(0)
        mo = tl.program_id(1) * BM + tl.arange(0, BM)
        no = tl.program_id(2) * BN + tl.arange(0, BN)
        mmask = mo < M
        nmask = no < N
        x = tl.load(
            X + row * M * N + no[:, None] * M + mo[None, :],
            mask=nmask[:, None] & mmask[None, :],
            other=0.0,
        )
        tl.store(
            Y + row * M * N + mo[:, None] * N + no[None, :],
            tl.trans(x),
            mask=mmask[:, None] & nmask[None, :],
        )

    @triton.jit
    def _ternary_part_kernel(
        SHADOW,
        PART,
        N,
        NSEG,
        SEG: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        """Partial |x| sums per (expert, segment) for the stacked absmean threshold."""
        e = tl.program_id(0)
        s = tl.program_id(1)
        base = e * N
        start = s * SEG
        acc = 0.0
        for k in tl.static_range(0, SEG, BLOCK):
            idx = start + k + tl.arange(0, BLOCK)
            mask = idx < N
            x = tl.load(SHADOW + base + idx, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(tl.abs(x))
        tl.store(PART + e * NSEG + s, acc)

    @triton.jit
    def _ternary_thresh_kernel(
        PART,
        THRESH,
        N,
        NSEG,
        EPS,
    ) -> None:
        """Sum the fixed-order partials, round to bf16, clamp like `_build_ternary_code`."""
        e = tl.program_id(0)
        acc = 0.0
        for s in range(0, NSEG):
            acc += tl.load(PART + e * NSEG + s)
        mean = acc / N
        t = mean.to(tl.bfloat16).to(tl.float32)
        t = tl.where(t < EPS, EPS, t)
        tl.store(THRESH + e, t.to(tl.bfloat16))

    @triton.jit
    def _ternary_quant_kernel(
        SHADOW,
        THRESH,
        CODE,
        WEIGHT,
        SCALE,
        N,
        BLOCK: tl.constexpr,
        STORE_WEIGHT: tl.constexpr = True,
    ) -> None:
        """One read of the shadow: int8 ternary code and `scale*code` bf16 weight."""
        e = tl.program_id(0)
        pid = tl.program_id(1)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        base = e * N
        t = tl.load(THRESH + e).to(tl.float32)
        x = tl.load(SHADOW + base + offs, mask=mask, other=0.0).to(tl.float32)
        q = (x / t).to(tl.bfloat16).to(tl.float32)
        c = tl.where(q > 0.5, 1.0, tl.where(q < -0.5, -1.0, 0.0))
        tl.store(CODE + base + offs, c.to(tl.int8), mask=mask)
        if STORE_WEIGHT:
            s = tl.load(SCALE + e).to(tl.bfloat16).to(tl.float32)
            tl.store(WEIGHT + base + offs, (s * c).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _ternary_dequant_kernel(
        CODE,
        SCALE,
        WEIGHT,
        N,
        BLOCK: tl.constexpr,
    ) -> None:
        """Transient bf16 dequant of one stacked ternary projection: `scale*code`."""
        e = tl.program_id(0)
        pid = tl.program_id(1)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        base = e * N
        s = tl.load(SCALE + e).to(tl.bfloat16).to(tl.float32)
        c = tl.load(CODE + base + offs, mask=mask, other=0).to(tl.float32)
        tl.store(WEIGHT + base + offs, (s * c).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _grouped_fwd_kernel(
        X,
        W,
        OFF,
        TOFF,
        Y,
        N: tl.constexpr,
        K: tl.constexpr,
        E: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ) -> None:
        """Rows sorted by expert: Y[r] = X[r] @ W[e(r)].T, fixed grid tiles."""
        tile_id = tl.program_id(0)
        n_pid = tl.program_id(1)
        total_tiles = tl.load(TOFF + E)
        if tile_id < total_tiles:
            e = 0
            for i in tl.static_range(E):
                if tl.load(TOFF + i + 1) <= tile_id:
                    e = i + 1
            row_start = tl.load(OFF + e) + (tile_id - tl.load(TOFF + e)) * BM
            row_end = tl.load(OFF + e + 1)
            rows = row_start + tl.arange(0, BM)
            rmask = rows < row_end
            offs_n = n_pid * BN + tl.arange(0, BN)
            nmask = offs_n < N
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, K, BK):
                offs_k = k0 + tl.arange(0, BK)
                kmask = offs_k < K
                a = tl.load(
                    X + rows[:, None] * K + offs_k[None, :],
                    mask=rmask[:, None] & kmask[None, :],
                    other=0.0,
                )
                b = tl.load(
                    W + e * N * K + offs_n[:, None] * K + offs_k[None, :],
                    mask=nmask[:, None] & kmask[None, :],
                    other=0.0,
                )
                acc += tl.dot(a, tl.trans(b))
            tl.store(
                Y + rows[:, None] * N + offs_n[None, :],
                acc.to(tl.bfloat16),
                mask=rmask[:, None] & nmask[None, :],
            )

    @triton.jit
    def _grouped_dx_kernel(
        DY,
        W,
        OFF,
        TOFF,
        DX,
        N: tl.constexpr,
        K: tl.constexpr,
        E: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ) -> None:
        """dx[r] = dY[r] @ W[e(r)], rows sorted by expert, fixed grid tiles."""
        tile_id = tl.program_id(0)
        k_pid = tl.program_id(1)
        total_tiles = tl.load(TOFF + E)
        if tile_id < total_tiles:
            e = 0
            for i in tl.static_range(E):
                if tl.load(TOFF + i + 1) <= tile_id:
                    e = i + 1
            row_start = tl.load(OFF + e) + (tile_id - tl.load(TOFF + e)) * BM
            row_end = tl.load(OFF + e + 1)
            rows = row_start + tl.arange(0, BM)
            rmask = rows < row_end
            offs_k = k_pid * BK + tl.arange(0, BK)
            kmask = offs_k < K
            acc = tl.zeros((BM, BK), dtype=tl.float32)
            for n0 in range(0, N, BN):
                offs_n = n0 + tl.arange(0, BN)
                nmask = offs_n < N
                dy = tl.load(
                    DY + rows[:, None] * N + offs_n[None, :],
                    mask=rmask[:, None] & nmask[None, :],
                    other=0.0,
                )
                w = tl.load(
                    W + e * N * K + offs_n[:, None] * K + offs_k[None, :],
                    mask=nmask[:, None] & kmask[None, :],
                    other=0.0,
                )
                acc += tl.dot(dy, w)
            tl.store(
                DX + rows[:, None] * K + offs_k[None, :],
                acc.to(tl.bfloat16),
                mask=rmask[:, None] & kmask[None, :],
            )

    @triton.jit
    def _grouped_dw_kernel(
        X,
        DY,
        OFF,
        DW,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ) -> None:
        """dW[e] = dY[segment e].T @ X[segment e], one program per output tile."""
        e = tl.program_id(0)
        n_pid = tl.program_id(1)
        k_pid = tl.program_id(2)
        start = tl.load(OFF + e)
        end = tl.load(OFF + e + 1)
        offs_n = n_pid * BN + tl.arange(0, BN)
        nmask = offs_n < N
        offs_k = k_pid * BK + tl.arange(0, BK)
        kmask = offs_k < K
        acc = tl.zeros((BN, BK), dtype=tl.float32)
        m = 0
        count = end - start
        while m < count:
            rows = start + m + tl.arange(0, BM)
            rmask = rows < end
            dy = tl.load(
                DY + rows[:, None] * N + offs_n[None, :],
                mask=rmask[:, None] & nmask[None, :],
                other=0.0,
            )
            x = tl.load(
                X + rows[:, None] * K + offs_k[None, :],
                mask=rmask[:, None] & kmask[None, :],
                other=0.0,
            )
            acc += tl.dot(tl.trans(dy), x)
            m += BM
        tl.store(
            DW + e * N * K + offs_n[:, None] * K + offs_k[None, :],
            acc.to(tl.bfloat16),
            mask=nmask[:, None] & kmask[None, :],
        )

    @triton.jit
    def _grouped_fwd_ternary_kernel(
        X,
        SHADOW,
        THRESH,
        SCALE,
        OFF,
        TOFF,
        Y,
        N: tl.constexpr,
        K: tl.constexpr,
        E: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ) -> None:
        """Rows sorted by expert: Y[r] = X[r] @ (scale*ternary(shadow))[e(r)].T.

        Reads the bf16 shadow directly and ternarises each tile in registers, so the
        step never materialises an int8 code or a bf16 dequantised expert buffer.
        """
        tile_id = tl.program_id(0)
        n_pid = tl.program_id(1)
        total_tiles = tl.load(TOFF + E)
        if tile_id < total_tiles:
            e = 0
            for i in tl.static_range(E):
                if tl.load(TOFF + i + 1) <= tile_id:
                    e = i + 1
            row_start = tl.load(OFF + e) + (tile_id - tl.load(TOFF + e)) * BM
            row_end = tl.load(OFF + e + 1)
            rows = row_start + tl.arange(0, BM)
            rmask = rows < row_end
            offs_n = n_pid * BN + tl.arange(0, BN)
            nmask = offs_n < N
            t = tl.load(THRESH + e).to(tl.float32)
            s = tl.load(SCALE + e).to(tl.bfloat16).to(tl.float32)
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, K, BK):
                offs_k = k0 + tl.arange(0, BK)
                kmask = offs_k < K
                a = tl.load(
                    X + rows[:, None] * K + offs_k[None, :],
                    mask=rmask[:, None] & kmask[None, :],
                    other=0.0,
                )
                x = tl.load(
                    SHADOW + e * N * K + offs_n[:, None] * K + offs_k[None, :],
                    mask=nmask[:, None] & kmask[None, :],
                    other=0.0,
                ).to(tl.float32)
                q = (x / t).to(tl.bfloat16).to(tl.float32)
                c = tl.where(q > 0.5, 1.0, tl.where(q < -0.5, -1.0, 0.0))
                b = (s * c).to(tl.bfloat16)
                acc += tl.dot(a, tl.trans(b))
            tl.store(
                Y + rows[:, None] * N + offs_n[None, :],
                acc.to(tl.bfloat16),
                mask=rmask[:, None] & nmask[None, :],
            )

    @triton.jit
    def _grouped_dx_ternary_kernel(
        DY,
        SHADOW,
        THRESH,
        SCALE,
        OFF,
        TOFF,
        DX,
        N: tl.constexpr,
        K: tl.constexpr,
        E: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ) -> None:
        """dx[r] = dY[r] @ (scale*ternary(shadow))[e(r)], ternarised per tile."""
        tile_id = tl.program_id(0)
        k_pid = tl.program_id(1)
        total_tiles = tl.load(TOFF + E)
        if tile_id < total_tiles:
            e = 0
            for i in tl.static_range(E):
                if tl.load(TOFF + i + 1) <= tile_id:
                    e = i + 1
            row_start = tl.load(OFF + e) + (tile_id - tl.load(TOFF + e)) * BM
            row_end = tl.load(OFF + e + 1)
            rows = row_start + tl.arange(0, BM)
            rmask = rows < row_end
            offs_k = k_pid * BK + tl.arange(0, BK)
            kmask = offs_k < K
            t = tl.load(THRESH + e).to(tl.float32)
            s = tl.load(SCALE + e).to(tl.bfloat16).to(tl.float32)
            acc = tl.zeros((BM, BK), dtype=tl.float32)
            for n0 in range(0, N, BN):
                offs_n = n0 + tl.arange(0, BN)
                nmask = offs_n < N
                dy = tl.load(
                    DY + rows[:, None] * N + offs_n[None, :],
                    mask=rmask[:, None] & nmask[None, :],
                    other=0.0,
                )
                x = tl.load(
                    SHADOW + e * N * K + offs_n[:, None] * K + offs_k[None, :],
                    mask=nmask[:, None] & kmask[None, :],
                    other=0.0,
                ).to(tl.float32)
                q = (x / t).to(tl.bfloat16).to(tl.float32)
                c = tl.where(q > 0.5, 1.0, tl.where(q < -0.5, -1.0, 0.0))
                b = (s * c).to(tl.bfloat16)
                acc += tl.dot(dy, b)
            tl.store(
                DX + rows[:, None] * K + offs_k[None, :],
                acc.to(tl.bfloat16),
                mask=rmask[:, None] & kmask[None, :],
            )

    @triton.jit
    def _dscale_xdx_kernel(
        X,
        DX,
        OFFSETS,
        SCALE,
        OUT,
        K: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        """Per-expert ternary scale grad from dx: `sum_t x . dx / scale`.

        The grouped backward already produced `dx = scale * (dy @ c)` with the same
        ternary code `c`; `sum(dw * c) = sum_t x_t . (dy_t @ c) = sum_t x_t . dx_t /
        scale`. Reading the routed input and dx (a few MB) replaces a full-size read
        of dw and the shadow (GBs).
        """
        e = tl.program_id(0)
        start = tl.load(OFFSETS + e)
        end = tl.load(OFFSETS + e + 1)
        acc = tl.zeros((BLOCK,), tl.float32)
        for r in range(start, end):
            for k0 in range(0, K, BLOCK):
                offs = k0 + tl.arange(0, BLOCK)
                kmask = offs < K
                x = tl.load(X + r * K + offs, mask=kmask, other=0.0).to(tl.float32)
                dx = tl.load(DX + r * K + offs, mask=kmask, other=0.0).to(tl.float32)
                acc += x * dx
        total = tl.sum(acc)
        s = tl.load(SCALE + e).to(tl.bfloat16).to(tl.float32)
        tl.store(OUT + e, total / tl.where(s != 0.0, s, 1.0))

    @triton.jit
    def _grouped_fwd_swiglu_ternary_kernel(
        X,
        GSHADOW,
        USHADOW,
        GTHRESH,
        UTHRESH,
        GSCALE,
        USCALE,
        OFF,
        TOFF,
        GATE,
        UP,
        HIDDEN,
        N: tl.constexpr,
        K: tl.constexpr,
        E: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ) -> None:
        """Grouped gate+up ternary GEMM with the SwiGLU epilogue: one X read.

        Writes the bf16 gate/up (saved for backward and checkpoint recompute) and
        hidden = silu(gate) * up from the rounded bf16 pair, matching `glu_kernel`.
        """
        tile_id = tl.program_id(0)
        n_pid = tl.program_id(1)
        total_tiles = tl.load(TOFF + E)
        if tile_id < total_tiles:
            e = 0
            for i in tl.static_range(E):
                if tl.load(TOFF + i + 1) <= tile_id:
                    e = i + 1
            row_start = tl.load(OFF + e) + (tile_id - tl.load(TOFF + e)) * BM
            row_end = tl.load(OFF + e + 1)
            rows = row_start + tl.arange(0, BM)
            rmask = rows < row_end
            offs_n = n_pid * BN + tl.arange(0, BN)
            nmask = offs_n < N
            tg = tl.load(GTHRESH + e).to(tl.float32)
            sg = tl.load(GSCALE + e).to(tl.bfloat16).to(tl.float32)
            tu = tl.load(UTHRESH + e).to(tl.float32)
            su = tl.load(USCALE + e).to(tl.bfloat16).to(tl.float32)
            acc_g = tl.zeros((BM, BN), dtype=tl.float32)
            acc_u = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, K, BK):
                offs_k = k0 + tl.arange(0, BK)
                kmask = offs_k < K
                a = tl.load(
                    X + rows[:, None] * K + offs_k[None, :],
                    mask=rmask[:, None] & kmask[None, :],
                    other=0.0,
                )
                xg = tl.load(
                    GSHADOW + e * N * K + offs_n[:, None] * K + offs_k[None, :],
                    mask=nmask[:, None] & kmask[None, :],
                    other=0.0,
                ).to(tl.float32)
                qg = (xg / tg).to(tl.bfloat16).to(tl.float32)
                cg = tl.where(qg > 0.5, 1.0, tl.where(qg < -0.5, -1.0, 0.0))
                bg = (sg * cg).to(tl.bfloat16)
                acc_g += tl.dot(a, tl.trans(bg))
                xu = tl.load(
                    USHADOW + e * N * K + offs_n[:, None] * K + offs_k[None, :],
                    mask=nmask[:, None] & kmask[None, :],
                    other=0.0,
                ).to(tl.float32)
                qu = (xu / tu).to(tl.bfloat16).to(tl.float32)
                cu = tl.where(qu > 0.5, 1.0, tl.where(qu < -0.5, -1.0, 0.0))
                bu = (su * cu).to(tl.bfloat16)
                acc_u += tl.dot(a, tl.trans(bu))
            gate_bf = acc_g.to(tl.bfloat16)
            up_bf = acc_u.to(tl.bfloat16)
            out_mask = rmask[:, None] & nmask[None, :]
            tl.store(GATE + rows[:, None] * N + offs_n[None, :], gate_bf, mask=out_mask)
            tl.store(UP + rows[:, None] * N + offs_n[None, :], up_bf, mask=out_mask)
            g = gate_bf.to(tl.float32)
            u = up_bf.to(tl.float32)
            hidden = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
            tl.store(HIDDEN + rows[:, None] * N + offs_n[None, :], hidden, mask=out_mask)

    @triton.jit
    def _grouped_dx_swiglu_ternary_kernel(
        DH,
        GATE,
        UP,
        GSHADOW,
        USHADOW,
        GTHRESH,
        UTHRESH,
        GSCALE,
        USCALE,
        OFF,
        TOFF,
        X,
        DX,
        PART_G,
        PART_U,
        N: tl.constexpr,
        K: tl.constexpr,
        E: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        NK: tl.constexpr,
    ) -> None:
        """Fused GLU backward + gate/up ternary dx and scale-grad partials."""
        tile_id = tl.program_id(0)
        k_pid = tl.program_id(1)
        total_tiles = tl.load(TOFF + E)
        if tile_id < total_tiles:
            e = 0
            for i in tl.static_range(E):
                if tl.load(TOFF + i + 1) <= tile_id:
                    e = i + 1
            row_start = tl.load(OFF + e) + (tile_id - tl.load(TOFF + e)) * BM
            row_end = tl.load(OFF + e + 1)
            rows = row_start + tl.arange(0, BM)
            rmask = rows < row_end
            offs_k = k_pid * BK + tl.arange(0, BK)
            kmask = offs_k < K
            tg = tl.load(GTHRESH + e).to(tl.float32)
            sg = tl.load(GSCALE + e).to(tl.bfloat16).to(tl.float32)
            tu = tl.load(UTHRESH + e).to(tl.float32)
            su = tl.load(USCALE + e).to(tl.bfloat16).to(tl.float32)
            acc_g = tl.zeros((BM, BK), dtype=tl.float32)
            acc_u = tl.zeros((BM, BK), dtype=tl.float32)
            for n0 in range(0, N, BN):
                offs_n = n0 + tl.arange(0, BN)
                nmask = offs_n < N
                rm = rmask[:, None] & nmask[None, :]
                dh = tl.load(DH + rows[:, None] * N + offs_n[None, :], mask=rm, other=0.0).to(
                    tl.float32
                )
                g = tl.load(GATE + rows[:, None] * N + offs_n[None, :], mask=rm, other=0.0).to(
                    tl.float32
                )
                u = tl.load(UP + rows[:, None] * N + offs_n[None, :], mask=rm, other=0.0).to(
                    tl.float32
                )
                sig = tl.sigmoid(g)
                dg = (dh * u * sig * (1.0 + g * (1.0 - sig))).to(tl.bfloat16)
                du = (dh * g * sig).to(tl.bfloat16)
                bm = nmask[:, None] & kmask[None, :]
                xg = tl.load(
                    GSHADOW + e * N * K + offs_n[:, None] * K + offs_k[None, :],
                    mask=bm,
                    other=0.0,
                ).to(tl.float32)
                qg = (xg / tg).to(tl.bfloat16).to(tl.float32)
                cg = tl.where(qg > 0.5, 1.0, tl.where(qg < -0.5, -1.0, 0.0))
                bg = (sg * cg).to(tl.bfloat16)
                acc_g += tl.dot(dg, bg)
                xu = tl.load(
                    USHADOW + e * N * K + offs_n[:, None] * K + offs_k[None, :],
                    mask=bm,
                    other=0.0,
                ).to(tl.float32)
                qu = (xu / tu).to(tl.bfloat16).to(tl.float32)
                cu = tl.where(qu > 0.5, 1.0, tl.where(qu < -0.5, -1.0, 0.0))
                bu = (su * cu).to(tl.bfloat16)
                acc_u += tl.dot(du, bu)
            dxg = acc_g.to(tl.bfloat16)
            dxu = acc_u.to(tl.bfloat16)
            dx = (dxg.to(tl.float32) + dxu.to(tl.float32)).to(tl.bfloat16)
            tl.store(
                DX + rows[:, None] * K + offs_k[None, :],
                dx,
                mask=rmask[:, None] & kmask[None, :],
            )
            x = tl.load(
                X + rows[:, None] * K + offs_k[None, :],
                mask=rmask[:, None] & kmask[None, :],
                other=0.0,
            ).to(tl.float32)
            pg = tl.sum(tl.sum(x * dxg.to(tl.float32), axis=1), axis=0)
            pu = tl.sum(tl.sum(x * dxu.to(tl.float32), axis=1), axis=0)
            slot = tile_id * NK + k_pid
            tl.store(PART_G + slot, pg)
            tl.store(PART_U + slot, pu)

    @triton.jit
    def _grouped_dw_swiglu_ternary_kernel(
        X,
        DH,
        GATE,
        UP,
        OFF,
        DWG,
        DWU,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ) -> None:
        """Per-expert dW_gate and dW_up from dHidden: one X tile and one GLU backward."""
        e = tl.program_id(0)
        n_pid = tl.program_id(1)
        k_pid = tl.program_id(2)
        start = tl.load(OFF + e)
        end = tl.load(OFF + e + 1)
        offs_n = n_pid * BN + tl.arange(0, BN)
        nmask = offs_n < N
        offs_k = k_pid * BK + tl.arange(0, BK)
        kmask = offs_k < K
        acc_g = tl.zeros((BN, BK), dtype=tl.float32)
        acc_u = tl.zeros((BN, BK), dtype=tl.float32)
        m = 0
        count = end - start
        while m < count:
            rows = start + m + tl.arange(0, BM)
            rmask = rows < end
            rm = rmask[:, None] & nmask[None, :]
            dh = tl.load(DH + rows[:, None] * N + offs_n[None, :], mask=rm, other=0.0).to(
                tl.float32
            )
            g = tl.load(GATE + rows[:, None] * N + offs_n[None, :], mask=rm, other=0.0).to(
                tl.float32
            )
            u = tl.load(UP + rows[:, None] * N + offs_n[None, :], mask=rm, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            dg = (dh * u * sig * (1.0 + g * (1.0 - sig))).to(tl.bfloat16)
            du = (dh * g * sig).to(tl.bfloat16)
            x = tl.load(
                X + rows[:, None] * K + offs_k[None, :],
                mask=rmask[:, None] & kmask[None, :],
                other=0.0,
            )
            acc_g += tl.dot(tl.trans(dg), x)
            acc_u += tl.dot(tl.trans(du), x)
            m += BM
        out_mask = nmask[:, None] & kmask[None, :]
        tl.store(
            DWG + e * N * K + offs_n[:, None] * K + offs_k[None, :],
            acc_g.to(tl.bfloat16),
            mask=out_mask,
        )
        tl.store(
            DWU + e * N * K + offs_n[:, None] * K + offs_k[None, :],
            acc_u.to(tl.bfloat16),
            mask=out_mask,
        )

    @triton.jit
    def _dscale_reduce_kernel(
        PART_G,
        PART_U,
        TOFF,
        GSCALE,
        USCALE,
        OUT_G,
        OUT_U,
        NK: tl.constexpr,
    ) -> None:
        """Deterministic per-expert sum of the dx scale-grad partials."""
        e = tl.program_id(0)
        lo = tl.load(TOFF + e)
        hi = tl.load(TOFF + e + 1)
        acc_g = 0.0
        acc_u = 0.0
        for t in range(lo, hi):
            for kp in tl.static_range(0, NK):
                slot = t * NK + kp
                acc_g += tl.load(PART_G + slot)
                acc_u += tl.load(PART_U + slot)
        sg = tl.load(GSCALE + e).to(tl.bfloat16).to(tl.float32)
        su = tl.load(USCALE + e).to(tl.bfloat16).to(tl.float32)
        tl.store(OUT_G + e, acc_g / tl.where(sg != 0.0, sg, 1.0))
        tl.store(OUT_U + e, acc_u / tl.where(su != 0.0, su, 1.0))

    @triton.jit
    def _counts_hist_kernel(
        IDS,
        COUNTS,
        N,
        E: tl.constexpr,
        E_PAD: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        """Exact int64 histogram of ids in [0, E) in one program."""
        acc = tl.zeros((E_PAD,), dtype=tl.int32)
        for start in range(0, N, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            mask = idx < N
            v = tl.load(IDS + idx, mask=mask, other=0).to(tl.int32)
            acc += tl.histogram(v, E_PAD, mask=mask)
        offs = tl.arange(0, E_PAD)
        tl.store(COUNTS + offs, acc.to(tl.int64), mask=offs < E)

    @triton.jit
    def _dispatch_offsets_kernel(
        COUNTS,
        OFFSETS,
        TILE_OFFSETS,
        E: tl.constexpr,
        BLOCK: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ) -> None:
        """Exclusive expert row offsets and tile offsets from counts in one flat."""
        k = tl.arange(0, BLOCK_E)
        src = k - 1
        c = tl.load(COUNTS + src, mask=(src >= 0) & (src < E), other=0).to(tl.int32)
        ends = tl.cumsum(c, axis=0)
        tiles = (c + (BLOCK - 1)) // BLOCK
        t_ends = tl.cumsum(tiles, axis=0)
        keep = k <= E
        tl.store(OFFSETS + k, ends, mask=keep)
        tl.store(TILE_OFFSETS + k, t_ends, mask=keep)

    @triton.jit
    def _bucket_sort_kernel(
        IDS,
        OFFSETS,
        ORDER,
        N,
        BLOCK: tl.constexpr,
    ) -> None:
        """Stable ascending-index bucket sort of assignment ids (one program per expert)."""
        e = tl.program_id(0)
        pos = tl.load(OFFSETS + e)
        lane = tl.arange(0, BLOCK)
        for start in range(0, N, BLOCK):
            offs = start + lane
            mask = offs < N
            v = tl.load(IDS + offs, mask=mask, other=-1)
            hit = (v == e) & mask
            incl = tl.cumsum(hit.to(tl.int32), axis=0)
            tl.store(ORDER + pos + incl - 1, offs.to(tl.int64), mask=hit)
            pos += tl.sum(hit.to(tl.int32), axis=0)

    @triton.jit
    def _row_dot_part_kernel(
        X,
        Y,
        PART,
        N: tl.constexpr,
        SPLITS: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        """One row slice of a per-row fp32 dot of two bf16 weight-shaped tensors."""
        row = tl.program_id(0)
        part = tl.program_id(1)
        chunk = (N + SPLITS - 1) // SPLITS
        lo = part * chunk
        hi = tl.minimum(lo + chunk, N)
        base = row * N
        acc = tl.zeros((BLOCK,), tl.float32)
        for c0 in range(lo, hi, BLOCK):
            offs = c0 + tl.arange(0, BLOCK)
            mask = offs < hi
            x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
            y = tl.load(Y + base + offs, mask=mask, other=0.0).to(tl.float32)
            acc += x * y
        tl.store(PART + row * SPLITS + part, tl.sum(acc))

    @triton.jit
    def _row_dot_reduce_kernel(
        PART,
        OUT,
        SPLITS: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        vals = tl.load(PART + row * SPLITS + offs, mask=offs < SPLITS, other=0.0)
        tl.store(OUT + row, tl.sum(vals))

    @triton.jit
    def _moe_ternary_gemv_kernel(
        X,
        W,
        SCALE,
        EXPERT,
        OUT,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """One-token GEMV against the selected expert's packed 2-bit ternary codes."""
        pid = tl.program_id(0)
        e = tl.load(EXPERT)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        kp: tl.constexpr = K // 4
        s = tl.load(SCALE + e).to(tl.bfloat16).to(tl.float32)
        base = e.to(tl.int64) * (N * kp)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, kp, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            cmask = cols < kp
            byte = tl.load(
                W + base + rows[:, None] * kp + cols[None, :],
                mask=rmask[:, None] & cmask[None, :],
                other=0,
            ).to(tl.int32)
            for i in tl.static_range(4):
                t = (((byte >> (2 * i)) & 1) - ((byte >> (2 * i + 1)) & 1)).to(tl.float32)
                kk = 4 * cols + i
                x = tl.load(X + kk, mask=kk < K, other=0.0).to(tl.float32)
                acc += tl.sum(x[None, :] * t, axis=1)
        tl.store(OUT + rows, (acc * s).to(OUT.dtype.element_ty), mask=rmask)

    @triton.jit
    def _moe_ternary_gemv_swiglu_kernel(
        X,
        WG,
        WU,
        SG,
        SU,
        EXPERT,
        OUT,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """One-token selected-expert gate+up ternary GEMV with the SwiGLU epilogue."""
        pid = tl.program_id(0)
        e = tl.load(EXPERT)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        kp: tl.constexpr = K // 4
        sg = tl.load(SG + e).to(tl.bfloat16).to(tl.float32)
        su = tl.load(SU + e).to(tl.bfloat16).to(tl.float32)
        base = e.to(tl.int64) * (N * kp)
        acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, kp, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            cmask = cols < kp
            wmask = rmask[:, None] & cmask[None, :]
            bg = tl.load(WG + base + rows[:, None] * kp + cols[None, :], mask=wmask, other=0).to(
                tl.int32
            )
            bu = tl.load(WU + base + rows[:, None] * kp + cols[None, :], mask=wmask, other=0).to(
                tl.int32
            )
            for i in tl.static_range(4):
                tg = (((bg >> (2 * i)) & 1) - ((bg >> (2 * i + 1)) & 1)).to(tl.float32)
                tu = (((bu >> (2 * i)) & 1) - ((bu >> (2 * i + 1)) & 1)).to(tl.float32)
                kk = 4 * cols + i
                x = tl.load(X + kk, mask=kk < K, other=0.0).to(tl.float32)
                acc_g += tl.sum(x[None, :] * tg, axis=1)
                acc_u += tl.sum(x[None, :] * tu, axis=1)
        gate_bf = (acc_g * sg).to(OUT.dtype.element_ty)
        up_bf = (acc_u * su).to(OUT.dtype.element_ty)
        g = gate_bf.to(tl.float32)
        hidden = (g * tl.sigmoid(g) * up_bf.to(tl.float32)).to(OUT.dtype.element_ty)
        tl.store(OUT + rows, hidden, mask=rmask)

    @triton.jit
    def _moe_int4_gemv_kernel(
        X,
        W,
        S,
        LEVELS,
        EXPERT,
        OUT,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """One-token GEMV against the selected expert's packed 4-bit E2M1 codes."""
        pid = tl.program_id(0)
        e = tl.load(EXPERT)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        kp: tl.constexpr = K // 2
        groups: tl.constexpr = K // 32
        wbase = e.to(tl.int64) * (N * kp)
        sbase = e.to(tl.int64) * (N * groups)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, kp, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            cmask = cols < kp
            byte = tl.load(
                W + wbase + rows[:, None] * kp + cols[None, :],
                mask=rmask[:, None] & cmask[None, :],
                other=0,
            ).to(tl.int32)
            for i in tl.static_range(2):
                code = (byte >> (4 * i)) & 15
                kk = 2 * cols + i
                level = tl.load(LEVELS + code, mask=kk[None, :] < K, other=0.0).to(tl.float32)
                scale = tl.load(
                    S + sbase + rows[:, None] * groups + (kk // 32)[None, :],
                    mask=rmask[:, None] & (kk[None, :] < K),
                    other=0.0,
                ).to(tl.float32)
                w = (level * scale).to(tl.bfloat16).to(tl.float32)
                x = tl.load(X + kk, mask=kk < K, other=0.0).to(tl.float32)
                acc += tl.sum(x[None, :] * w, axis=1)
        tl.store(OUT + rows, acc.to(OUT.dtype.element_ty), mask=rmask)

    @triton.jit
    def _fp4_ternary_gemv_same_x_kernel(
        X,
        W0,
        S0,
        O0,
        N0,
        W1,
        S1,
        O1,
        N1,
        W2,
        S2,
        O2,
        N2,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        NW: tl.constexpr,
        FUSE_GLU: tl.constexpr,
    ) -> None:
        """Multi-output one-row fp4 activation quant + 2-bit ternary GEMV (shared X).

        Each output reproduces `_fp4_ternary_gemv_kernel` bit for bit; the programs
        of all outputs run in one launch and share one fp4 quantisation of X.
        Requires N0 >= N1 >= N2.
        """
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        s0 = tl.maximum(tl.load(S0).to(tl.float32), 0.001953125)
        s0 = s0.to(tl.float8e4nv).to(tl.float32)
        s1 = tl.maximum(tl.load(S1).to(tl.float32), 0.001953125)
        s1 = s1.to(tl.float8e4nv).to(tl.float32)
        if NW >= 3:
            s2 = tl.maximum(tl.load(S2).to(tl.float32), 0.001953125)
            s2 = s2.to(tl.float8e4nv).to(tl.float32)
        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        kp4: tl.constexpr = K // 4
        shifts = tl.arange(0, 4)
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(X + kk, mask=kk < K, other=0.0).to(tl.float32)
            xb = tl.reshape(x, (BLOCK_K // 16, 16))
            amax = tl.max(tl.abs(xb), axis=1)
            step = tl.maximum(amax * (1.0 / 6.0), 1e-8)
            s8 = tl.minimum(step, 448.0).to(tl.float8e4nv)
            sf = tl.maximum(s8.to(tl.float32), 0.001953125)
            v = xb / sf[:, None]
            a = tl.abs(v)
            idx = (
                (a > 0.25).to(tl.int32)
                + (a > 0.75).to(tl.int32)
                + (a > 1.25).to(tl.int32)
                + (a > 1.75).to(tl.int32)
                + (a > 2.5).to(tl.int32)
                + (a > 3.5).to(tl.int32)
                + (a > 5.0).to(tl.int32)
            )
            lvl = tl.where(
                idx <= 4,
                idx.to(tl.float32) * 0.5,
                tl.where(idx == 5, 3.0, tl.where(idx == 6, 4.0, 6.0)),
            )
            sign = tl.where(v < 0.0, -1.0, 1.0)
            xq = tl.reshape(sign * lvl * sf[:, None], (BLOCK_K,))
            cols = k0 // 4 + tl.arange(0, BLOCK_K // 4)
            cmask = cols < kp4
            byte0 = tl.load(
                W0 + rows[:, None] * kp4 + cols[None, :],
                mask=(rows < N0)[:, None] & cmask[None, :],
                other=0,
            ).to(tl.int32)
            base0 = byte0[:, :, None]
            b00 = (base0 >> (2 * shifts[None, None, :])) & 1
            b01 = (base0 >> (2 * shifts[None, None, :] + 1)) & 1
            t0 = tl.reshape((b00 - b01).to(tl.float32), (BLOCK_N, BLOCK_K))
            acc0 += tl.sum(t0 * xq[None, :], axis=1)
            if NW >= 2 and pid * BLOCK_N < N1:
                byte1 = tl.load(
                    W1 + rows[:, None] * kp4 + cols[None, :],
                    mask=(rows < N1)[:, None] & cmask[None, :],
                    other=0,
                ).to(tl.int32)
                base1 = byte1[:, :, None]
                b10 = (base1 >> (2 * shifts[None, None, :])) & 1
                b11 = (base1 >> (2 * shifts[None, None, :] + 1)) & 1
                t1 = tl.reshape((b10 - b11).to(tl.float32), (BLOCK_N, BLOCK_K))
                acc1 += tl.sum(t1 * xq[None, :], axis=1)
            if NW >= 3 and pid * BLOCK_N < N2:
                byte2 = tl.load(
                    W2 + rows[:, None] * kp4 + cols[None, :],
                    mask=(rows < N2)[:, None] & cmask[None, :],
                    other=0,
                ).to(tl.int32)
                base2 = byte2[:, :, None]
                b20 = (base2 >> (2 * shifts[None, None, :])) & 1
                b21 = (base2 >> (2 * shifts[None, None, :] + 1)) & 1
                t2 = tl.reshape((b20 - b21).to(tl.float32), (BLOCK_N, BLOCK_K))
                acc2 += tl.sum(t2 * xq[None, :], axis=1)
        if FUSE_GLU:
            gate = (acc0 * s0).to(O0.dtype.element_ty)
            up = (acc1 * s1).to(O0.dtype.element_ty)
            g = gate.to(tl.float32)
            hidden = (g * tl.sigmoid(g) * up.to(tl.float32)).to(O0.dtype.element_ty)
            tl.store(O0 + rows, hidden, mask=rows < N0)
        else:
            tl.store(O0 + rows, (acc0 * s0).to(O0.dtype.element_ty), mask=rows < N0)
            if NW >= 2:
                tl.store(O1 + rows, (acc1 * s1).to(O1.dtype.element_ty), mask=rows < N1)
            if NW >= 3:
                tl.store(O2 + rows, (acc2 * s2).to(O2.dtype.element_ty), mask=rows < N2)

    @triton.jit
    def _fp4_ternary_gemv_pair_kernel(
        X0,
        W0,
        S0,
        O0,
        N0,
        X1,
        W1,
        S1,
        O1,
        N1,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """Two-input one-row fp4 activation quant + ternary GEMV in one launch."""
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        kp4: tl.constexpr = K // 4
        shifts = tl.arange(0, 4)
        s0 = tl.maximum(tl.load(S0).to(tl.float32), 0.001953125)
        s0 = s0.to(tl.float8e4nv).to(tl.float32)
        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(X0 + kk, mask=kk < K, other=0.0).to(tl.float32)
            xb = tl.reshape(x, (BLOCK_K // 16, 16))
            amax = tl.max(tl.abs(xb), axis=1)
            step = tl.maximum(amax * (1.0 / 6.0), 1e-8)
            s8 = tl.minimum(step, 448.0).to(tl.float8e4nv)
            sf = tl.maximum(s8.to(tl.float32), 0.001953125)
            v = xb / sf[:, None]
            a = tl.abs(v)
            idx = (
                (a > 0.25).to(tl.int32)
                + (a > 0.75).to(tl.int32)
                + (a > 1.25).to(tl.int32)
                + (a > 1.75).to(tl.int32)
                + (a > 2.5).to(tl.int32)
                + (a > 3.5).to(tl.int32)
                + (a > 5.0).to(tl.int32)
            )
            lvl = tl.where(
                idx <= 4,
                idx.to(tl.float32) * 0.5,
                tl.where(idx == 5, 3.0, tl.where(idx == 6, 4.0, 6.0)),
            )
            sign = tl.where(v < 0.0, -1.0, 1.0)
            xq = tl.reshape(sign * lvl * sf[:, None], (BLOCK_K,))
            cols = k0 // 4 + tl.arange(0, BLOCK_K // 4)
            cmask = cols < kp4
            byte0 = tl.load(
                W0 + rows[:, None] * kp4 + cols[None, :],
                mask=(rows < N0)[:, None] & cmask[None, :],
                other=0,
            ).to(tl.int32)
            base0 = byte0[:, :, None]
            b00 = (base0 >> (2 * shifts[None, None, :])) & 1
            b01 = (base0 >> (2 * shifts[None, None, :] + 1)) & 1
            t0 = tl.reshape((b00 - b01).to(tl.float32), (BLOCK_N, BLOCK_K))
            acc0 += tl.sum(t0 * xq[None, :], axis=1)
        tl.store(O0 + rows, (acc0 * s0).to(O0.dtype.element_ty), mask=rows < N0)
        if pid * BLOCK_N < N1:
            s1 = tl.maximum(tl.load(S1).to(tl.float32), 0.001953125)
            s1 = s1.to(tl.float8e4nv).to(tl.float32)
            acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                kk = k0 + tl.arange(0, BLOCK_K)
                x = tl.load(X1 + kk, mask=kk < K, other=0.0).to(tl.float32)
                xb = tl.reshape(x, (BLOCK_K // 16, 16))
                amax = tl.max(tl.abs(xb), axis=1)
                step = tl.maximum(amax * (1.0 / 6.0), 1e-8)
                s8 = tl.minimum(step, 448.0).to(tl.float8e4nv)
                sf = tl.maximum(s8.to(tl.float32), 0.001953125)
                v = xb / sf[:, None]
                a = tl.abs(v)
                idx1 = (
                    (a > 0.25).to(tl.int32)
                    + (a > 0.75).to(tl.int32)
                    + (a > 1.25).to(tl.int32)
                    + (a > 1.75).to(tl.int32)
                    + (a > 2.5).to(tl.int32)
                    + (a > 3.5).to(tl.int32)
                    + (a > 5.0).to(tl.int32)
                )
                lvl = tl.where(
                    idx1 <= 4,
                    idx1.to(tl.float32) * 0.5,
                    tl.where(idx1 == 5, 3.0, tl.where(idx1 == 6, 4.0, 6.0)),
                )
                sign = tl.where(v < 0.0, -1.0, 1.0)
                xq = tl.reshape(sign * lvl * sf[:, None], (BLOCK_K,))
                cols = k0 // 4 + tl.arange(0, BLOCK_K // 4)
                cmask = cols < kp4
                byte1 = tl.load(
                    W1 + rows[:, None] * kp4 + cols[None, :],
                    mask=(rows < N1)[:, None] & cmask[None, :],
                    other=0,
                ).to(tl.int32)
                base1 = byte1[:, :, None]
                b10 = (base1 >> (2 * shifts[None, None, :])) & 1
                b11 = (base1 >> (2 * shifts[None, None, :] + 1)) & 1
                t1 = tl.reshape((b10 - b11).to(tl.float32), (BLOCK_N, BLOCK_K))
                acc1 += tl.sum(t1 * xq[None, :], axis=1)
            tl.store(O1 + rows, (acc1 * s1).to(O1.dtype.element_ty), mask=rows < N1)

    def _fp4_module_spec(
        module: Any, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
        """Packed ternary weight + scalar scale for one decode-eligible module, or None."""
        if module is None or torch.is_grad_enabled():
            return None
        shadow = getattr(module, "weight", None)
        scale = getattr(module, "scale", None)
        if (
            not isinstance(shadow, torch.Tensor)
            or not isinstance(scale, torch.Tensor)
            or shadow.ndim != 2
            or shadow.dtype != torch.bfloat16
            or getattr(module, "bias", None) is not None
            or scale.numel() != 1
            or scale.device != shadow.device
        ):
            return None
        k = x.shape[-1]
        n = shadow.shape[0]
        if shadow.shape[1] != k or k % 64 or n % 16 or (n < 128 and n % 64):
            return None
        from . import lowbit_mm

        if lowbit_mm.mode() != "fp4":
            return None
        code = lowbit_mm._int8_codes(module, shadow, "w", False)
        if code.dtype != torch.int8 or code.shape != shadow.shape:
            return None
        weight = lowbit_mm._decode_pack_ternary(module, "w", code)
        module.__dict__.setdefault("_lowbit_slots", {}).setdefault("w", (shadow, False))
        return weight, scale, n, k

    def _fp4_gemv_shape(x: torch.Tensor) -> bool:
        return bool(
            x.is_cuda
            and not torch.is_grad_enabled()
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and x.numel() == x.shape[-1]
        )

    def fp4_ternary_gemv_many(
        x: torch.Tensor,
        modules: list[Any],
        *,
        glu: bool = False,
    ) -> list[torch.Tensor] | torch.Tensor | None:
        """Fuse 2-3 one-row lowbit GEMVs sharing X (and optionally the GLU epilogue)."""
        if (
            not _FUSED_DECODE
            or not _fp4_gemv_shape(x)
            or len(modules) not in (2, 3)
            or (glu and len(modules) != 2)
        ):
            return None
        specs = [_fp4_module_spec(module, x) for module in modules]
        if any(spec is None for spec in specs):
            return None
        typed = cast(list[tuple[torch.Tensor, torch.Tensor, int, int]], specs)
        ns = [spec[2] for spec in typed]
        ks = {spec[3] for spec in typed}
        if len(ks) != 1 or any(ns[i] < ns[i + 1] for i in range(len(ns) - 1)):
            return None
        if glu and ns[0] != ns[1]:
            return None
        k = x.shape[-1]
        block_k = min(512, max(64, 1 << max(0, (k - 1).bit_length())))
        block_n = 8 if k >= 192 else 16
        if glu:
            outs = [torch.empty(ns[0], dtype=x.dtype, device=x.device)]
        else:
            outs = [torch.empty(n, dtype=x.dtype, device=x.device) for n in ns]
        w0, s0 = typed[0][0], typed[0][1]
        w1, s1 = typed[1][0], typed[1][1]
        if len(modules) == 3:
            w2, s2, n2 = typed[2][0], typed[2][1], typed[2][2]
        else:
            w2, s2, n2 = w0, s0, 0
        o0 = outs[0]
        o1 = outs[0] if glu else (outs[1] if len(outs) > 1 else outs[0])
        o2 = outs[2] if len(outs) > 2 else outs[0]
        n1 = ns[1] if len(ns) > 1 else 0
        grid = (triton.cdiv(ns[0], block_n),)
        _fp4_ternary_gemv_same_x_kernel[grid](
            x.reshape(k).contiguous(),
            w0,
            s0,
            o0,
            ns[0],
            w1,
            s1,
            o1,
            n1,
            w2,
            s2,
            o2,
            n2,
            K=k,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            NW=len(modules),
            FUSE_GLU=glu,
            num_warps=4,
            num_stages=1,
        )
        if glu:
            return outs[0].reshape(*x.shape[:-1], ns[0])
        return [out.reshape(*x.shape[:-1], n) for out, n in zip(outs, ns, strict=True)]

    def fp4_ternary_gemv_pair(
        x0: torch.Tensor,
        m0: Any,
        x1: torch.Tensor,
        m1: Any,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Fuse two one-row lowbit GEMVs with different inputs into one launch."""
        if not _FUSED_DECODE or not _fp4_gemv_shape(x0) or not _fp4_gemv_shape(x1):
            return None
        if x0.shape[-1] != x1.shape[-1]:
            return None
        spec0 = _fp4_module_spec(m0, x0)
        spec1 = _fp4_module_spec(m1, x1)
        if spec0 is None or spec1 is None:
            return None
        k = x0.shape[-1]
        n0, n1 = spec0[2], spec1[2]
        if n0 < n1:
            return None
        block_k = min(512, max(64, 1 << max(0, (k - 1).bit_length())))
        block_n = 8 if k >= 192 else 16
        out0 = torch.empty(n0, dtype=x0.dtype, device=x0.device)
        out1 = torch.empty(n1, dtype=x1.dtype, device=x1.device)
        grid = (triton.cdiv(n0, block_n),)
        _fp4_ternary_gemv_pair_kernel[grid](
            x0.reshape(k).contiguous(),
            spec0[0],
            spec0[1],
            out0,
            n0,
            x1.reshape(k).contiguous(),
            spec1[0],
            spec1[1],
            out1,
            n1,
            K=k,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=1,
        )
        return (
            out0.reshape(*x0.shape[:-1], n0),
            out1.reshape(*x1.shape[:-1], n1),
        )


#: bf16-rounded 1e-8, the threshold floor `scalars.scalar(1e-8, bf16)` produces.
_BF16_EPS = float(torch.tensor(1e-8, dtype=torch.bfloat16).item())
_TERNARY_SEG = 4096
_TERNARY_BLOCK = 1024
#: Persistent bf16 dequantised expert cache. Off by default: 3.56 GiB on the 2B
#: E216 model, and transient dequant of one projection costs a few ms per step.
_TERNARY_WEIGHT_CACHE = os.environ.get("DORMOUSE_TERNARY_WEIGHT_CACHE", "0") != "0"
#: Same choice for the hi-precision int4 block's stacked experts (0.24 GiB at 2B).
_INT4_WEIGHT_CACHE = os.environ.get("DORMOUSE_INT4_WEIGHT_CACHE", "0") != "0"
_NVFP4_WEIGHT_CACHE = os.environ.get("DORMOUSE_NVFP4_WEIGHT_CACHE", "0") != "0"


def _cache_tensor(old: torch.Tensor | None, fresh: torch.Tensor) -> torch.Tensor:
    """Write `fresh` into the existing buffer when it fits (graph-stable address)."""
    if (
        old is not None
        and old.shape == fresh.shape
        and old.dtype == fresh.dtype
        and old.device == fresh.device
    ):
        if old.data_ptr() == fresh.data_ptr():
            #: A module-owned scratch buffer (e.g. the router rstd) already holds
            #: the fresh values; a self-copy would bump its autograd version.
            return old
        with torch.no_grad():
            old.copy_(fresh.detach())
        return old
    return fresh.detach()


def _cache_tuple(
    old: tuple[torch.Tensor, ...] | None, fresh: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, ...]:
    if old is None or len(old) != len(fresh):
        return tuple(tensor.detach() for tensor in fresh)
    return tuple(_cache_tensor(prev, new) for prev, new in zip(old, fresh, strict=True))


_DIRECT_GRAD = False
#: Dropless grouped dispatch for `moe_dispatch='stacked'` (0 restores the capped pass).
_MOE_COMPACT = os.environ.get("DORMOUSE_MOE_COMPACT", "1") != "0"
#: One-token packed-GEMV fast path for top-1 stacked experts (env 0 = old dispatch).
_DECODE_FAST = os.environ.get("DORMOUSE_MOE_DECODE_FAST", "1") != "0"
#: Fused ternary SwiGLU train kernels, decode GEMVs and kth quantile (default old path:
#: the fused train bundle regressed the step, the decode GEMVs drifted the 50-step
#: logits; env = 1 opts in for A/B).
_FUSED_SWIGLU_TRAIN = os.environ.get("DORMOUSE_MOE_FUSED_SWIGLU", "0") != "0"
_FUSED_DECODE = os.environ.get("DORMOUSE_MOE_FUSED_DECODE", "0") != "0"
_FUSED_COLQ = os.environ.get("DORMOUSE_MOE_FUSED_COLQ", "0") != "0"
#: Keep the forward gate/up/out outputs for the checkpoint recompute (off trades
#: ~0.5 GiB at 8192-token windows for rebuilding the grouped forward GEMMs).
#: `auto` drops the cache at windows wider than 4096 rows, where it no longer fits
#: beside the 8-bit optimizer state; DORMOUSE_MOE_GROUP_CACHE=0/1 forces a side.
_GROUPED_CACHE = os.environ.get("DORMOUSE_MOE_GROUP_CACHE", "auto")


def _grouped_cache_enabled(rows: int, experts: int) -> bool:
    if _GROUPED_CACHE == "1":
        return True
    if _GROUPED_CACHE == "0":
        return False
    return rows <= 4096 or experts <= 64


def set_direct_grad(enabled: bool) -> None:
    """Graph capture flag: expert shadows overwrite their pre-zeroed grad buffer."""
    global _DIRECT_GRAD
    _DIRECT_GRAD = enabled


def _recomputing() -> bool:
    """True while autograd executes a gradient-checkpoint recompute, not a forward."""
    task = getattr(torch._C, "_current_graph_task_id", None)
    return bool(task is not None and task() >= 0)


#: Dropless grouped expert GEMM row/output tile (benchmarked on the 650M shape).
_GROUPED_BLOCK = 64


def _grouped_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    tile_offsets: torch.Tensor,
    max_tiles: int,
) -> torch.Tensor:
    e, n, k = weight.shape
    out = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
    bn = 128 if k <= 256 and n >= 128 else _GROUPED_BLOCK
    bk = 32 if k <= 256 else _GROUPED_BLOCK
    grid = (max_tiles, triton.cdiv(n, bn))
    _grouped_fwd_kernel[grid](
        x,
        weight,
        offsets,
        tile_offsets,
        out,
        N=n,
        K=k,
        E=e,
        BM=_GROUPED_BLOCK,
        BN=bn,
        BK=bk,
        num_warps=4,
    )
    return out


def _grouped_dx(
    dy: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    tile_offsets: torch.Tensor,
    max_tiles: int,
) -> torch.Tensor:
    e, n, k = weight.shape
    dx = torch.empty((dy.shape[0], k), dtype=dy.dtype, device=dy.device)
    grid = (max_tiles, triton.cdiv(k, _GROUPED_BLOCK))
    _grouped_dx_kernel[grid](
        dy,
        weight,
        offsets,
        tile_offsets,
        dx,
        N=n,
        K=k,
        E=e,
        BM=_GROUPED_BLOCK,
        BN=_GROUPED_BLOCK,
        BK=_GROUPED_BLOCK,
        num_warps=4,
    )
    return dx


def _grouped_dw_into(
    x: torch.Tensor,
    dy: torch.Tensor,
    offsets: torch.Tensor,
    dw: torch.Tensor,
) -> None:
    """Fill `dw` [E, N, K] with per-expert dY^T @ X."""
    e = offsets.shape[0] - 1
    n = dy.shape[1]
    k = x.shape[1]
    grid = (
        e,
        triton.cdiv(n, _GROUPED_BLOCK),
        triton.cdiv(k, _GROUPED_BLOCK),
    )
    _grouped_dw_kernel[grid](
        x,
        dy,
        offsets,
        dw,
        N=n,
        K=k,
        BM=32,
        BN=_GROUPED_BLOCK,
        BK=_GROUPED_BLOCK,
        num_warps=4,
    )


def _grouped_dw(x: torch.Tensor, dy: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    e = offsets.shape[0] - 1
    n = dy.shape[1]
    k = x.shape[1]
    dw = torch.empty((e, n, k), dtype=dy.dtype, device=x.device)
    _grouped_dw_into(x, dy, offsets, dw)
    return dw


def _dscale_xdx(
    dx: torch.Tensor, x: torch.Tensor, offsets: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Per-expert scale grad from the dx backward: `sum(x * dx) / scale`."""
    experts = offsets.shape[0] - 1
    k = x.shape[1]
    block = min(triton.next_power_of_2(max(1, k)), 1024)
    out = torch.empty((experts,), dtype=torch.float32, device=x.device)
    _dscale_xdx_kernel[(experts,)](x, dx, offsets, scale, out, K=k, BLOCK=block, num_warps=4)
    return out


def _direct_ternary_ready(shadow: torch.Tensor, scale: torch.Tensor) -> bool:
    """CUDA bf16 stacked ternary weight/scale pair usable by the direct kernels."""
    return (
        shadow.is_cuda
        and shadow.dtype == torch.bfloat16
        and shadow.is_contiguous()
        and shadow.ndim >= 2
        and shadow.shape[0] > 0
        and scale.is_cuda
        and scale.is_contiguous()
        and scale.dtype in (torch.float32, torch.bfloat16)
        and scale.numel() == shadow.shape[0]
    )


def _grouped_forward_ternary(
    x: torch.Tensor,
    shadow: torch.Tensor,
    thresh: torch.Tensor,
    scale: torch.Tensor,
    offsets: torch.Tensor,
    tile_offsets: torch.Tensor,
    max_tiles: int,
) -> torch.Tensor:
    e, n, k = shadow.shape
    out = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
    bn = 128 if k <= 256 and n >= 128 else _GROUPED_BLOCK
    bk = 32 if k <= 256 else _GROUPED_BLOCK
    grid = (max_tiles, triton.cdiv(n, bn))
    _grouped_fwd_ternary_kernel[grid](
        x,
        shadow,
        thresh,
        scale,
        offsets,
        tile_offsets,
        out,
        N=n,
        K=k,
        E=e,
        BM=_GROUPED_BLOCK,
        BN=bn,
        BK=bk,
        num_warps=4,
    )
    return out


def _grouped_dx_ternary(
    dy: torch.Tensor,
    shadow: torch.Tensor,
    thresh: torch.Tensor,
    scale: torch.Tensor,
    offsets: torch.Tensor,
    tile_offsets: torch.Tensor,
    max_tiles: int,
) -> torch.Tensor:
    e, n, k = shadow.shape
    dx = torch.empty((dy.shape[0], k), dtype=dy.dtype, device=dy.device)
    grid = (max_tiles, triton.cdiv(k, _GROUPED_BLOCK))
    _grouped_dx_ternary_kernel[grid](
        dy,
        shadow,
        thresh,
        scale,
        offsets,
        tile_offsets,
        dx,
        N=n,
        K=k,
        E=e,
        BM=_GROUPED_BLOCK,
        BN=_GROUPED_BLOCK,
        BK=_GROUPED_BLOCK,
        num_warps=4,
    )
    return dx


def _grouped_forward_swiglu_ternary(
    x: torch.Tensor,
    g_shadow: torch.Tensor,
    u_shadow: torch.Tensor,
    g_thresh: torch.Tensor,
    u_thresh: torch.Tensor,
    g_scale: torch.Tensor,
    u_scale: torch.Tensor,
    offsets: torch.Tensor,
    tile_offsets: torch.Tensor,
    max_tiles: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    e, n, k = g_shadow.shape
    gate = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
    up = torch.empty_like(gate)
    hidden = torch.empty_like(gate)
    bm, bn, bk = _SWIGLU_TILES
    grid = (max_tiles, triton.cdiv(n, bn))
    _grouped_fwd_swiglu_ternary_kernel[grid](
        x,
        g_shadow,
        u_shadow,
        g_thresh,
        u_thresh,
        g_scale,
        u_scale,
        offsets,
        tile_offsets,
        gate,
        up,
        hidden,
        N=n,
        K=k,
        E=e,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=4,
    )
    return gate, up, hidden


#: (BM, BN, BK) tiles for the fused gate+up forward and backward.
_SWIGLU_TILES = (64, 64, 32)
_SWIGLU_DW_TILES = (16, 64, 64)


class _TernarySwiGLU(torch.autograd.Function):
    """Grouped ternary gate+up+GLU with fused backward (dx+scale partials, dw)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        g_shadow: torch.Tensor,
        u_shadow: torch.Tensor,
        g_thresh: torch.Tensor,
        u_thresh: torch.Tensor,
        g_scale: torch.Tensor,
        u_scale: torch.Tensor,
        offsets: torch.Tensor,
        tile_offsets: torch.Tensor,
        max_tiles: int,
        cached_gate: torch.Tensor | None,
        cached_up: torch.Tensor | None,
        act: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from . import fused

        if cached_gate is None or cached_up is None:
            gate, up, hidden = _grouped_forward_swiglu_ternary(
                x,
                g_shadow,
                u_shadow,
                g_thresh,
                u_thresh,
                g_scale,
                u_scale,
                offsets,
                tile_offsets,
                max_tiles,
            )
        else:
            gate, up = cached_gate, cached_up
            hidden = fused.glu(gate, up, None, act=act)
        ctx.save_for_backward(
            x,
            g_shadow,
            u_shadow,
            g_thresh,
            u_thresh,
            g_scale,
            u_scale,
            offsets,
            tile_offsets,
            gate,
            up,
        )
        ctx.max_tiles = max_tiles
        ctx.grad_target_g = g_shadow.grad if _DIRECT_GRAD else None
        ctx.grad_target_u = u_shadow.grad if _DIRECT_GRAD else None
        ctx.mark_non_differentiable(gate, up)
        return hidden, gate, up

    @staticmethod
    def backward(
        ctx: Any,
        grad_hidden: torch.Tensor,
        _grad_gate: torch.Tensor | None,
        _grad_up: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        (
            x,
            g_shadow,
            u_shadow,
            g_thresh,
            u_thresh,
            g_scale,
            u_scale,
            offsets,
            tile_offsets,
            gate,
            up,
        ) = ctx.saved_tensors
        grad_h = grad_hidden.contiguous()
        experts, n, k = g_shadow.shape
        rows = x.shape[0]
        dx = torch.empty((rows, k), dtype=g_shadow.dtype, device=x.device)
        bm, bn, bk = _SWIGLU_TILES
        nk = triton.cdiv(k, bk)
        part_g = torch.empty((ctx.max_tiles * nk,), dtype=torch.float32, device=x.device)
        part_u = torch.empty_like(part_g)
        grid = (ctx.max_tiles, nk)
        _grouped_dx_swiglu_ternary_kernel[grid](
            grad_h,
            gate,
            up,
            g_shadow,
            u_shadow,
            g_thresh,
            u_thresh,
            g_scale,
            u_scale,
            offsets,
            tile_offsets,
            x,
            dx,
            part_g,
            part_u,
            N=n,
            K=k,
            E=experts,
            BM=bm,
            BN=bn,
            BK=bk,
            NK=nk,
            num_warps=4,
        )

        def direct_ok(target: torch.Tensor | None, shadow: torch.Tensor) -> bool:
            return bool(
                target is not None
                and _DIRECT_GRAD
                and grad_h.is_cuda
                and target.is_cuda
                and target.dtype == grad_h.dtype
                and target.shape == shadow.shape
                and target.shape == (experts, n, k)
                and target.is_contiguous()
            )

        target_g = ctx.grad_target_g if direct_ok(ctx.grad_target_g, g_shadow) else None
        target_u = ctx.grad_target_u if direct_ok(ctx.grad_target_u, u_shadow) else None
        dw_g = (
            target_g
            if target_g is not None
            else torch.empty((experts, n, k), dtype=grad_h.dtype, device=x.device)
        )
        dw_u = (
            target_u
            if target_u is not None
            else torch.empty((experts, n, k), dtype=grad_h.dtype, device=x.device)
        )
        dwm, dwn, dwk = _SWIGLU_DW_TILES
        grid_dw = (experts, triton.cdiv(n, dwn), triton.cdiv(k, dwk))
        _grouped_dw_swiglu_ternary_kernel[grid_dw](
            x,
            grad_h,
            gate,
            up,
            offsets,
            dw_g,
            dw_u,
            N=n,
            K=k,
            BM=dwm,
            BN=dwn,
            BK=dwk,
            num_warps=4,
        )
        dscale_g = torch.empty((experts,), dtype=torch.float32, device=x.device)
        dscale_u = torch.empty_like(dscale_g)
        _dscale_reduce_kernel[(experts,)](
            part_g,
            part_u,
            tile_offsets,
            g_scale,
            u_scale,
            dscale_g,
            dscale_u,
            NK=nk,
            num_warps=1,
        )
        dscale_g = dscale_g.to(g_scale.dtype).reshape(g_scale.shape)
        dscale_u = dscale_u.to(u_scale.dtype).reshape(u_scale.shape)
        return (
            dx,
            None if target_g is not None else dw_g,
            None if target_u is not None else dw_u,
            None,
            None,
            dscale_g,
            dscale_u,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _TernaryGroupedGemm(torch.autograd.Function):
    """Grouped expert GEMM reading the ternary shadow with a per-expert threshold.

    Backward returns dx and the scale grad directly; the shadow grad is written
    into its pre-zeroed buffer when direct overwrite is armed, so no weight, code,
    dequantised copy or intermediate dw tensor is materialised for the step.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        shadow: torch.Tensor,
        thresh: torch.Tensor,
        scale: torch.Tensor,
        offsets: torch.Tensor,
        tile_offsets: torch.Tensor,
        max_tiles: int,
        cached: torch.Tensor | None,
    ) -> torch.Tensor:
        if cached is None:
            out = _grouped_forward_ternary(
                x, shadow, thresh, scale, offsets, tile_offsets, max_tiles
            )
        else:
            out = cached
        ctx.save_for_backward(x, shadow, thresh, scale, offsets, tile_offsets)
        ctx.max_tiles = max_tiles
        ctx.grad_target = shadow.grad if _DIRECT_GRAD else None
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x, shadow, thresh, scale, offsets, tile_offsets = ctx.saved_tensors
        grad = grad.contiguous()
        dx = _grouped_dx_ternary(grad, shadow, thresh, scale, offsets, tile_offsets, ctx.max_tiles)
        target = ctx.grad_target
        direct = (
            target is not None
            and _DIRECT_GRAD
            and grad.is_cuda
            and target.is_cuda
            and target.dtype == grad.dtype
            and target.shape == shadow.shape
            and target.shape == (offsets.shape[0] - 1, grad.shape[1], x.shape[1])
            and target.is_contiguous()
        )
        dw = (
            target
            if direct
            else torch.empty(
                (offsets.shape[0] - 1, grad.shape[1], x.shape[1]), dtype=grad.dtype, device=x.device
            )
        )
        _grouped_dw_into(x, grad, offsets, dw)
        dscale = _dscale_xdx(dx, x, offsets, scale)
        dscale = dscale.to(scale.dtype).reshape(scale.shape)
        return (
            dx,
            None if direct else dw,
            None,
            dscale,
            None,
            None,
            None,
            None,
        )


class _GroupedGemm(torch.autograd.Function):
    """Expert GEMM over contiguous per-expert segments from device offsets."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        offsets: torch.Tensor,
        tile_offsets: torch.Tensor,
        max_tiles: int,
    ) -> torch.Tensor:
        out = _grouped_forward(x, weight, offsets, tile_offsets, max_tiles)
        ctx.save_for_backward(x, weight, offsets, tile_offsets)
        ctx.max_tiles = max_tiles
        return out

    @staticmethod
    def backward(
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        x, weight, offsets, tile_offsets = ctx.saved_tensors
        grad = grad.contiguous()
        dx = _grouped_dx(grad, weight, offsets, tile_offsets, ctx.max_tiles)
        dw = _grouped_dw(x, grad, offsets)
        return dx, dw, None, None, None


class _CachedGroupedMm(torch.autograd.Function):
    """Recompute-time grouped expert GEMM from a cached forward output."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        counts: torch.Tensor,
        offsets: torch.Tensor,
        tile_offsets: torch.Tensor,
        max_tiles: int,
        cached: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight, offsets, tile_offsets)
        ctx.max_tiles = max_tiles
        return cached

    @staticmethod
    def backward(
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None, None, None]:
        x, weight, offsets, tile_offsets = ctx.saved_tensors
        grad = grad.contiguous()
        dx = _grouped_dx(grad, weight, offsets, tile_offsets, ctx.max_tiles)
        dw = _grouped_dw(x, grad, offsets)
        return dx, dw, None, None, None, None, None


def _grouped_mm_torch(x: torch.Tensor, weight: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Reference per-expert matmul for CPU / non-bf16 calls."""
    pieces = []
    start = 0
    for index, value in enumerate(counts.tolist()):
        end = start + int(value)
        if end > start:
            pieces.append(x[start:end] @ weight[index].t())
        start = end
    if not pieces:
        return x.new_zeros((x.shape[0], weight.shape[1]))
    return torch.cat(pieces, dim=0)


def _grouped_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    counts: torch.Tensor,
    offsets: torch.Tensor,
    tile_offsets: torch.Tensor,
    max_tiles: int,
) -> torch.Tensor:
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and offsets.is_cuda
        and tile_offsets.is_cuda
    ):
        return cast(
            torch.Tensor,
            _GroupedGemm.apply(x, weight, offsets, tile_offsets, max_tiles),
        )
    return _grouped_mm_torch(x, weight, counts)


#: Fixed step of the aux-loss-free load balancer. One forward moves one expert by at
#: most this much logit; 5,000 steps cannot exhaust the ±1 clamp.
BALANCE_STEP = 0.001


def _env_float(name: str, default: float, value: float | None) -> float:
    return float(os.environ.get(name, str(default))) if value is None else float(value)


def _env_int(name: str, default: int, value: int | None) -> int:
    return int(os.environ.get(name, str(default))) if value is None else int(value)


def _env_bool(name: str, default: bool, value: bool | None) -> bool:
    return (os.environ.get(name, "1" if default else "0") == "1") if value is None else bool(value)


def _env_str(name: str, default: str, value: str | None) -> str:
    return os.environ.get(name, default) if value is None else value


class _PrefixLayerNorm(torch.autograd.Function):
    """Causal prefix-mean centering + LayerNorm (no affine) in fp32, no cumsum tensor."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        mu: torch.Tensor,
        eps: float,
        sum_out: torch.Tensor | None,
        rstd_out: torch.Tensor | None,
    ) -> torch.Tensor:
        d = x.shape[-1]
        seq = x.shape[-2]
        rows = x.numel() // (seq * d)
        out_bf16 = x.dtype == torch.bfloat16
        out_dtype = torch.bfloat16 if out_bf16 else torch.float32
        centered = torch.empty(x.shape, dtype=out_dtype, device=x.device)
        if sum_out is None:
            row_sum = torch.empty((rows, d), dtype=torch.float32, device=x.device)
        else:
            row_sum = sum_out
        block_d = triton.next_power_of_2(d)
        _prefix_center_kernel[(rows, (d + 31) // 32)](
            x,
            mu.contiguous(),
            centered,
            row_sum,
            seq,
            d,
            128,
            32,
            OUT_BF16=out_bf16,
            HAS_SUM=sum_out is not None,
            num_warps=4,
        )
        tokens = rows * seq
        y = torch.empty((tokens, d), dtype=out_dtype, device=x.device)
        rstd = (
            torch.empty((tokens,), dtype=torch.float32, device=x.device)
            if rstd_out is None
            else rstd_out
        )
        cflat = centered.reshape(tokens, d)
        _prefix_ln_stats_kernel[(tokens,)](
            cflat,
            y,
            rstd,
            D=d,
            EPS=eps,
            BLOCK_D=block_d,
            OUT_BF16=out_bf16,
            num_warps=8 if block_d >= 1024 else 4,
        )
        ctx.save_for_backward(y, rstd)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        return y.view(x.shape)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        y, rstd = ctx.saved_tensors
        x_shape = ctx.x_shape
        d = x_shape[-1]
        tokens = y.shape[0]
        dy = grad.reshape(tokens, d).contiguous()
        dx = torch.empty((tokens, d), dtype=ctx.x_dtype, device=y.device)
        block_d = triton.next_power_of_2(d)
        _prefix_ln_bwd2_kernel[(tokens,)](
            y,
            dy,
            rstd,
            dx,
            D=d,
            BLOCK_D=block_d,
            OUT_BF16=ctx.x_dtype == torch.bfloat16,
            num_warps=8 if block_d >= 1024 else 4,
        )
        return dx.view(x_shape), None, None, None, None


class _CachedRouterFn(torch.autograd.Function):
    """Recompute-time router read from cached normalised input/logits with full grads."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        y: torch.Tensor,
        rstd: torch.Tensor,
        raw: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(y, rstd, y, weight)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        return raw

    @staticmethod
    def backward(
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        y, rstd, _, weight = ctx.saved_tensors
        dy, dw = _router_y_grad(grad, y, weight)
        d = ctx.x_shape[-1]
        tokens = y.shape[0]
        dx = torch.empty((tokens, d), dtype=ctx.x_dtype, device=y.device)
        block_d = triton.next_power_of_2(d)
        _prefix_ln_bwd2_kernel[(tokens,)](
            y,
            dy,
            rstd,
            dx,
            D=d,
            BLOCK_D=block_d,
            OUT_BF16=ctx.x_dtype == torch.bfloat16,
            num_warps=8 if block_d >= 1024 else 4,
        )
        return dx.view(ctx.x_shape), dw, None, None, None


def _router_linear_small(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """No-grad small-M router linear: one program per expert, weights read once."""
    m, k = x.shape
    n = weight.shape[0]
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    block_m = max(2, 1 << max(0, (m - 1).bit_length()))
    _router_gemv_kernel[(n,)](
        x,
        weight,
        out,
        m,
        k,
        n,
        BLOCK_M=block_m,
        BLOCK_K=256,
        SPLIT_X=x.dtype == torch.float32,
        num_warps=4,
    )
    return out


class _PrefixCenter(torch.autograd.Function):
    """Fused CUDA causal prefix-mean centering; backward is the cast back to x dtype."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        ctx.x_dtype = x.dtype
        d = x.shape[-1]
        s = x.shape[-2]
        rows = x.numel() // (s * d)
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        block_d = 64
        block_t = 64
        _prefix_center_kernel[(rows, (d + block_d - 1) // block_d)](
            x,
            mu.contiguous(),
            out,
            out,
            s,
            d,
            block_t,
            block_d,
            OUT_BF16=False,
            HAS_SUM=False,
            num_warps=4,
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad.to(ctx.x_dtype), None


class _RouterLinearFn(torch.autograd.Function):
    """bf16-input tensor-core router linear with fp32 accumulation and fp32 logits."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        m, k = x.shape
        n = weight.shape[0]
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        grid = (triton.cdiv(m, 64), triton.cdiv(n, 64))
        _router_fwd_kernel[grid](
            x,
            weight,
            out,
            m,
            k,
            n,
            64,
            64,
            64,
            SPLIT_X=x.dtype == torch.float32,
            num_warps=4,
        )
        ctx.save_for_backward(x, weight)
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, weight = ctx.saved_tensors
        return _router_y_grad(grad, x, weight)


def _router_y_grad(
    grad: torch.Tensor, y: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    grad = grad.contiguous()
    m, k = y.shape
    n = weight.shape[0]
    dy = torch.empty_like(y)
    grid = (triton.cdiv(m, 32), triton.cdiv(k, 128))
    _router_bwd_x_kernel[grid](
        grad,
        weight,
        dy,
        m,
        k,
        n,
        32,
        128,
        64,
        OUT_BF16=y.dtype == torch.bfloat16,
        num_warps=4,
    )
    dw = torch.empty_like(weight)
    splits = 8
    part = torch.empty((splits, n, k), dtype=torch.float32, device=y.device)
    grid_w = (triton.cdiv(n, 32), triton.cdiv(k, 128), splits)
    _router_bwd_w_kernel[grid_w](
        grad,
        y,
        part,
        m,
        k,
        n,
        splits,
        32,
        128,
        64,
        SPLIT_X=y.dtype == torch.float32,
        num_warps=4,
    )
    _router_bwd_w_reduce_kernel[(triton.cdiv(n * k, 1024),)](
        part, dw, n, k, splits, 1024, num_warps=4
    )
    return dy, dw


def _row_dot_bf16(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Deterministic per-row fp32 dot of contiguous [rows, *] tensors (y may be int8)."""
    rows = x.shape[0]
    n = x.numel() // rows
    splits = 16
    part = torch.empty((rows, splits), dtype=torch.float32, device=x.device)
    block = min(triton.next_power_of_2(max(1, n // splits)), 1024)
    _row_dot_part_kernel[(rows, splits)](
        x,
        y,
        part,
        N=n,
        SPLITS=splits,
        BLOCK=block,
        num_warps=4,
    )
    out = torch.empty((rows,), dtype=torch.float32, device=x.device)
    _row_dot_reduce_kernel[(rows,)](
        part,
        out,
        SPLITS=splits,
        BLOCK=triton.next_power_of_2(splits),
        num_warps=1,
    )
    return out


class _StackedTernary(torch.autograd.Function):
    """Top-k expert weights stacked `[E, out, in]`, ternary with a per-expert scale.

    Reads the per-step materialised weight `weight = scale * code`; backward computes
    the per-expert scale grad as `sum(grad * weight) / scale` with one fused Triton
    dot (bf16 CUDA), so recompute and backward never re-materialise or re-cast code.
    """

    @staticmethod
    def forward(
        ctx: Any,
        shadow: torch.Tensor,
        scale: torch.Tensor,
        code: torch.Tensor,
        weight: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        ctx.save_for_backward(weight, code, scale)
        ctx.grad_target = shadow.grad if _DIRECT_GRAD else None
        ctx.scale_dtype = scale.dtype
        return weight

    @staticmethod
    def backward(
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
        from . import fp4_bwd, quant

        quant.note_ste_backward()
        weight, code, scale = ctx.saved_tensors
        saved = getattr(ctx, "scale_dtype", grad.dtype)
        if (
            grad.is_cuda
            and weight.is_cuda
            and grad.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and grad.shape == weight.shape
            and (
                grad.is_contiguous() or (grad.ndim == 3 and grad.transpose(-2, -1).is_contiguous())
            )
        ):
            rows = grad.shape[0]
            if grad.is_contiguous():
                total = _row_dot_bf16(grad.reshape(rows, -1), code.reshape(rows, -1))
                dscale = total
            else:
                total = fp4_bwd.dot_bf16_rows_t(weight, grad.transpose(-2, -1))
                dscale = total / scale.to(weight.dtype).float().reshape(-1)
        else:
            dscale = torch.sum(grad * code.to(grad.dtype), dim=(-2, -1), dtype=torch.float32)
        dscale = dscale.to(saved).reshape(scale.shape)
        target = getattr(ctx, "grad_target", None)
        if (
            target is not None
            and grad.is_cuda
            and target.dtype == grad.dtype
            and target.shape == grad.shape
            and target.is_contiguous()
            and _DIRECT_GRAD
        ):
            #: Captured body: zero_grad kept a stable buffer; overwrite it here
            #: instead of letting AccumulateGrad add_ (the transpose makes the
            #: non-contiguous add_ 4x slower than a tiled copy).
            if (
                grad.ndim == 3
                and not grad.is_contiguous()
                and grad.transpose(-2, -1).is_contiguous()
            ):
                e, m, n = target.shape
                _transpose_copy3d_kernel[(e, triton.cdiv(m, 64), triton.cdiv(n, 64))](
                    grad.transpose(-2, -1), target, m, n, 64, 64, num_warps=4
                )
            else:
                target.copy_(grad)
            return None, dscale, None, None, None
        return grad, dscale, None, None, None


class _StackedInt4(torch.autograd.Function):
    """Stacked expert weights in `lowbit.NativeInt4Linear`'s group-32 E2M1 grid."""

    @staticmethod
    def forward(ctx: Any, shadow: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
        return _int4_dequant_weight(shadow, levels)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, None]:
        from . import quant

        quant.note_ste_backward()
        return grad, None


class _StackedInt4Read(torch.autograd.Function):
    """Read a cached E2M1 dequantised weight; STE sends grad to the shadow."""

    @staticmethod
    def forward(ctx: Any, shadow: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return weight

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, None]:
        from . import quant

        quant.note_ste_backward()
        return grad, None


class _StackedNvfp4(torch.autograd.Function):
    """Stacked expert weights in `lowbit.NativeNvfp4Linear`'s per-16 E4M3 grid."""

    @staticmethod
    def forward(ctx: Any, shadow: torch.Tensor) -> torch.Tensor:
        return _nvfp4_dequant_weight(shadow)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor]:
        from . import quant

        quant.note_ste_backward()
        return (grad,)


def _int4_pack_exact(
    shadow: torch.Tensor, levels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-expert packed E2M1 nibbles + group-32 scales with the dequant kernel's rounding."""
    experts, n, k = shadow.shape
    if k % 32:
        raise ValueError(f"int4 packing needs k % 32 == 0, got {k}")
    groups = k // 32
    codes = torch.empty((experts, n, k // 2), dtype=torch.uint8, device=shadow.device)
    scales = torch.empty((experts, n, groups), dtype=torch.float32, device=shadow.device)
    lv = levels.detach().to(torch.float32)
    eps = float(torch.tensor(1e-8, dtype=torch.bfloat16).item())
    for e in range(experts):
        rows = shadow[e].detach().reshape(-1, 32).float()
        amax = rows.abs().amax(dim=1, keepdim=True)
        s = (amax / 6.0).to(torch.bfloat16).to(torch.float32).clamp_min(eps)
        a = (rows / s).to(torch.bfloat16).to(torch.float32).abs()
        dist = (a.unsqueeze(-1) - lv.view(1, 1, -1)).to(torch.bfloat16).to(torch.float32).abs()
        idx = dist.argmin(dim=-1).to(torch.uint8)
        nibble = idx | ((rows < 0).to(torch.uint8) << 3)
        nibble = nibble.reshape(n, k)
        codes[e] = (nibble[:, 0::2] | (nibble[:, 1::2] << 4)).to(torch.uint8)
        scales[e] = s.reshape(n, groups)
    return codes, scales


def _int4_dequant_weight(
    shadow: torch.Tensor, levels: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    shape = shadow.shape
    if shape[-1] % 32:
        raise ValueError(
            f"stacked int4 groups of 32 need the last dimension divisible by 32, got {shape}"
        )
    from .lowbit import dequant_int4_into

    if out is not None and dequant_int4_into(shadow, levels, out):
        return out
    if out is None:
        fresh = torch.empty_like(shadow)
        if dequant_int4_into(shadow, levels, fresh):
            return fresh
    rows = shadow.reshape(-1, 32)
    scale = (rows.detach().abs().amax(dim=1, keepdim=True) / 6.0).clamp_min(1e-8)
    normalised = rows / scale
    index = (normalised.detach().abs().unsqueeze(-1) - levels.view(1, 1, -1)).abs().argmin(dim=-1)
    code = levels.expand(rows.shape[0], 32, -1).gather(2, index.unsqueeze(-1)).squeeze(-1)
    return (torch.sign(rows) * code * scale).reshape(shape)


def _nvfp4_dequant_weight(shadow: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    shape = shadow.shape
    if shape[-1] % 16:
        raise ValueError(
            f"stacked nvfp4 groups of 16 need the last dimension divisible by 16, got {shape}"
        )
    from .lowbit import _nvfp4_code, dequant_nvfp4_into

    if out is not None and dequant_nvfp4_into(shadow, out):
        return out
    if out is None:
        fresh = torch.empty_like(shadow)
        if dequant_nvfp4_into(shadow, fresh):
            return fresh
    return _nvfp4_code(shadow).to(shadow.dtype)


class _StackedExperts(nn.Module):
    """One stacked weight tensor per projection instead of `experts` small modules.

    `state_dict` keeps the per-expert key layout (`experts_list.{e}.gate.weight`,
    `...scale`), so checkpoints and warm starts round-trip against the per-expert
    storage. The optimizer and the per-parameter clip see six tensors per layer
    instead of hundreds of tiny ones.
    """

    def __init__(
        self,
        experts: int,
        in_dim: int,
        ffn: int,
        *,
        kind: str,
        act: str,
        write_std: float,
        init_seed: int,
        init_name: str,
        paired_init: bool,
    ) -> None:
        super().__init__()
        if kind not in ("linear", "ternary", "int4", "nvfp4"):
            raise ValueError(f"stacked expert kind {kind!r} is not linear, ternary, int4 or nvfp4")
        if kind == "int4" and (ffn % 32 or in_dim % 32):
            raise ValueError(
                f"stacked int4 experts need F_e and latent/d_model divisible by 32, "
                f"got {ffn}x{in_dim}"
            )
        if kind == "nvfp4" and (ffn % 16 or in_dim % 16):
            raise ValueError(
                f"stacked nvfp4 experts need F_e and latent/d_model divisible by 16, "
                f"got {ffn}x{in_dim}"
            )
        from .block import INIT_STD

        self.experts = int(experts)
        self.in_dim = int(in_dim)
        self.ffn = int(ffn)
        self.kind = kind
        self.act = act
        #: Opt-in prepare hook: quant.prepare rebuilds the ternary codes once per step
        #: (inside the captured graph) so forward recomputes do not recode E weights.
        if kind == "ternary":
            self.__dict__["_step_prepare"] = self._prepare_ternary_codes
        elif kind == "int4":
            self.__dict__["_step_prepare"] = self._prepare_int4
        elif kind == "nvfp4":
            self.__dict__["_step_prepare"] = self._prepare_nvfp4
        self.gate_weight = nn.Parameter(torch.empty(experts, ffn, in_dim))
        self.up_weight = nn.Parameter(torch.empty(experts, ffn, in_dim))
        self.down_weight = nn.Parameter(torch.empty(experts, in_dim, ffn))
        if kind == "ternary":
            #: `_StackedTernary.backward` writes these grads in place inside a
            #: captured graph, so the graph's zero_grad may skip them.
            self.gate_weight._direct_overwrite = True  # type: ignore[attr-defined]
            self.up_weight._direct_overwrite = True  # type: ignore[attr-defined]
            self.down_weight._direct_overwrite = True  # type: ignore[attr-defined]
        for index in range(experts):
            name = f"{init_name}.experts.{index}"
            with seeded_init(init_seed, name, enabled=paired_init):
                #: `gate`/`up`/`down` draw from the same sequence as `SwiGLU`'s
                #: `tsct.project` (nn.Linear kaiming draw then normal_); the paired
                #: prefix override below replaces the values, keeping capacity and
                #: stacked initial weights identical at the same seed.
                for weight, std in (
                    (self.gate_weight[index], INIT_STD),
                    (self.up_weight[index], INIT_STD),
                    (self.down_weight[index], write_std),
                ):
                    nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
                    nn.init.normal_(weight, std=std)
                if paired_init:
                    paired_normal_(
                        self.gate_weight[index],
                        seed=init_seed,
                        name=f"{name}.gate",
                        std=INIT_STD,
                        rows_vary=True,
                    )
                    paired_normal_(
                        self.up_weight[index],
                        seed=init_seed,
                        name=f"{name}.up",
                        std=INIT_STD,
                        rows_vary=True,
                    )
                    paired_normal_(
                        self.down_weight[index],
                        seed=init_seed,
                        name=f"{name}.down",
                        std=write_std,
                        rows_vary=False,
                    )
        if kind == "ternary":
            with torch.no_grad():
                self.gate_scale = nn.Parameter(self._scale_for_rms(self.gate_weight))
                self.up_scale = nn.Parameter(self._scale_for_rms(self.up_weight))
                self.down_scale = nn.Parameter(self._scale_for_rms(self.down_weight))
        elif kind == "int4":
            from .lowbit import E2M1_LEVELS

            self.register_buffer(
                "levels",
                torch.tensor(E2M1_LEVELS, dtype=self.gate_weight.dtype),
                persistent=False,
            )

    @staticmethod
    def _scale_for_rms(shadow: torch.Tensor) -> torch.Tensor:
        sd = shadow.detach()
        threshold = sd.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        code = (sd / threshold).round().clamp(-1.0, 1.0)
        code_rms = code.square().mean(dim=(-2, -1)).sqrt().clamp_min(1e-8)
        rms = sd.square().mean(dim=(-2, -1)).sqrt()
        return (rms / code_rms).reshape(-1).clone()

    def _save_to_state_dict(
        self, destination: dict[str, Any], prefix: str, keep_vars: bool
    ) -> None:
        for index in range(self.experts):
            for name, weight in (
                ("gate", self.gate_weight),
                ("up", self.up_weight),
                ("down", self.down_weight),
            ):
                value = weight[index]
                destination[f"{prefix}{index}.{name}.weight"] = (
                    value if keep_vars else value.detach()
                )
                if self.kind == "ternary":
                    scale = getattr(self, f"{name}_scale")[index]
                    destination[f"{prefix}{index}.{name}.scale"] = (
                        scale if keep_vars else scale.detach()
                    )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        expected: set[str] = set()
        for index in range(self.experts):
            for name, weight in (
                ("gate", self.gate_weight),
                ("up", self.up_weight),
                ("down", self.down_weight),
            ):
                key = f"{prefix}{index}.{name}.weight"
                expected.add(key)
                if key not in state_dict:
                    if strict:
                        missing_keys.append(key)
                else:
                    incoming = state_dict[key]
                    if incoming.shape != weight[index].shape:
                        error_msgs.append(
                            f"size mismatch for {key}: checkpoint {tuple(incoming.shape)} "
                            f"vs model {tuple(weight[index].shape)}"
                        )
                    else:
                        with torch.no_grad():
                            weight[index].copy_(incoming)
                if self.kind == "ternary":
                    scale_key = f"{prefix}{index}.{name}.scale"
                    expected.add(scale_key)
                    if scale_key not in state_dict:
                        if strict:
                            missing_keys.append(scale_key)
                    else:
                        scale = getattr(self, f"{name}_scale")[index]
                        with torch.no_grad():
                            scale.copy_(state_dict[scale_key].reshape(()))
        for key in state_dict:
            if key.startswith(prefix) and key not in expected:
                unexpected_keys.append(key)

    def _decode_pack(self, name: str, shadow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Packed per-expert codes + scale for one-token decode (built once per version)."""
        from . import packed

        cache = self.__dict__.setdefault("_decode_packed", {})
        entry = cache.get(name)
        if entry is not None and entry[0] is shadow and entry[1] == shadow._version:
            return cast(tuple[torch.Tensor, torch.Tensor], (entry[2], entry[3]))
        if self.kind == "ternary":
            codes = packed.pack_ternary(self._build_ternary_code(shadow))
            extra: torch.Tensor = getattr(self, f"{name}_scale")
        else:
            codes, extra = _int4_pack_exact(shadow, cast(torch.Tensor, self.levels))
        cache[name] = (shadow, shadow._version, codes, extra)
        return codes, extra

    def decode_gemv(self, x: torch.Tensor, name: str, expert: torch.Tensor) -> torch.Tensor:
        """[1, K] @ selected expert weight.T -> [1, N] (one packed GEMV, no full dequant)."""
        shadow = cast(torch.Tensor, getattr(self, f"{name}_weight"))
        codes, extra = self._decode_pack(name, shadow)
        n, k = int(shadow.shape[1]), int(shadow.shape[2])
        out = torch.empty((1, n), dtype=x.dtype, device=x.device)
        block_n = 64 if n >= 1024 else 32
        block_k = 64
        grid = (triton.cdiv(n, block_n),)
        if self.kind == "ternary":
            _moe_ternary_gemv_kernel[grid](
                x.reshape(-1),
                codes,
                extra,
                expert,
                out.reshape(-1),
                N=n,
                K=k,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
            )
        else:
            from . import packed

            _moe_int4_gemv_kernel[grid](
                x.reshape(-1),
                codes,
                extra,
                packed._levels(x.device),
                expert,
                out.reshape(-1),
                N=n,
                K=k,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
            )
        return out

    def decode_expert(self, x: torch.Tensor, expert: torch.Tensor) -> torch.Tensor:
        """Run the one routed top-1 expert for a single row through packed GEMVs."""
        from . import fused

        if _FUSED_DECODE and self.kind == "ternary" and self.act == "swiglu" and x.is_cuda:
            shadow_g = cast(torch.Tensor, self.gate_weight)
            shadow_u = cast(torch.Tensor, self.up_weight)
            codes_g, extra_g = self._decode_pack("gate", shadow_g)
            codes_u, extra_u = self._decode_pack("up", shadow_u)
            n_g, k_g = int(shadow_g.shape[1]), int(shadow_g.shape[2])
            n_u, k_u = int(shadow_u.shape[1]), int(shadow_u.shape[2])
            if n_g == n_u and k_g == k_u:
                out = torch.empty((1, n_g), dtype=x.dtype, device=x.device)
                block_n = 64 if n_g >= 1024 else 32
                block_k = 64
                grid = (triton.cdiv(n_g, block_n),)
                _moe_ternary_gemv_swiglu_kernel[grid](
                    x.reshape(-1),
                    codes_g,
                    codes_u,
                    extra_g,
                    extra_u,
                    expert,
                    out.reshape(-1),
                    N=n_g,
                    K=k_g,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                    num_warps=4,
                )
                return self.decode_gemv(out, "down", expert)
        gate = self.decode_gemv(x, "gate", expert)
        up = self.decode_gemv(x, "up", expert)
        hidden = fused.glu(gate, up, None, act=self.act)
        return self.decode_gemv(hidden, "down", expert)

    def _build_ternary_code(self, shadow: torch.Tensor) -> torch.Tensor:
        from . import scalars

        sd = shadow.detach()
        threshold = sd.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(scalars.scalar(1e-8, sd))
        return (sd / threshold).round().clamp(-1.0, 1.0).to(torch.int8)

    def _ternary_buffers(
        self, name: str, shadow: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Reusable code/weight/partial/threshold buffers (graph-stable pointers)."""
        bufs = self.__dict__.setdefault("_ternary_bufs", {})
        entry = bufs.get(name)
        experts = shadow.shape[0]
        width = shadow.numel() // experts
        nseg = max(1, (width + _TERNARY_SEG - 1) // _TERNARY_SEG)
        if (
            entry is None
            or entry[0] != tuple(shadow.shape)
            or entry[1] != shadow.device
            or entry[2] != width
            or entry[3] != nseg
            or (entry[5] is not None and entry[5].dtype != shadow.dtype)
            or (entry[5] is None) == _TERNARY_WEIGHT_CACHE
        ):
            code = torch.empty(shadow.shape, dtype=torch.int8, device=shadow.device)
            weight = (
                torch.empty(shadow.shape, dtype=shadow.dtype, device=shadow.device)
                if _TERNARY_WEIGHT_CACHE
                else None
            )
            part = torch.empty(experts * nseg, dtype=torch.float32, device=shadow.device)
            thresh = torch.empty(experts, dtype=shadow.dtype, device=shadow.device)
            entry = (tuple(shadow.shape), shadow.device, width, nseg, code, weight, part, thresh)
            bufs[name] = entry
        return entry[4], entry[5], entry[6], entry[7]

    def _ternary_thresholds(self, name: str, shadow: torch.Tensor, reuse: bool) -> torch.Tensor:
        """Per-expert absmean threshold bf16 buffer (graph-stable, refreshed per forward).

        `reuse=True` is the backward recompute: the forward pass already refreshed
        the buffer from the same (unchanged) weights, so the reduction is skipped.
        """
        bufs = self.__dict__.setdefault("_ternary_thresh", {})
        entry = bufs.get(name)
        experts = shadow.shape[0]
        width = shadow.numel() // experts
        nseg = max(1, (width + _TERNARY_SEG - 1) // _TERNARY_SEG)
        if (
            entry is None
            or entry[0] is not shadow
            or entry[1] != tuple(shadow.shape)
            or entry[2] != shadow.device
            or entry[3] != width
            or entry[4] != nseg
            or entry[5].dtype != shadow.dtype
        ):
            part = torch.empty(experts * nseg, dtype=torch.float32, device=shadow.device)
            thresh = torch.empty(experts, dtype=shadow.dtype, device=shadow.device)
            entry = (
                shadow,
                tuple(shadow.shape),
                shadow.device,
                width,
                nseg,
                thresh,
                part,
                shadow._version,
            )
            bufs[name] = entry
        if not reuse:
            part = entry[6]
            thresh = entry[5]
            _ternary_part_kernel[(experts, nseg)](
                shadow,
                part,
                width,
                nseg,
                SEG=_TERNARY_SEG,
                BLOCK=_TERNARY_BLOCK,
                num_warps=4,
            )
            _ternary_thresh_kernel[(experts,)](part, thresh, width, nseg, _BF16_EPS, num_warps=1)
            entry = (*entry[:7], shadow._version)
            bufs[name] = entry
        return cast(torch.Tensor, entry[5])

    def _ternary_threshold_read(
        self, name: str, shadow: torch.Tensor, recomputing: bool
    ) -> torch.Tensor:
        """Threshold for the direct grouped kernel; refresh once per forward pass.

        With the step code cache on, `quant.prepare` calls the refresh hook inside
        the captured graph and the version key lets the forward reuse it. With the
        cache off the hook is skipped, so the forward itself records the refresh
        (and the recompute reuses the buffer the forward just wrote).
        """
        from . import quant

        if recomputing:
            return self._ternary_thresholds(name, shadow, reuse=True)
        entry = self.__dict__.get("_ternary_thresh", {}).get(name)
        if (
            quant.step_code_cache_enabled()
            and entry is not None
            and entry[0] is shadow
            and entry[1] == tuple(shadow.shape)
            and entry[2] == shadow.device
            and entry[7] == shadow._version
        ):
            return cast(torch.Tensor, entry[5])
        return self._ternary_thresholds(name, shadow, reuse=False)

    def _prepare_ternary_codes(self) -> int:
        """Refresh per-expert ternary thresholds once at step top; hook for quant.prepare."""
        if self.kind != "ternary":
            return 0
        for name in ("gate", "up", "down"):
            shadow = getattr(self, f"{name}_weight")
            scale = getattr(self, f"{name}_scale")
            fast = (
                shadow.is_cuda
                and shadow.dtype == torch.bfloat16
                and shadow.is_contiguous()
                and shadow.ndim >= 2
                and shadow.shape[0] > 0
                and scale.is_cuda
                and scale.dtype in (torch.float32, torch.bfloat16)
                and scale.is_contiguous()
                and scale.numel() == shadow.shape[0]
            )
            if not fast:
                cache = self.__dict__.setdefault("_ternary_codes", {})
                cache[name] = (shadow, shadow._version, self._build_ternary_code(shadow))
                weights = self.__dict__.setdefault("_ternary_weights", {})
                entry = weights.get(name)
                if entry is not None:
                    weights[name] = (entry[0], -1, entry[2], -1, entry[4], entry[5])
                continue
            self._ternary_thresholds(name, shadow, reuse=False)
        return 3

    def _prepare_int4(self) -> int:
        """Mark the dequantised int4 read stale so prepare rebuilds it in-graph."""
        weights = self.__dict__.get("_int4_weights")
        if weights:
            for name, entry in list(weights.items()):
                weights[name] = (entry[0], -1, entry[2])
        return 0

    def _prepare_nvfp4(self) -> int:
        """Mark the dequantised nvfp4 read stale so prepare rebuilds it in-graph."""
        weights = self.__dict__.get("_nvfp4_weights")
        if weights:
            for name, entry in list(weights.items()):
                weights[name] = (entry[0], -1, entry[2])
        return 0

    def _ternary_code(self, name: str, shadow: torch.Tensor) -> torch.Tensor:
        from . import quant

        cache = self.__dict__.setdefault("_ternary_codes", {})
        entry = cache.get(name)
        if entry is not None and entry[0] is shadow and entry[1] == shadow._version:
            return cast(torch.Tensor, entry[2])
        new_code = self._build_ternary_code(shadow)
        code = new_code
        if (
            entry is not None
            and entry[0] is shadow
            and entry[2].shape == new_code.shape
            and entry[2].dtype == new_code.dtype
            and entry[2].device == new_code.device
        ):
            with torch.no_grad():
                entry[2].copy_(new_code)
            code = cast(torch.Tensor, entry[2])
        if quant.step_code_cache_enabled():
            cache[name] = (shadow, shadow._version, code)
        return code

    def effective_weights(
        self, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read the three projection weights at `dtype` with the quant STE."""
        if self.kind == "linear":
            return (
                self.gate_weight.to(dtype),
                self.up_weight.to(dtype),
                self.down_weight.to(dtype),
            )
        if self.kind == "ternary":

            def ternary(shadow: torch.Tensor, scale: torch.Tensor, name: str) -> torch.Tensor:
                code = self._ternary_code(name, shadow)
                if not _TERNARY_WEIGHT_CACHE:
                    #: Transient dequant: one projection at a time (85 MiB at 2B E216)
                    #: instead of a 3.56 GiB persistent bf16 cache.
                    if (
                        shadow.is_cuda
                        and dtype == torch.bfloat16
                        and code.dtype == torch.int8
                        and code.is_contiguous()
                        and scale.is_cuda
                        and scale.is_contiguous()
                        and scale.numel() == shadow.shape[0]
                    ):
                        experts = shadow.shape[0]
                        width = shadow.numel() // experts
                        weight = torch.empty(shadow.shape, dtype=dtype, device=shadow.device)
                        _ternary_dequant_kernel[
                            (experts, (width + _TERNARY_BLOCK - 1) // _TERNARY_BLOCK)
                        ](
                            code,
                            scale,
                            weight,
                            width,
                            BLOCK=_TERNARY_BLOCK,
                            num_warps=4,
                        )
                    else:
                        with torch.no_grad():
                            weight = scale.to(dtype).reshape(-1, 1, 1) * code.to(dtype)
                    return cast(
                        torch.Tensor, _StackedTernary.apply(shadow, scale, code, weight, dtype)
                    )
                cache = self.__dict__.setdefault("_ternary_weights", {})
                entry = cache.get(name)
                if (
                    entry is not None
                    and entry[0] is shadow
                    and entry[1] == shadow._version
                    and entry[2] is scale
                    and entry[3] == scale._version
                    and entry[4] == dtype
                ):
                    weight = cast(torch.Tensor, entry[5])
                else:
                    existing: torch.Tensor | None = (
                        None if entry is None else cast(torch.Tensor, entry[5])
                    )
                    with torch.no_grad():
                        if (
                            existing is not None
                            and existing.shape == shadow.shape
                            and existing.dtype == dtype
                            and existing.device == shadow.device
                        ):
                            torch.mul(
                                scale.to(dtype).reshape(-1, 1, 1), code.to(dtype), out=existing
                            )
                            weight = existing
                        else:
                            weight = scale.to(dtype).reshape(-1, 1, 1) * code.to(dtype)
                    cache[name] = (shadow, shadow._version, scale, scale._version, dtype, weight)
                return cast(torch.Tensor, _StackedTernary.apply(shadow, scale, code, weight, dtype))

            return (
                ternary(self.gate_weight, self.gate_scale, "gate"),
                ternary(self.up_weight, self.up_scale, "up"),
                ternary(self.down_weight, self.down_scale, "down"),
            )

        if self.kind == "nvfp4":

            def nvfp4(name: str, shadow: torch.Tensor) -> torch.Tensor:
                if not _NVFP4_WEIGHT_CACHE:
                    if not torch.is_grad_enabled() and not self.training:
                        #: Inference/decode: keep the bf16 dequantised stack (75 MiB
                        #: at 64x1024x192) across tokens while the shadow version holds.
                        cache = self.__dict__.setdefault("_nvfp4_infer", {})
                        entry = cache.get(name)
                        if (
                            entry is not None
                            and entry[0] is shadow
                            and entry[1] == shadow._version
                            and entry[2].shape == shadow.shape
                            and entry[2].dtype == shadow.dtype
                            and entry[2].device == shadow.device
                        ):
                            weight = cast(torch.Tensor, entry[2])
                        else:
                            existing_infer = None if entry is None else cast(torch.Tensor, entry[2])
                            if (
                                existing_infer is not None
                                and existing_infer.shape == shadow.shape
                                and existing_infer.dtype == shadow.dtype
                                and existing_infer.device == shadow.device
                            ):
                                weight = _nvfp4_dequant_weight(shadow, out=existing_infer)
                                if weight is not existing_infer:
                                    existing_infer.copy_(weight)
                                    weight = existing_infer
                            else:
                                weight = _nvfp4_dequant_weight(shadow)
                            cache[name] = (shadow, shadow._version, weight)
                        out = weight
                        return out if out.dtype == dtype else out.to(dtype)
                    out = cast(torch.Tensor, _StackedNvfp4.apply(shadow))
                    return out if out.dtype == dtype else out.to(dtype)
                cache = self.__dict__.setdefault("_nvfp4_weights", {})
                entry = cache.get(name)
                if entry is not None and entry[0] is shadow and entry[1] == shadow._version:
                    weight = cast(torch.Tensor, entry[2])
                else:
                    with torch.no_grad():
                        existing: torch.Tensor | None = (
                            None if entry is None else cast(torch.Tensor, entry[2])
                        )
                        if (
                            existing is not None
                            and existing.shape == shadow.shape
                            and existing.dtype == shadow.dtype
                            and existing.device == shadow.device
                        ):
                            weight = _nvfp4_dequant_weight(shadow, out=existing)
                            if weight is not existing:
                                existing.copy_(weight)
                                weight = existing
                        else:
                            weight = _nvfp4_dequant_weight(shadow)
                    cache[name] = (shadow, shadow._version, weight)
                out = cast(torch.Tensor, _StackedInt4Read.apply(shadow, weight))
                return out if out.dtype == dtype else out.to(dtype)

            return (
                nvfp4("gate", self.gate_weight),
                nvfp4("up", self.up_weight),
                nvfp4("down", self.down_weight),
            )

        def int4(name: str, shadow: torch.Tensor) -> torch.Tensor:
            if not _INT4_WEIGHT_CACHE:
                with torch.no_grad():
                    weight = _int4_dequant_weight(shadow, cast(torch.Tensor, self.levels))
                out = cast(torch.Tensor, _StackedInt4Read.apply(shadow, weight))
                return out if out.dtype == dtype else out.to(dtype)
            cache = self.__dict__.setdefault("_int4_weights", {})
            entry = cache.get(name)
            if entry is not None and entry[0] is shadow and entry[1] == shadow._version:
                weight = cast(torch.Tensor, entry[2])
            else:
                with torch.no_grad():
                    existing: torch.Tensor | None = (
                        None if entry is None else cast(torch.Tensor, entry[2])
                    )
                    if (
                        existing is not None
                        and existing.shape == shadow.shape
                        and existing.dtype == shadow.dtype
                        and existing.device == shadow.device
                    ):
                        weight = _int4_dequant_weight(
                            shadow, cast(torch.Tensor, self.levels), out=existing
                        )
                        if weight is not existing:
                            existing.copy_(weight)
                            weight = existing
                    else:
                        weight = _int4_dequant_weight(shadow, cast(torch.Tensor, self.levels))
                cache[name] = (shadow, shadow._version, weight)
            out = cast(torch.Tensor, _StackedInt4Read.apply(shadow, weight))
            return out if out.dtype == dtype else out.to(dtype)

        return (
            int4("gate", self.gate_weight),
            int4("up", self.up_weight),
            int4("down", self.down_weight),
        )

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Any:
        """Keep ternary scales fp32 under a bf16 model cast, like the per-expert read."""
        result = super()._apply(fn, recurse)  # type: ignore[no-untyped-call]
        self.__dict__.pop("_ternary_codes", None)  # moved/staged tensors invalidate codes
        self.__dict__.pop("_ternary_weights", None)
        self.__dict__.pop("_ternary_bufs", None)
        self.__dict__.pop("_ternary_thresh", None)
        self.__dict__.pop("_int4_weights", None)
        self.__dict__.pop("_nvfp4_weights", None)
        self.__dict__.pop("_nvfp4_infer", None)
        if self.kind == "ternary":
            for name in ("gate_scale", "up_scale", "down_scale"):
                scale = getattr(self, name)
                if scale.dtype in (torch.float16, torch.bfloat16):
                    with torch.no_grad():
                        scale.data = scale.data.float()
        return result


class MoEFFN(nn.Module):
    """`shared + top-k experts`; shared at `d_ffn`, routed at `expert_ffn` (0 => `d_ffn`)."""

    balance_bias: torch.Tensor
    expert_hits: torch.Tensor
    pending_hits: torch.Tensor
    _pending_margins: torch.Tensor | None
    router_mean: torch.Tensor
    router_mean_ready: torch.Tensor
    pending_router_mean: torch.Tensor
    _qb_tick: torch.Tensor
    _sg_step: torch.Tensor
    load_ema: torch.Tensor
    dropped: torch.Tensor
    last_aux: tuple[torch.Tensor, float] | None

    def __init__(
        self,
        d_model: int,
        d_ffn: int,
        *,
        experts: int,
        top_k: int = 2,
        shared: int = 1,
        act: str = "swiglu",
        write_std: float,
        dispatch: str = "eager",
        capacity: int = 0,
        expert_ffn: int = 0,
        sg_top1: bool = False,
        aux_alpha: float = 0.0,
        static_route: bool = False,
        latent: int = 0,
        init_seed: int = 0,
        init_name: str = "moe",
        paired_init: bool = False,
        weight_qat: str = "none",
        router_mean_beta: float | None = None,
        sg_controller: str | None = None,
        sinkhorn_t: float | None = None,
        sinkhorn_iters: int | None = None,
        sg_cosine: bool | None = None,
        sg_no_ln: bool | None = None,
        sg_temp: float | None = None,
        qb_ema: float | None = None,
        qb_every: int | None = None,
        sign_eta: float | None = None,
        sign_eta_min: float | None = None,
        eta_decay_steps: float | None = None,
        eta_sqrt_scale: float | None = None,
        bias_soft: bool | None = None,
        bias_decay: float | None = None,
        floor_alpha: float | None = None,
        floor_kick: float | None = None,
        floor_ema: float | None = None,
    ) -> None:
        """Build the shared expert, the routed experts and the router."""
        super().__init__()
        if experts < 1:
            raise ValueError(f"moe_experts={experts} needs at least one expert")
        if not 1 <= top_k <= experts:
            raise ValueError(f"moe_topk={top_k} is outside [1, {experts}]")
        if sg_top1 and top_k not in (1, 2):
            raise ValueError(f"sg_top1 supports top-1 or top-2: top_k={top_k} is not 1 or 2")
        if sg_top1 and experts < top_k + 1:
            raise ValueError(
                f"sg_top1 needs at least {top_k + 1} experts (QB margins read top-{top_k + 1}), "
                f"got experts={experts}"
            )
        if expert_ffn < 0:
            raise ValueError(f"moe_expert_ffn={expert_ffn} must be >= 0 (0 means d_ffn={d_ffn})")
        if not (0.0 <= aux_alpha < float("inf")):
            raise ValueError(f"aux_alpha={aux_alpha} must be finite and >= 0")
        if aux_alpha > 0.0 and not sg_top1:
            raise ValueError("aux_alpha > 0 needs sg_top1=True")
        if latent < 0:
            raise ValueError(f"latent={latent} must be >= 0 (0 disables the latent path)")
        if latent > d_model:
            raise ValueError(f"latent={latent} cannot exceed d_model={d_model}")
        if latent and not sg_top1:
            raise ValueError("latent routed experts need sg_top1=True for the QB controller")
        if latent and expert_ffn <= 0:
            raise ValueError("latent routed experts need expert_ffn > 0 (width in latent space)")
        if latent and static_route:
            raise ValueError("latent routed experts cannot use static_route")
        #: Imported here because `block` imports this module at load time.
        from .block import RMSNorm, SwiGLU

        self.d_model = int(d_model)
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.latent = int(latent)
        #: Set by `DecodeSession` for causal prefix-mean parity across decode steps:
        #: owner -> pass -> (running sum of router inputs, token count).
        self._decode_prefix: dict[Any, dict[int, tuple[torch.Tensor, torch.Tensor]]] | None = None
        self._decode_owner: Any = None
        self._decode_pass = 0
        if dispatch not in ("eager", "capacity", "stacked", "overflow"):
            raise ValueError(
                f"dispatch={dispatch!r} is not eager, capacity or stacked (or overflow)"
            )
        self.dispatch = dispatch
        self.capacity = int(capacity)
        self.expert_ffn = int(expert_ffn) or int(d_ffn)
        self.sg_top1 = bool(sg_top1)
        self.aux_alpha = float(aux_alpha)
        self.static_route = bool(static_route)
        self.last_aux = None
        self._route_ids: torch.Tensor | None = None
        self.shared: SwiGLU | None = None
        if shared:
            with seeded_init(init_seed, f"{init_name}.shared", enabled=paired_init):
                self.shared = SwiGLU(
                    d_model,
                    d_ffn,
                    act=act,
                    write_std=write_std,
                    init_seed=init_seed,
                    init_name=f"{init_name}.shared",
                    paired_init=paired_init,
                )
        self.down_proj: nn.Linear | None = None
        self.up_proj: nn.Linear | None = None
        self.latent_norm: RMSNorm | None = None
        if self.latent:
            with seeded_init(init_seed, f"{init_name}.latent", enabled=paired_init):
                self.down_proj = nn.Linear(d_model, self.latent, bias=False)
                nn.init.normal_(self.down_proj.weight, std=0.02)
                self.up_proj = nn.Linear(self.latent, d_model, bias=False)
                nn.init.normal_(self.up_proj.weight, std=write_std)
            self.latent_norm = RMSNorm(self.latent)
        expert_dim = self.latent or d_model
        if dispatch in ("stacked", "overflow"):
            kinds = {
                "none": "linear",
                "ternary_native": "ternary",
                "int4_native": "int4",
                "nvfp4": "nvfp4",
            }
            if weight_qat not in kinds:
                raise ValueError(f"weight_qat={weight_qat!r} has no stacked expert read")
            self.experts_list = cast(
                Any,
                _StackedExperts(
                    experts,
                    expert_dim,
                    self.expert_ffn,
                    kind=kinds[weight_qat],
                    act=act,
                    write_std=write_std,
                    init_seed=init_seed,
                    init_name=init_name,
                    paired_init=paired_init,
                ),
            )
        else:
            experts_list: list[SwiGLU] = []
            for index in range(experts):
                with seeded_init(init_seed, f"{init_name}.experts.{index}", enabled=paired_init):
                    experts_list.append(
                        SwiGLU(
                            expert_dim,
                            self.expert_ffn,
                            act=act,
                            write_std=write_std,
                            init_seed=init_seed,
                            init_name=f"{init_name}.experts.{index}",
                            paired_init=paired_init,
                        )
                    )
            self.experts_list = nn.ModuleList(experts_list)
        if not self.static_route:
            with seeded_init(init_seed, f"{init_name}.router", enabled=paired_init):
                self.router = nn.Linear(d_model, experts, bias=False)
                nn.init.normal_(self.router.weight, std=0.02)
        else:
            self.router = None  # type: ignore[assignment]
        if self.sg_top1:
            #: Equal row norms: ternary codes stay ±1, so every expert's initial logit
            #: variance is identical and top-1 selection starts uniform across experts
            #: instead of favouring rows whose random draw happened to have larger norm.
            with torch.no_grad():
                self.router.weight.copy_(torch.sign(self.router.weight) * 0.02)
        #: SG-Top1's calibrated selection bias is part of the learned routing state and
        #: must survive a checkpoint reload; the legacy path keeps its old state-dict keys.
        self.register_buffer("balance_bias", torch.zeros(experts), persistent=self.sg_top1)
        self.register_buffer("expert_hits", torch.zeros(experts), persistent=False)
        self.register_buffer("pending_hits", torch.zeros(experts), persistent=False)
        #: Quantile Balancing keeps the previous training forward's margins here and
        #: writes them in place so a captured replay reads the address the graph
        #: records. Plain attribute: a buffer with a dynamic first-forward shape would
        #: break the graph's pre-warmup buffer snapshot restore.
        self._pending_margins = None
        self._has_pending_margins = False
        self._router_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._grouped_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._last_router_sum: torch.Tensor | None = None
        self._last_router_rstd: torch.Tensor | None = None
        #: Causal running mean of the hidden state (past batches only): subtracted
        #: before the per-token LayerNorm so the shared hidden direction cannot make
        #: top-k selection collapse, without mixing tokens inside one sequence.
        #: Persistent routing state for SG-Top1 (saved in state_dict, fp32); the
        #: default path keeps its historical keys (non-persistent buffers only).
        self.register_buffer(
            "router_mean", torch.zeros(d_model, dtype=torch.float32), persistent=self.sg_top1
        )
        self.register_buffer(
            "router_mean_ready",
            torch.zeros((), dtype=torch.float32),
            persistent=self.sg_top1,
        )
        self.register_buffer(
            "pending_router_mean", torch.zeros(d_model, dtype=torch.float32), persistent=False
        )
        self._has_pending_router_mean = False
        #: Explicit controller knobs (config fields in a training run; direct MoEFFN
        #: callers may still omit them and inherit the env/default diagnostic values).
        self._router_mean_beta = _env_float("DORMOUSE_ROUTER_MEAN_BETA", 0.1, router_mean_beta)
        self._sg_controller = _env_str("DORMOUSE_SG_CTRL", "qb", sg_controller)
        self._sinkhorn_t = _env_float("DORMOUSE_SINKHORN_T", 1.0, sinkhorn_t)
        self._sinkhorn_iters = _env_int("DORMOUSE_SINKHORN_ITERS", 5, sinkhorn_iters)
        self._sg_cosine = _env_bool("DORMOUSE_SG_COSINE", False, sg_cosine)
        self._sg_no_ln = _env_bool("DORMOUSE_SG_NO_LN", False, sg_no_ln)
        self._sg_temp = _env_float("DORMOUSE_SG_TEMP", 1.0, sg_temp)
        self._qb_ema = _env_float("DORMOUSE_QB_EMA", 1.0, qb_ema)
        self._qb_every = _env_int("DORMOUSE_QB_EVERY", 1, qb_every)
        self._sign_eta = _env_float("DORMOUSE_SIGN_ETA", 0.01, sign_eta)
        self._sign_eta_min = (
            float(os.environ.get("DORMOUSE_SIGN_ETA_MIN", str(self._sign_eta)))
            if sign_eta_min is None
            else float(sign_eta_min)
        )
        self._eta_decay_steps = _env_float("DORMOUSE_ETA_DECAY_STEPS", 0.0, eta_decay_steps)
        self._eta_sqrt_scale = _env_float("DORMOUSE_ETA_SQRT_SCALE", 0.0, eta_sqrt_scale)
        self._soft_clamp = _env_bool("DORMOUSE_BIAS_SOFT", False, bias_soft)
        self._bias_decay = _env_float("DORMOUSE_BIAS_DECAY", 1.0, bias_decay)
        self._floor_alpha = _env_float("DORMOUSE_FLOOR_ALPHA", 0.0, floor_alpha)
        self._floor_kick = _env_float("DORMOUSE_FLOOR_KICK", 0.05, floor_kick)
        self._floor_ema = _env_float("DORMOUSE_FLOOR_EMA", 0.9, floor_ema)
        #: Transient controller bookkeeping (`_qb_tick` phase, `_sg_step` sign
        #: controller count, `load_ema` load average) is not persisted in the
        #: state dict and not cleared by `clear_pending_balance`; a resumed run
        #: restarts the counters from their construction values.
        self.register_buffer("_qb_tick", torch.zeros((), dtype=torch.int64), persistent=False)
        self.register_buffer("_sg_step", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer(
            "load_ema",
            torch.full((experts,), 1.0 / experts, dtype=torch.float32),
            persistent=False,
        )
        #: Assignments past the fixed capacity, summed over forwards; zero is the proof
        #: that capacity dispatch read the same set the eager gather would have.
        self.register_buffer("dropped", torch.zeros((), dtype=torch.long), persistent=False)
        self.track_usage = True

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Any:
        """Keep SG-Top1's routing controller buffers in fp32 under a bf16 model cast.

        `model.to(torch.bfloat16)` would round the 0.001 sign step to zero around
        ±0.5, freezing the selection bias and collapsing routing; the legacy path keeps
        its historical dtype and state-dict keys.
        """
        result = super()._apply(fn, recurse)  # type: ignore[no-untyped-call]
        if self.sg_top1:
            for name in (
                "balance_bias",
                "pending_hits",
                "expert_hits",
                "router_mean",
                "router_mean_ready",
                "pending_router_mean",
                "_qb_tick",
                "_sg_step",
                "load_ema",
            ):
                buf = self._buffers.get(name)
                if buf is not None and buf.dtype in (torch.float16, torch.bfloat16):
                    self._buffers[name] = buf.float()
        return result

    def enable_decode_prefix(self, owner: Any, batch: int, passes: int, dtype: torch.dtype) -> None:
        """Track the running prefix mean per pass for a `DecodeSession`."""
        device = self.router_mean.device
        work_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        if self._decode_prefix is None:
            self._decode_prefix = {}
        self._decode_prefix[owner] = {
            index: (
                torch.zeros(batch, self.d_model, device=device, dtype=work_dtype),
                torch.zeros(batch, 1, device=device, dtype=work_dtype),
            )
            for index in range(passes)
        }
        self._decode_owner = owner
        self._decode_pass = 0

    def _zero_decode_prefix(self, owner: Any) -> None:
        states = None if self._decode_prefix is None else self._decode_prefix.get(owner)
        if states is not None:
            for total, count in states.values():
                total.zero_()
                count.zero_()

    def release_decode_prefix(self, owner: Any) -> None:
        """Drop a finished `DecodeSession`'s prefix state (weakref finalizer)."""
        if self._decode_prefix is not None:
            self._decode_prefix.pop(owner, None)
            if not self._decode_prefix:
                self._decode_prefix = None
        if self._decode_owner is owner:
            self._decode_owner = None

    def _router_input(self, x: torch.Tensor) -> torch.Tensor:
        """SG-Top1 causal router input: prefix-mean centring + per-token LayerNorm.

        Sequence position t subtracts the mean over strictly earlier tokens of the
        same sequence (cumsum shifted by one; document boundaries are leading dims
        because packed docs arrive as separate rows). Token 0 subtracts the global
        EMA `router_mean`. The prefix is detached: selection is causal, and the
        gate gradient still reaches the current token's features. In a DecodeSession
        the per-pass running sum/count makes a one-token step see the same prefix
        mean as the full prefill window; token 0 still falls back to router_mean.
        """
        d_model = x.shape[-1]
        decode_states = (
            None if self._decode_prefix is None else self._decode_prefix.get(self._decode_owner)
        )
        prefilling = (
            decode_states is not None
            and x.dtype == torch.bfloat16
            and x.ndim >= 2
            and x.shape[-2] > 1
        )
        if (
            x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and x.ndim >= 2
            and x.is_contiguous()
            and (decode_states is None or prefilling)
        ):
            if self._sg_no_ln:
                self._last_router_sum = None
                self._last_router_rstd = None
                if decode_states is not None:
                    #: The no-ln path has no fused sum buffer; roll the decode prefix
                    #: counters forward from the plain token sum so the first decode
                    #: step continues the prefill instead of dropping it.
                    seq = x.shape[-2]
                    rows = x.numel() // (seq * d_model)
                    with torch.no_grad():
                        st_total, st_count = decode_states[self._decode_pass]
                        st_total.reshape(rows, d_model).add_(
                            x.reshape(rows, seq, d_model).float().sum(dim=1)
                        )
                        st_count.reshape(rows, 1).add_(seq)
                return cast(torch.Tensor, _PrefixCenter.apply(x, self.router_mean))
            if x.dtype in (torch.bfloat16, torch.float32):
                seq = x.shape[-2]
                rows = x.numel() // (seq * d_model)
                tokens = rows * seq
                bufs = self.__dict__.setdefault("_router_sum_bufs", {})
                key = (x.device, rows, d_model)
                sum_buf = bufs.get(key)
                if sum_buf is None:
                    sum_buf = torch.empty((rows, d_model), dtype=torch.float32, device=x.device)
                    bufs[key] = sum_buf
                rstd_bufs = self.__dict__.setdefault("_router_rstd_bufs", {})
                rkey = (x.device, tokens)
                rstd_buf = rstd_bufs.get(rkey)
                if rstd_buf is None:
                    rstd_buf = torch.empty((tokens,), dtype=torch.float32, device=x.device)
                    rstd_bufs[rkey] = rstd_buf
                self._last_router_sum = sum_buf
                self._last_router_rstd = rstd_buf
                y = _PrefixLayerNorm.apply(x, self.router_mean, 1e-5, sum_buf, rstd_buf)
                if decode_states is not None:
                    #: The fused prefill leaves its exact row sum in `sum_buf`; roll the
                    #: decode prefix counters forward so the first step continues it.
                    with torch.no_grad():
                        st_total, st_count = decode_states[self._decode_pass]
                        st_total.reshape(rows, d_model).add_(sum_buf)
                        st_count.reshape(rows, 1).add_(seq)
                return cast(torch.Tensor, y)
            self._last_router_sum = None
            self._last_router_rstd = None
            centered = cast(torch.Tensor, _PrefixCenter.apply(x, self.router_mean))
            return F.layer_norm(centered, (d_model,), eps=1e-5)
        if (
            decode_states is not None
            and not prefilling
            and not self._sg_no_ln
            and x.is_cuda
            and x.ndim >= 2
            and x.shape[-2] == 1
            and x.is_contiguous()
            and x.dtype in (torch.bfloat16, torch.float32)
        ):
            total, count = decode_states[self._decode_pass]
            rows = x.numel() // d_model
            if (
                total.shape[0] == rows
                and count.shape[0] == rows
                and self.router_mean.shape == (d_model,)
                and self.router_mean.is_contiguous()
                and (
                    x.dtype == torch.float32
                    or (total.dtype == torch.float32 and count.dtype == torch.float32)
                )
            ):
                self._last_router_sum = None
                self._last_router_rstd = None
                out = torch.empty_like(x)
                _router_decode_norm_kernel[(rows,)](
                    x,
                    self.router_mean,
                    total,
                    count,
                    out,
                    D=d_model,
                    BLOCK=triton.next_power_of_2(d_model),
                    BF16_CAST=x.dtype == torch.bfloat16,
                    EPS=1e-5,
                    num_warps=8,
                )
                return out
        self._last_router_sum = None
        self._last_router_rstd = None
        work_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        xf = x.to(work_dtype)
        with torch.no_grad():
            det = xf.detach()
            mu = self.router_mean.to(device=xf.device, dtype=xf.dtype)
            if det.ndim == 1:
                prefix = mu
            elif decode_states is not None:
                total, count = decode_states[self._decode_pass]
                rows_shape = det.shape[:-2]
                rows = math.prod(rows_shape) if rows_shape else 1
                seq = det.shape[-2]
                flat = det.reshape(rows, seq, d_model)
                total = total.reshape(rows, 1, d_model)
                count = count.reshape(rows, 1, 1)
                first = torch.where(
                    count > 0,
                    total / count.clamp_min(1.0),
                    mu.view(1, 1, d_model).expand(rows, 1, d_model),
                )
                if seq == 1:
                    prefix = first
                else:
                    local = torch.cumsum(flat[:, :-1, :], dim=1)
                    denom = torch.arange(1, seq, device=det.device, dtype=det.dtype).view(
                        1, seq - 1, 1
                    )
                    rest = (total + local) / (count + denom)
                    prefix = torch.cat((first, rest), dim=1)
                prefix = prefix.reshape(*rows_shape, seq, d_model)
                st_total, st_count = decode_states[self._decode_pass]
                st_total.reshape(rows, d_model).add_(flat.sum(dim=1))
                st_count.reshape(rows, 1).add_(seq)
            else:
                first = mu.view(*([1] * (det.ndim - 1)), d_model).expand(
                    *det.shape[:-2], 1, d_model
                )
                if det.shape[-2] == 1:
                    prefix = first
                else:
                    cum = torch.cumsum(det[..., :-1, :], dim=-2)
                    denom = torch.arange(1, det.shape[-2], device=det.device, dtype=det.dtype).view(
                        *([1] * (det.ndim - 2)), det.shape[-2] - 1, 1
                    )
                    prefix = torch.cat((first, cum / denom), dim=-2)
        centered = xf - prefix
        if self._sg_no_ln:
            return centered
        if decode_states is not None and x.dtype == torch.bfloat16:
            #: Match the fused kernel's bf16-centre store + bf16 normalised output.
            centered = centered.to(torch.bfloat16).to(torch.float32)
            return F.layer_norm(centered, (d_model,), eps=1e-5).to(torch.bfloat16)
        return F.layer_norm(centered, (d_model,), eps=1e-5)

    def _router_logits(self, x: torch.Tensor) -> torch.Tensor:
        """SG-Top1 router logits [tokens, experts]; low-precision router runs in fp32."""
        weight = self.router.weight
        d_model = x.shape[-1]
        fast_cuda = (
            not self._sg_cosine
            and not self._sg_no_ln
            and x.is_cuda
            and x.ndim >= 2
            and x.is_contiguous()
            and x.dtype in (torch.bfloat16, torch.float32)
            and (self._decode_prefix is None or self._decode_prefix.get(self._decode_owner) is None)
            and weight.is_cuda
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
        )
        if fast_cuda and _recomputing():
            cache = getattr(self, "_router_cache", None)
            if cache is not None:
                y_c, rstd_c, raw_c = cache
                tokens = x.numel() // d_model
                if (
                    y_c.shape == (tokens, d_model)
                    and y_c.dtype == x.dtype
                    and y_c.device == x.device
                    and raw_c.shape == (tokens, weight.shape[0])
                    and raw_c.device == x.device
                    and rstd_c.numel() == tokens
                ):
                    return cast(
                        torch.Tensor,
                        _CachedRouterFn.apply(x, weight, y_c, rstd_c, raw_c),
                    )
        y = self._router_input(x)
        routed_in = y.reshape(-1, d_model)
        if self._sg_cosine:
            with torch.autocast(device_type=routed_in.device.type, enabled=False):
                xc = F.normalize(routed_in.float(), dim=-1)
                w = F.normalize(weight.float(), dim=-1)
                return F.linear(xc, w)
        if weight.dtype in (torch.float16, torch.bfloat16):
            if (
                routed_in.is_cuda
                and weight.is_cuda
                and weight.dtype == torch.bfloat16
                and routed_in.dtype in (torch.bfloat16, torch.float32)
                and routed_in.is_contiguous()
                and weight.is_contiguous()
            ):
                if not torch.is_grad_enabled() and routed_in.shape[0] <= 32:
                    raw = _router_linear_small(routed_in, weight)
                else:
                    raw = cast(torch.Tensor, _RouterLinearFn.apply(routed_in, weight))
                rstd = getattr(self, "_last_router_rstd", None)
                if (
                    self.training
                    and not _recomputing()
                    and rstd is not None
                    and rstd.shape[0] == routed_in.shape[0]
                    and routed_in.dtype == x.dtype
                ):
                    self._router_cache = cast(
                        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                        _cache_tuple(
                            getattr(self, "_router_cache", None),
                            (routed_in, rstd, raw),
                        ),
                    )
                return raw
            with torch.autocast(device_type=routed_in.device.type, enabled=False):
                return F.linear(routed_in.float(), weight.float())
        return cast(torch.Tensor, self.router(routed_in))

    def _column_quantile(self, values: torch.Tensor, q: float) -> torch.Tensor:
        """Linear-interpolated column quantile via kthvalue on the transposed layout.

        `torch.quantile(dim=0)` sorts every 8192-row column; kthvalue on contiguous
        [experts, tokens] rows only selects the two bracketing order statistics and
        reproduces quantile's linear interpolation exactly.
        """
        n = values.shape[0]
        if n == 0:
            return values.new_zeros(values.shape[1])
        pos = q * (n - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        rows = values.t().contiguous()
        if (
            _FUSED_COLQ
            and values.is_cuda
            and values.dtype == torch.float32
            and values.ndim == 2
            and values.is_contiguous()
            and values.shape[1] <= 256
            and 1 <= n <= 65536
        ):
            out = torch.empty((values.shape[1],), dtype=torch.float32, device=values.device)
            _column_kth_pair_kernel[(values.shape[1],)](
                rows,
                out,
                n,
                lo,
                hi,
                float(pos - lo),
                BLOCK=1024,
                num_warps=4,
            )
            return out
        v_lo = torch.kthvalue(rows, lo + 1, dim=-1).values
        if hi == lo:
            return v_lo
        v_hi = torch.kthvalue(rows, hi + 1, dim=-1).values
        return v_lo + (v_hi - v_lo) * (pos - lo)

    def _pick(self, scores: torch.Tensor) -> torch.Tensor:
        """Selection indices `[tokens, top_k]`; top-1 keeps argmax's tie break."""
        if self.top_k == 1:
            return scores.argmax(dim=-1, keepdim=True)
        return scores.topk(self.top_k, dim=-1).indices

    def _counts(self, ids: torch.Tensor) -> torch.Tensor:
        """Histogram of expert ids as int64, fixed shape `experts`.

        `torch.bincount` copies its `minlength` through the host and refuses a CUDA
        capture; `index_add_` into a fixed buffer is the same count with a fixed launch.
        int64 keeps capacity overflow exact past float32's 2^24 assignment limit.
        """
        if (
            ids.is_cuda
            and ids.dtype == torch.long
            and ids.is_contiguous()
            and ids.ndim == 1
            and self.experts <= 256
        ):
            counts = torch.empty(self.experts, dtype=torch.long, device=ids.device)
            _counts_hist_kernel[(1,)](
                ids,
                counts,
                ids.numel(),
                E=self.experts,
                E_PAD=triton.next_power_of_2(self.experts),
                BLOCK=1024,
                num_warps=4,
            )
            return counts
        counts = torch.zeros(self.experts, device=ids.device, dtype=torch.long)
        return counts.index_add_(
            0, ids, torch.ones(ids.numel(), device=ids.device, dtype=torch.long)
        )

    def reset_usage(self) -> None:
        """Clear the expert hit counts before a probe."""
        self.expert_hits.zero_()

    def clear_pending_balance(self) -> None:
        """Drop the previous forward's pending hits/margins/router mean before a probe."""
        self.pending_hits.zero_()
        self.pending_router_mean.zero_()
        self._has_pending_margins = False
        self._has_pending_router_mean = False

    def update_balance(self) -> None:
        """Refresh the routing bias from the previous training forward's state.

        Called once per model forward, before the blocks. The forward itself never
        mutates the bias: a gradient-checkpoint recompute that routes tokens again
        must see the same logits, or it rebuilds different-shaped expert gathers.
        SG-Top1 uses Quantile Balancing (Kimi K3 eq. 14), the legacy path keeps the
        additive fixed-step rule.
        """
        if not self.training or self.static_route:
            return
        #: Router/grouped recompute caches keep their buffers across steps so a
        #: captured graph reuses the pinned addresses instead of allocating a
        #: second copy beside the warmup tensors.
        if self.sg_top1:
            with torch.no_grad():
                if self._has_pending_router_mean:
                    pending = self.pending_router_mean
                    ready = self.router_mean_ready
                    beta = self._router_mean_beta
                    ema = self.router_mean * (1.0 - beta) + pending * beta
                    new_mean = ready * ema + (1.0 - ready) * pending
                    self.router_mean.copy_(new_mean)
                    self.router_mean_ready.fill_(1.0)
                    self._has_pending_router_mean = False
                if self._sg_controller in ("sinkhorn", "none"):
                    self.pending_hits.zero_()
                    self._has_pending_margins = False
                    return
                if self._sg_controller == "sign":
                    total = self.pending_hits.sum()
                    scale = (total > 0).to(self.pending_hits.dtype)
                    load = self.pending_hits / total.clamp_min(1.0)
                    step = self._sg_step + 1.0
                    self._sg_step.copy_(step)
                    eta: Any = self._sign_eta
                    if self._eta_decay_steps > 0:
                        frac = torch.clamp(1.0 - (step - 1.0) / self._eta_decay_steps, 0.0, 1.0)
                        eta = self._sign_eta_min + (self._sign_eta - self._sign_eta_min) * frac
                    elif self._eta_sqrt_scale > 0:
                        eta = torch.clamp(
                            self._sign_eta / torch.sqrt(1.0 + (step - 1.0) / self._eta_sqrt_scale),
                            min=self._sign_eta_min,
                        )
                    if self._bias_decay < 1.0:
                        self.balance_bias.mul_(1.0 - scale + scale * self._bias_decay)
                    self.balance_bias.add_(scale * (eta * torch.sign(1.0 / self.experts - load)))
                    if self._floor_alpha > 0.0:
                        self.load_ema.mul_(self._floor_ema).add_(
                            load.to(self.load_ema.dtype), alpha=1.0 - self._floor_ema
                        )
                        floor_mask = (self.load_ema < self._floor_alpha / self.experts).to(
                            self.balance_bias.dtype
                        )
                        self.balance_bias.add_(scale * self._floor_kick * floor_mask)
                    if self._soft_clamp:
                        bound = 1.0
                        self.balance_bias.copy_(torch.tanh(self.balance_bias / bound) * bound)
                    else:
                        self.balance_bias.clamp_(-1.0, 1.0)
                    self.pending_hits.zero_()
                    self._has_pending_margins = False
                    return
                if not self._has_pending_margins or self._pending_margins is None:
                    return
                if self._qb_every > 1:
                    tick = self._qb_tick + 1
                    apply = (tick % self._qb_every == 0).to(self.balance_bias.dtype)
                    self._qb_tick.copy_(tick % self._qb_every)
                else:
                    apply = None
                margins = self._pending_margins.detach()
                if margins.dtype in (torch.float16, torch.bfloat16):
                    margins = margins.float()
                #: Each expert's target share is top_k/E, so the load threshold is 1 - k/E.
                q = self._column_quantile(margins, 1.0 - self.top_k / self.experts)
                bias = -q
                bias = bias - bias.mean()
                if self._qb_ema < 1.0:
                    bias = self.balance_bias.to(bias.dtype) + self._qb_ema * (
                        bias - self.balance_bias.to(bias.dtype)
                    )
                if apply is None:
                    self.balance_bias.copy_(bias.to(self.balance_bias.dtype))
                    self._has_pending_margins = False
                else:
                    new_b = (
                        apply * bias.to(self.balance_bias.dtype) + (1.0 - apply) * self.balance_bias
                    )
                    self.balance_bias.copy_(new_b)
                    self._has_pending_margins = False
                self.pending_hits.zero_()
            return
        #: No host read: a `float(total)` here would synchronise inside a captured graph.
        #: When the previous forward saw no tokens, the scale is zero and nothing moves.
        with torch.no_grad():
            total = self.pending_hits.sum()
            scale = (total > 0).to(self.pending_hits.dtype)
            load = self.pending_hits / total.clamp_min(1.0)
            self.balance_bias.add_(scale * (BALANCE_STEP * (1.0 / self.experts - load)))
            self.balance_bias.clamp_(-1.0, 1.0)
            self.pending_hits.zero_()

    def _shared_read(self, flat: torch.Tensor, counters: Counters | None) -> torch.Tensor:
        shared = self.shared
        if (
            shared is not None
            and flat.shape[0] == 1
            and flat.is_cuda
            and not torch.is_grad_enabled()
            and not self.training
            and getattr(shared, "act", "swiglu") == "swiglu"
            and hasattr(shared, "gate")
            and hasattr(shared, "up")
            and hasattr(shared, "down")
        ):
            hidden = fp4_ternary_gemv_many(flat, [shared.gate, shared.up], glu=True)
            if isinstance(hidden, torch.Tensor):
                return cast(torch.Tensor, shared.down(hidden))
        return cast(torch.Tensor, shared(flat, counters))

    def forward(self, x: torch.Tensor, counters: Counters | None = None) -> torch.Tensor:
        """`x [..., d_model]` → the shared read plus the two routed expert reads."""
        leading = x.shape[:-1]
        flat = x.reshape(-1, x.shape[-1])
        recomputing = _recomputing()
        self.last_aux = None
        if flat.shape[0] == 0:
            return flat.new_zeros(*leading, x.shape[-1])
        #: A single routed expert with top-1 always reads every token at weight 1.0:
        #: softmax over one logit is constant, so the router stays in the graph
        #: (zero gradient) while dispatch skips the sort/gather/slots/scatter path.
        if (
            self.experts == 1
            and self.top_k == 1
            and self.dispatch == "capacity"
            and not self.sg_top1
            and not self.static_route
            and (self.capacity == 0 or self.capacity >= flat.shape[0])
        ):
            gate = torch.softmax(self.router(flat) + self.balance_bias, dim=-1)
            if self.training and not _recomputing():
                with torch.no_grad():
                    self.pending_hits.add_(flat.shape[0])
            out = (
                self._shared_read(flat, counters)
                if self.shared is not None
                else flat.new_zeros(flat.shape[0], flat.shape[1])
            )
            out = out + gate * self.experts_list[0](flat, counters)
            if self.track_usage and not _recomputing():
                with torch.no_grad():
                    self.expert_hits.add_(flat.shape[0])
            if counters is not None:
                counters.count("moe_route", flat.shape[0] * self.top_k)
            return cast(torch.Tensor, out.reshape(*leading, x.shape[-1]))
        if self.static_route:
            route = self._route_ids
            if route is None:
                raise RuntimeError(
                    "moe_hbs forward needs route ids (DormouseModel._hidden installs them "
                    "from the current token ids)"
                )
            chosen = route.reshape(-1, 1)
            weights = flat.new_ones((flat.shape[0], 1))
        elif self.sg_top1:
            #: Selection uses the calibrated bias; the gate is the raw bias-free
            #: sigmoid of the chosen logit, never renormalised.
            raw_logits = self._router_logits(x)
            margins_fused = False
            if self._sg_controller == "none":
                chosen = self._pick(raw_logits)
            elif self._sg_controller == "sinkhorn":
                probabilities = torch.softmax(raw_logits.float() / self._sinkhorn_t, dim=-1)
                target = probabilities.shape[0] / float(self.experts)
                for _ in range(self._sinkhorn_iters):
                    probabilities = probabilities * (
                        target / probabilities.sum(dim=0, keepdim=True).clamp_min(1e-12)
                    )
                    probabilities = probabilities / probabilities.sum(
                        dim=-1, keepdim=True
                    ).clamp_min(1e-12)
                chosen = self._pick(probabilities)
            else:
                scaled = raw_logits if self._sg_temp == 1.0 else raw_logits / self._sg_temp
                if (
                    self.training
                    and not recomputing
                    and not self.static_route
                    and self.top_k == 1
                    and 2 <= self.experts <= 256
                    and raw_logits.is_cuda
                    and raw_logits.dtype == torch.float32
                    and raw_logits.is_contiguous()
                    and raw_logits.shape[1] == self.experts
                    and self.balance_bias.is_cuda
                    and self.balance_bias.dtype == torch.float32
                    and self.balance_bias.is_contiguous()
                ):
                    pending = self._pending_margins
                    if (
                        pending is None
                        or pending.shape != raw_logits.shape
                        or pending.device != raw_logits.device
                        or pending.dtype != torch.float32
                    ):
                        pending = torch.empty_like(raw_logits)
                        self._pending_margins = pending
                    chosen = torch.empty(
                        (raw_logits.shape[0], 1), dtype=torch.long, device=raw_logits.device
                    )
                    _router_pick_margins_kernel[(raw_logits.shape[0],)](
                        raw_logits,
                        self.balance_bias,
                        chosen,
                        pending,
                        self.experts,
                        TEMP=float(self._sg_temp),
                        BLOCK_E=triton.next_power_of_2(self.experts),
                        num_warps=4,
                    )
                    margins_fused = True
                else:
                    chosen = self._pick(scaled + self.balance_bias.to(scaled.dtype))
            weights = torch.sigmoid(raw_logits).gather(1, chosen)
            if self.training and self.aux_alpha > 0.0 and not _recomputing():
                aux_logits = (
                    raw_logits.float()
                    if raw_logits.dtype in (torch.float16, torch.bfloat16)
                    else raw_logits
                )
                probability = torch.sigmoid(aux_logits)
                fraction = self._counts(chosen.reshape(-1)) / (raw_logits.shape[0] * self.top_k)
                aux = self.aux_alpha * self.experts * (fraction * probability.mean(dim=0)).sum()
                self.last_aux = (aux, 1.0)
        else:
            raw_logits = self.router(flat)
            logits = raw_logits + self.balance_bias
            probabilities = torch.softmax(logits, dim=-1)
            weights, chosen = probabilities.topk(self.top_k, dim=-1)
            weights = weights / weights.sum(dim=-1, keepdim=True)

        counts: torch.Tensor | None = None
        if self.training and not self.static_route and not recomputing:
            with torch.no_grad():
                counts = self._counts(chosen.reshape(-1))
                self.pending_hits.add_(counts)
                if self.sg_top1:
                    #: loop_passes > 1 with SG-Top1 is refused at config/model load:
                    #: these pending mean/margins keep only the last pass while
                    #: pending_hits sums over passes.
                    row_sum = getattr(self, "_last_router_sum", None)
                    if (
                        row_sum is not None
                        and row_sum.device == flat.device
                        and row_sum.shape[-1] == flat.shape[-1]
                    ):
                        torch.sum(row_sum, dim=0, out=self.pending_router_mean)
                        self.pending_router_mean.div_(float(flat.shape[0]))
                    else:
                        self.pending_router_mean.copy_(
                            flat.detach().mean(dim=0, dtype=torch.float32)
                        )
                    self._has_pending_router_mean = True
                if self.sg_top1 and self._sg_controller not in ("sinkhorn", "none"):
                    if margins_fused:
                        self._has_pending_margins = True
                    else:
                        raw_det = raw_logits.detach()
                        scaled_det = raw_det if self._sg_temp == 1.0 else raw_det / self._sg_temp
                        if scaled_det.dtype in (torch.float16, torch.bfloat16):
                            scaled_det = scaled_det.float()
                        biased = scaled_det + self.balance_bias.to(scaled_det.dtype)
                        #: The (k+1)-th biased score is the boundary just outside top-k.
                        cutoff = biased.topk(self.top_k + 1, dim=-1).values[:, self.top_k]
                        margins = scaled_det - cutoff.unsqueeze(-1)
                        if (
                            self._pending_margins is None
                            or self._pending_margins.shape != margins.shape
                            or self._pending_margins.device != margins.device
                        ):
                            self._pending_margins = torch.empty_like(margins)
                        self._pending_margins.copy_(margins)
                        self._has_pending_margins = True

        out = (
            self._shared_read(flat, counters)
            if self.shared is not None
            else flat.new_zeros(flat.shape[0], flat.shape[1])
        )
        static_idxs = getattr(self, "_route_idxs", None)
        if (
            self.static_route
            and self.shared is None
            and static_idxs is not None
            and self.dispatch == "eager"
        ):
            # HBS eager path: routing is static, so the per-expert index slices are
            # built once per forward in the model and reused by every block; the
            # in-place scatter avoids one full [tokens, d] copy per expert.
            for expert, ix in zip(self.experts_list, static_idxs, strict=True):
                if ix.numel() == 0:
                    continue
                read = expert(flat.index_select(0, ix), counters)
                out.index_add_(0, ix, read.to(out.dtype))
        else:
            if self.latent:
                down_proj = self.down_proj
                up_proj = self.up_proj
                latent_norm = self.latent_norm
                assert down_proj is not None and up_proj is not None and latent_norm is not None
                z = down_proj(flat)
                u = z.new_zeros(z.shape)
                if self.dispatch == "eager":
                    for index, expert in enumerate(self.experts_list):
                        match = chosen == index
                        ids = torch.nonzero(match.any(dim=-1), as_tuple=False).squeeze(1)
                        if ids.numel() == 0:
                            continue
                        combine = (weights * match).sum(dim=-1).index_select(0, ids)
                        read = expert(z.index_select(0, ids), counters)
                        u = u.index_add(0, ids, combine.to(read.dtype).unsqueeze(-1) * read)
                elif self.dispatch in ("stacked", "overflow"):
                    fast = (
                        _DECODE_FAST
                        and flat.shape[0] == 1
                        and self.top_k == 1
                        and not torch.is_grad_enabled()
                        and z.is_cuda
                        and isinstance(self.experts_list, _StackedExperts)
                        and self.experts_list.kind in ("ternary", "int4")
                    )
                    if fast:
                        read = self.experts_list.decode_expert(z, chosen.reshape(-1))
                        u = (weights.reshape(-1).unsqueeze(-1) * read).to(z.dtype)
                    elif self.dispatch == "stacked" and _MOE_COMPACT:
                        u = self._forward_compact(z, weights, chosen, u, counters, counts)
                    else:
                        u = self._forward_stacked(z, weights, chosen, u, counters)
                else:
                    u = self._forward_capacity(z, weights, chosen, u, counters)
                out = out + up_proj(latent_norm(u))
            else:
                #: The shared down-projection output is saved by `_LowBitLinear` for
                #: the scale-grad identity; accumulate routed reads on a fresh buffer
                #: and add once instead of mutating that saved output in place.
                routed = (
                    flat.new_zeros(flat.shape[0], flat.shape[1]) if self.shared is not None else out
                )
                if self.dispatch == "eager":
                    for index, expert in enumerate(self.experts_list):
                        match = chosen == index
                        ids = torch.nonzero(match.any(dim=-1), as_tuple=False).squeeze(1)
                        if ids.numel() == 0:
                            continue
                        combine = (weights * match).sum(dim=-1).index_select(0, ids)
                        read = expert(flat.index_select(0, ids), counters)
                        routed = routed.index_add(
                            0, ids, combine.to(read.dtype).unsqueeze(-1) * read
                        )
                elif self.dispatch in ("stacked", "overflow"):
                    fast = (
                        _DECODE_FAST
                        and flat.shape[0] == 1
                        and self.top_k == 1
                        and not torch.is_grad_enabled()
                        and flat.is_cuda
                        and isinstance(self.experts_list, _StackedExperts)
                        and self.experts_list.kind in ("ternary", "int4")
                    )
                    if fast:
                        read = self.experts_list.decode_expert(flat, chosen.reshape(-1))
                        routed = routed + (weights.reshape(-1).unsqueeze(-1) * read).to(flat.dtype)
                    elif self.dispatch == "stacked" and _MOE_COMPACT:
                        routed = self._forward_compact(
                            flat, weights, chosen, routed, counters, counts
                        )
                    else:
                        routed = self._forward_stacked(flat, weights, chosen, routed, counters)
                else:
                    routed = self._forward_capacity(flat, weights, chosen, routed, counters)
                out = routed if self.shared is None else out + routed

        if self.track_usage and not recomputing:
            with torch.no_grad():
                if counts is None:
                    counts = self._counts(chosen.reshape(-1))
                self.expert_hits.add_(counts)
        if counters is not None:
            counters.count("moe_route", flat.shape[0] * self.top_k)
        return out.reshape(*leading, x.shape[-1])

    def _slots(self, tokens: int) -> int:
        """Fixed slots per expert: the config's number, else six sigma (2x mean for SG)."""
        if self.capacity > 0:
            return self.capacity
        mean = tokens * self.top_k / self.experts
        slots = math.ceil(mean + 6.0 * math.sqrt(max(mean, 1.0)))
        slots = max(8, (slots + 7) // 8 * 8)
        if self.sg_top1:
            twice = max(8, (math.ceil(2.0 * mean) + 7) // 8 * 8)
            slots = max(slots, twice)
        return slots

    def _forward_capacity(
        self,
        flat: torch.Tensor,
        weights: torch.Tensor,
        chosen: torch.Tensor,
        out: torch.Tensor,
        counters: Counters | None,
    ) -> torch.Tensor:
        """Read every expert at one fixed shape; the assignment index is data, not a shape.

        A sort by expert turns the assignments into `experts` contiguous segments. Each
        expert then reads exactly `slots` rows: its own segment, padded with the last
        assignment and weighted zero past the count. Every launch has the same shape, so
        a captured graph replays against the new sort indices. Overflow past `slots` is
        dropped and counted; the default slack is six sigma.
        """
        tokens = flat.shape[0]
        if tokens == 0:
            return out
        slots = self._slots(tokens)
        assignments = tokens * self.top_k
        expert_ids = chosen.reshape(-1)
        combine = weights.reshape(-1)
        order = torch.argsort(expert_ids, stable=True)
        counts = self._counts(expert_ids)
        ends = torch.cumsum(counts, dim=0).to(torch.int64)
        starts = ends - counts.to(torch.int64)
        lane = self._lane(flat.device, slots)
        slots_at = (starts[:, None] + lane[None, :]).clamp_max(assignments - 1)
        valid = lane[None, :] < counts[:, None]
        gather = order[slots_at]
        #: Assignment index a is token a // top_k (top_k entries are token-major).
        read_at = gather if self.top_k == 1 else gather // self.top_k
        weight = combine[gather] * valid.to(combine.dtype)
        routed_in = flat[read_at.reshape(-1)]
        pieces = [
            expert(routed_in[index * slots : (index + 1) * slots], counters)
            for index, expert in enumerate(self.experts_list)
        ]
        routed = torch.stack(pieces, dim=0)
        contribution = (weight.unsqueeze(-1) * routed).reshape(-1, flat.shape[1])
        out.index_add_(0, read_at.reshape(-1), contribution.to(out.dtype))
        with torch.no_grad():
            self.dropped.add_((counts - slots).clamp_min(0).sum().long())
        return out

    def _stacked_experts(
        self,
        routed_in: torch.Tensor,
        counters: Counters | None,
    ) -> torch.Tensor:
        """Run all experts as three batched GEMMs over `[E, slots, width]` rows."""
        from . import fused

        stacked = cast(_StackedExperts, self.experts_list)
        gate_w, up_w, down_w = stacked.effective_weights(routed_in.dtype)
        gate = torch.bmm(routed_in, gate_w.transpose(1, 2))
        up = torch.bmm(routed_in, up_w.transpose(1, 2))
        hidden = fused.glu(gate, up, counters, act=stacked.act)
        return torch.bmm(hidden, down_w.transpose(1, 2))

    def _lane(self, device: torch.device, slots: int) -> torch.Tensor:
        """Cached `arange(slots)` so dispatch does not allocate it per call."""
        cache = self.__dict__.setdefault("_lane_cache", {})
        key = (device, slots)
        lane = cache.get(key)
        if lane is None:
            lane = torch.arange(slots, device=device)
            cache[key] = lane
        return cast(torch.Tensor, lane)

    def _stacked_pass(
        self,
        flat: torch.Tensor,
        order: torch.Tensor,
        starts: torch.Tensor,
        counts: torch.Tensor,
        combine: torch.Tensor,
        lane_start: int,
        slots: int,
        out: torch.Tensor,
        counters: Counters | None,
    ) -> torch.Tensor:
        """One fixed-width stacked bmm pass over sorted rows [lane_start, lane_start+slots)."""
        assignments = flat.shape[0] * self.top_k
        width = flat.shape[-1]
        lane = self._lane(flat.device, slots) + lane_start
        slots_at = (starts[:, None] + lane[None, :]).clamp_max(assignments - 1)
        valid = lane[None, :] < counts[:, None]
        gather = order[slots_at]
        read_at = gather if self.top_k == 1 else gather // self.top_k
        weight = combine[gather] * valid.to(combine.dtype)
        routed_in = flat[read_at.reshape(-1)]
        routed = self._stacked_experts(routed_in.reshape(self.experts, slots, width), counters)
        contribution = (weight.unsqueeze(-1) * routed).reshape(-1, width)
        out.index_add_(0, read_at.reshape(-1), contribution.to(out.dtype))
        return out

    def _forward_compact(
        self,
        flat: torch.Tensor,
        weights: torch.Tensor,
        chosen: torch.Tensor,
        out: torch.Tensor,
        counters: Counters | None,
        counts_in: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dropless grouped dispatch over the actual assignment rows.

        The assignments are sorted by expert and compacted to `tokens * top_k` rows
        (no capacity slots). Expert matrices run through a fixed-grid grouped GEMM
        whose segments come from device offsets, so a captured graph replays against
        the new sort; every assignment is read and `dropped` stays zero.
        """
        tokens = flat.shape[0]
        if tokens == 0:
            return out
        assignments = tokens * self.top_k
        expert_ids = chosen.reshape(-1)
        combine = weights.reshape(-1)
        counts = self._counts(expert_ids) if counts_in is None else counts_in
        if flat.is_cuda and expert_ids.is_cuda and counts.is_cuda and self.experts <= 256:
            offsets = torch.empty(self.experts + 1, dtype=torch.int32, device=flat.device)
            tile_offsets = torch.empty_like(offsets)
            _dispatch_offsets_kernel[(1,)](
                counts,
                offsets,
                tile_offsets,
                E=self.experts,
                BLOCK=_GROUPED_BLOCK,
                BLOCK_E=triton.next_power_of_2(self.experts + 1),
                num_warps=1,
            )
            order = torch.empty(assignments, dtype=torch.long, device=flat.device)
            _bucket_sort_kernel[(self.experts,)](
                expert_ids,
                offsets,
                order,
                assignments,
                BLOCK=1024,
                num_warps=4,
            )
            max_tiles = assignments // _GROUPED_BLOCK + self.experts
        else:
            order = torch.argsort(expert_ids, stable=True)
            offsets = torch.zeros(self.experts + 1, dtype=torch.int32, device=flat.device)
            torch.cumsum(counts.to(torch.int32), 0, out=offsets[1:])
            tiles = (counts.to(torch.int32) + (_GROUPED_BLOCK - 1)) // _GROUPED_BLOCK
            tile_offsets = torch.zeros(self.experts + 1, dtype=torch.int32, device=flat.device)
            torch.cumsum(tiles, 0, out=tile_offsets[1:])
            max_tiles = assignments // _GROUPED_BLOCK + self.experts
        read_at = order if self.top_k == 1 else order // self.top_k
        routed_in = flat.index_select(0, read_at)
        combine = combine.index_select(0, order)
        routed = self._stacked_experts_compact(
            routed_in, counts, offsets, tile_offsets, max_tiles, counters
        )
        contribution = (combine.unsqueeze(-1) * routed).reshape(-1, flat.shape[1])
        out.index_add_(0, read_at.reshape(-1), contribution.to(out.dtype))
        return out

    def _stacked_experts_compact(
        self,
        routed_in: torch.Tensor,
        counts: torch.Tensor,
        offsets: torch.Tensor,
        tile_offsets: torch.Tensor,
        max_tiles: int,
        counters: Counters | None,
    ) -> torch.Tensor:
        """Three grouped GEMMs over actual segments (gate/up share rows, then down)."""
        from . import fused

        stacked = cast(_StackedExperts, self.experts_list)
        recomputing = _recomputing()
        use_cache = _grouped_cache_enabled(routed_in.shape[0], self.experts)
        cache = getattr(self, "_grouped_cache", None) if use_cache else None
        if (
            stacked.kind == "ternary"
            and routed_in.is_cuda
            and routed_in.dtype == torch.bfloat16
            and offsets.is_cuda
            and tile_offsets.is_cuda
            and _direct_ternary_ready(stacked.gate_weight, stacked.gate_scale)
            and _direct_ternary_ready(stacked.up_weight, stacked.up_scale)
            and _direct_ternary_ready(stacked.down_weight, stacked.down_scale)
        ):
            c_gate = c_up = c_out = None
            if recomputing and cache is not None:
                g_c, u_c, o_c = cache
                rows = routed_in.shape[0]
                width = routed_in.shape[-1]
                if (
                    g_c.shape == (rows, self.expert_ffn)
                    and u_c.shape == g_c.shape
                    and o_c.shape == (rows, width)
                    and g_c.dtype == routed_in.dtype
                    and o_c.dtype == routed_in.dtype
                    and g_c.device == routed_in.device
                    and o_c.device == routed_in.device
                ):
                    c_gate, c_up, c_out = g_c, u_c, o_c

            def grouped(
                x: torch.Tensor,
                name: str,
                shadow: torch.Tensor,
                scale: torch.Tensor,
                cached: torch.Tensor | None,
            ) -> torch.Tensor:
                thresh = stacked._ternary_threshold_read(name, shadow, recomputing)
                return cast(
                    torch.Tensor,
                    _TernaryGroupedGemm.apply(
                        x,
                        shadow,
                        thresh,
                        scale,
                        offsets,
                        tile_offsets,
                        max_tiles,
                        cached,
                    ),
                )

            if stacked.act == "swiglu" and _FUSED_SWIGLU_TRAIN and self.training:
                g_thresh = stacked._ternary_threshold_read("gate", stacked.gate_weight, recomputing)
                u_thresh = stacked._ternary_threshold_read("up", stacked.up_weight, recomputing)
                hidden, gate, up = _TernarySwiGLU.apply(
                    routed_in,
                    stacked.gate_weight,
                    stacked.up_weight,
                    g_thresh,
                    u_thresh,
                    stacked.gate_scale,
                    stacked.up_scale,
                    offsets,
                    tile_offsets,
                    max_tiles,
                    c_gate,
                    c_up,
                    stacked.act,
                )
            else:
                gate = grouped(routed_in, "gate", stacked.gate_weight, stacked.gate_scale, c_gate)
                up = grouped(routed_in, "up", stacked.up_weight, stacked.up_scale, c_up)
                hidden = fused.glu(gate, up, counters, act=stacked.act)
            out = grouped(hidden, "down", stacked.down_weight, stacked.down_scale, c_out)
            if self.training and not recomputing and use_cache:
                self._grouped_cache = cast(
                    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                    _cache_tuple(getattr(self, "_grouped_cache", None), (gate, up, out)),
                )
            return out

        gate_w, up_w, down_w = stacked.effective_weights(routed_in.dtype)
        if (
            recomputing
            and cache is not None
            and routed_in.is_cuda
            and routed_in.dtype == torch.bfloat16
        ):
            c_gate, c_up, c_out = cache
            rows = routed_in.shape[0]
            width = routed_in.shape[-1]
            if (
                c_gate.shape == (rows, self.expert_ffn)
                and c_up.shape == c_gate.shape
                and c_out.shape == (rows, width)
                and c_gate.dtype == routed_in.dtype
                and c_out.dtype == routed_in.dtype
                and c_gate.device == routed_in.device
                and c_out.device == routed_in.device
            ):
                gate = _CachedGroupedMm.apply(
                    routed_in, gate_w, counts, offsets, tile_offsets, max_tiles, c_gate
                )
                up = _CachedGroupedMm.apply(
                    routed_in, up_w, counts, offsets, tile_offsets, max_tiles, c_up
                )
                hidden = fused.glu(gate, up, counters, act=stacked.act)
                return cast(
                    torch.Tensor,
                    _CachedGroupedMm.apply(
                        hidden, down_w, counts, offsets, tile_offsets, max_tiles, c_out
                    ),
                )
        gate = _grouped_mm(routed_in, gate_w, counts, offsets, tile_offsets, max_tiles)
        up = _grouped_mm(routed_in, up_w, counts, offsets, tile_offsets, max_tiles)
        hidden = fused.glu(gate, up, counters, act=stacked.act)
        out = _grouped_mm(hidden, down_w, counts, offsets, tile_offsets, max_tiles)
        if (
            self.training
            and not recomputing
            and use_cache
            and routed_in.is_cuda
            and routed_in.dtype == torch.bfloat16
        ):
            self._grouped_cache = cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                _cache_tuple(getattr(self, "_grouped_cache", None), (gate, up, out)),
            )
        return out

    def _forward_stacked(
        self,
        flat: torch.Tensor,
        weights: torch.Tensor,
        chosen: torch.Tensor,
        out: torch.Tensor,
        counters: Counters | None,
    ) -> torch.Tensor:
        """Fixed-slot dispatch with stacked expert weights and batched GEMMs.

        `overflow` runs a second fixed-width pass for the tail past `capacity` (default
        slot width = round8(mean)), keeping total padded rows at cap + ~mean instead of
        sizing one pass to the worst-case expert; both passes are graph-safe (no host
        reads) and drop only assignments past `cap + overflow`.
        """
        tokens = flat.shape[0]
        if tokens == 0:
            return out
        slots = self._slots(tokens)
        expert_ids = chosen.reshape(-1)
        combine = weights.reshape(-1)
        order = torch.argsort(expert_ids, stable=True)
        counts = self._counts(expert_ids)
        ends = torch.cumsum(counts, dim=0).to(torch.int64)
        starts = ends - counts.to(torch.int64)
        total_slots = slots
        out = self._stacked_pass(flat, order, starts, counts, combine, 0, slots, out, counters)
        if self.dispatch == "overflow":
            mean = tokens * self.top_k / self.experts
            extra = max(8, (math.ceil(mean) + 7) // 8 * 8)
            out = self._stacked_pass(
                flat, order, starts, counts, combine, slots, extra, out, counters
            )
            total_slots += extra
        with torch.no_grad():
            self.dropped.add_((counts - total_slots).clamp_min(0).sum().long())
        return out
