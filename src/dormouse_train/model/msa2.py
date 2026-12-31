"""MSA2-lite attention: shared-KV MQA main branch plus a pooled block indexer.

Main branch (Lite-A): one shared 256-dim key/value latent ``c = W_c x``.  The
key is ``[RoPE(c[:d_rope]); c[d_rope:]]``; the value is ``c[d_rope:]``
(rotary-free).  Queries are ``Hq = d_model / head_dim`` heads of width
``head_dim``; only the first ``d_rope`` query channels are rotated.  Attention
is block-sparse: block ``B`` tokens, each query block attends to its own local
block (causal mask) plus the top ``top_k - 1`` past blocks.

Indexer: ``H_I`` query heads of width ``d_I`` against one key head ``k_I``.
The input is the stopgrad pre-MoE residual of layer ``n - 2`` (2-layer
lookahead), RMS-normalised; queries and keys are RMS-normalised and RoPE'd.
``k_I`` is compressed ``pool_window``x by a learned softmax pool with a
per-layer probe vector.  A block score is the max over index heads and pooled
keys of ``q_I . k_I / sqrt(d_I)`` (exp-free Max-Max selection); a fused Triton
kernel computes the block scores without materialising the token x window
logit matrix.

During training a window-level KL aux loss distills the group-averaged main
branch probabilities (pools after softmax) into the compressed indexer
(pools keys before softmax), using one shared log-sum-exp normalizer over
index heads and selected past windows (paper Eqs. 12, 18).
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
import triton
import triton.language as tl
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F

__all__ = ["MSA2Attention"]

INIT_STD = 0.02
ROPE_BASE = 10_000.0


@triton.jit
def _bf16_rtne(x):  # type: ignore[no-untyped-def]
    """Round fp32 to the nearest bf16 value and back, without cast fusion."""
    bits = x.to(tl.int32, bitcast=True)
    bits = bits + 0x7FFF + ((bits >> 16) & 1)
    return (bits & -65536).to(tl.float32, bitcast=True)


@triton.jit  # type: ignore[untyped-decorator]
def _block_scores_kernel(  # type: ignore[no-untyped-def]
    Q,
    K,
    OUT,
    COS,
    SIN,
    S,
    NWIN,
    NB,
    QSTRIDE,
    NQB,
    QB_OFF,
    SCALE: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    WPB: tl.constexpr,
    H: tl.constexpr,
    HG: tl.constexpr,
    KVB: tl.constexpr,
    CAUSAL: tl.constexpr,
    QNORM: tl.constexpr,
    QROPE: tl.constexpr,
):
    """Fused multi-head block scores `OUT[b,qb,hg,kb] = max_{h in hg,t,w}`.

    One program owns a query block and `HG` index heads: it keeps them in one
    `[BLOCK*HG, D]` tile, dots `KVB` pooled key blocks per iteration and reduces
    the max over query tokens, heads and pool windows in registers.
    """
    pid = tl.program_id(0)
    n_hg: tl.constexpr = H // HG
    hg_idx = pid % n_hg
    tmp = pid // n_hg
    qb = tmp % NQB
    b = tmp // NQB
    M: tl.constexpr = BLOCK * HG
    r = tl.arange(0, M)
    t = r // HG
    h = hg_idx * HG + (r % HG)
    d = tl.arange(0, D)
    q_off = (b * S + qb * BLOCK + t) * QSTRIDE + h * D
    if QNORM:
        half: tl.constexpr = QROPE // 2
        p = tl.arange(0, half)
        qe = tl.load(Q + q_off[:, None] + p[None, :] * 2).to(tl.float32)
        qo = tl.load(Q + q_off[:, None] + p[None, :] * 2 + 1).to(tl.float32)
        sumsq = tl.sum(qe * qe + qo * qo, axis=1)
        inv = tl.rsqrt(sumsq / D + 1.0e-6)
        e_n = _bf16_rtne(qe * inv[:, None])
        o_n = _bf16_rtne(qo * inv[:, None])
        tok = qb * BLOCK + t
        c = tl.load(COS + tok[:, None] * half + p[None, :]).to(tl.float32)
        sn = tl.load(SIN + tok[:, None] * half + p[None, :]).to(tl.float32)
        e_r = _bf16_rtne(_bf16_rtne(e_n * c) - _bf16_rtne(o_n * sn))
        o_r = _bf16_rtne(_bf16_rtne(e_n * sn) + _bf16_rtne(o_n * c))
        q = tl.reshape(tl.join(e_r, o_r), (M, D)).to(tl.bfloat16)
    else:
        q = tl.load(Q + q_off[:, None] + d[None, :])
    n_end = NB
    if CAUSAL:
        n_end = qb + QB_OFF + 1
    nt = tl.arange(0, KVB * WPB)
    b_local = nt // WPB
    w_local = nt % WPB
    k_out = tl.arange(0, KVB)
    out_base = OUT + ((b * NQB + qb) * n_hg + hg_idx) * NB
    for kb0 in range(0, n_end, KVB):
        block_ids = kb0 + b_local
        win = block_ids * WPB + w_local
        valid = (win < NWIN) & (block_ids < n_end)
        widx = tl.minimum(win, NWIN - 1)
        k = tl.load(
            K + (b * NWIN + widx)[:, None] * D + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        acc = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
        acc = tl.where(valid[None, :], acc, -1.0e30)
        acc3 = tl.reshape(acc, (M, KVB, WPB))
        m1 = tl.max(acc3, axis=0)
        m2 = tl.max(m1, axis=1)
        out_idx = kb0 + k_out
        if CAUSAL:
            m2 = tl.where(out_idx == qb + QB_OFF, 1.0e4, m2)
        tl.store(out_base + out_idx, m2, mask=out_idx < n_end)
    if CAUSAL:
        fut = tl.arange(0, 64)
        for c0 in range(0, NB, 64):
            idx = c0 + fut
            mask = (idx >= n_end) & (idx < NB)
            tl.store(out_base + idx, -1.0e30, mask=mask)


@triton.jit  # type: ignore[untyped-decorator]
def _rope_kernel(  # type: ignore[no-untyped-def]
    X,
    OUT,
    COS,
    SIN,
    NROWS,
    SEQ,
    HEADS,
    D: tl.constexpr,
    HALF: tl.constexpr,
    ROWS: tl.constexpr,
    INVERSE: tl.constexpr,
    LOWP: tl.constexpr,
):
    """RoPE on `[rows, heads, D]` (or `[rows, D]` with HEADS=1), in place or out."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    rmask = rows < NROWS
    p = tl.arange(0, HALF)
    t = (rows // HEADS) % SEQ
    base = rows[:, None] * D + p[None, :] * 2
    off = base
    m = rmask[:, None] & (p[None, :] < HALF)
    even = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
    odd = tl.load(X + off + 1, mask=m, other=0.0).to(tl.float32)
    c = tl.load(COS + t[:, None] * HALF + p[None, :], mask=m, other=0.0).to(tl.float32)
    s = tl.load(SIN + t[:, None] * HALF + p[None, :], mask=m, other=0.0).to(tl.float32)
    if LOWP:
        if INVERSE:
            ne = _bf16_rtne(_bf16_rtne(even * c) + _bf16_rtne(odd * s))
            no = _bf16_rtne(_bf16_rtne(odd * c) - _bf16_rtne(even * s))
        else:
            ec = _bf16_rtne(even * c)
            os_ = _bf16_rtne(odd * s)
            es = _bf16_rtne(even * s)
            oc = _bf16_rtne(odd * c)
            ne = _bf16_rtne(ec - os_)
            no = _bf16_rtne(es + oc)
        tl.store(OUT + off, ne.to(tl.bfloat16), mask=m)
        tl.store(OUT + off + 1, no.to(tl.bfloat16), mask=m)
    else:
        if INVERSE:
            ne = even * c + odd * s
            no = odd * c - even * s
        else:
            ne = even * c - odd * s
            no = even * s + odd * c
        tl.store(OUT + off, ne, mask=m)
        tl.store(OUT + off + 1, no, mask=m)


@triton.jit  # type: ignore[untyped-decorator]
def _q_i_norm_rope_kernel(  # type: ignore[no-untyped-def]
    X,
    COS,
    SIN,
    NROWS,
    SEQ,
    HEADS,
    STRIDE,
    D: tl.constexpr,
    HALF: tl.constexpr,
    ROWS: tl.constexpr,
):
    """RMSNorm + RoPE for index queries, in place on `[B*S*H, D]` bf16."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    rmask = rows < NROWS
    p = tl.arange(0, HALF)
    tok = rows // HEADS
    hh = rows % HEADS
    t = tok % SEQ
    base = (tok[:, None] * STRIDE + hh[:, None] * D) + p[None, :] * 2
    m = rmask[:, None]
    even = tl.load(X + base, mask=m, other=0.0).to(tl.float32)
    odd = tl.load(X + base + 1, mask=m, other=0.0).to(tl.float32)
    sumsq = tl.sum(even * even + odd * odd, axis=1)
    inv = tl.rsqrt(sumsq / D + 1.0e-6)
    e_n = _bf16_rtne(even * inv[:, None])
    o_n = _bf16_rtne(odd * inv[:, None])
    c = tl.load(COS + t[:, None] * HALF + p[None, :], mask=m, other=0.0).to(tl.float32)
    s = tl.load(SIN + t[:, None] * HALF + p[None, :], mask=m, other=0.0).to(tl.float32)
    ne = _bf16_rtne(_bf16_rtne(e_n * c) - _bf16_rtne(o_n * s))
    no = _bf16_rtne(_bf16_rtne(e_n * s) + _bf16_rtne(o_n * c))
    tl.store(X + base, ne.to(tl.bfloat16), mask=m)
    tl.store(X + base + 1, no.to(tl.bfloat16), mask=m)


@triton.jit  # type: ignore[untyped-decorator]
def _pool_keys_kernel(  # type: ignore[no-untyped-def]
    X,
    COS,
    SIN,
    WPOOL,
    OUT,
    SEQ,
    NWIN,
    STRIDE,
    XOFF,
    SCALE: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    POOL: tl.constexpr,
):
    """RMSNorm+RoPE index keys then 4x learned softmax pool, fused."""
    pid = tl.program_id(0)
    w = pid % NWIN
    b = pid // NWIN
    r = tl.arange(0, POOL)
    p = tl.arange(0, HALF)
    t = w * POOL + r
    base = ((b * SEQ + t)[:, None] * STRIDE) + XOFF + p[None, :] * 2
    even = tl.load(X + base).to(tl.float32)
    odd = tl.load(X + base + 1).to(tl.float32)
    sumsq = tl.sum(even * even + odd * odd, axis=1)
    inv = tl.rsqrt(sumsq / D + 1.0e-6)
    e_n = _bf16_rtne(even * inv[:, None])
    o_n = _bf16_rtne(odd * inv[:, None])
    c = tl.load(COS + t[:, None] * HALF + p[None, :]).to(tl.float32)
    s = tl.load(SIN + t[:, None] * HALF + p[None, :]).to(tl.float32)
    e_r = _bf16_rtne(_bf16_rtne(e_n * c) - _bf16_rtne(o_n * s))
    o_r = _bf16_rtne(_bf16_rtne(e_n * s) + _bf16_rtne(o_n * c))
    we = _bf16_rtne(tl.load(WPOOL + p * 2).to(tl.float32))
    wo = _bf16_rtne(tl.load(WPOOL + p * 2 + 1).to(tl.float32))
    pe = _bf16_rtne(e_r * we[None, :])
    po = _bf16_rtne(o_r * wo[None, :])
    logit_sum = _bf16_rtne(tl.sum(pe + po, axis=1))
    logits = _bf16_rtne(logit_sum * SCALE)
    lmax = tl.max(logits, axis=0)
    ex = tl.exp(logits - lmax)
    wgt = ex / tl.sum(ex, axis=0)
    pooled_e = tl.sum(wgt[:, None] * e_r, axis=0)
    pooled_o = tl.sum(wgt[:, None] * o_r, axis=0)
    out_base = (b * NWIN + w) * D + p * 2
    tl.store(OUT + out_base, pooled_e.to(tl.bfloat16))
    tl.store(OUT + out_base + 1, pooled_o.to(tl.bfloat16))


@triton.jit  # type: ignore[untyped-decorator]
def _idx_q_norm_rope_kernel(  # type: ignore[no-untyped-def]
    X,
    QI,
    INV,
    COS,
    SIN,
    NROWS,
    SEQ,
    HEADS,
    D: tl.constexpr,
    HALF: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Index query RMSNorm+RoPE (out of place) plus saved normed and inverse RMS."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    rmask = rows < NROWS
    p = tl.arange(0, HALF)
    tok = rows // HEADS
    hh = rows % HEADS
    t = tok % SEQ
    base = (tok[:, None] * (HEADS * D) + hh[:, None] * D) + p[None, :] * 2
    m = rmask[:, None]
    even = tl.load(X + base, mask=m, other=0.0).to(tl.float32)
    odd = tl.load(X + base + 1, mask=m, other=0.0).to(tl.float32)
    sumsq = tl.sum(even * even + odd * odd, axis=1)
    inv = tl.rsqrt(sumsq / D + 1.0e-6)
    tl.store(INV + rows, inv, mask=rmask)
    e_n = _bf16_rtne(even * inv[:, None])
    o_n = _bf16_rtne(odd * inv[:, None])
    c = tl.load(COS + t[:, None] * HALF + p[None, :], mask=m, other=0.0).to(tl.float32)
    s = tl.load(SIN + t[:, None] * HALF + p[None, :], mask=m, other=0.0).to(tl.float32)
    ne = _bf16_rtne(_bf16_rtne(e_n * c) - _bf16_rtne(o_n * s))
    no = _bf16_rtne(_bf16_rtne(e_n * s) + _bf16_rtne(o_n * c))
    tl.store(QI + base, ne.to(tl.bfloat16), mask=m)
    tl.store(QI + base + 1, no.to(tl.bfloat16), mask=m)


@triton.jit  # type: ignore[untyped-decorator]
def _idx_k_pool_fwd_kernel(  # type: ignore[no-untyped-def]
    X,
    KROT,
    KPOOL,
    INV,
    WGT,
    COS,
    SIN,
    WPOOL,
    SEQ,
    NWIN,
    SCALE: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    POOL: tl.constexpr,
):
    """Index key RMSNorm+RoPE (+saved k_rot/inv) and learned softmax pool."""
    pid = tl.program_id(0)
    w = pid % NWIN
    b = pid // NWIN
    r = tl.arange(0, POOL)
    p = tl.arange(0, HALF)
    t = w * POOL + r
    base = ((b * SEQ + t)[:, None] * D) + p[None, :] * 2
    even = tl.load(X + base).to(tl.float32)
    odd = tl.load(X + base + 1).to(tl.float32)
    sumsq = tl.sum(even * even + odd * odd, axis=1)
    inv = tl.rsqrt(sumsq / D + 1.0e-6)
    tl.store(INV + b * SEQ + t, inv)
    e_n = _bf16_rtne(even * inv[:, None])
    o_n = _bf16_rtne(odd * inv[:, None])
    c = tl.load(COS + t[:, None] * HALF + p[None, :]).to(tl.float32)
    s = tl.load(SIN + t[:, None] * HALF + p[None, :]).to(tl.float32)
    e_r = _bf16_rtne(_bf16_rtne(e_n * c) - _bf16_rtne(o_n * s))
    o_r = _bf16_rtne(_bf16_rtne(e_n * s) + _bf16_rtne(o_n * c))
    tl.store(KROT + base, e_r.to(tl.bfloat16))
    tl.store(KROT + base + 1, o_r.to(tl.bfloat16))
    we = _bf16_rtne(tl.load(WPOOL + p * 2).to(tl.float32))
    wo = _bf16_rtne(tl.load(WPOOL + p * 2 + 1).to(tl.float32))
    pe = _bf16_rtne(e_r * we[None, :])
    po = _bf16_rtne(o_r * wo[None, :])
    logit_sum = _bf16_rtne(tl.sum(pe + po, axis=1))
    logits = _bf16_rtne(logit_sum * SCALE)
    lmax = tl.max(logits, axis=0)
    ex = tl.exp(logits - lmax)
    wgt = ex / tl.sum(ex, axis=0)
    tl.store(WGT + b * SEQ + t, wgt)
    pooled_e = tl.sum(wgt[:, None] * e_r, axis=0)
    pooled_o = tl.sum(wgt[:, None] * o_r, axis=0)
    out_base = (b * NWIN + w) * D + p * 2
    tl.store(KPOOL + out_base, pooled_e.to(tl.bfloat16))
    tl.store(KPOOL + out_base + 1, pooled_o.to(tl.bfloat16))


@triton.jit  # type: ignore[untyped-decorator]
def _idx_q_bwd_kernel(  # type: ignore[no-untyped-def]
    QRAW,
    DQ,
    INV,
    COS,
    SIN,
    DQRAW,
    NROWS,
    SEQ,
    HEADS,
    D: tl.constexpr,
    HALF: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Backward through index query RoPE + RMSNorm (bf16-rounded rope chain)."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    rmask = rows < NROWS
    p = tl.arange(0, HALF)
    tok = rows // HEADS
    hh = rows % HEADS
    t = tok % SEQ
    base = (tok[:, None] * (HEADS * D) + hh[:, None] * D) + p[None, :] * 2
    m = rmask[:, None]
    inv = tl.load(INV + rows, mask=rmask, other=0.0)
    xe = tl.load(QRAW + base, mask=m, other=0.0).to(tl.float32) * inv[:, None]
    xo = tl.load(QRAW + base + 1, mask=m, other=0.0).to(tl.float32) * inv[:, None]
    dye = tl.load(DQ + base, mask=m, other=0.0).to(tl.float32)
    dyo = tl.load(DQ + base + 1, mask=m, other=0.0).to(tl.float32)
    c = tl.load(COS + t[:, None] * HALF + p[None, :], mask=m, other=0.0).to(tl.float32)
    s = tl.load(SIN + t[:, None] * HALF + p[None, :], mask=m, other=0.0).to(tl.float32)
    ge = _bf16_rtne(_bf16_rtne(dye * c) + _bf16_rtne(dyo * s))
    go = _bf16_rtne(_bf16_rtne(-dye * s) + _bf16_rtne(dyo * c))
    dot = tl.sum(ge * xe + go * xo, axis=1) / D
    dxe = inv[:, None] * (ge - xe * dot[:, None])
    dxo = inv[:, None] * (go - xo * dot[:, None])
    tl.store(DQRAW + base, dxe.to(tl.bfloat16), mask=m)
    tl.store(DQRAW + base + 1, dxo.to(tl.bfloat16), mask=m)


@triton.jit  # type: ignore[untyped-decorator]
def _idx_k_bwd_kernel(  # type: ignore[no-untyped-def]
    KROT,
    KRAW,
    DKPOOL,
    INV,
    WGT,
    WPOOL,
    COS,
    SIN,
    DKRAW,
    DPW,
    SEQ,
    NWIN,
    SCALE: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    POOL: tl.constexpr,
):
    """Backward through index key pool + RoPE + RMSNorm; atomic-add d_pool_w."""
    pid = tl.program_id(0)
    w = pid % NWIN
    b = pid // NWIN
    r = tl.arange(0, POOL)
    p = tl.arange(0, HALF)
    t = w * POOL + r
    base = ((b * SEQ + t)[:, None] * D) + p[None, :] * 2
    ke = tl.load(KROT + base).to(tl.float32)
    ko = tl.load(KROT + base + 1).to(tl.float32)
    inv = tl.load(INV + b * SEQ + t)
    xe = tl.load(KRAW + base).to(tl.float32) * inv[:, None]
    xo = tl.load(KRAW + base + 1).to(tl.float32) * inv[:, None]
    c = tl.load(COS + t[:, None] * HALF + p[None, :]).to(tl.float32)
    s = tl.load(SIN + t[:, None] * HALF + p[None, :]).to(tl.float32)
    out_base = (b * NWIN + w) * D + p * 2
    gke = tl.load(DKPOOL + out_base).to(tl.float32)
    gko = tl.load(DKPOOL + out_base + 1).to(tl.float32)
    wgt = tl.load(WGT + b * SEQ + t)
    dweight = tl.sum(gke[None, :] * ke + gko[None, :] * ko, axis=1)
    wsum = tl.sum(wgt * dweight, axis=0)
    dlogit = _bf16_rtne(wgt * (dweight - wsum))
    glog = _bf16_rtne(dlogit * SCALE)
    we = tl.load(WPOOL + p * 2).to(tl.float32)
    wo = tl.load(WPOOL + p * 2 + 1).to(tl.float32)
    dke = _bf16_rtne(
        _bf16_rtne(wgt[:, None] * gke[None, :]) + _bf16_rtne(glog[:, None] * we[None, :])
    )
    dko = _bf16_rtne(
        _bf16_rtne(wgt[:, None] * gko[None, :]) + _bf16_rtne(glog[:, None] * wo[None, :])
    )
    ge = _bf16_rtne(_bf16_rtne(dke * c) + _bf16_rtne(dko * s))
    go = _bf16_rtne(_bf16_rtne(-dke * s) + _bf16_rtne(dko * c))
    dot = tl.sum(ge * xe + go * xo, axis=1) / D
    dxe = inv[:, None] * (ge - xe * dot[:, None])
    dxo = inv[:, None] * (go - xo * dot[:, None])
    tl.store(DKRAW + base, dxe.to(tl.bfloat16))
    tl.store(DKRAW + base + 1, dxo.to(tl.bfloat16))
    dpwe = tl.sum(_bf16_rtne(ke * glog[:, None]), axis=0)
    dpwo = tl.sum(_bf16_rtne(ko * glog[:, None]), axis=0)
    tl.atomic_add(DPW + p * 2, dpwe)
    tl.atomic_add(DPW + p * 2 + 1, dpwo)


@triton.jit  # type: ignore[untyped-decorator]
def _sparse_fwd_kernel(  # type: ignore[no-untyped-def]
    Q,
    C,
    SEL,
    OUT,
    LSE,
    WIN,
    S,
    NB,
    NQT,
    H,
    QOFF,
    QB_OFF,
    T,
    NQB,
    SCALE: tl.constexpr,
    DK: tl.constexpr,
    D_ROPE: tl.constexpr,
    DV0: tl.constexpr,
    DV1: tl.constexpr,
    DV: tl.constexpr,
    BLOCK: tl.constexpr,
    BQ: tl.constexpr,
    NQTB: tl.constexpr,
    TK: tl.constexpr,
    WPB: tl.constexpr,
    POOL: tl.constexpr,
    WRITE_WIN: tl.constexpr,
):
    """Block-sparse shared-KV MQA flash attention forward (bf16)."""
    pid = tl.program_id(0)
    h = pid % H
    tmp = pid // H
    qt = tmp % NQT
    b = tmp // NQT
    qb = qt // NQTB
    qb_abs = QB_OFF + qb
    qpos = qt * BQ + tl.arange(0, BQ)
    qpos_abs = QOFF + qpos
    d = tl.arange(0, DK)
    d0 = tl.arange(0, DV0)
    d1 = tl.arange(0, DV1)
    bk = tl.arange(0, BLOCK)
    q = tl.load(Q + ((b * S + qpos[:, None]) * (H + 1) + h) * DK + d[None, :])
    m_i = tl.full((BQ,), -1.0e30, tl.float32)
    l_i = tl.zeros((BQ,), tl.float32)
    acc0 = tl.zeros((BQ, DV0), tl.float32)
    acc1 = tl.zeros((BQ, DV1), tl.float32)
    sel_base = (b * NQB + qb) * TK
    n_valid = tl.minimum(TK, qb_abs + 1)
    for j in range(0, n_valid):
        kb = tl.load(SEL + sel_base + j).to(tl.int32)
        kb_s = tl.minimum(tl.maximum(kb, 0), NB - 1)
        kpos = kb_s * BLOCK + bk
        k = tl.load(C + (b * T + kpos[:, None]) * DK + d[None, :])
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
        kmask = (kpos[None, :] <= qpos_abs[:, None]) & (kb >= 0) & (kb <= qb_abs)
        s_m = tl.where(kmask, s, -1.0e30)
        row_max = tl.max(s_m, axis=1)
        m_new = tl.maximum(m_i, row_max)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(kmask, tl.exp(s_m - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v0 = tl.load(C + (b * T + kpos[:, None]) * DK + D_ROPE + d0[None, :])
        v1 = tl.load(C + (b * T + kpos[:, None]) * DK + D_ROPE + DV0 + d1[None, :])
        p_bf = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, v0, out_dtype=tl.float32)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, v1, out_dtype=tl.float32)
        m_i = m_new
    lse = m_i + tl.log(l_i)
    out0 = acc0 / l_i[:, None]
    out1 = acc1 / l_i[:, None]
    out_base = ((b * S + qpos[:, None]) * H + h) * DV
    tl.store(OUT + out_base + d0[None, :], out0.to(tl.bfloat16))
    tl.store(OUT + out_base + DV0 + d1[None, :], out1.to(tl.bfloat16))
    tl.store(LSE + (b * H + h) * S + qpos, lse)
    if WRITE_WIN:
        w_ar = tl.arange(0, WPB)
        win_base = ((b * S + qpos[:, None]) * H + h) * (TK * WPB)
        for j in range(0, n_valid):
            kb = tl.load(SEL + sel_base + j).to(tl.int32)
            kb_s = tl.minimum(tl.maximum(kb, 0), NB - 1)
            kpos = kb_s * BLOCK + bk
            k = tl.load(C + (b * T + kpos[:, None]) * DK + d[None, :])
            s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
            kmask = (kpos[None, :] <= qpos_abs[:, None]) & (kb >= 0) & (kb <= qb_abs)
            pn = tl.where(kmask, tl.exp(s - lse[:, None]), 0.0)
            pn3 = tl.reshape(pn, (BQ, WPB, POOL))
            wsum = tl.sum(pn3, axis=2)
            tl.store(WIN + win_base + j * WPB + w_ar[None, :], wsum)
        zero_win = tl.zeros((BQ, WPB), dtype=tl.float32)
        for j in range(n_valid, TK):
            tl.store(WIN + win_base + j * WPB + w_ar[None, :], zero_win)


@triton.jit  # type: ignore[untyped-decorator]
def _delta_kernel(  # type: ignore[no-untyped-def]
    OUT,
    DO,
    DELTA,
    S,
    H,
    DV0: tl.constexpr,
    DV1: tl.constexpr,
    DV: tl.constexpr,
    R: tl.constexpr,
):
    """`delta[b,h,s] = sum_d out[b,s,h,d] * do[b,s,h,d]` fp32."""
    bh = tl.program_id(0)
    pid1 = tl.program_id(1)
    b = bh // H
    h = bh % H
    s = pid1 * R + tl.arange(0, R)
    valid = s < S
    d0 = tl.arange(0, DV0)
    d1 = tl.arange(0, DV1)
    base = ((b * S + s[:, None]) * H + h) * DV
    o0 = tl.load(OUT + base + d0[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    g0 = tl.load(DO + base + d0[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    o1 = tl.load(OUT + base + DV0 + d1[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    g1 = tl.load(DO + base + DV0 + d1[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    delta = tl.sum(o0 * g0, axis=1) + tl.sum(o1 * g1, axis=1)
    tl.store(DELTA + (b * H + h) * S + s, delta, mask=valid)


@triton.jit  # type: ignore[untyped-decorator]
def _sparse_bwd_dq_kernel(  # type: ignore[no-untyped-def]
    Q,
    C,
    DO,
    OUT,
    LSE,
    DELTA,
    SEL,
    DQ,
    S,
    NB,
    NQT,
    H,
    QOFF,
    QB_OFF,
    T,
    NQB,
    SCALE: tl.constexpr,
    DK: tl.constexpr,
    D_ROPE: tl.constexpr,
    DV0: tl.constexpr,
    DV1: tl.constexpr,
    DV: tl.constexpr,
    BLOCK: tl.constexpr,
    BQ: tl.constexpr,
    NQTB: tl.constexpr,
    TK: tl.constexpr,
):
    """Block-sparse flash attention backward: dQ for selected blocks."""
    pid = tl.program_id(0)
    h = pid % H
    tmp = pid // H
    qt = tmp % NQT
    b = tmp // NQT
    qb = qt // NQTB
    qb_abs = QB_OFF + qb
    qpos = qt * BQ + tl.arange(0, BQ)
    qpos_abs = QOFF + qpos
    d = tl.arange(0, DK)
    d0 = tl.arange(0, DV0)
    d1 = tl.arange(0, DV1)
    bk = tl.arange(0, BLOCK)
    q = tl.load(Q + ((b * S + qpos[:, None]) * (H + 1) + h) * DK + d[None, :])
    obase = ((b * S + qpos[:, None]) * H + h) * DV
    do0 = tl.load(DO + obase + d0[None, :])
    do1 = tl.load(DO + obase + DV0 + d1[None, :])
    o0 = tl.load(OUT + obase + d0[None, :])
    o1 = tl.load(OUT + obase + DV0 + d1[None, :])
    lse = tl.load(LSE + (b * H + h) * S + qpos)
    delta = tl.sum(o0.to(tl.float32) * do0.to(tl.float32), axis=1) + tl.sum(
        o1.to(tl.float32) * do1.to(tl.float32), axis=1
    )
    tl.store(DELTA + (b * H + h) * S + qpos, delta)
    dq_acc = tl.zeros((BQ, DK), tl.float32)
    sel_base = (b * NQB + qb) * TK
    for j in range(0, TK):
        kb = tl.load(SEL + sel_base + j).to(tl.int32)
        kb_s = tl.minimum(tl.maximum(kb, 0), NB - 1)
        kpos = kb_s * BLOCK + bk
        k = tl.load(C + (b * T + kpos[:, None]) * DK + d[None, :])
        v0 = tl.load(C + (b * T + kpos[:, None]) * DK + D_ROPE + d0[None, :])
        v1 = tl.load(C + (b * T + kpos[:, None]) * DK + D_ROPE + DV0 + d1[None, :])
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
        kmask = (kpos[None, :] <= qpos_abs[:, None]) & (kb >= 0) & (kb <= qb_abs)
        p = tl.where(kmask, tl.exp(s - lse[:, None]), 0.0)
        dp = tl.dot(do0, tl.trans(v0), out_dtype=tl.float32) + tl.dot(
            do1, tl.trans(v1), out_dtype=tl.float32
        )
        ds = p * (dp - delta[:, None]) * SCALE
        dq_acc += tl.dot(ds.to(tl.bfloat16), k, out_dtype=tl.float32)
    tl.store(
        DQ + ((b * S + qpos[:, None]) * (H + 1) + h) * DK + d[None, :],
        dq_acc.to(tl.bfloat16),
    )


@triton.jit  # type: ignore[untyped-decorator]
def _sparse_bwd_dkv_kernel(  # type: ignore[no-untyped-def]
    Q,
    C,
    DO,
    LSE,
    DELTA,
    COUNTS,
    INV,
    DC,
    S,
    T,
    NB,
    NQB,
    QOFF,
    H,
    SCALE: tl.constexpr,
    DK: tl.constexpr,
    D_ROPE: tl.constexpr,
    DV: tl.constexpr,
    BLOCK: tl.constexpr,
    BK: tl.constexpr,
    BQK: tl.constexpr,
    KEY_SPLIT: tl.constexpr,
):
    """Block-sparse flash attention backward: dK+dV into shared C via inverse map."""
    pid = tl.program_id(0)
    split = pid % KEY_SPLIT
    tmp = pid // KEY_SPLIT
    kb = tmp % NB
    b = tmp // NB
    kpos = kb * BLOCK + split * BK + tl.arange(0, BK)
    d = tl.arange(0, DK)
    q_ar = tl.arange(0, BQK)
    c_tile = tl.load(C + (b * T + kpos[:, None]) * DK + d[None, :])
    dc_acc = tl.zeros((BK, DK), tl.float32)
    gid = b * NB + kb
    end = tl.load(COUNTS + gid)
    d_do = tl.maximum(d - D_ROPE, 0)
    do_ok = (d >= D_ROPE) & (d < D_ROPE + DV)
    for e in range(0, end):
        qb = tl.load(INV + gid * NQB + e)
        for qs in range(0, BLOCK, BQK):
            qpos = qb * BLOCK + qs + q_ar
            qpos_abs = QOFF + qpos
            for h in range(0, H):
                q = tl.load(Q + ((b * S + qpos[:, None]) * (H + 1) + h) * DK + d[None, :])
                lse = tl.load(LSE + (b * H + h) * S + qpos)
                delta = tl.load(DELTA + (b * H + h) * S + qpos)
                do = tl.load(
                    DO + ((b * S + qpos[:, None]) * H + h) * DV + d_do[None, :],
                    mask=do_ok[None, :],
                    other=0.0,
                )
                s = tl.dot(q, tl.trans(c_tile), out_dtype=tl.float32) * SCALE
                kmask = kpos[None, :] <= qpos_abs[:, None]
                p = tl.where(kmask, tl.exp(s - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(c_tile), out_dtype=tl.float32)
                ds = p * (dp - delta[:, None]) * SCALE
                dc_acc += tl.dot(tl.trans(ds.to(tl.bfloat16)), q, out_dtype=tl.float32)
                dc_acc += tl.dot(tl.trans(p.to(tl.bfloat16)), do, out_dtype=tl.float32)
    tl.store(
        DC + (b * T + kpos[:, None]) * DK + d[None, :],
        dc_acc.to(tl.bfloat16),
    )


@triton.jit  # type: ignore[untyped-decorator]
def _inv_selection_kernel(  # type: ignore[no-untyped-def]
    SEL,
    COUNTS,
    INV,
    NQB,
    NB,
    QB_OFF,
    TK,
    BTK: tl.constexpr,
):
    """Build inverse selection lists: for each (b, kb), INV[...] holds qblocks."""
    row = tl.program_id(0)
    blk = tl.program_id(1)
    qb = row % NQB
    b = row // NQB
    slots = blk * BTK + tl.arange(0, BTK)
    mask = slots < TK
    kb = tl.load(SEL + row * TK + slots, mask=mask, other=0).to(tl.int32)
    ok = mask & (kb >= 0) & (kb <= qb + QB_OFF)
    bucket = b * NB + tl.maximum(kb, 0)
    old = tl.atomic_add(COUNTS + bucket, 1, mask=ok)
    tl.store(INV + bucket * NQB + old, qb, mask=ok)


@triton.jit  # type: ignore[untyped-decorator]
def _select_blocks_kernel(  # type: ignore[no-untyped-def]
    PART,
    SEL,
    NB,
    H: tl.constexpr,
    TK: tl.constexpr,
    BK: tl.constexpr,
):
    """`SEL[b,qb,:]`: top-TK key blocks from max-over-heads partial scores."""
    row = tl.program_id(0)
    idx = tl.arange(0, BK)
    mask = idx < NB
    base = row * H * NB
    vals = tl.full((BK,), -1.0e30, tl.float32)
    for h in range(0, H):
        v = tl.load(PART + base + h * NB + idx, mask=mask, other=-1.0e30)
        vals = tl.maximum(vals, v)
    out_base = row * TK
    for j in range(0, TK):
        best = tl.argmax(vals, axis=0)
        best_val = tl.max(vals, axis=0)
        pick = tl.where(best_val > -1.0e20, best, -1)
        tl.store(SEL + out_base + j, pick.to(tl.int64))
        vals = tl.where(idx == best, -1.0e31, vals)


@triton.jit  # type: ignore[untyped-decorator]
def _kl_fwd_kernel(  # type: ignore[no-untyped-def]
    Q,
    KSEL,
    WIN,
    SEL,
    GM,
    COLSUM,
    DS_OUT,
    KL_OUT,
    S,
    NB,
    QB_OFF,
    SCALE: tl.constexpr,
    INV_BS: tl.constexpr,
    COEFF: tl.constexpr,
    LOG_HI: tl.constexpr,
    D: tl.constexpr,
    HI: tl.constexpr,
    HI_PAD: tl.constexpr,
    HQ: tl.constexpr,
    HQ_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    WPB: tl.constexpr,
    TK: tl.constexpr,
    WT: tl.constexpr,
):
    """Fused window-level indexer KL: teacher from `win`, student logits fused.

    One program owns one query token: pass 1 computes logsumexp over all index
    heads and selected windows and the per-main-head teacher mass; pass 2 writes
    the KL value and the scaled gradient `dKL/dlogits` for the backward.
    """
    pid = tl.program_id(0)
    b = pid // S
    t = pid % S
    qb = t // BLOCK
    W: tl.constexpr = TK * WPB
    h_idx = tl.arange(0, HI_PAD)
    d_idx = tl.arange(0, D)
    h_valid = h_idx < HI
    q = tl.load(
        Q + ((b * S + t) * HI + h_idx[:, None]) * D + d_idx[None, :],
        mask=h_valid[:, None],
        other=0.0,
    )
    g_idx = tl.arange(0, HQ_PAD)
    g_valid = g_idx < HQ
    sel_base = (b * NB + qb) * TK
    kbase = (b * NB + qb) * W
    m_i = tl.zeros((1,), dtype=tl.float32) - 1.0e30
    l_i = tl.zeros((1,), dtype=tl.float32)
    mass = tl.zeros((HQ_PAD,), dtype=tl.float32)
    for w0 in range(0, W, WT):
        w = w0 + tl.arange(0, WT)
        j = w // WPB
        sel = tl.load(SEL + sel_base + j).to(tl.int32)
        past = (sel >= 0) & (sel < qb + QB_OFF)
        k = tl.load(KSEL + (kbase + w[:, None]) * D + d_idx[None, :])
        dots = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        sb = dots.to(tl.bfloat16)
        s = (sb.to(tl.float32) * SCALE).to(tl.bfloat16).to(tl.float32)
        s = tl.where(past[None, :], s, -1.0e4)
        smax = tl.where(h_valid[:, None], s, -1.0e30)
        tile_max = tl.max(tl.max(smax, axis=1), axis=0)
        m_new = tl.maximum(m_i, tile_max)
        ex = tl.where(h_valid[:, None], tl.exp(s - m_new), 0.0)
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.sum(ex, axis=1), axis=0)
        m_i = m_new
        win = tl.load(
            WIN + ((b * S + t) * HQ + g_idx[:, None]) * W + w[None, :],
            mask=g_valid[:, None],
            other=0.0,
        )
        win = tl.where(past[None, :], win, 0.0)
        mass += tl.sum(win, axis=1)
    lse = m_i + tl.log(tl.maximum(l_i, 1.0e-30))
    cs = tl.load(COLSUM + g_idx, mask=g_valid, other=0.0)
    pt_mass = mass * cs / tl.maximum(mass, 1.0e-6)
    p_total = tl.sum(pt_mass, axis=0)
    kl_t = tl.zeros((1,), dtype=tl.float32)
    for w0 in range(0, W, WT):
        w = w0 + tl.arange(0, WT)
        j = w // WPB
        sel = tl.load(SEL + sel_base + j).to(tl.int32)
        past = (sel >= 0) & (sel < qb + QB_OFF)
        k = tl.load(KSEL + (kbase + w[:, None]) * D + d_idx[None, :])
        dots = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        sb = dots.to(tl.bfloat16)
        s = (sb.to(tl.float32) * SCALE).to(tl.bfloat16).to(tl.float32)
        s = tl.where(past[None, :], s, -1.0e4)
        p_s = tl.where(h_valid[:, None], tl.exp(s - lse), 0.0)
        pt = tl.zeros((HI_PAD, WT), dtype=tl.float32)
        for g in range(0, HQ):
            win_g = tl.load(WIN + ((b * S + t) * HQ + g) * W + w)
            win_g = tl.where(past, win_g, 0.0)
            mg = tl.sum(tl.where(g_idx == g, mass, 0.0), axis=0)
            pg = win_g / tl.maximum(mg, 1.0e-6)
            gm_col = tl.load(GM + h_idx * HQ + g, mask=h_valid, other=0.0)
            pt += gm_col[:, None] * pg[None, :]
        log_pt = tl.log(tl.maximum(pt, 1.0e-9))
        log_student = s - lse + LOG_HI
        kl_t += tl.sum(
            tl.sum(tl.where(h_valid[:, None], pt * (log_pt - log_student), 0.0), axis=1),
            axis=0,
        )
        ds = (p_total * p_s - pt) * (INV_BS * COEFF)
        ds = tl.where(h_valid[:, None] & past[None, :], ds, 0.0)
        tl.store(
            DS_OUT + ((b * S + t) * HI + h_idx[:, None]) * W + w[None, :],
            ds.to(tl.bfloat16),
            mask=h_valid[:, None],
        )
    tl.store(KL_OUT + b * S + t, tl.sum(kl_t, axis=0))


@triton.jit  # type: ignore[untyped-decorator]
def _kl_bwd_dq_kernel(  # type: ignore[no-untyped-def]
    DS,
    KSEL,
    DQ,
    RATIO,
    S,
    NB,
    SCALE: tl.constexpr,
    D: tl.constexpr,
    HI: tl.constexpr,
    HI_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    WPB: tl.constexpr,
    TK: tl.constexpr,
    WT: tl.constexpr,
):
    """`dq_i[t,h,:] = sum_w ds[t,h,w] * k_sel[qb,w,:]` (bf16 output)."""
    pid = tl.program_id(0)
    b = pid // S
    t = pid % S
    qb = t // BLOCK
    W: tl.constexpr = TK * WPB
    ratio = tl.load(RATIO + 0)
    h_idx = tl.arange(0, HI_PAD)
    d_idx = tl.arange(0, D)
    h_valid = h_idx < HI
    kbase = (b * NB + qb) * W
    acc = tl.zeros((HI_PAD, D), dtype=tl.float32)
    for w0 in range(0, W, WT):
        w = w0 + tl.arange(0, WT)
        g1 = tl.load(
            DS + ((b * S + t) * HI + h_idx[:, None]) * W + w[None, :],
            mask=h_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        g1 = (g1 * ratio).to(tl.bfloat16)
        g2 = (g1.to(tl.float32) * SCALE).to(tl.bfloat16)
        k = tl.load(KSEL + (kbase + w[:, None]) * D + d_idx[None, :])
        acc += tl.dot(g2, k, out_dtype=tl.float32)
    tl.store(
        DQ + ((b * S + t) * HI + h_idx[:, None]) * D + d_idx[None, :],
        acc.to(tl.bfloat16),
        mask=h_valid[:, None],
    )


@triton.jit  # type: ignore[untyped-decorator]
def _kl_bwd_dk_kernel(  # type: ignore[no-untyped-def]
    DS,
    Q,
    DKSEL,
    RATIO,
    S,
    NB,
    SCALE: tl.constexpr,
    D: tl.constexpr,
    HI: tl.constexpr,
    HI_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    WPB: tl.constexpr,
    TK: tl.constexpr,
    WT: tl.constexpr,
):
    """`dk_sel[b,qb,w,:] = sum_{t in qb,h} ds[t,h,w] * q_i[t,h,:]` (bf16)."""
    pid = tl.program_id(0)
    W: tl.constexpr = TK * WPB
    NWT: tl.constexpr = W // WT
    wt = pid % NWT
    tmp = pid // NWT
    qb = tmp % NB
    b = tmp // NB
    ratio = tl.load(RATIO + 0)
    w = wt * WT + tl.arange(0, WT)
    h_idx = tl.arange(0, HI_PAD)
    d_idx = tl.arange(0, D)
    h_valid = h_idx < HI
    acc = tl.zeros((WT, D), dtype=tl.float32)
    for tt in range(0, BLOCK):
        t = qb * BLOCK + tt
        g1 = tl.load(
            DS + ((b * S + t) * HI + h_idx[:, None]) * W + w[None, :],
            mask=h_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        g1 = (g1 * ratio).to(tl.bfloat16)
        g2 = (g1.to(tl.float32) * SCALE).to(tl.bfloat16)
        q = tl.load(
            Q + ((b * S + t) * HI + h_idx[:, None]) * D + d_idx[None, :],
            mask=h_valid[:, None],
            other=0.0,
        )
        acc += tl.dot(tl.trans(g2), q, out_dtype=tl.float32)
    tl.store(
        DKSEL + ((b * NB + qb) * W + w[:, None]) * D + d_idx[None, :],
        acc.to(tl.bfloat16),
    )


@triton.jit  # type: ignore[untyped-decorator]
def _reduce_heads_kernel(  # type: ignore[no-untyped-def]
    IN,
    OUT,
    NB,
    H: tl.constexpr,
    BK: tl.constexpr,
):
    """`OUT[b,qb,kb] = max_h IN[b,qb,h,kb]` for the block-score partials."""
    row = tl.program_id(0)
    blk = tl.program_id(1)
    idx = blk * BK + tl.arange(0, BK)
    mask = idx < NB
    base = row * H * NB
    m = tl.full((BK,), -1.0e30, tl.float32)
    for h in range(0, H):
        v = tl.load(IN + base + h * NB + idx, mask=mask, other=-1.0e30)
        m = tl.maximum(m, v)
    tl.store(OUT + row * NB + idx, m, mask=mask)


@triton.jit  # type: ignore[untyped-decorator]
def _qik_pool_kernel(  # type: ignore[no-untyped-def]
    X,
    COS,
    SIN,
    WPOOL,
    OUT,
    SEQ,
    NWIN,
    SCALE: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    POOL: tl.constexpr,
    H: tl.constexpr,
    STRIDE: tl.constexpr,
):
    """One program per (window, chunk): norm+RoPE q_i chunks; pool chunk H."""
    pid = tl.program_id(0)
    nch: tl.constexpr = H + 1
    chunk = pid % nch
    tmp = pid // nch
    w = tmp % NWIN
    b = tmp // NWIN
    r = tl.arange(0, POOL)
    p = tl.arange(0, HALF)
    t = w * POOL + r
    tok = b * SEQ + t
    base = tok[:, None] * STRIDE + chunk * D + p[None, :] * 2
    even = tl.load(X + base).to(tl.float32)
    odd = tl.load(X + base + 1).to(tl.float32)
    sumsq = tl.sum(even * even + odd * odd, axis=1)
    inv = tl.rsqrt(sumsq / D + 1.0e-6)
    e_n = _bf16_rtne(even * inv[:, None])
    o_n = _bf16_rtne(odd * inv[:, None])
    c = tl.load(COS + t[:, None] * HALF + p[None, :]).to(tl.float32)
    s = tl.load(SIN + t[:, None] * HALF + p[None, :]).to(tl.float32)
    e_r = _bf16_rtne(_bf16_rtne(e_n * c) - _bf16_rtne(o_n * s))
    o_r = _bf16_rtne(_bf16_rtne(e_n * s) + _bf16_rtne(o_n * c))
    if chunk < H:
        tl.store(X + base, e_r.to(tl.bfloat16))
        tl.store(X + base + 1, o_r.to(tl.bfloat16))
    else:
        we = _bf16_rtne(tl.load(WPOOL + p * 2).to(tl.float32))
        wo = _bf16_rtne(tl.load(WPOOL + p * 2 + 1).to(tl.float32))
        pe = _bf16_rtne(e_r * we[None, :])
        po = _bf16_rtne(o_r * wo[None, :])
        logit_sum = _bf16_rtne(tl.sum(pe + po, axis=1))
        logits = _bf16_rtne(logit_sum * SCALE)
        lmax = tl.max(logits, axis=0)
        ex = tl.exp(logits - lmax)
        wgt = ex / tl.sum(ex, axis=0)
        pooled_e = tl.sum(wgt[:, None] * e_r, axis=0)
        pooled_o = tl.sum(wgt[:, None] * o_r, axis=0)
        out_base = (b * NWIN + w) * D + p * 2
        tl.store(OUT + out_base, pooled_e.to(tl.bfloat16))
        tl.store(OUT + out_base + 1, pooled_o.to(tl.bfloat16))


def _rope_tables(rope_base: float, dim: int, max_seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    half = dim // 2
    freq = rope_base ** (-2.0 * torch.arange(half, dtype=torch.float32) / dim)
    angle = torch.outer(torch.arange(max_seq, dtype=torch.float32), freq)
    return angle.cos(), angle.sin()


def _rotate_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    even, odd = x[..., 0::2], x[..., 1::2]
    turned = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return turned.flatten(-2)


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    """Parameter-free RMSNorm (paper Eq. 4), one fused kernel on CUDA."""
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


def _rope_launch(
    x: torch.Tensor,
    out: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    seq: int,
    heads: int,
    *,
    inverse: bool,
    lowp: bool,
) -> None:
    rows = x.numel() // x.shape[-1]
    grid = (triton.cdiv(rows, 4),)
    _rope_kernel[grid](
        x,
        out,
        cos,
        sin,
        rows,
        seq,
        heads,
        D=x.shape[-1],
        HALF=cos.shape[-1],
        ROWS=4,
        INVERSE=inverse,
        LOWP=lowp,
        num_warps=2,
    )


class _RopeFn(torch.autograd.Function):
    """In-place RoPE on `[b, s, heads, d]` with the adjoint rotation backward."""

    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seq: int, heads: int
    ) -> torch.Tensor:
        lowp = x.dtype == torch.bfloat16
        _rope_launch(x, x, cos, sin, seq, heads, inverse=False, lowp=lowp)
        ctx.save_for_backward(cos, sin)
        ctx.seq = seq
        ctx.heads = heads
        ctx.lowp = lowp
        return x

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        cos, sin = ctx.saved_tensors
        g = grad if grad.is_contiguous() else grad.contiguous()
        _rope_launch(g, g, cos, sin, ctx.seq, ctx.heads, inverse=True, lowp=ctx.lowp)
        return g, None, None, None, None


def _rotate_inplace(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seq: int, heads: int
) -> torch.Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    if not torch.is_grad_enabled() or not x.requires_grad:
        _rope_launch(x, x, cos, sin, seq, heads, inverse=False, lowp=x.dtype == torch.bfloat16)
        return x
    return cast(torch.Tensor, _RopeFn.apply(x, cos, sin, seq, heads))


DV0 = 128
DV1 = 64


def _sparse_fwd_launch(
    qc: torch.Tensor,
    c_all: torch.Tensor,
    sel: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    win: torch.Tensor,
    *,
    q_off: int,
    scale: float,
    tk: int,
    block: int,
    wpb: int,
    pool: int,
    bq: int,
    write_win: bool,
    num_warps: int,
) -> None:
    batch, seq, nch, dk = qc.shape
    heads = nch - 1
    nqt = seq // bq
    nqb = seq // block
    total = c_all.shape[1]
    nb = total // block
    grid = (batch * nqt * heads,)
    _sparse_fwd_kernel[grid](
        qc,
        c_all,
        sel,
        out,
        lse,
        win,
        seq,
        nb,
        nqt,
        heads,
        q_off,
        q_off // block,
        total,
        nqb,
        SCALE=scale,
        DK=dk,
        D_ROPE=64,
        DV0=DV0,
        DV1=DV1,
        DV=192,
        BLOCK=block,
        BQ=bq,
        NQTB=block // bq,
        TK=tk,
        WPB=wpb,
        POOL=pool,
        WRITE_WIN=write_win,
        num_warps=num_warps,
        num_stages=1,
    )


class _SparseAttnFn(torch.autograd.Function):
    """Block-sparse shared-KV MQA attention (bf16, fwd+bwd Triton).

    Queries are the current chunk `qc [b, S, H+1, DK]` (heads + shared c slot);
    keys/values are read from `c_all [b, T, DK]` (past chunks + current keys),
    with block selections in global block ids and `q_off` the absolute token
    offset of the chunk. The past slice of `c_all` is detached by the caller.
    """

    @staticmethod
    def forward(
        ctx: Any,
        qc: torch.Tensor,
        c_all: torch.Tensor,
        sel: torch.Tensor,
        scale: float,
        tk: int,
        block: int,
        heads: int,
        d_rope: int,
        dv: int,
        bq: int,
        wpb: int,
        pool: int,
        write_win: bool,
        q_off: int,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch, seq, _nch, _dk = qc.shape
        out = torch.empty((batch, seq, heads * dv), dtype=qc.dtype, device=qc.device)
        lse = torch.empty((batch, heads, seq), dtype=torch.float32, device=qc.device)
        win = (
            torch.empty((batch, seq, heads, tk * wpb), dtype=torch.float32, device=qc.device)
            if write_win
            else out
        )
        _sparse_fwd_launch(
            qc,
            c_all,
            sel,
            out,
            lse,
            win,
            q_off=q_off,
            scale=scale,
            tk=tk,
            block=block,
            wpb=wpb,
            pool=pool,
            bq=bq,
            write_win=write_win,
            num_warps=4,
        )
        ctx.save_for_backward(qc, c_all, sel, out, lse)
        ctx.scale = scale
        ctx.tk = tk
        ctx.block = block
        ctx.heads = heads
        ctx.d_rope = d_rope
        ctx.dv = dv
        ctx.bq = bq
        ctx.wpb = wpb
        ctx.pool = pool
        ctx.write_win = write_win
        ctx.q_off = q_off
        if write_win:
            ctx.mark_non_differentiable(win)
            return out, win
        return out

    @staticmethod
    def backward(ctx: Any, *grads: Any) -> tuple[Any, ...]:
        grad_out: torch.Tensor = grads[0]
        qc, c_all, sel, out, lse = ctx.saved_tensors
        batch, seq, nch, dk = qc.shape
        heads = nch - 1
        do = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        block = ctx.block
        nqb = seq // block
        total = c_all.shape[1]
        nb = total // block
        scale = ctx.scale
        delta = torch.empty((batch, heads, seq), dtype=torch.float32, device=qc.device)
        nqt = seq // ctx.bq
        dqc = torch.empty_like(qc)
        dqc[:, :, heads, :] = 0
        _sparse_bwd_dq_kernel[(batch * nqt * heads,)](
            qc,
            c_all,
            do,
            out,
            lse,
            delta,
            sel,
            dqc,
            seq,
            nb,
            nqt,
            heads,
            ctx.q_off,
            ctx.q_off // block,
            total,
            nqb,
            SCALE=scale,
            DK=dk,
            D_ROPE=ctx.d_rope,
            DV0=DV0,
            DV1=DV1,
            DV=192,
            BLOCK=block,
            BQ=ctx.bq,
            NQTB=block // ctx.bq,
            TK=ctx.tk,
            num_warps=4,
            num_stages=2,
        )
        tk_blk = triton.next_power_of_2(ctx.tk)
        flat = torch.zeros((batch * nb * (1 + nqb),), dtype=torch.int32, device=qc.device)
        counts = flat[: batch * nb]
        inv = flat[batch * nb :].view(batch * nb, nqb)
        _inv_selection_kernel[(batch * nqb, triton.cdiv(ctx.tk, tk_blk))](
            sel, counts, inv, nqb, nb, ctx.q_off // block, ctx.tk, BTK=tk_blk, num_warps=1
        )
        key_split = 1 if block <= 16 else 2
        bk = block // key_split
        dc_all = torch.empty_like(c_all)
        _sparse_bwd_dkv_kernel[(batch * nb * key_split,)](
            qc,
            c_all,
            do,
            lse,
            delta,
            counts,
            inv,
            dc_all,
            seq,
            total,
            nb,
            nqb,
            ctx.q_off,
            heads,
            SCALE=scale,
            DK=dk,
            D_ROPE=ctx.d_rope,
            DV=ctx.dv,
            BLOCK=block,
            BK=bk,
            BQK=16 if seq >= 4096 else block,
            KEY_SPLIT=key_split,
            num_warps=4,
            num_stages=1,
        )
        return dqc, dc_all, None, None, None, None, None, None, None, None, None, None, None, None


class _CatLinearFn(torch.autograd.Function):
    """Two plain Linear projections as one cached-weight GEMM, split grads backward."""

    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, wq: torch.Tensor, wc: torch.Tensor, wcat: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(x, wcat)
        ctx.split = wq.shape[0]
        return F.linear(x, wcat)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        x, wcat = ctx.saved_tensors
        g = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        need_x, need_q, need_c, _ = ctx.needs_input_grad
        n = x.numel() // x.shape[-1]
        g2 = g.reshape(n, wcat.shape[0])
        dx = torch.matmul(g2, wcat).view_as(x) if need_x else None
        if need_q or need_c:
            x2 = x.reshape(n, x.shape[-1])
            dw = torch.matmul(g2.t(), x2)
            dwq = dw[: ctx.split] if need_q else None
            dwc = dw[ctx.split :] if need_c else None
        else:
            dwq = None
            dwc = None
        return dx, dwq, dwc, None


def _gather_k_sel(k_pool: torch.Tensor, selected: torch.Tensor, wpb: int, w: int) -> torch.Tensor:
    """Gather pooled index keys for the top-k blocks of every query block."""
    batch, nb, _tk = selected.shape
    nwin = k_pool.shape[1]
    device = k_pool.device
    rows = k_pool.reshape(batch * nwin, k_pool.shape[-1])
    safe = selected.clamp_min(0)
    k_idx = (safe[..., None] * wpb + torch.arange(wpb, device=device)).reshape(batch, nb, w)
    off = torch.arange(batch, device=device)[:, None, None] * nwin
    flat = (off + k_idx).reshape(-1)
    return rows.index_select(0, flat).view(batch, nb, w, k_pool.shape[-1])


class _KlLossFn(torch.autograd.Function):
    """Fused window-level indexer KL loss with Triton forward/backward."""

    @staticmethod
    def forward(
        ctx: Any,
        q_i: torch.Tensor,
        k_pool: torch.Tensor,
        win: torch.Tensor,
        selected: torch.Tensor,
        group_map: torch.Tensor,
        colsum: torch.Tensor,
        scale: float,
        coeff: float,
        block: int,
        wpb: int,
        top_k: int,
        qb_off: int = 0,
    ) -> torch.Tensor:
        batch, seq, hi, d = q_i.shape
        nb = seq // block
        w = top_k * wpb
        k_sel = _gather_k_sel(k_pool, selected, wpb, w)
        ds = torch.empty((batch, seq, hi, w), dtype=torch.bfloat16, device=q_i.device)
        kl_tok = torch.empty((batch, seq), dtype=torch.float32, device=q_i.device)
        wt = 64 if w % 64 == 0 else (32 if w % 32 == 0 else 16)
        pad = max(16, triton.next_power_of_2(hi))
        hq_pad = max(2, triton.next_power_of_2(win.shape[2]))
        _kl_fwd_kernel[(batch * seq,)](
            q_i,
            k_sel,
            win,
            selected,
            group_map,
            colsum,
            ds,
            kl_tok,
            seq,
            nb,
            qb_off,
            SCALE=float(scale),
            INV_BS=1.0 / float(batch * seq * block),
            COEFF=float(coeff),
            LOG_HI=math.log(hi),
            D=d,
            HI=hi,
            HI_PAD=pad,
            HQ=win.shape[2],
            HQ_PAD=hq_pad,
            BLOCK=block,
            WPB=wpb,
            TK=top_k,
            WT=wt,
            num_warps=4,
        )
        kl = kl_tok.sum() / float(batch * seq * block)
        ctx.save_for_backward(q_i, k_sel, ds, selected)
        ctx.scale = float(scale)
        ctx.coeff = float(coeff)
        ctx.block = block
        ctx.wpb = wpb
        ctx.top_k = top_k
        ctx.nwin = k_pool.shape[1]
        ctx.qb_off = qb_off
        return kl

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[Any, ...]:
        q_i, k_sel, ds, selected = ctx.saved_tensors
        batch, seq, hi, d = q_i.shape
        nb = seq // ctx.block
        w = ctx.top_k * ctx.wpb
        wt = 64 if w % 64 == 0 else (32 if w % 32 == 0 else 16)
        pad = max(16, triton.next_power_of_2(hi))
        ratio = (grad.to(torch.float32) / ctx.coeff).reshape(1).contiguous()
        dq = torch.empty_like(q_i)
        _kl_bwd_dq_kernel[(batch * seq,)](
            ds,
            k_sel,
            dq,
            ratio,
            seq,
            nb,
            SCALE=ctx.scale,
            D=d,
            HI=hi,
            HI_PAD=pad,
            BLOCK=ctx.block,
            WPB=ctx.wpb,
            TK=ctx.top_k,
            WT=wt,
            num_warps=4,
        )
        dk_sel = torch.empty((batch, nb, w, d), dtype=torch.bfloat16, device=q_i.device)
        _kl_bwd_dk_kernel[(batch * nb * (w // wt),)](
            ds,
            q_i,
            dk_sel,
            ratio,
            seq,
            nb,
            SCALE=ctx.scale,
            D=d,
            HI=hi,
            HI_PAD=pad,
            BLOCK=ctx.block,
            WPB=ctx.wpb,
            TK=ctx.top_k,
            WT=wt,
            num_warps=4,
        )
        device = q_i.device
        safe = selected.clamp_min(0)
        k_idx = (safe[..., None] * ctx.wpb + torch.arange(ctx.wpb, device=device)).reshape(
            batch, nb, w
        )
        off = torch.arange(batch, device=device)[:, None, None] * ctx.nwin
        flat = (off + k_idx).reshape(-1)
        dk_pool = torch.zeros((batch * ctx.nwin, d), dtype=torch.float32, device=device)
        dk_pool.index_add_(0, flat, dk_sel.reshape(-1, d).to(torch.float32))
        dk_pool = dk_pool.to(q_i.dtype).view(batch, ctx.nwin, d)
        return dq, dk_pool, None, None, None, None, None, None, None, None, None, None


class _IndexNormPoolFn(torch.autograd.Function):
    """Fused indexer norm+RoPE+softmax-pool with Triton forward/backward."""

    @staticmethod
    def forward(
        ctx: Any,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pool_w: torch.Tensor,
        scale: float,
        seq: int,
        heads: int,
        pool: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, s, h, d = q_raw.shape
        nwin = s // pool
        qi = torch.empty_like(q_raw)
        rows = batch * s * h
        inv_q = torch.empty((rows,), dtype=torch.float32, device=q_raw.device)
        rows_per = 8
        _idx_q_norm_rope_kernel[(triton.cdiv(rows, rows_per),)](
            q_raw,
            qi,
            inv_q,
            cos,
            sin,
            rows,
            seq,
            heads,
            D=d,
            HALF=d // 2,
            ROWS=rows_per,
            num_warps=4,
        )
        k_rot = torch.empty_like(k_raw)
        k_pool = torch.empty((batch, nwin, d), dtype=k_raw.dtype, device=k_raw.device)
        inv_k = torch.empty((batch, s), dtype=torch.float32, device=q_raw.device)
        wgt = torch.empty((batch, s), dtype=torch.float32, device=q_raw.device)
        _idx_k_pool_fwd_kernel[(batch * nwin,)](
            k_raw,
            k_rot,
            k_pool,
            inv_k,
            wgt,
            cos,
            sin,
            pool_w,
            seq,
            nwin,
            SCALE=float(scale),
            D=d,
            HALF=d // 2,
            POOL=pool,
            num_warps=4,
        )
        ctx.save_for_backward(q_raw, k_raw, k_rot, inv_q, inv_k, wgt, cos, sin, pool_w)
        ctx.scale = float(scale)
        ctx.seq = seq
        ctx.heads = heads
        ctx.pool = pool
        return qi, k_pool

    @staticmethod
    def backward(ctx: Any, dqi: torch.Tensor, dkpool: torch.Tensor) -> tuple[Any, ...]:
        q_raw, k_raw, k_rot, inv_q, inv_k, wgt, cos, sin, pool_w = ctx.saved_tensors
        batch, seq, heads, d = q_raw.shape
        nwin = seq // ctx.pool
        rows = batch * seq * heads
        dqraw = torch.empty_like(q_raw)
        rows_per = 8
        _idx_q_bwd_kernel[(triton.cdiv(rows, rows_per),)](
            q_raw,
            dqi.contiguous(),
            inv_q,
            cos,
            sin,
            dqraw,
            rows,
            seq,
            heads,
            D=d,
            HALF=d // 2,
            ROWS=rows_per,
            num_warps=4,
        )
        dkraw = torch.empty_like(k_rot)
        dpw = torch.zeros((d,), dtype=torch.float32, device=q_raw.device)
        _idx_k_bwd_kernel[(batch * nwin,)](
            k_rot,
            k_raw,
            dkpool.contiguous(),
            inv_k,
            wgt,
            pool_w,
            cos,
            sin,
            dkraw,
            dpw,
            seq,
            nwin,
            SCALE=ctx.scale,
            D=d,
            HALF=d // 2,
            POOL=ctx.pool,
            num_warps=4,
        )
        return dqraw, dkraw, None, None, dpw.to(pool_w.dtype), None, None, None, None


class MSA2Attention(nn.Module):
    """MSA2-lite attention layer (see module docstring)."""

    def __init__(
        self,
        d_model: int,
        *,
        head_dim: int = 256,
        d_rope: int = 64,
        dv: int | None = None,
        n_index_heads: int = 8,
        d_index: int = 64,
        block_size: int = 64,
        top_k: int = 16,
        pool_window: int = 4,
        max_seq: int,
        rope_base: float = ROPE_BASE,
        write_std: float = INIT_STD,
        kl_coeff: float = 0.1,
        layer_index: int = 0,
        chunk_elements: int = 16_000_000,
        fast_indexer: bool = True,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        if d_model < 1 or head_dim < 2 or d_model % head_dim:
            raise LoudError(
                f"MSA2 needs d_model divisible by head_dim, got {d_model} / {head_dim}",
                "d_model = Hq * head_dim; use head_dim 256",
            )
        if d_rope < 2 or d_rope % 2 or d_rope > head_dim:
            raise LoudError(
                f"MSA2 d_rope={d_rope} must be even and in [2, head_dim={head_dim}]",
                "RoPE rotates the first d_rope channels of keys and queries",
            )
        value_dim = head_dim - d_rope if dv is None else dv
        if value_dim < 1 or value_dim > head_dim - d_rope:
            raise LoudError(
                f"MSA2 dv={value_dim} must fit c[d_rope:] (width {head_dim - d_rope})",
                "the rotary-free value is c[d_rope:]",
            )
        if block_size < pool_window or block_size % pool_window:
            raise LoudError(
                f"MSA2 block_size={block_size} must be a multiple of pool_window={pool_window}",
                "pool windows are aligned to blocks",
            )
        if top_k < 1 or max_seq < block_size:
            raise LoudError(
                f"MSA2 top_k={top_k}, max_seq={max_seq}, block_size={block_size} invalid",
                "use top_k >= 1 and max_seq >= block_size",
            )
        if d_index < 2 or d_index % 2:
            raise LoudError(
                f"MSA2 d_index={d_index} must be an even number >= 2",
                "RoPE rotates pairs of index channels",
            )
        self.d_model = d_model
        self.head_dim = head_dim
        self.d_rope = d_rope
        self.dv = value_dim
        self.n_heads = d_model // head_dim
        self.n_index_heads = n_index_heads
        self.d_index = d_index
        self.block_size = block_size
        self.top_k = top_k
        self.pool_window = pool_window
        self.max_seq = max_seq
        self.scale = head_dim**-0.5
        self.index_scale = d_index**-0.5
        self.kl_coeff = float(kl_coeff)
        self.layer_index = int(layer_index)
        self.chunk_elements = int(chunk_elements)
        self.fast_indexer = bool(fast_indexer)
        self._sdpa_ok = bool(use_sdpa)
        self._sdpa_error: str | None = None
        self._residuals: list[torch.Tensor | None] | None = None
        self.last_aux: tuple[torch.Tensor, float] | None = None

        self.q_proj = nn.Linear(d_model, self.n_heads * head_dim, bias=False)
        self.c_proj = nn.Linear(d_model, head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * value_dim, d_model, bias=False)
        self.q_i_proj = nn.Linear(d_model, n_index_heads * d_index, bias=False)
        self.k_i_proj = nn.Linear(d_model, d_index, bias=False)
        for linear in (self.q_proj, self.c_proj, self.q_i_proj, self.k_i_proj):
            nn.init.normal_(linear.weight, std=INIT_STD)
        nn.init.normal_(self.o_proj.weight, std=write_std)
        self.pool_w = nn.Parameter(torch.zeros(d_index))
        cos, sin = _rope_tables(rope_base, d_rope, max_seq)
        self.cos: torch.Tensor
        self.sin: torch.Tensor
        self.cos_i: torch.Tensor
        self.sin_i: torch.Tensor
        self.group_map: torch.Tensor
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        cos_i, sin_i = _rope_tables(rope_base, d_index, max_seq)
        self.register_buffer("cos_i", cos_i, persistent=False)
        self.register_buffer("sin_i", sin_i, persistent=False)
        #: Index head h distills its main-head group (Hq/H_I contiguous heads);
        #: when H_I > H_q (screen Hq=3, H_I=8) head h maps to main head h % Hq.
        group_map = torch.zeros(n_index_heads, self.n_heads, dtype=torch.float32)
        if self.n_heads >= n_index_heads and self.n_heads % n_index_heads == 0:
            groups = self.n_heads // n_index_heads
            for h in range(n_index_heads):
                group_map[h, h * groups : (h + 1) * groups] = 1.0 / groups
        else:
            for h in range(n_index_heads):
                group_map[h, h % self.n_heads] = 1.0
        self.register_buffer("group_map", group_map, persistent=False)
        self.register_buffer("group_colsum", group_map.sum(dim=0).contiguous(), persistent=False)
        self._table_cache: dict[tuple[str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self._wcat_cache: dict[str, tuple[torch.Tensor, torch.Tensor, int, int, torch.Tensor]] = {}

    def _set_residuals(self, residuals: list[torch.Tensor | None]) -> None:
        self._residuals = residuals

    def _lookahead(self, x: torch.Tensor) -> torch.Tensor:
        """Lookahead source: pre-MoE residual of layer n-2 when present, else x."""
        if (
            self.layer_index >= 2
            and self._residuals is not None
            and self.layer_index - 2 < len(self._residuals)
        ):
            prev = self._residuals[self.layer_index - 2]
            if prev is not None and prev.shape == x.shape:
                return prev
        return x

    def _index_input(self, x: torch.Tensor) -> torch.Tensor:
        """Stopgrad lookahead input: pre-MoE residual of layer n-2 when present."""
        return self._lookahead(x).detach()

    def _key_value(
        self, x: torch.Tensor, q_off: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Queries `[b,s,h,dh]`, keys `[b,s,dh]`, values `[b,s,dv]` at `q_off`."""
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim)
        c = self.c_proj(x).view(batch, seq, self.head_dim)
        cos = self.cos[q_off : q_off + seq].to(x.dtype)
        sin = self.sin[q_off : q_off + seq].to(x.dtype)
        d = self.d_rope
        q_rot = _rotate_pairs(q[..., :d], cos[None, :, None, :], sin[None, :, None, :])
        q = torch.cat((q_rot, q[..., d:]), dim=-1)
        c_rot = _rotate_pairs(c[..., :d], cos[None, :, :], sin[None, :, :])
        k = torch.cat((c_rot, c[..., d:]), dim=-1)
        v = c[..., d : d + self.dv]
        return q, k, v

    def _pooled_index_keys(
        self, x_lookahead: torch.Tensor, q_off: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Index queries `[b,s,H_I,d_I]` and 4x softmax-pooled keys `[b,s/4,d_I]`."""
        batch, seq, _ = x_lookahead.shape
        x_idx = _rms_norm(x_lookahead)
        q_i = self.q_i_proj(x_idx).view(batch, seq, self.n_index_heads, self.d_index)
        k_i = self.k_i_proj(x_idx)
        q_i = _rms_norm(q_i)
        k_i = _rms_norm(k_i)
        cos_i = self.cos_i[q_off : q_off + seq].to(q_i.dtype)
        sin_i = self.sin_i[q_off : q_off + seq].to(q_i.dtype)
        q_i = _rotate_pairs(q_i, cos_i[None, :, None, :], sin_i[None, :, None, :])
        k_i = _rotate_pairs(k_i, cos_i[None, :, :], sin_i[None, :, :])
        pool = self.pool_window
        nwin = seq // pool
        logits = ((k_i * self.pool_w.to(k_i.dtype)).sum(dim=-1) * self.index_scale).view(
            batch, nwin, pool
        )
        weight = torch.softmax(logits.float(), dim=-1)
        k_windows = k_i.view(batch, nwin, pool, self.d_index)
        k_pool = (weight.unsqueeze(-1) * k_windows.float()).sum(dim=2).to(k_i.dtype)
        return q_i, k_pool

    def _block_scores_torch(self, q_i: torch.Tensor, k_pool: torch.Tensor) -> torch.Tensor:
        """Reference block score `[b,nqb,nblocks]` without the fused kernel.

        `k_pool` may cover past chunks too (`nblocks` from its window count);
        `q_i` is the current chunk and already carries its absolute RoPE.
        """
        batch, seq, _, _ = q_i.shape
        block = self.block_size
        wpb = block // self.pool_window
        nblocks = k_pool.shape[1] // wpb
        nqb = seq // block
        out: list[torch.Tensor] = []
        for qb0 in range(0, nqb, 16):
            qb1 = min(qb0 + 16, nqb)
            qc = qb1 - qb0
            rows = q_i[:, qb0 * block : qb1 * block].reshape(
                batch, qc * block * self.n_index_heads, self.d_index
            )
            raw = torch.matmul(rows, k_pool.transpose(1, 2)) * self.index_scale
            s = raw.view(batch, qc, block, self.n_index_heads, nblocks, wpb).amax(dim=-1)
            out.append(s.amax(dim=(2, 3)))
        return torch.cat(out, dim=1)

    def _block_scores(
        self, q_i: torch.Tensor, k_pool: torch.Tensor, *, causal: bool = False, q_off: int = 0
    ) -> torch.Tensor:
        _, _seq, _, _ = q_i.shape
        block = self.block_size
        wpb = block // self.pool_window
        use_fast = (
            self.fast_indexer
            and q_i.is_cuda
            and q_i.dtype == torch.bfloat16
            and q_i.is_contiguous()
            and k_pool.is_contiguous()
            and block == 64
            and wpb == 16
            and self.d_index == 64
            and self.n_index_heads in (1, 2, 4, 8, 16)
        )
        if not use_fast:
            return self._block_scores_torch(q_i, k_pool)
        return self._block_scores_fast(q_i, k_pool, causal=causal, q_off=q_off)

    def _block_scores_partial(
        self,
        q_i: torch.Tensor,
        k_pool: torch.Tensor,
        *,
        causal: bool,
        raw: bool = False,
        q_stride: int | None = None,
        cos_i: torch.Tensor | None = None,
        sin_i: torch.Tensor | None = None,
        q_off: int = 0,
    ) -> torch.Tensor:
        batch, seq, _, _ = q_i.shape
        block = self.block_size
        wpb = block // self.pool_window
        h = self.n_index_heads
        nqb = seq // block
        nwin = k_pool.shape[1]
        nblocks = nwin // wpb
        stride = q_i.stride(1) if q_stride is None else q_stride
        if cos_i is None or sin_i is None:
            cos_i, sin_i = self._tables("idx", q_i.dtype, q_i.device)
            if q_off:
                cos_i = cos_i[q_off : q_off + seq]
                sin_i = sin_i[q_off : q_off + seq]
        out = torch.empty((batch, nqb, h, nblocks), dtype=torch.float32, device=q_i.device)
        _block_scores_kernel[(batch * nqb * h,)](
            q_i,
            k_pool,
            out,
            cos_i,
            sin_i,
            seq,
            nwin,
            nblocks,
            stride,
            nqb,
            q_off // block,
            SCALE=float(self.index_scale),
            D=self.d_index,
            BLOCK=block,
            WPB=wpb,
            H=h,
            HG=1,
            KVB=8,
            CAUSAL=causal,
            QNORM=raw,
            QROPE=self.d_index,
            num_warps=4,
            num_stages=2,
        )
        return out

    def _select_blocks(self, part: torch.Tensor) -> torch.Tensor:
        batch, nqb, h, nb = part.shape
        bk = triton.next_power_of_2(nb)
        sel = torch.empty((batch, nqb, self.top_k), dtype=torch.int64, device=part.device)
        _select_blocks_kernel[(batch * nqb,)](part, sel, nb, H=h, TK=self.top_k, BK=bk, num_warps=1)
        return sel

    def _block_scores_fast(
        self, q_i: torch.Tensor, k_pool: torch.Tensor, *, causal: bool, q_off: int = 0
    ) -> torch.Tensor:
        out = self._block_scores_partial(q_i, k_pool, causal=causal, q_off=q_off)
        batch, nqb, h, nb = out.shape
        scores = torch.empty((batch, nqb, nb), dtype=torch.float32, device=q_i.device)
        bk = min(128, triton.next_power_of_2(nb))
        _reduce_heads_kernel[(batch * nqb, triton.cdiv(nb, bk))](
            out,
            scores,
            nb,
            H=h,
            BK=bk,
            num_warps=1,
        )
        return scores

    def _index_keys_raw(
        self, x_lookahead: torch.Tensor, q_off: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq, _ = x_lookahead.shape
        n_index = self.n_index_heads
        wcat = self._cat_weight("idx", self.q_i_proj, self.k_i_proj)
        both = F.linear(x_lookahead, wcat).view(batch, seq, n_index + 1, self.d_index)
        return self._pool_raw_keys(both, q_off)

    def _pool_raw_keys(
        self, both: torch.Tensor, q_off: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq, _, _ = both.shape
        n_index = self.n_index_heads
        nwin = seq // self.pool_window
        k_pool = torch.empty((batch, nwin, self.d_index), dtype=both.dtype, device=both.device)
        cos_i, sin_i = self._tables("idx", both.dtype, both.device)
        if q_off:
            cos_i = cos_i[q_off : q_off + seq]
            sin_i = sin_i[q_off : q_off + seq]
        stride = (n_index + 1) * self.d_index
        _pool_keys_kernel[(batch * nwin,)](
            both,
            cos_i,
            sin_i,
            self.pool_w,
            k_pool,
            seq,
            nwin,
            stride,
            n_index * self.d_index,
            SCALE=float(self.index_scale),
            D=self.d_index,
            HALF=self.d_index // 2,
            POOL=self.pool_window,
            num_warps=1,
        )
        return both, k_pool, cos_i, sin_i

    def _pooled_index_keys_fast(
        self, x_lookahead: torch.Tensor, q_off: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq, _ = x_lookahead.shape
        x_idx = _rms_norm(x_lookahead)
        half = self.d_index // 2
        n_index = self.n_index_heads
        nwin = seq // self.pool_window
        plain = type(self.q_i_proj) is nn.Linear and type(self.k_i_proj) is nn.Linear
        if plain:
            wcat = self._cat_weight("idx", self.q_i_proj, self.k_i_proj)
            both = F.linear(x_idx, wcat).view(batch, seq, n_index + 1, self.d_index)
            q_i = both[:, :, :n_index, :]
            k_pool = torch.empty((batch, nwin, self.d_index), dtype=both.dtype, device=both.device)
            cos_i, sin_i = self._tables("idx", both.dtype, both.device)
            if q_off:
                cos_i = cos_i[q_off : q_off + seq]
                sin_i = sin_i[q_off : q_off + seq]
            stride = (n_index + 1) * self.d_index
            _qik_pool_kernel[(batch * nwin * (n_index + 1),)](
                both,
                cos_i,
                sin_i,
                self.pool_w,
                k_pool,
                seq,
                nwin,
                SCALE=float(self.index_scale),
                D=self.d_index,
                HALF=self.d_index // 2,
                POOL=self.pool_window,
                H=n_index,
                STRIDE=stride,
                num_warps=1,
            )
            return q_i, k_pool
        else:
            qi_raw = self.q_i_proj(x_idx).view(batch, seq, n_index, self.d_index)
            k_i = self.k_i_proj(x_idx)
            if not qi_raw.is_contiguous():
                qi_raw = qi_raw.contiguous()
            if not k_i.is_contiguous():
                k_i = k_i.contiguous()
            q_i = qi_raw
            q_x = qi_raw
            q_stride = n_index * self.d_index
            pool_x = k_i
            pool_stride = self.d_index
            pool_off = 0
            k_pool = torch.empty((batch, nwin, self.d_index), dtype=k_i.dtype, device=k_i.device)
        cos_i, sin_i = self._tables("idx", q_i.dtype, q_i.device)
        if q_off:
            cos_i = cos_i[q_off : q_off + seq]
            sin_i = sin_i[q_off : q_off + seq]
        rows = batch * seq * n_index
        _q_i_norm_rope_kernel[(triton.cdiv(rows, 8),)](
            q_x,
            cos_i,
            sin_i,
            rows,
            seq,
            n_index,
            q_stride,
            D=self.d_index,
            HALF=half,
            ROWS=8,
            num_warps=4,
        )
        _pool_keys_kernel[(batch * nwin,)](
            pool_x,
            cos_i,
            sin_i,
            self.pool_w,
            k_pool,
            seq,
            nwin,
            pool_stride,
            pool_off,
            SCALE=float(self.index_scale),
            D=self.d_index,
            HALF=half,
            POOL=self.pool_window,
            num_warps=1,
        )
        return q_i, k_pool

    def _cat_weight(self, tag: str, a: nn.Linear, b: nn.Linear) -> torch.Tensor:
        """Cached row-concatenation of two plain Linear weights, refreshed on any change."""
        wa, wb = a.weight, b.weight
        ver_a, ver_b = int(wa._version), int(wb._version)
        entry = self._wcat_cache.get(tag)
        if (
            entry is not None
            and entry[0] is wa
            and entry[1] is wb
            and entry[2] == ver_a
            and entry[3] == ver_b
        ):
            return entry[4]
        with torch.no_grad():
            wcat = torch.cat((wa, wb), dim=0)
        self._wcat_cache[tag] = (wa, wb, ver_a, ver_b, wcat)
        return wcat

    def _tables(
        self, kind: str, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (kind, dtype)
        cached = self._table_cache.get(key)
        if cached is None or cached[0].device != device:
            src = (self.cos_i, self.sin_i) if kind == "idx" else (self.cos, self.sin)
            cached = (
                src[0].to(device=device, dtype=dtype),
                src[1].to(device=device, dtype=dtype),
            )
            self._table_cache[key] = cached
        return cached

    def _sparse_main(
        self,
        qc: torch.Tensor,
        c_all: torch.Tensor,
        sel: torch.Tensor,
        *,
        write_win: bool,
        q_off: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq, nch, _ = qc.shape
        heads = nch - 1
        block = self.block_size
        wpb = block // self.pool_window
        tk = self.top_k
        bq = 16 if block <= 32 else 32
        if torch.is_grad_enabled() and qc.requires_grad:
            res = _SparseAttnFn.apply(
                qc,
                c_all,
                sel,
                self.scale,
                tk,
                block,
                heads,
                self.d_rope,
                self.dv,
                bq,
                wpb,
                self.pool_window,
                write_win,
                q_off,
            )
            if write_win:
                return cast(tuple[torch.Tensor, torch.Tensor], res)
            out = cast(torch.Tensor, res)
            return out, out
        out = torch.empty((batch, seq, heads * self.dv), dtype=qc.dtype, device=qc.device)
        lse = torch.empty((batch, heads, seq), dtype=torch.float32, device=qc.device)
        win = (
            torch.empty((batch, seq, heads, tk * wpb), dtype=torch.float32, device=qc.device)
            if write_win
            else out
        )
        _sparse_fwd_launch(
            qc,
            c_all,
            sel,
            out,
            lse,
            win,
            q_off=q_off,
            scale=self.scale,
            tk=tk,
            block=block,
            wpb=wpb,
            pool=self.pool_window,
            bq=bq,
            write_win=write_win,
            num_warps=4,
        )
        return out, win

    def _fast_ok(self, x: torch.Tensor) -> bool:
        return (
            self.fast_indexer
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and self.head_dim == 256
            and self.d_rope == 64
            and self.dv == 192
            and self.block_size in (16, 64)
            and self.pool_window == 4
            and self.d_index == 64
            and self.n_index_heads in (1, 2, 4, 8, 16)
        )

    def _kl_fast_ok(
        self,
        q_i: torch.Tensor,
        k_pool: torch.Tensor,
        win: torch.Tensor,
        selected: torch.Tensor,
    ) -> bool:
        w = self.top_k * (self.block_size // self.pool_window)
        return (
            q_i.is_cuda
            and q_i.dtype == torch.bfloat16
            and k_pool.dtype == torch.bfloat16
            and win.dtype == torch.float32
            and q_i.ndim == 4
            and win.ndim == 4
            and self.d_index == 64
            and 1 <= self.n_index_heads <= 16
            and 1 <= self.n_heads <= 16
            and w >= 16
            and w % 16 == 0
            and q_i.is_contiguous()
            and k_pool.is_contiguous()
            and win.is_contiguous()
            and selected.dtype == torch.int64
            and selected.is_contiguous()
        )

    def _idx_fast_ok(self, x_lookahead: torch.Tensor) -> bool:
        return (
            self.fast_indexer
            and x_lookahead.is_cuda
            and x_lookahead.dtype == torch.bfloat16
            and self.d_index == 64
            and self.pool_window == 4
            and self.n_index_heads in (1, 2, 4, 8, 16)
            and x_lookahead.shape[1] % self.pool_window == 0
        )

    def _pooled_index_keys_fused(
        self, x_lookahead: torch.Tensor, q_off: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq, _ = x_lookahead.shape
        x_idx = _rms_norm(x_lookahead)
        q_raw = self.q_i_proj(x_idx).view(batch, seq, self.n_index_heads, self.d_index)
        k_raw = self.k_i_proj(x_idx)
        if not (q_raw.is_contiguous() and k_raw.is_contiguous()):
            return self._pooled_index_keys(x_lookahead, q_off)
        cos, sin = self._tables("idx", q_raw.dtype, q_raw.device)
        if q_off:
            cos = cos[q_off : q_off + seq]
            sin = sin[q_off : q_off + seq]
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            _IndexNormPoolFn.apply(
                q_raw,
                k_raw,
                cos,
                sin,
                self.pool_w,
                self.index_scale,
                seq,
                self.n_index_heads,
                self.pool_window,
            ),
        )

    def _kl_loss_fused(
        self,
        q_i: torch.Tensor,
        k_pool: torch.Tensor,
        win: torch.Tensor,
        selected: torch.Tensor,
        q_off: int = 0,
    ) -> torch.Tensor:
        wpb = self.block_size // self.pool_window
        return cast(
            torch.Tensor,
            _KlLossFn.apply(
                q_i,
                k_pool,
                win,
                selected,
                self.group_map,
                self.group_colsum,
                self.index_scale,
                self.kl_coeff,
                self.block_size,
                wpb,
                self.top_k,
                q_off // self.block_size,
            ),
        )

    def _kl_loss_fast(
        self,
        q_i: torch.Tensor,
        k_pool: torch.Tensor,
        win: torch.Tensor,
        selected: torch.Tensor,
        q_off: int = 0,
    ) -> torch.Tensor:
        batch, seq, _, _ = q_i.shape
        block = self.block_size
        nblocks = seq // block
        qb_off = q_off // block
        top_k = self.top_k
        wpb = block // self.pool_window
        nwin = k_pool.shape[1]
        device = q_i.device
        chunk_qb = min(nblocks, 64)
        window_ids = torch.arange(wpb, device=device)
        k_pool_flat = k_pool.reshape(batch * nwin, self.d_index)
        kl_sum = q_i.new_zeros((), dtype=torch.float32)
        for qb0 in range(0, nblocks, chunk_qb):
            qb1 = min(qb0 + chunk_qb, nblocks)
            qc = qb1 - qb0
            qb_idx = torch.arange(qb0, qb1, device=device)
            selected_c = selected[:, qb0:qb1]
            win_c = win[:, qb0 * block : qb1 * block]
            if not win_c.is_contiguous():
                win_c = win_c.contiguous()
            wc = win_c.view(batch, qc, block, self.n_heads, top_k * wpb)
            p_h = wc.to(torch.float32)
            is_past = (selected_c >= 0) & (selected_c < (qb_idx + qb_off)[None, :, None])
            mask_sel = (
                is_past[:, :, None, None, :, None]
                .expand(batch, qc, 1, 1, top_k, wpb)
                .reshape(batch, qc, 1, 1, top_k * wpb)
            )
            p_h = p_h * mask_sel.to(p_h.dtype)
            mass = p_h.sum(dim=-1, keepdim=True)
            p_h = p_h / mass.clamp_min(1e-6)
            p_teacher = torch.matmul(
                p_h.permute(0, 1, 2, 4, 3), self.group_map.to(p_h.dtype).T
            ).permute(0, 1, 2, 4, 3)
            k_idx = selected_c.clamp_min(0)[..., None] * wpb + window_ids[None, None, None, :]
            k_flat_idx = (
                (torch.arange(batch, device=device) * nwin)[:, None, None, None] + k_idx
            ).reshape(-1)
            k_sel = k_pool_flat.index_select(0, k_flat_idx).view(
                batch, qc, top_k * wpb, self.d_index
            )
            q_i_c = q_i[:, qb0 * block : qb1 * block]
            if not q_i_c.is_contiguous():
                q_i_c = q_i_c.contiguous()
            q_rows = q_i_c.view(batch, qc, block * self.n_index_heads, self.d_index)
            sel_logits = torch.matmul(q_rows, k_sel.transpose(-1, -2)) * self.index_scale
            sel_logits = sel_logits.view(batch, qc, block, self.n_index_heads, top_k * wpb).float()
            past_win = (
                is_past[:, :, None, None, :, None]
                .expand(batch, qc, 1, 1, top_k, wpb)
                .reshape(batch, qc, 1, 1, top_k * wpb)
            )
            sel_logits = sel_logits.masked_fill(~past_win, -1e4)
            lse_h = torch.logsumexp(sel_logits, dim=-1)
            lse_shared = torch.logsumexp(lse_h, dim=-1) - math.log(self.n_index_heads)
            log_student = sel_logits - lse_shared[..., None, None]
            kl_term = p_teacher * (torch.log(p_teacher.clamp_min(1e-9)) - log_student)
            kl_sum = kl_sum + kl_term.sum(dim=(-1, -2)).mean(dim=-1).sum()
        return kl_sum / max(batch * seq, 1)

    @staticmethod
    def _storage_view(
        storage: Any,
        shape: tuple[int, ...],
        strides: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """A tensor over `storage` with its own autograd version counter.

        `torch.Tensor.set_` on a fresh 0-element tensor gives a TensorImpl that
        shares the storage but not the version counter with the view passed to a
        checkpoint input, so writing new keys beyond the saved prefix does not
        trip autograd's in-place version guard.
        """
        tensor = torch.empty(0, dtype=dtype, device=device)
        tensor.set_(storage, 0, shape, strides)
        return tensor

    def _forward_fast(
        self,
        x: torch.Tensor,
        q_off: int = 0,
        past_c: torch.Tensor | None = None,
        past_kp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq, _ = x.shape
        train_kl = self.training and self.kl_coeff > 0.0 and torch.is_grad_enabled()
        hq = self.n_heads
        plain_idx = type(self.q_i_proj) is nn.Linear and type(self.k_i_proj) is nn.Linear
        if type(self.q_proj) is nn.Linear and type(self.c_proj) is nn.Linear:
            wcat = self._cat_weight("main", self.q_proj, self.c_proj)
            if torch.is_grad_enabled():
                qc = _CatLinearFn.apply(x, self.q_proj.weight, self.c_proj.weight, wcat)
            else:
                qc = F.linear(x, wcat)
            qc = qc.view(batch, seq, hq + 1, self.head_dim)
        else:
            q = self.q_proj(x).view(batch, seq, hq, self.head_dim)
            c = self.c_proj(x).view(batch, seq, 1, self.head_dim)
            qc = torch.cat((q, c), dim=2)
        cos, sin = self._tables("main", qc.dtype, qc.device)
        if q_off:
            cos = cos[q_off : q_off + seq]
            sin = sin[q_off : q_off + seq]
        qc = _rotate_inplace(qc, cos, sin, seq, hq + 1)
        c_cur = qc[:, :, hq, :].contiguous()
        if past_c is None:
            c_all = c_cur
        else:
            c_all = torch.cat((past_c.to(c_cur.dtype), c_cur), dim=1).contiguous()
        if train_kl:
            idx_in = self._index_input(x)
            if self._idx_fast_ok(idx_in):
                q_i, k_pool = self._pooled_index_keys_fused(idx_in, q_off)
            else:
                q_i, k_pool = self._pooled_index_keys(idx_in, q_off)
            if past_kp is None:
                k_pool_all = k_pool.contiguous()
            else:
                k_pool_all = torch.cat((past_kp.to(k_pool.dtype), k_pool), dim=1).contiguous()
            q_id = q_i.detach()
            k_pd = k_pool_all.detach()
            if (
                self.fast_indexer
                and q_id.is_cuda
                and q_id.dtype == torch.bfloat16
                and q_id.is_contiguous()
                and k_pd.is_contiguous()
                and self.block_size in (16, 64)
                and self.d_index == 64
                and self.n_index_heads in (1, 2, 4, 8, 16)
            ):
                part = self._block_scores_partial(q_id, k_pd, causal=True, q_off=q_off)
                selected = self._select_blocks(part)
            else:
                scores = self._block_scores_fast(q_id, k_pd, causal=True, q_off=q_off)
                selected = torch.topk(scores, self.top_k, dim=-1).indices
            out, win = self._sparse_main(qc, c_all, selected, write_win=True, q_off=q_off)
            y = self.o_proj(out)
            if self._kl_fast_ok(q_i, k_pool_all, win, selected):
                kl = self._kl_loss_fused(q_i, k_pool_all, win, selected, q_off)
            else:
                kl = self._kl_loss_fast(q_i, k_pool_all, win.detach(), selected, q_off)
            self.last_aux = (kl, self.kl_coeff)
            return cast(torch.Tensor, y), c_cur, k_pool
        with torch.no_grad():
            idx_in = self._lookahead(x)
            if plain_idx:
                both, k_pool, cos_i, sin_i = self._index_keys_raw(idx_in, q_off)
                if past_kp is None:
                    k_pool_all = k_pool.contiguous()
                else:
                    k_pool_all = torch.cat((past_kp.to(k_pool.dtype), k_pool), dim=1).contiguous()
                part = self._block_scores_partial(
                    both,
                    k_pool_all,
                    causal=True,
                    raw=True,
                    q_stride=(self.n_index_heads + 1) * self.d_index,
                    cos_i=cos_i,
                    sin_i=sin_i,
                    q_off=q_off,
                )
                selected = self._select_blocks(part)
            else:
                q_i, k_pool = self._pooled_index_keys_fast(idx_in, q_off)
                if past_kp is None:
                    k_pool_all = k_pool.contiguous()
                else:
                    k_pool_all = torch.cat((past_kp.to(k_pool.dtype), k_pool), dim=1).contiguous()
                scores = self._block_scores_fast(q_i, k_pool_all, causal=True, q_off=q_off)
                selected = torch.topk(scores, self.top_k, dim=-1, sorted=True).indices
        out, _win = self._sparse_main(qc, c_all, selected, write_win=False, q_off=q_off)
        return cast(torch.Tensor, self.o_proj(out)), c_cur, k_pool

    def _forward_eager(
        self,
        x: torch.Tensor,
        q_off: int = 0,
        past_c: torch.Tensor | None = None,
        past_kp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq, _ = x.shape
        block = self.block_size
        wpb = block // self.pool_window
        q, k, _v = self._key_value(x, q_off)
        c_all = k if past_c is None else torch.cat((past_c.to(k.dtype), k), dim=1).contiguous()
        total = c_all.shape[1]
        nblocks = total // block
        qb_off = q_off // block
        nqb = seq // block
        q_i, k_pool = self._pooled_index_keys(self._index_input(x), q_off)
        if past_kp is None:
            k_pool_all = k_pool.contiguous()
        else:
            k_pool_all = torch.cat((past_kp.to(k_pool.dtype), k_pool), dim=1).contiguous()
        nwin = k_pool_all.shape[1]
        block_scores = self._block_scores_torch(q_i, k_pool_all).float()
        device = x.device
        qb_idx = qb_off + torch.arange(nqb, device=device)
        key_idx = torch.arange(nblocks, device=device)
        future = key_idx[None, :] > qb_idx[:, None]
        diag = key_idx[None, :] == qb_idx[:, None]
        sel_scores = block_scores.masked_fill(future[None], -1e9)
        sel_scores = sel_scores.masked_fill(diag[None], 1e4)
        k_eff = min(self.top_k, nblocks)
        selected = torch.topk(sel_scores, k_eff, dim=-1).indices
        if k_eff < self.top_k:
            pad = selected.new_full((batch, nqb, self.top_k - k_eff), -1)
            selected = torch.cat((selected, pad), dim=-1)
        chunk_qb = min(nqb, 64)
        k_flat = c_all.reshape(batch * total, self.head_dim)
        v_flat = k_flat[:, self.d_rope : self.d_rope + self.dv]
        k_pool_flat = k_pool_all.reshape(batch * nwin, self.d_index)
        local = torch.arange(block, device=device)
        window_ids = torch.arange(wpb, device=device)
        train_kl = self.training and self.kl_coeff > 0.0 and torch.is_grad_enabled()
        kl_sum = x.new_zeros((), dtype=torch.float32)
        outputs: list[torch.Tensor] = []
        for qb0 in range(0, nqb, chunk_qb):
            qb1 = min(qb0 + chunk_qb, nqb)
            qc = qb1 - qb0
            qb_local = torch.arange(qb0, qb1, device=device)
            qb_abs = qb_off + qb_local
            selected_c = selected[:, qb0:qb1]
            valid_c = (selected_c >= 0) & (selected_c <= qb_abs[None, :, None])
            key_pos = selected_c.clamp_min(0)[..., None] * block + local[None, None, None, :]
            kb = self.top_k * block
            key_pos_flat = key_pos.reshape(batch, qc, kb)
            valid_flat = (
                valid_c[..., None].expand(batch, qc, self.top_k, block).reshape(batch, qc, kb)
            )
            q_pos_abs = (q_off + qb_local[:, None] * block + local[None, :])[None, :, :, None]
            mask = valid_flat[:, :, None, :] & (key_pos_flat[:, :, None, :] <= q_pos_abs)
            offsets = (torch.arange(batch, device=device) * total)[:, None, None]
            flat_idx = (key_pos_flat + offsets).reshape(-1)
            kg = k_flat.index_select(0, flat_idx).view(batch, qc, kb, self.head_dim)
            vg = v_flat.index_select(0, flat_idx).view(batch, qc, kb, self.dv)
            q_c = q[:, qb0 * block : qb1 * block].view(
                batch, qc, block, self.n_heads, self.head_dim
            )
            q_c = q_c.permute(0, 1, 3, 2, 4)
            scores = torch.matmul(q_c, kg.transpose(-1, -2).unsqueeze(2)) * self.scale
            scores = scores.float().masked_fill(~mask[:, :, None, :, :], float("-inf"))
            weight_f = torch.softmax(scores, dim=-1)
            out = torch.matmul(weight_f.to(q.dtype), vg.unsqueeze(2))
            outputs.append(
                out.permute(0, 1, 3, 2, 4).reshape(batch, qc * block, self.n_heads * self.dv)
            )
            if train_kl:
                k_idx = selected_c.clamp_min(0)[..., None] * wpb + window_ids[None, None, None, :]
                k_flat_idx = (
                    (torch.arange(batch, device=device) * nwin)[:, None, None, None] + k_idx
                ).reshape(-1)
                k_sel = k_pool_flat.index_select(0, k_flat_idx).view(
                    batch, qc, self.top_k * wpb, self.d_index
                )
                q_rows = q_i[:, qb0 * block : qb1 * block].view(
                    batch, qc, block * self.n_index_heads, self.d_index
                )
                sel_logits = torch.matmul(q_rows, k_sel.transpose(-1, -2)) * self.index_scale
                sel_logits = sel_logits.view(
                    batch, qc, block, self.n_index_heads, self.top_k * wpb
                ).float()
                is_past = (selected_c >= 0) & (selected_c < qb_abs[None, :, None])
                past_win = (
                    is_past[:, :, None, None, :, None]
                    .expand(batch, qc, 1, 1, self.top_k, wpb)
                    .reshape(batch, qc, 1, 1, self.top_k * wpb)
                )
                sel_logits = sel_logits.masked_fill(~past_win, -1e4)
                lse_h = torch.logsumexp(sel_logits, dim=-1)
                lse_shared = torch.logsumexp(lse_h, dim=-1) - math.log(self.n_index_heads)
                log_student = sel_logits - lse_shared[..., None, None]
                w_blk = weight_f.detach().view(batch, qc, self.n_heads, block, self.top_k, block)
                w_win = w_blk.view(
                    batch, qc, self.n_heads, block, self.top_k, wpb, self.pool_window
                ).sum(dim=-1)
                p_h = w_win.reshape(batch, qc, self.n_heads, block, self.top_k * wpb).permute(
                    0, 1, 3, 2, 4
                )
                p_h = p_h * past_win.to(p_h.dtype)
                mass = p_h.sum(dim=-1, keepdim=True)
                p_h = p_h / mass.clamp_min(1e-6)
                p_teacher = torch.matmul(
                    p_h.permute(0, 1, 2, 4, 3), self.group_map.to(p_h.dtype).T
                ).permute(0, 1, 2, 4, 3)
                kl_term = p_teacher * (torch.log(p_teacher.clamp_min(1e-9)) - log_student)
                kl_sum = kl_sum + kl_term.sum(dim=(-1, -2)).mean(dim=-1).sum()
        out_all = torch.cat(outputs, dim=1)
        y = cast(torch.Tensor, self.o_proj(out_all))
        if train_kl:
            kl = kl_sum / max(batch * seq, 1)
            self.last_aux = (kl, self.kl_coeff)
        return y, k, k_pool

    def _compute(
        self,
        x: torch.Tensor,
        q_off: int,
        past_c: torch.Tensor | None,
        past_kp: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._fast_ok(x):
            return self._forward_fast(x, q_off, past_c, past_kp)
        return self._forward_eager(x, q_off, past_c, past_kp)

    def forward(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        positions: torch.Tensor | None = None,
        window: int = 0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x [b,s,d_model]` -> attention write, same shape.

        `window`/`attn_mask` mirror the GQA call shape used by `Block._branch`;
        MSA2-lite has its own block mask and text-only windows, so both must be off.
        `positions` is accepted for the shared call shape; a standalone MSA2 window
        starts at position 0 (RoPE is relative) and carried chunks get their offset
        from the KV-state length (`run`).
        """
        if window:
            raise LoudError(
                f"MSA2Attention does not support a sliding window (got {window})",
                "use gqa_window=0; sparse block selection already bounds the main branch",
            )
        if attn_mask is not None:
            raise LoudError(
                "MSA2Attention does not support an attention mask",
                "the screen runs text-only windows; use vision=false",
            )
        batch, seq, _ = x.shape
        if seq > self.max_seq or seq % self.block_size:
            raise LoudError(
                f"MSA2 got seq={seq} with max_seq={self.max_seq}, block={self.block_size}",
                "seq must be a multiple of block_size and <= max_seq",
            )
        self.last_aux = None
        if self.top_k > seq // self.block_size:
            raise LoudError(
                f"MSA2 top_k={self.top_k} exceeds {seq // self.block_size} blocks at seq={seq}",
                "use top_k <= seq / block_size",
            )
        y, _k_cur, _k_pool = self._compute(x, 0, None, None)
        if counters is not None:
            counters.count("msa2_fwd", batch * seq)
        return y

    def run(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: Any = None,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Carried-chunk forward: global block-sparse attention over past KV blocks.

        The state is `(c_view, kp_view)`: prefix views over a preallocated
        `[b, max_seq, 256]` rotated-shared-KV buffer and its `[b, max_seq/4, 64]`
        pooled index-key buffer. The views carry the filled length in their shape,
        so the chunk offset is `state0[0].shape[1]` with no host sync. Past slices
        are treated as constants (truncated BPTT); the configuration validator
        requires `sleep_detach=true` for MSA2 sleep chunks.
        """
        batch, seq, _ = x.shape
        if seq % self.block_size or seq % self.pool_window:
            raise LoudError(
                f"MSA2 run got seq={seq} with block={self.block_size}",
                "seq must be a multiple of block_size=64 (and pool_window=4)",
            )
        self.last_aux = None
        kp_width = self.max_seq // self.pool_window
        if state0 is None:
            q_off = 0
            if seq > self.max_seq:
                raise LoudError(
                    f"MSA2 run seq={seq} exceeds max_seq={self.max_seq}",
                    "build the layer with max_seq=config.seq_len",
                )
            c_buf = torch.empty(
                (batch, self.max_seq, self.head_dim), dtype=x.dtype, device=x.device
            )
            kp_buf = torch.empty((batch, kp_width, self.d_index), dtype=x.dtype, device=x.device)
            past_c: torch.Tensor | None = None
            past_kp: torch.Tensor | None = None
        else:
            if not (isinstance(state0, tuple) and len(state0) == 2):
                raise LoudError(
                    "msa2 carry state must be a (c_cache, k_pool_cache) pair",
                    "pass the state returned by the previous chunk",
                )
            c_view, kp_view = state0
            if (
                c_view.ndim != 3
                or c_view.shape[0] != batch
                or c_view.shape[2] != self.head_dim
                or kp_view.ndim != 3
                or kp_view.shape[0] != batch
                or kp_view.shape[2] != self.d_index
            ):
                raise LoudError(
                    f"msa2 carry state shapes {tuple(c_view.shape)} / {tuple(kp_view.shape)} "
                    f"do not match batch={batch}, head_dim={self.head_dim}, d_index={self.d_index}",
                    "pass the state returned by the previous chunk of this layer",
                )
            q_off = int(c_view.shape[1])
            if kp_view.shape[1] != q_off // self.pool_window:
                raise LoudError(
                    f"msa2 carry state lengths disagree: c={q_off}, "
                    f"k_pool windows={kp_view.shape[1]}",
                    "pass the state returned by the previous chunk",
                )
            if q_off + seq > self.max_seq:
                raise LoudError(
                    f"MSA2 run would reach token {q_off + seq} > max_seq={self.max_seq}",
                    "raise model.seq_len (it sets max_seq) to cover the window",
                )
            c_buf = self._storage_view(
                c_view.untyped_storage(),
                (batch, self.max_seq, self.head_dim),
                (self.max_seq * self.head_dim, self.head_dim, 1),
                c_view.dtype,
                c_view.device,
            )
            kp_buf = self._storage_view(
                kp_view.untyped_storage(),
                (batch, kp_width, self.d_index),
                (kp_width * self.d_index, self.d_index, 1),
                kp_view.dtype,
                kp_view.device,
            )
            past_c = c_view if q_off > 0 else None
            past_kp = kp_view if q_off > 0 else None
        y, k_cur, k_pool = self._compute(x, q_off, past_c, past_kp)
        with torch.no_grad():
            c_buf[:, q_off : q_off + seq].copy_(k_cur.detach())
            w0 = q_off // self.pool_window
            w1 = w0 + seq // self.pool_window
            kp_buf[:, w0:w1].copy_(k_pool.detach())
        total = q_off + seq
        state = (
            self._storage_view(
                c_buf.untyped_storage(),
                (batch, total, self.head_dim),
                (self.max_seq * self.head_dim, self.head_dim, 1),
                c_buf.dtype,
                c_buf.device,
            ),
            self._storage_view(
                kp_buf.untyped_storage(),
                (batch, total // self.pool_window, self.d_index),
                (kp_width * self.d_index, self.d_index, 1),
                kp_buf.dtype,
                kp_buf.device,
            ),
        )
        if counters is not None:
            counters.count("msa2_fwd", batch * seq)
        return y, state
