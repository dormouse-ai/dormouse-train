"""Kimi Delta Attention: delta rule with per-channel diagonal decay.

Per head (Kimi Linear eq. 1; Gated DeltaNet 2412.06464 after DeltaNet):

    S_t = (I - beta_t k_t k_t^T) Diag(alpha_t) S_{t-1} + beta_t k_t v_t^T;  o_t = S_t^T q_t
    alpha_t = exp(-softplus(W_alpha x_t + b_alpha)) in (0,1)^d_k  (per channel)
    beta_t  = sigmoid(W_beta x_t) in (0,1);  q_t, k_t = L2Norm(Swish(ShortConv(W x_t)))

Chunk form (`a_t = prod_{i<=t} alpha_i` in a chunk; A strictly lower, unit diag):
    A[t,i] = beta_t <a_t . k_t, k_i / a_i>;  y = A^-1 Diag(beta)(v - (a.k) S_0)
    o_t = (a_t.q_t) S_0 + sum_{i<=t} <a_t.q_t, k_i/a_i> y_i
    S_C = Diag(a_C) S_0 + sum_i Diag(a_C/a_i) k_i y_i^T

Ratios are exps of log-decays in one tile of at most `GAMMA_WINDOW` (32), so `1/a` and
`1/a^2` stay representable; `alpha` clamps at a floor keeping both. The window caps
arithmetic, not the model (64 = two 32 carries, exact). Backends: eager + fused FLA.
"""

# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"

from __future__ import annotations

import math
import os
import weakref
from typing import Any, cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn

from . import scalars
from .kda_fla import _chunk_kda_fla, fla_requested
from .projections import PROJ_STD, LatentProjections

__all__ = ["KDA", "fla_requested"]


def _triton_ok() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


if _triton_ok():  # pragma: no cover - kernel bodies run only on CUDA
    import triton
    import triton.language as tl

    @triton.jit
    def _kda_pack_fwd_kernel(
        PACKED,
        WEIGHT,
        BIAS,
        Q,
        K,
        V,
        SEQ,
        P,
        D_KV,
        D_KV_KV,
        HEAD_DIM,
        GROUPS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Causal depthwise conv4 + SiLU on packed [b*s, P] -> fp32 q|k|v [b*s, D_KV]."""
        row = tl.program_id(0)
        cb = tl.program_id(1)
        c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        cmask = c < P
        t = row % SEQ
        acc = tl.load(BIAS + c, mask=cmask, other=0.0).to(tl.float32)
        for j in tl.static_range(0, 4):
            lag = 3 - j
            prev = tl.where(t >= lag, row - lag, row)
            x = tl.load(PACKED + prev * P + c, mask=cmask & (t >= lag), other=0.0).to(tl.float32)
            w = tl.load(WEIGHT + c * 4 + j, mask=cmask, other=0.0).to(tl.float32)
            acc += x * w
        yb = acc.to(tl.bfloat16).to(tl.float32)
        zb = (yb * (1.0 / (1.0 + tl.exp(-yb)))).to(tl.bfloat16).to(tl.float32)
        qmask = cmask & (c < D_KV)
        tl.store(Q + row * D_KV + c, zb, mask=qmask)
        kmask = cmask & (c >= D_KV) & (c < D_KV + D_KV_KV)
        rel = tl.where(kmask, c - D_KV, 0)
        kh = rel // HEAD_DIM
        d = rel - kh * HEAD_DIM
        for r in tl.static_range(0, GROUPS):
            idx = (kh * GROUPS + r) * HEAD_DIM + d
            tl.store(K + row * D_KV + idx, zb, mask=kmask)
        vmask = cmask & (c >= D_KV + D_KV_KV)
        rel2 = tl.where(vmask, c - D_KV - D_KV_KV, 0)
        kh2 = rel2 // HEAD_DIM
        d2 = rel2 - kh2 * HEAD_DIM
        for r in tl.static_range(0, GROUPS):
            idx2 = (kh2 * GROUPS + r) * HEAD_DIM + d2
            tl.store(V + row * D_KV + idx2, zb, mask=vmask)

    @triton.jit
    def _kda_pack_fwd_norm_kernel(
        PACKED,
        WEIGHT,
        BIAS,
        Q,
        K,
        V,
        QR,
        KR,
        ROWS,
        SEQ,
        P,
        D_KV,
        HEAD_DIM: tl.constexpr,
        BT: tl.constexpr,
        GROUPS: tl.constexpr,
        N_HEADS: tl.constexpr,
        N_KV: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """Conv4 + SiLU and per-head L2 norm for q/k in a [BT, HEAD_DIM] tile.

        One program owns `BT` tokens of one head (q head, or kv head repeated
        across its GROUPS query heads), so the `tl.sum(..., axis=1)` reduction has
        the same `[64, 64]` layout and reduction order as FLA's `l2norm_fwd_kernel`.
        """
        ib = tl.program_id(0)
        cb = tl.program_id(1)
        o_t = ib * BT + tl.arange(0, BT)
        m_t = o_t < ROWS
        o_d = tl.arange(0, HEAD_DIM)
        t = o_t % SEQ
        # channel index base depends on which stream this program writes.
        if cb < N_HEADS:
            ch0 = cb * HEAD_DIM
        elif cb < N_HEADS + N_KV:
            ch0 = D_KV + (cb - N_HEADS) * HEAD_DIM
        else:
            ch0 = D_KV + N_KV * HEAD_DIM + (cb - N_HEADS - N_KV) * HEAD_DIM
        c = ch0 + o_d
        cm = c < P
        acc = tl.load(BIAS + c, mask=cm, other=0.0).to(tl.float32)
        acc2 = tl.zeros((BT, HEAD_DIM), dtype=tl.float32) + acc[None, :]
        for j in tl.static_range(0, 4):
            lag = 3 - j
            valid = m_t & (t >= lag)
            prev = tl.where(t >= lag, o_t - lag, o_t)
            x = tl.load(
                PACKED + prev[:, None] * P + c[None, :],
                mask=valid[:, None] & cm[None, :],
                other=0.0,
            ).to(tl.float32)
            w = tl.load(WEIGHT + c * 4 + j, mask=cm, other=0.0).to(tl.float32)
            acc2 += x * w[None, :]
        yb = acc2.to(tl.bfloat16).to(tl.float32)
        zb = (yb * (1.0 / (1.0 + tl.exp(-yb)))).to(tl.bfloat16).to(tl.float32)
        if cb < N_HEADS:
            rstd = 1.0 / tl.sqrt(tl.sum(zb * zb, axis=1) + EPS)
            zn = (zb * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
            tl.store(
                Q + o_t[:, None] * D_KV + cb * HEAD_DIM + o_d[None, :],
                zn,
                mask=m_t[:, None] & cm[None, :],
            )
            tl.store(QR + o_t * N_HEADS + cb, rstd, mask=m_t)
        elif cb < N_HEADS + N_KV:
            kh = cb - N_HEADS
            rstd = 1.0 / tl.sqrt(tl.sum(zb * zb, axis=1) + EPS)
            zn = (zb * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
            for r in tl.static_range(0, GROUPS):
                oh = kh * GROUPS + r
                tl.store(
                    K + o_t[:, None] * D_KV + oh * HEAD_DIM + o_d[None, :],
                    zn,
                    mask=m_t[:, None] & cm[None, :],
                )
                tl.store(KR + o_t * N_HEADS + oh, rstd, mask=m_t)
        else:
            kh = cb - N_HEADS - N_KV
            for r in tl.static_range(0, GROUPS):
                oh = kh * GROUPS + r
                tl.store(
                    V + o_t[:, None] * D_KV + oh * HEAD_DIM + o_d[None, :],
                    zb,
                    mask=m_t[:, None] & cm[None, :],
                )

    @triton.jit
    def _kda_emit_dx(
        GPACKED,
        p,
        start,
        end,
        ROWS,
        SEQ,
        P,
        c,
        cmask,
        d0,
        d1,
        d2,
        d3,
        w0,
        w1,
        w2,
        w3,
    ):
        """Store one `dx[p]` row from the four bf16-rounded dy rows `p..p+3`."""
        p_store = tl.maximum(p, 0)
        tp = p_store % SEQ
        acc = d0 * w3
        acc = acc + tl.where(tp + 1 < SEQ, d1 * w2, 0.0)
        acc = acc + tl.where(tp + 2 < SEQ, d2 * w1, 0.0)
        acc = acc + tl.where(tp + 3 < SEQ, d3 * w0, 0.0)
        mask = cmask & (p >= start) & (p < end) & (p < ROWS)
        tl.store(GPACKED + p_store * P + c, acc.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _kda_pack_bwd_fused_kernel(
        PACKED,
        WEIGHT,
        BIAS,
        GQ,
        GK,
        GV,
        GPACKED,
        WPART,
        BPART,
        ROWS,
        SEQ,
        P,
        D_KV,
        D_KV_KV,
        HEAD_DIM,
        GROUPS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SEG: tl.constexpr,
    ):
        """Fused conv backward: recompute dy, write dx and weight/bias partials."""
        cb = tl.program_id(0)
        seg = tl.program_id(1)
        c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        cmask = c < P
        start = seg * SEG
        end = tl.minimum(start + SEG, ROWS)
        bias = tl.load(BIAS + c, mask=cmask, other=0.0).to(tl.float32)
        w0 = tl.load(WEIGHT + c * 4 + 0, mask=cmask, other=0.0).to(tl.float32)
        w1 = tl.load(WEIGHT + c * 4 + 1, mask=cmask, other=0.0).to(tl.float32)
        w2 = tl.load(WEIGHT + c * 4 + 2, mask=cmask, other=0.0).to(tl.float32)
        w3 = tl.load(WEIGHT + c * 4 + 3, mask=cmask, other=0.0).to(tl.float32)
        qmask = cmask & (c < D_KV)
        kmask = cmask & (c >= D_KV) & (c < D_KV + D_KV_KV)
        vmask = cmask & (c >= D_KV + D_KV_KV)
        rel = tl.where(kmask, c - D_KV, 0)
        kh = rel // HEAD_DIM
        kd = rel - kh * HEAD_DIM
        rel2 = tl.where(vmask, c - D_KV - D_KV_KV, 0)
        kh2 = rel2 // HEAD_DIM
        vd = rel2 - kh2 * HEAD_DIM
        r_m3 = start - 3
        xm3 = tl.load(PACKED + r_m3 * P + c, mask=cmask & (r_m3 >= 0), other=0.0).to(tl.float32)
        r_m2 = start - 2
        xm2 = tl.load(PACKED + r_m2 * P + c, mask=cmask & (r_m2 >= 0), other=0.0).to(tl.float32)
        r_m1 = start - 1
        xm1 = tl.load(PACKED + r_m1 * P + c, mask=cmask & (r_m1 >= 0), other=0.0).to(tl.float32)
        a0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        a1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        a2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        a3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        bacc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dym3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dym2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dym1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        stop = tl.minimum(end + 3, ROWS)
        for row in range(start, stop):
            t = row % SEQ
            xcur = tl.load(PACKED + row * P + c, mask=cmask, other=0.0).to(tl.float32)
            xv3 = tl.where(t >= 3, xm3, 0.0)
            xv2 = tl.where(t >= 2, xm2, 0.0)
            xv1 = tl.where(t >= 1, xm1, 0.0)
            acc = bias + xv3 * w0
            acc = acc + xv2 * w1
            acc = acc + xv1 * w2
            acc = acc + xcur * w3
            yb = acc.to(tl.bfloat16).to(tl.float32)
            sig = 1.0 / (1.0 + tl.exp(-yb))
            silu_grad = sig * (1.0 + yb * (1.0 - sig))
            gz = tl.zeros((BLOCK_C,), dtype=tl.float32)
            gq = tl.load(GQ + row * D_KV + c, mask=qmask, other=0.0)
            gz = tl.where(qmask, gq.to(tl.bfloat16).to(tl.float32), gz)
            ksum = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for r in tl.static_range(0, GROUPS):
                idx = (kh * GROUPS + r) * HEAD_DIM + kd
                ksum += tl.load(GK + row * D_KV + idx, mask=kmask, other=0.0)
            gz = tl.where(kmask, ksum.to(tl.bfloat16).to(tl.float32), gz)
            vsum = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for r in tl.static_range(0, GROUPS):
                idx2 = (kh2 * GROUPS + r) * HEAD_DIM + vd
                vsum += tl.load(GV + row * D_KV + idx2, mask=vmask, other=0.0)
            gz = tl.where(vmask, vsum.to(tl.bfloat16).to(tl.float32), gz)
            dy = (gz * silu_grad).to(tl.bfloat16)
            dyf = dy.to(tl.float32)
            mdy = tl.where(row < end, dyf, 0.0)
            a0 += xv3 * mdy
            a1 += xv2 * mdy
            a2 += xv1 * mdy
            a3 += xcur * mdy
            bacc += mdy
            _kda_emit_dx(
                GPACKED,
                row - 3,
                start,
                end,
                ROWS,
                SEQ,
                P,
                c,
                cmask,
                dym3,
                dym2,
                dym1,
                dyf,
                w0,
                w1,
                w2,
                w3,
            )
            dym3 = dym2
            dym2 = dym1
            dym1 = dyf
            xm3 = xm2
            xm2 = xm1
            xm1 = xcur
        z = tl.zeros((BLOCK_C,), dtype=tl.float32)
        _kda_emit_dx(
            GPACKED,
            stop - 3,
            start,
            end,
            ROWS,
            SEQ,
            P,
            c,
            cmask,
            dym3,
            dym2,
            dym1,
            z,
            w0,
            w1,
            w2,
            w3,
        )
        _kda_emit_dx(
            GPACKED,
            stop - 2,
            start,
            end,
            ROWS,
            SEQ,
            P,
            c,
            cmask,
            dym2,
            dym1,
            z,
            z,
            w0,
            w1,
            w2,
            w3,
        )
        _kda_emit_dx(
            GPACKED,
            stop - 1,
            start,
            end,
            ROWS,
            SEQ,
            P,
            c,
            cmask,
            dym1,
            z,
            z,
            z,
            w0,
            w1,
            w2,
            w3,
        )
        base = seg * P * 4 + c * 4
        tl.store(WPART + base + 0, a0, mask=cmask)
        tl.store(WPART + base + 1, a1, mask=cmask)
        tl.store(WPART + base + 2, a2, mask=cmask)
        tl.store(WPART + base + 3, a3, mask=cmask)
        tl.store(BPART + seg * P + c, bacc, mask=cmask)

    @triton.jit
    def _bias_clamp_kernel(
        X,
        BIAS,
        OUT,
        MASK,
        ROWMAX,
        ROWS,
        H,
        D: tl.constexpr,
        WMAX,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused `work + bias`, clamp at WMAX, per-row max and backward mask."""
        rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
        rmask = rows < ROWS
        offs = tl.arange(0, BLOCK_D)
        dmask = offs < D
        m = rmask[:, None] & dmask[None, :]
        x = tl.load(X + rows[:, None] * D + offs[None, :], mask=m, other=0.0).to(tl.float32)
        h = rows % H
        b = tl.load(BIAS + h[:, None] * D + offs[None, :], mask=m, other=0.0).to(tl.float32)
        v = x + b
        tl.store(
            ROWMAX + rows,
            tl.max(tl.where(dmask[None, :], v, -float("inf")), axis=1),
            mask=rmask,
        )
        tl.store(OUT + rows[:, None] * D + offs[None, :], tl.minimum(v, WMAX), mask=m)
        tl.store(MASK + rows[:, None] * D + offs[None, :], (v <= WMAX).to(tl.uint8), mask=m)

    @triton.jit
    def _bias_clamp_bwd_kernel(
        DY,
        MASK,
        DX,
        ROWS,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Backward of `_bias_clamp_kernel`: mask the gradient at the clamp."""
        rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
        rmask = rows < ROWS
        offs = tl.arange(0, BLOCK_D)
        m = rmask[:, None] & (offs[None, :] < D)
        dy = tl.load(DY + rows[:, None] * D + offs[None, :], mask=m, other=0.0).to(tl.float32)
        keep = tl.load(MASK + rows[:, None] * D + offs[None, :], mask=m, other=0).to(tl.float32)
        tl.store(DX + rows[:, None] * D + offs[None, :], dy * keep, mask=m)

    @triton.jit
    def _rms_gate_fwd_kernel(
        X,
        G,
        W,
        Y,
        XSB,
        XSS,
        XSH,
        T,
        H,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused per-head RMSNorm(out) * sigmoid(gate) -> bf16."""
        pid_t = tl.program_id(0)
        h = tl.program_id(1)
        b = pid_t // T
        t = pid_t - b * T
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        xp = X + b * XSB + t * XSS + h * XSH + offs
        gp = G + (pid_t * H + h) * D + offs
        x = tl.load(xp, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gp, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x * x, axis=0) / D
        r = 1.0 / tl.sqrt(mean + EPS)
        nb = (x * r * w).to(tl.bfloat16).to(tl.float32)
        s = 1.0 / (1.0 + tl.exp(-g))
        sb = s.to(tl.bfloat16).to(tl.float32)
        yp = Y + (pid_t * H + h) * D + offs
        tl.store(yp, (nb * sb).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _rms_gate_bwd_kernel(
        X,
        G,
        W,
        DY,
        DX,
        DG,
        PART,
        XSB,
        XSS,
        XSH,
        T,
        H,
        ROWS,
        SEG,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Backward of fused RMSNorm(out)*sigmoid(gate): dx, dgate and weight partials."""
        seg = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        start = seg * SEG
        end = tl.minimum(start + SEG, ROWS)
        for row in range(start, end):
            pid_t = row // H
            h = row - pid_t * H
            b = pid_t // T
            t = pid_t - b * T
            xp = X + b * XSB + t * XSS + h * XSH + offs
            x = tl.load(xp, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(G + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            mean = tl.sum(x * x, axis=0) / D
            r = 1.0 / tl.sqrt(mean + EPS)
            n = x * r * w
            nb = n.to(tl.bfloat16).to(tl.float32)
            s = 1.0 / (1.0 + tl.exp(-g))
            sb = s.to(tl.bfloat16).to(tl.float32)
            dn = dy * sb
            dg = dy * nb * sb * (1.0 - sb)
            dot = tl.sum(dn * n, axis=0)
            dx = r * w * dn - (r * r * x / D) * dot
            tl.store(DX + row * D + offs, dx.to(tl.bfloat16), mask=mask)
            tl.store(DG + row * D + offs, dg.to(tl.bfloat16), mask=mask)
            acc += dn * x * r
        tl.store(PART + seg * D + offs, acc, mask=mask)

    @triton.jit
    def _e2m1_code(v, sf):
        """v / sf on the E2M1 grid: magnitude index low nibble, sign bit 3."""
        q = v / sf
        a = tl.abs(q)
        idx = (
            (a > 0.25).to(tl.int32)
            + (a > 0.75).to(tl.int32)
            + (a > 1.25).to(tl.int32)
            + (a > 1.75).to(tl.int32)
            + (a > 2.5).to(tl.int32)
            + (a > 3.5).to(tl.int32)
            + (a > 5.0).to(tl.int32)
        )
        return idx.to(tl.uint8) | ((q < 0).to(tl.uint8) << 3)

    @triton.jit
    def _rms_gate_quant_fwd_kernel(
        X,
        G,
        W,
        Y,
        OUT,
        SC,
        TOUT,
        TSC,
        M: tl.constexpr,
        K: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK: tl.constexpr,
        KB4: tl.constexpr,
        KB4P: tl.constexpr,
        MB4: tl.constexpr,
    ):
        """Fused `RMSNorm(out)*sigmoid(gate)` plus FP4 row/dw pack in one pass."""
        rows = tl.program_id(0) * 16 + tl.arange(0, 16)
        rmask = rows < M
        pid1 = tl.program_id(1)
        cols = pid1 * BLOCK + tl.arange(0, BLOCK)
        cmask = cols < K
        m2 = rmask[:, None] & cmask[None, :]
        x = tl.load(X + rows[:, None] * K + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        g = tl.load(G + rows[:, None] * K + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        offs_d = tl.arange(0, BLOCK)
        w = tl.load(W + offs_d, mask=offs_d < HEAD_DIM, other=0.0).to(tl.float32)
        mean = tl.sum(x * x, axis=1) / HEAD_DIM
        r = 1.0 / tl.sqrt(mean + EPS)
        nb = (x * r[:, None] * w[None, :]).to(tl.bfloat16).to(tl.float32)
        s = 1.0 / (1.0 + tl.exp(-g))
        sb = s.to(tl.bfloat16).to(tl.float32)
        yb = (nb * sb).to(tl.bfloat16)
        tl.store(Y + rows[:, None] * K + cols[None, :], yb, mask=m2)
        xf = yb.to(tl.float32)
        absx = tl.abs(xf)
        xb = tl.reshape(xf, (16, BLOCK // 16, 16))
        amax = tl.max(tl.abs(xb), 2)
        step = tl.maximum(amax * (1.0 / 6.0), 1e-8)
        s8 = tl.minimum(step, 448.0).to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32), 0.001953125)
        code = _e2m1_code(xb, sf[:, :, None])
        code = tl.reshape(code, (16, BLOCK))
        lo, hi = tl.split(tl.reshape(code, (16, BLOCK // 2, 2)))
        pair_idx = pid1 * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
        tl.store(
            OUT + rows[:, None] * (K // 2) + pair_idx[None, :],
            lo | (hi << 4),
            mask=rmask[:, None] & (pair_idx[None, :] < K // 2),
        )
        base = (rows // 128) * (KB4 * 512) + (rows % 32) * 16 + ((rows % 128) // 32) * 4
        kg = tl.arange(0, KB4P)
        lane = tl.arange(0, 4)
        kbc = tl.minimum(KB4P, KB4 - pid1 * KB4P)
        tl.store(
            SC
            + base[:, None, None]
            + (pid1 * KB4P + kg)[None, :, None] * 512
            + lane[None, None, :],
            tl.reshape(sf, (16, KB4P, 4)),
            mask=rmask[:, None, None] & (kg[None, :, None] < kbc),
        )
        g16 = tl.max(absx, 0)
        tstep = tl.maximum(g16 * (1.0 / 6.0), 1e-8)
        ts8 = tl.minimum(tstep, 448.0).to(tl.float8e4nv)
        tsf = tl.maximum(ts8.to(tl.float32), 0.001953125)
        tcode = _e2m1_code(xf, tsf[None, :])
        even, odd = tl.split(tl.permute(tl.reshape(tcode, (8, 2, BLOCK)), (0, 2, 1)))
        m0 = tl.program_id(0) * 16
        tl.store(
            TOUT + cols[:, None] * (MB4 * 32) + (m0 // 2 + tl.arange(0, 8))[None, :],
            tl.trans(even | (odd << 4)),
            mask=cmask[:, None],
        )
        tbase = (cols // 128) * (MB4 * 512) + (cols % 32) * 16 + ((cols % 128) // 32) * 4
        tl.store(TSC + tbase + (m0 // 64) * 512 + (m0 % 64) // 16, tsf, mask=cmask)

    @triton.jit
    def _kda_pack_bwd_wreduce_kernel(
        WPART,
        BPART,
        GW,
        GB,
        NSEG,
        P,
        BLOCK_C: tl.constexpr,
    ):
        """Deterministic sum of segment partials -> bf16 weight/bias grads."""
        cb = tl.program_id(0)
        c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        cmask = c < P
        w0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        w1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        w2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        w3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        bacc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for s in range(0, NSEG):
            base = s * P * 4 + c * 4
            w0 += tl.load(WPART + base + 0, mask=cmask, other=0.0)
            w1 += tl.load(WPART + base + 1, mask=cmask, other=0.0)
            w2 += tl.load(WPART + base + 2, mask=cmask, other=0.0)
            w3 += tl.load(WPART + base + 3, mask=cmask, other=0.0)
            bacc += tl.load(BPART + s * P + c, mask=cmask, other=0.0)
        tl.store(GW + c * 4 + 0, w0.to(tl.bfloat16), mask=cmask)
        tl.store(GW + c * 4 + 1, w1.to(tl.bfloat16), mask=cmask)
        tl.store(GW + c * 4 + 2, w2.to(tl.bfloat16), mask=cmask)
        tl.store(GW + c * 4 + 3, w3.to(tl.bfloat16), mask=cmask)
        tl.store(GB + c, bacc.to(tl.bfloat16), mask=cmask)


def _kda_groups(n_heads: int, n_kv_heads: int) -> int:
    return n_heads // n_kv_heads


class _BiasClamp(torch.autograd.Function):
    """Fused decay bias add, clamp at WMAX, per-row max and backward mask."""

    @staticmethod
    def forward(
        ctx: Any, work: torch.Tensor, bias: torch.Tensor, wmax: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq, heads, dim = work.shape
        rows = batch * seq * heads
        if not work.is_contiguous():
            work = work.contiguous()
        out = torch.empty_like(work)
        mask = torch.empty((rows, dim), dtype=torch.uint8, device=work.device)
        rowmax = torch.empty((rows,), dtype=torch.float32, device=work.device)
        block_d = triton.next_power_of_2(dim)
        block_r = min(8, max(1, 256 // block_d))
        _bias_clamp_kernel[(triton.cdiv(rows, block_r),)](
            work,
            bias,
            out,
            mask,
            rowmax,
            rows,
            heads,
            dim,
            wmax,
            BLOCK_D=block_d,
            BLOCK_R=block_r,
            num_warps=4 if block_r * block_d >= 256 else 2,
        )
        ctx.save_for_backward(mask)
        ctx.shape = work.shape
        ctx.bias_dtype = bias.dtype
        ctx.mark_non_differentiable(rowmax)
        return out, rowmax

    @staticmethod
    def backward(
        ctx: Any, dout: torch.Tensor | None, _drowmax: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        if dout is None:
            return None, None, None
        (mask,) = ctx.saved_tensors
        shape = ctx.shape
        dim = shape[-1]
        d = dout.reshape(-1, dim).contiguous()
        dx = torch.empty_like(d)
        block_d = triton.next_power_of_2(dim)
        block_r = min(8, max(1, 256 // block_d))
        _bias_clamp_bwd_kernel[(triton.cdiv(d.shape[0], block_r),)](
            d,
            mask,
            dx,
            d.shape[0],
            D=dim,
            BLOCK_D=block_d,
            BLOCK_R=block_r,
            num_warps=4 if block_r * block_d >= 256 else 2,
        )
        dx = dx.reshape(shape)
        dbias = dx.reshape(-1, shape[-2], dim).sum(dim=0).to(ctx.bias_dtype)
        return dx, dbias, None


class _RmsGate(torch.autograd.Function):
    """Fused RMSNorm(out) * sigmoid(gate) with a bf16 CUDA kernel path."""

    @staticmethod
    def forward(
        ctx: Any,
        out: torch.Tensor,
        gate_pre: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        batch, seq, heads, dim = out.shape
        block_d = triton.next_power_of_2(dim)
        y = torch.empty((batch, seq, heads, dim), dtype=torch.bfloat16, device=out.device)
        _rms_gate_fwd_kernel[(batch * seq, heads)](
            out,
            gate_pre,
            weight,
            y,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            seq,
            heads,
            D=dim,
            EPS=eps,
            BLOCK_D=block_d,
            num_warps=2 if block_d <= 64 else 4,
        )
        ctx.save_for_backward(out, gate_pre, weight)
        ctx.eps = eps
        return y

    @staticmethod
    def backward(
        ctx: Any, dy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        out, gate_pre, weight = ctx.saved_tensors
        batch, seq, heads, dim = out.shape
        block_d = triton.next_power_of_2(dim)
        rows = batch * seq * heads
        dx = torch.empty((batch, seq, heads, dim), dtype=torch.bfloat16, device=out.device)
        dg = torch.empty((batch, seq, heads, dim), dtype=torch.bfloat16, device=out.device)
        nseg = min(rows, 4096)
        seg = (rows + nseg - 1) // nseg
        nseg = (rows + seg - 1) // seg
        part = torch.empty((nseg, dim), dtype=torch.float32, device=out.device)
        _rms_gate_bwd_kernel[(nseg,)](
            out,
            gate_pre,
            weight,
            dy.contiguous(),
            dx,
            dg,
            part,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            seq,
            heads,
            rows,
            seg,
            D=dim,
            EPS=ctx.eps,
            BLOCK_D=block_d,
            num_warps=2 if block_d <= 64 else 4,
        )
        dw = part.sum(dim=0).to(weight.dtype)
        return dx, dg, dw, None


class _RmsGateQuant(torch.autograd.Function):
    """Fused RMSNorm(out)*sigmoid(gate) plus the FP4 row and dw packs for `proj`."""

    @staticmethod
    def forward(
        ctx: Any,
        out: torch.Tensor,
        gate_pre: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq, heads, dim = out.shape
        m = batch * seq
        k = heads * dim
        y = torch.empty((batch, seq, k), dtype=torch.bfloat16, device=out.device)
        codes = torch.empty((m, k // 2), dtype=torch.uint8, device=out.device)
        kb4 = k // 64
        scales = (
            torch.zeros(
                ((m + 127) // 128) * kb4 * 512,
                dtype=torch.float8_e4m3fn,
                device=out.device,
            )
            if m % 128
            else torch.empty(
                ((m + 127) // 128) * kb4 * 512,
                dtype=torch.float8_e4m3fn,
                device=out.device,
            )
        )
        mb4 = (m + 63) // 64
        zeros = m % 64 != 0
        tcodes = (
            torch.zeros((k, mb4 * 32), dtype=torch.uint8, device=out.device)
            if zeros
            else torch.empty((k, mb4 * 32), dtype=torch.uint8, device=out.device)
        )
        tscales = (
            torch.zeros(
                ((k + 127) // 128) * mb4 * 512,
                dtype=torch.float8_e4m3fn,
                device=out.device,
            )
            if zeros
            else torch.empty(
                ((k + 127) // 128) * mb4 * 512,
                dtype=torch.float8_e4m3fn,
                device=out.device,
            )
        )
        _rms_gate_quant_fwd_kernel[(m // 16, heads)](
            out,
            gate_pre,
            weight,
            y,
            codes,
            scales,
            tcodes,
            tscales,
            M=m,
            K=k,
            HEAD_DIM=dim,
            EPS=eps,
            BLOCK=dim,
            KB4=kb4,
            KB4P=1,
            MB4=mb4,
            num_warps=4,
        )
        ctx.save_for_backward(out, gate_pre, weight)
        ctx.eps = eps
        ctx.mark_non_differentiable(codes, scales, tcodes, tscales)
        return y, codes, scales, tcodes, tscales

    @staticmethod
    def backward(
        ctx: Any, dy: torch.Tensor, *_rest: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        out, gate_pre, weight = ctx.saved_tensors
        batch, seq, heads, dim = out.shape
        block_d = triton.next_power_of_2(dim)
        rows = batch * seq * heads
        dx = torch.empty((batch, seq, heads, dim), dtype=torch.bfloat16, device=out.device)
        dg = torch.empty((batch, seq, heads, dim), dtype=torch.bfloat16, device=out.device)
        nseg = min(rows, 4096)
        seg = (rows + nseg - 1) // nseg
        nseg = (rows + seg - 1) // seg
        part = torch.empty((nseg, dim), dtype=torch.float32, device=out.device)
        _rms_gate_bwd_kernel[(nseg,)](
            out,
            gate_pre,
            weight,
            dy.reshape(batch, seq, heads, dim).contiguous(),
            dx,
            dg,
            part,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            seq,
            heads,
            rows,
            seg,
            D=dim,
            EPS=ctx.eps,
            BLOCK_D=block_d,
            num_warps=2 if block_d <= 64 else 4,
        )
        dw = part.sum(dim=0).to(weight.dtype)
        return dx, dg, dw, None


class _KdaPackFast(torch.autograd.Function):
    """Fused causal conv4 + SiLU + GQA expand in fp32 FLA layout."""

    @staticmethod
    def forward(
        ctx: Any,
        packed: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        out_bf16: bool,
        norm_qk: bool,
    ) -> tuple[torch.Tensor, ...]:
        batch, seq, channels = packed.shape
        rows = batch * seq
        d_kv = n_heads * head_dim
        d_kv_kv = n_kv_heads * head_dim
        groups = _kda_groups(n_heads, n_kv_heads)
        dtype = torch.bfloat16 if out_bf16 else torch.float32
        q = torch.empty((batch, seq, n_heads, head_dim), dtype=dtype, device=packed.device)
        k = torch.empty_like(q)
        v = torch.empty_like(q)
        if norm_qk:
            qr = torch.empty((batch, seq, n_heads), dtype=torch.float32, device=packed.device)
            kr = torch.empty_like(qr)
            _kda_pack_fwd_norm_kernel[(triton.cdiv(rows, 64), n_heads + 2 * n_kv_heads)](
                packed,
                weight,
                bias,
                q,
                k,
                v,
                qr,
                kr,
                rows,
                seq,
                channels,
                d_kv,
                HEAD_DIM=head_dim,
                BT=64,
                GROUPS=groups,
                N_HEADS=n_heads,
                N_KV=n_kv_heads,
                EPS=1e-6,
                num_warps=8,
            )
            ctx.save_for_backward(packed, weight, bias)
            ctx.dims = (n_heads, n_kv_heads, head_dim)
            ctx.mark_non_differentiable(qr, kr)
            return q, k, v, qr, kr
        block_c = 128
        grid = (rows, (channels + block_c - 1) // block_c)
        _kda_pack_fwd_kernel[grid](
            packed,
            weight,
            bias,
            q,
            k,
            v,
            seq,
            channels,
            d_kv,
            d_kv_kv,
            head_dim,
            GROUPS=groups,
            BLOCK_C=block_c,
            num_warps=1,
        )
        ctx.save_for_backward(packed, weight, bias)
        ctx.dims = (n_heads, n_kv_heads, head_dim)
        return q, k, v

    @staticmethod
    def backward(ctx: Any, *grads: Any) -> tuple[Any, ...]:
        gq, gk, gv = grads[:3]
        packed, weight, bias = ctx.saved_tensors
        n_heads, n_kv_heads, head_dim = ctx.dims
        batch, seq, channels = packed.shape
        rows = batch * seq
        d_kv = n_heads * head_dim
        d_kv_kv = n_kv_heads * head_dim
        groups = _kda_groups(n_heads, n_kv_heads)
        shape = (batch, seq, n_heads, head_dim)
        if gq is None:
            gq = torch.zeros(shape, dtype=torch.float32, device=packed.device)
        if gk is None:
            gk = torch.zeros(shape, dtype=torch.float32, device=packed.device)
        if gv is None:
            gv = torch.zeros(shape, dtype=torch.float32, device=packed.device)
        gq = gq.contiguous()
        gk = gk.contiguous()
        gv = gv.contiguous()
        block_c = 128
        seg = 64
        nseg = max(1, (rows + seg - 1) // seg)
        grad_packed = torch.empty_like(packed)
        wpart = torch.empty((nseg, channels, 4), dtype=torch.float32, device=packed.device)
        bpart = torch.empty((nseg, channels), dtype=torch.float32, device=packed.device)
        _kda_pack_bwd_fused_kernel[((channels + block_c - 1) // block_c, nseg)](
            packed,
            weight,
            bias,
            gq,
            gk,
            gv,
            grad_packed,
            wpart,
            bpart,
            rows,
            seq,
            channels,
            d_kv,
            d_kv_kv,
            head_dim,
            GROUPS=groups,
            BLOCK_C=block_c,
            SEG=seg,
            num_warps=4,
        )
        grad_weight = torch.empty_like(weight)
        grad_bias = torch.empty_like(bias)
        _kda_pack_bwd_wreduce_kernel[(len(range(0, channels, block_c)),)](
            wpart,
            bpart,
            grad_weight,
            grad_bias,
            nseg,
            channels,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return grad_packed, grad_weight, grad_bias, None, None, None, None, None


#: Per-channel decay bias at init: alpha ~= 0.982/step, ~38-token half-life.
A_BIAS_INIT = -4.0
#: Absolute decay floor; `representable_alpha_floor` raises it per chunk.
ALPHA_FLOOR = 1e-6
#: Longest ratio window whose `1/a^2` gradient still fits fp32 at the floor.
GAMMA_WINDOW = 32


def representable_alpha_floor(chunk: int) -> float:
    """Smallest per-token decay whose `chunk`-long product stays representable."""
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    decay = (2.0 * float(torch.finfo(torch.float32).tiny)) ** (1.0 / chunk)
    return float(max(ALPHA_FLOOR, decay))


def backward_alpha_floor(window: int) -> float:
    """Smallest per-token decay whose `window`-long product keeps `1/a^2` finite."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    max_fp32 = float(torch.finfo(torch.float32).max)
    return float(max(ALPHA_FLOOR, (2.0 / max_fp32**0.5) ** (1.0 / window)))


def _bf16_fla_requested() -> bool:
    """Fused bf16 FLA path for per-channel KDA; env escape restores fp32 operands."""
    return os.getenv("DORMOUSE_KDA_BF16", "1").strip().lower() not in {"0", "off", "false", "no"}


def _intra_wy_requested() -> bool:
    """Opt-in fused FLA intra-chunk WY forward; default keeps the slower separate pass."""
    return os.getenv("DORMOUSE_KDA_INTRA_WY", "0").strip().lower() not in {
        "0",
        "off",
        "false",
        "no",
    }


def _pack_norm_requested() -> bool:
    """Per-head q/k L2 norm fused into the pack kernel; env escape restores FLA's."""
    return os.getenv("DORMOUSE_KDA_PACK_NORM", "1").strip().lower() not in {
        "0",
        "off",
        "false",
        "no",
    }


def _rms_quant_requested() -> bool:
    """Fuse the `_RmsGate` forward with the `proj` FP4 row/dw pack; env escape."""
    return os.getenv("DORMOUSE_KDA_RMS_QUANT", "1").strip().lower() not in {
        "0",
        "off",
        "false",
        "no",
    }


class _BroadcastLogDecay(torch.autograd.Function):
    """`-softplus(raw)` per decay group, broadcast to channels; sum-group backward."""

    @staticmethod
    def forward(ctx: Any, raw: torch.Tensor, group_size: int) -> torch.Tensor:
        ctx.save_for_backward(raw)
        ctx.group_size = group_size
        log_group = -nn.functional.softplus(raw)
        return log_group.repeat_interleave(group_size, dim=-1)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        (raw,) = ctx.saved_tensors
        grouped = grad.reshape(*grad.shape[:-1], raw.shape[-1], ctx.group_size)
        total = grouped.sum(dim=-1)
        return total * (-torch.sigmoid(raw)), None


class _ChunkKdaNorm(torch.autograd.Function):
    """FLA KDA core on pre-normalised q/k; l2norm backward chained in fp32.

    Mirrors `fla.ops.kda.ChunkKDAFunction` with in-kernel qk l2norm off, except
    the gradient to the normalised q/k is kept fp32 through `chunk_kda_bwd` and
    the exact FLA l2norm backward is applied before rounding to bf16, so
    `_KdaPackFast.backward` sees the same gradient the old in-kernel path gave it.
    """

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        qr: torch.Tensor,
        kr: torch.Tensor,
        chunk: int,
        initial_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from fla.ops.kda.chunk_fwd import chunk_kda_fwd

        if (
            _intra_wy_requested()
            and chunk == 64
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and q.shape == k.shape == g.shape
            and q.shape[-1] == 64
            and v.shape == q.shape
        ):
            from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
            from fla.ops.common.gate import chunk_gate_cumsum_fwd
            from fla.ops.gla.chunk import chunk_gla_fwd_o_gk
            from fla.ops.kda.chunk_fwd_wy import chunk_kda_fwd_intra_wy
            from fla.ops.utils.constant import RCP_LN2

            g_cumsum = chunk_gate_cumsum_fwd(
                g=g,
                A_log=None,
                dt_bias=None,
                chunk_size=chunk,
                scale=RCP_LN2,
                lower_bound=None,
                cu_seqlens=None,
                chunk_indices=None,
                use_gate=True,
                use_graph=False,
            )
            w, u, qg, kg, Aqk, Akk = chunk_kda_fwd_intra_wy(
                q=q,
                k=k,
                v=v,
                gk=g_cumsum,
                beta=beta,
                scale=1.0,
                safe_gate=False,
                store_qg=True,
                cu_seqlens=None,
                chunk_indices=None,
                chunk_size=chunk,
                use_graph=False,
            )
            h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
                k=kg,
                w=w,
                u=u,
                gk=g_cumsum,
                initial_state=initial_state,
                output_final_state=True,
                chunk_size=chunk,
                state_v_first=False,
                cu_seqlens=None,
                cu_seqlens_cpu=None,
                chunk_indices=None,
                chunk_offsets=None,
            )
            o = chunk_gla_fwd_o_gk(
                q=q,
                v=v_new,
                g=g_cumsum,
                A=Aqk,
                h=h,
                scale=1.0,
                state_v_first=False,
                cu_seqlens=None,
                chunk_size=chunk,
                chunk_indices=None,
                use_graph=False,
            )
        else:
            (o, final_state, g_cumsum, Aqk, Akk, w, u, qg, kg, v_new, h, initial_state) = (
                chunk_kda_fwd(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    scale=1.0,
                    initial_state=initial_state,
                    output_final_state=True,
                    A_log=None,
                    dt_bias=None,
                    use_gate_in_kernel=True,
                    safe_gate=False,
                    lower_bound=None,
                    disable_recompute=True,
                    return_intermediate_states=False,
                    state_v_first=False,
                    chunk_size=chunk,
                )
            )
        ctx.save_for_backward(
            q, k, v, g, g_cumsum, beta, qr, kr, Aqk, Akk, w, u, qg, kg, v_new, h, initial_state
        )
        ctx.chunk = chunk
        return o.to(q.dtype), final_state

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor, dht: torch.Tensor) -> tuple[Any, ...]:
        from fla.modules.norm.l2norm import l2norm_bwd
        from fla.ops.kda.chunk_bwd import chunk_kda_bwd

        (q, k, v, g, g_cumsum, beta, qr, kr, Aqk, Akk, w, u, qg, kg, v_new, h, initial_state) = (
            ctx.saved_tensors
        )
        dq, dk, dv, db, dg, dh0, _, _ = chunk_kda_bwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            Aqk=Aqk,
            Akk=Akk,
            scale=1.0,
            initial_state=initial_state,
            do=dout,
            dht=dht,
            g=g_cumsum,
            g_org=g,
            A_log=None,
            dt_bias=None,
            q_rstd=None,
            k_rstd=None,
            w=w,
            u=u,
            qg=qg,
            kg=kg,
            v_new=v_new,
            h=h,
            use_gate_in_kernel=True,
            safe_gate=False,
            lower_bound=None,
            disable_recompute=True,
            state_v_first=False,
            chunk_size=ctx.chunk,
            output_dtype=torch.bfloat16,
        )
        dq = l2norm_bwd(q, qr, dq)
        dk = l2norm_bwd(k, kr, dk)
        return (
            dq.to(q.dtype),
            dk.to(k.dtype),
            dv.to(v.dtype),
            dg.to(g.dtype),
            db.to(beta.dtype),
            None,
            None,
            None,
            None if initial_state is None else dh0,
        )


def _chunk_kda_bf16_fla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk: int,
    use_qk_l2norm: bool,
    raw_logits: bool,
    norm_rstd: tuple[torch.Tensor, torch.Tensor] | None = None,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16-operand FLA path: unlocks FLA's fused kernels, fp32 gate math.

    `raw_logits=True` passes fp32 pre-softplus logits with the in-kernel gate
    (per-channel KDA); `raw_logits=False` passes fp32 natural-log decay and
    `safe_gate=True` post-scales the intra-chunk pairwise matrix (grouped
    decay path). q/k/v/beta are bf16, the recurrent state stays fp32.
    """
    # q/k/v/beta arrive as [b,h,s,d]/[b,h,s] views of [b,s,·] tensors. Transpose
    # back first so the bf16 cast produces the contiguous [b,s,·] FLA wants in
    # one copy (casting a non-contiguous view would add a second contiguous pass).
    qb = q.transpose(1, 2).to(torch.bfloat16)
    kb = k.transpose(1, 2).to(torch.bfloat16)
    vb = v.transpose(1, 2).to(torch.bfloat16)
    betab = beta.transpose(1, 2).to(torch.bfloat16)
    if norm_rstd is not None and raw_logits:
        qr, kr = norm_rstd
        out, state = _ChunkKdaNorm.apply(
            qb, kb, vb, g.transpose(1, 2), betab, qr, kr, chunk, initial_state
        )
    else:
        try:
            from fla.ops.kda import chunk_kda
        except ImportError as exc:
            raise LoudError(
                "KDA bf16 FLA path needs flash-linear-attention",
                "install flash-linear-attention or set DORMOUSE_KDA_FLA=0 for the eager core",
            ) from exc
        out, state = chunk_kda(
            qb,
            kb,
            vb,
            g.transpose(1, 2),
            betab,
            scale=1.0,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm,
            use_gate_in_kernel=raw_logits,
            safe_gate=not raw_logits,
            disable_recompute=True,
            chunk_size=chunk,
        )
    if state.dtype != torch.float32:
        raise LoudError(
            f"FLA returned a {state.dtype} recurrent state, expected fp32",
            "the precision fix requires fp32 state; do not accept a bf16 kernel here",
        )
    return out.transpose(1, 2), state


class KDA(LatentProjections):
    """Chunkwise KDA: `W_proj(gate . RMSNorm(chunk_delta_rule(q, k, v, alpha, beta)))`."""

    _alpha_floor_hit: torch.Tensor
    _alpha_floor_seen: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        *,
        n_kv_heads: int | None = None,
        c_lat: int | None = None,
        chunk: int = 64,
        gamma: int = 0,
        conv_width: int = 4,
        delta: bool = True,
        decay: bool = True,
        decay_groups: int = 0,
        write_std: float = PROJ_STD,
        device: torch.device | str | None = None,
    ) -> None:
        """Projections, short conv, gates. `delta=False`/`decay=False` are refused."""
        super().__init__(
            d_model, n_heads, head_dim, n_kv_heads=n_kv_heads, c_lat=c_lat, device=device
        )
        if not delta:
            raise LoudError(
                "KDA(delta=False): the delta rule is not a switch, it is the mechanism",
                "keep delta=True; a plain accumulation is linear attention, another arm",
            )
        if not decay:
            raise LoudError(
                "KDA(decay=False): without Diag(alpha_t) this is not Kimi Delta Attention",
                "keep decay=True; an undecayed recurrence is Gated DeltaNet with alpha=1",
            )
        if chunk < 1:
            raise LoudError(
                f"chunk={chunk} holds no positions",
                "one chunk is the smallest unit the chunkwise form can run; 64 is the recipe",
            )
        if conv_width < 2:
            raise LoudError(
                f"conv_width={conv_width}: a short conv of one tap is a scale",
                "use 4 (Kimi's ShortConv), or drop the conv if that is the arm you mean",
            )
        if decay_groups < 0 or (decay_groups and head_dim % decay_groups):
            raise LoudError(
                f"decay_groups={decay_groups} does not partition head_dim={head_dim}",
                "use 0 for per-channel KDA, or a divisor of head_dim (4 gives groups of 16)",
            )
        self.decay_groups = decay_groups
        self.decay_group_size = head_dim // decay_groups if decay_groups else 0
        gate_width = n_heads * decay_groups if decay_groups else self.d_kv
        self.chunk = chunk
        self._masks: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        if gamma < 0 or gamma > chunk:
            raise LoudError(
                f"kda_gamma={gamma} is outside 0..chunk={chunk}",
                "use 0 for the legacy window, or a divisor of kda_chunk",
            )
        if gamma and chunk % gamma:
            raise LoudError(
                f"kda_gamma={gamma} does not tile kda_chunk={chunk}",
                "the ratio window must divide the nominal chunk",
            )
        self.gamma = gamma if gamma else min(chunk, GAMMA_WINDOW)
        self.alpha_floor = max(representable_alpha_floor(chunk), backward_alpha_floor(self.gamma))
        #: Same floor in natural-log space: FLA's gate kernel computes
        #: `-softplus(delta)`, so clamping raw logits at `softplus^-1(-log_floor)`
        #: enforces `alpha >= alpha_floor` without exp/log round trips.
        self._decay_log_floor = math.log(self.alpha_floor)
        self._decay_wmax = math.log(math.expm1(-self._decay_log_floor))
        self.activation = nn.SiLU()
        self.conv = nn.Conv1d(  # depthwise, left-padded, on packed q|k|v width
            self.packed,
            self.packed,
            conv_width,
            groups=self.packed,
            padding=conv_width - 1,
            device=device,
        )
        self.a_down = nn.Linear(d_model, head_dim, bias=False, device=device)
        self.a_up = nn.Linear(head_dim, gate_width, bias=False, device=device)
        if gate_width < self.d_kv:
            # paired_init: burn the draws the wider per-channel a_up consumed so
            # later modules (beta, gate, proj) keep identical weights across arms.
            burned = nn.Linear(head_dim, self.d_kv - gate_width, bias=False, device=device)
            del burned
        self.a_bias = nn.Parameter(
            torch.full((n_heads, decay_groups or head_dim), A_BIAS_INIT, device=device)
        )
        self.register_buffer(
            "_alpha_floor_hit", torch.zeros((), dtype=torch.bool, device=device), persistent=False
        )
        self.register_buffer(
            "_alpha_floor_seen",
            torch.zeros((), dtype=torch.bool, device=device),
            persistent=False,
        )
        self.beta = nn.Linear(d_model, n_heads, bias=True, device=device)
        self.gate = nn.Linear(d_model, self.d_kv, bias=False, device=device)
        self.head_norm = nn.Parameter(torch.ones(head_dim, device=device))
        self.proj = nn.Linear(self.d_kv, d_model, bias=False, device=device)
        for linear in (self.a_down, self.a_up, self.gate, self.beta):
            nn.init.normal_(linear.weight, std=PROJ_STD)
            if linear is self.a_up and gate_width < self.d_kv:
                nn.init.normal_(
                    torch.empty((self.d_kv - gate_width, head_dim), device=device), std=PROJ_STD
                )
        nn.init.zeros_(self.beta.bias)
        nn.init.normal_(self.conv.weight, std=PROJ_STD)
        nn.init.normal_(self.proj.weight, std=write_std)

    def extra_repr(self) -> str:
        groups = f", decay_groups={self.decay_groups}" if self.decay_groups else ""
        return f"chunk={self.chunk}{groups}, " + super().extra_repr()

    def forward(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: torch.Tensor | None = None,
        conv0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x [batch, seq, d_model]` -> attention write, same shape."""
        return self.run(x, counters, state0, conv0)[0]

    def run(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: torch.Tensor | None = None,
        conv0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write plus final state `S_T` per head (`state0=None` is the zero state).

        `conv0` is the last `conv_width-1` packed projection rows before `x`
        (`[batch, width-1, packed]`), so a chunked prefill matches a whole-window
        forward across chunk boundaries.
        """
        batch, seq, _ = x.shape
        if conv0 is not None:
            width = self.conv.kernel_size[0] - 1
            if conv0.shape != (batch, width, self.packed):
                raise LoudError(
                    f"KDA conv0 shape {tuple(conv0.shape)} does not match "
                    f"({batch}, {width}, {self.packed})",
                    "carry the last width-1 packed projection rows of the previous chunk",
                )
        if seq % self.chunk:
            raise LoudError(
                f"a {seq}-token forward does not tile chunk={self.chunk}: "
                f"{seq % self.chunk} tokens are left over",
                f"pad the window to a multiple of {self.chunk}, or build KDA with a "
                "chunk that divides it",
            )
        use_fla = (
            fla_requested()
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and self.chunk in (32, 64)
        )
        log_alpha: torch.Tensor | None = None
        expanded = True
        bf16_fast = use_fla and (self.decay_groups > 0 or _bf16_fla_requested())
        norm_rstd: tuple[torch.Tensor, torch.Tensor] | None = None
        if use_fla:
            # FLA path: bf16 operands unlock fused kernels; conv+SiLU fuses into
            # `_pack_fast`, which returns bf16 q/k/v directly for this path.
            norm_qk = (
                bf16_fast
                and _pack_norm_requested()
                and not self.decay_groups
                and self.head_dim == 64
                and self.n_kv_heads == 2
                and self.n_heads % 2 == 0
                and self.packed % 128 == 0
            )
            if self._pack_fast_eligible(x):
                if norm_qk:
                    q, k, v, qr, kr = self._pack_fast(x, bf16_fast, True, conv0)
                    norm_rstd = (qr, kr)
                else:
                    q, k, v = self._pack_fast(x, bf16_fast, False, conv0)
                expanded = False
            else:
                packed = self.project(x)
                if conv0 is None:
                    q, k, v = self.split(self._pack(x))
                else:
                    c = conv0.to(packed.dtype)
                    buf = torch.cat((c, packed), dim=1)
                    rows = self.activation(
                        self.conv(buf.transpose(1, 2))[..., c.shape[1] : c.shape[1] + seq]
                    ).transpose(1, 2)
                    q, k, v = self.split(rows)
                q = q.contiguous()
                k = k.float()
                v = v.float()
            beta = torch.sigmoid(self.beta(x))
            if self.decay_groups:
                # Grouped decay: clamp/softplus on the G per-group logits, then
                # broadcast log-decay, so FLA's safe_gate post-scale path runs.
                with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
                    work_x = (
                        x.to(torch.float32) if x.dtype in (torch.bfloat16, torch.float16) else x
                    )
                    grouped = (
                        self._decay_mlp_fp32(work_x).view(
                            batch, seq, self.n_heads, self.decay_groups
                        )
                        + self.a_bias
                    )
                hit = grouped.amax() > self._decay_wmax
                self._alpha_floor_hit = self._alpha_floor_hit | hit
                self._alpha_floor_seen = self._alpha_floor_seen | hit
                grouped.clamp_max_(self._decay_wmax)
                log_alpha = _BroadcastLogDecay.apply(grouped, self.decay_group_size)
                alpha = log_alpha
            else:
                raw = self._decay_raw(x)
                work, rowmax = _BiasClamp.apply(raw, self.a_bias, self._decay_wmax)
                hit = rowmax.amax() > self._decay_wmax
                self._alpha_floor_hit = self._alpha_floor_hit | hit
                self._alpha_floor_seen = self._alpha_floor_seen | hit
                log_alpha = work
                alpha = log_alpha
        else:
            if conv0 is None:
                q, k, v, alpha, beta = self._project(x)
            else:
                q, k, v, alpha, beta = self._project_carry(x, conv0)
        # Per-forward clamp report. The flag is device-side; this host read is
        # skipped while a CUDA graph captures, and the sticky copy is what
        # eval-boundary reporting reads, so no step depends on this sync.
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        if not capturing and bool(self._alpha_floor_hit):
            if counters is not None:
                counters.count("alpha_clamped")
            self._alpha_floor_hit.zero_()
        # One state per query head: shared kv heads broadcast to their readers.
        groups = self.n_heads // self.n_kv_heads
        if expanded and groups > 1:
            k = k.repeat_interleave(groups, dim=2)
            v = v.repeat_interleave(groups, dim=2)
        out, state = self._chunkwise(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            alpha.transpose(1, 2),
            beta.transpose(1, 2),
            counters=counters,
            state0=state0,
            log_alpha=None if log_alpha is None else log_alpha.transpose(1, 2),
            use_qk_l2norm=use_fla,
            use_gate_kernel=use_fla and not (bf16_fast and self.decay_groups),
            bf16_path=bf16_fast,
            log_decay=bool(self.decay_groups),
            norm_rstd=norm_rstd,
        )
        y = self._write(x, out.transpose(1, 2))
        if counters is not None:
            counters.count("kda_fwd", batch * seq)
            counters.count("kda_chunks", batch * (seq // self.chunk))
            if y.requires_grad:
                # Typed public API; `Tensor.register_hook` is unannotated in torch 2.15.
                torch.autograd.graph.register_multi_grad_hook(
                    [y], lambda _grad: counters.count("kda_bwd", batch * seq), mode="any"
                )
        return y, state

    def recurrent(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        state0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Eq. 1 verbatim. Kernels shapes: `q,k,v,alpha [b,h,s,d]`, `beta [b,h,s]`."""
        batch, heads, seq, width = q.shape
        state = q.new_zeros(batch, heads, width, width) if state0 is None else state0
        out = []
        for t in range(seq):
            kt = k[:, :, t]
            step = beta[:, :, t].view(batch, heads, 1, 1)
            state = state * alpha[:, :, t].unsqueeze(-1)
            state = state - step * kt.unsqueeze(-1) * (kt.unsqueeze(-2) @ state)
            state = state + step * kt.unsqueeze(-1) * v[:, :, t].unsqueeze(-2)
            out.append(torch.einsum("bhdv,bhd->bhv", state, q[:, :, t]))
        return torch.stack(out, dim=2), state

    def _pack(self, x: torch.Tensor) -> torch.Tensor:
        """`q|k|v` projections through the short conv and SiLU, `[b,s,packed]`."""
        seq = x.shape[1]
        packed = self.project(x).transpose(1, 2)
        return cast(torch.Tensor, self.activation(self.conv(packed)[..., :seq]).transpose(1, 2))

    def _pack_fast_eligible(self, x: torch.Tensor) -> bool:
        weight = self.conv.weight
        bias = self.conv.bias
        return (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and self.conv.kernel_size[0] == 4
            and self.conv.groups == self.packed
            and weight.is_cuda
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and weight.shape == (self.packed, 1, 4)
            and bias is not None
            and bias.is_cuda
            and bias.dtype == torch.bfloat16
            and bias.is_contiguous()
            and bias.shape == (self.packed,)
        )

    def _project_carry(
        self, x: torch.Tensor, conv0: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`_project` with the previous chunk's conv carry prepended."""
        _, seq, _ = x.shape
        packed = self.project(x)
        c = conv0.to(packed.dtype)
        buf = torch.cat((c, packed), dim=1)
        rows = self.activation(
            self.conv(buf.transpose(1, 2))[..., c.shape[1] : c.shape[1] + seq]
        ).transpose(1, 2)
        q, k, v = self.split(rows)
        q = nn.functional.normalize(q, dim=-1, eps=1e-6)
        k = nn.functional.normalize(k, dim=-1, eps=1e-6)
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            alpha = torch.exp(-nn.functional.softplus(self._decay_work(x)))
        floor = scalars.scalar(self.alpha_floor, alpha)
        hit = (alpha < floor).any()
        self._alpha_floor_hit = self._alpha_floor_hit | hit
        self._alpha_floor_seen = self._alpha_floor_seen | hit
        alpha = alpha.clamp_min(floor)
        return q, k, v, alpha, torch.sigmoid(self.beta(x))

    def _pack_fast(
        self,
        x: torch.Tensor,
        out_bf16: bool = False,
        norm_qk: bool = False,
        conv0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        packed = self.project(x)
        offset = 0
        if conv0 is not None:
            c = conv0.to(packed.dtype)
            if c.shape != (packed.shape[0], self.conv.kernel_size[0] - 1, self.packed):
                raise LoudError(
                    f"KDA conv0 shape {tuple(c.shape)} does not match "
                    f"({packed.shape[0]}, {self.conv.kernel_size[0] - 1}, {self.packed})",
                    "carry the last width-1 packed projection rows of the previous chunk",
                )
            offset = c.shape[1]
            packed = torch.cat((c, packed), dim=1)
        if packed.dtype != torch.bfloat16 or not packed.is_contiguous():
            raise LoudError(
                "KDA fused pack expects a contiguous bf16 projection",
                "disable the fused pack guard or run under bf16 autocast",
            )
        out = _KdaPackFast.apply(
            packed,
            self.conv.weight.view(self.packed, 4),
            self.conv.bias,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            out_bf16,
            norm_qk,
        )
        if offset:
            seq = x.shape[1]
            out = tuple(t[:, offset : offset + seq].contiguous() for t in out)
        return cast(tuple[torch.Tensor, ...], out)

    def _decay_mlp_fp32(self, work_x: torch.Tensor) -> torch.Tensor:
        """Decay MLP at the input's high-precision dtype (fp32/fp64), not the parameter dtype."""
        dtype = work_x.dtype
        w_down = self.a_down.weight.to(dtype)
        w_up = self.a_up.weight.to(dtype)
        hidden = self.activation(torch.nn.functional.linear(work_x, w_down))
        return torch.nn.functional.linear(hidden, w_up)

    def _decay_raw(self, x: torch.Tensor) -> torch.Tensor:
        """Per-channel decay logits before bias, `[b,s,h,d]` in fp32."""
        batch, seq, _ = x.shape
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            work_x = x.to(torch.float32) if x.dtype in (torch.bfloat16, torch.float16) else x
            work = self._decay_mlp_fp32(work_x)
            return work.view(batch, seq, self.n_heads, self.head_dim)

    def _decay_work(self, x: torch.Tensor) -> torch.Tensor:
        """Raw decay logits before softplus, `[b,s,h,d]` in fp32 (fp64 anchor stays)."""
        batch, seq, _ = x.shape
        # Decay in fp32 before anything rounds it.
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            work_x = x.to(torch.float32) if x.dtype in (torch.bfloat16, torch.float16) else x
            work = self._decay_mlp_fp32(work_x)
            if self.decay_groups:
                grouped = work.view(batch, seq, self.n_heads, self.decay_groups) + self.a_bias
                return grouped.repeat_interleave(self.decay_group_size, dim=-1)
            return work.view(batch, seq, self.n_heads, self.head_dim) + self.a_bias

    def _project(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`x` -> q,k,v [b,s,h,d], alpha [b,s,h,d], beta [b,s,h] (kv at n_kv)."""
        q, k, v = self.split(self._pack(x))
        q = nn.functional.normalize(q, dim=-1, eps=1e-6)
        k = nn.functional.normalize(k, dim=-1, eps=1e-6)
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            alpha = torch.exp(-nn.functional.softplus(self._decay_work(x)))
        floor = scalars.scalar(self.alpha_floor, alpha)
        hit = (alpha < floor).any()
        self._alpha_floor_hit = self._alpha_floor_hit | hit
        self._alpha_floor_seen = self._alpha_floor_seen | hit
        alpha = alpha.clamp_min(floor)
        return q, k, v, alpha, torch.sigmoid(self.beta(x))

    def _write(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        gate_pre = self.gate(x)
        bf16_cast = x.dtype == torch.bfloat16 and (self.decay_groups or _bf16_fla_requested())
        if (
            bf16_cast
            and out.is_cuda
            and out.ndim == 4
            and out.dtype == torch.bfloat16
            and out.stride(-1) == 1
            and out.shape[:3] == (batch, seq, self.n_heads)
            and gate_pre.is_contiguous()
            and gate_pre.shape == (batch, seq, self.d_kv)
            and self.head_norm.is_cuda
            and self.head_norm.is_contiguous()
            and self.head_norm.dtype in (torch.bfloat16, torch.float32)
            and out.shape[-1] == self.head_dim
        ):
            if (
                torch.is_grad_enabled()
                and out.is_contiguous()
                and self.head_dim == 64
                and _rms_quant_requested()
            ):
                from . import fp4_bwd, lowbit_mm
                from .quant import NativeTernaryLinear

                if (
                    isinstance(self.proj, NativeTernaryLinear)
                    and self.proj.bias is None
                    and self.proj.weight.is_contiguous()
                    and self.proj.weight.dtype == torch.bfloat16
                    and self.proj.out_features % 64 == 0
                    and self.proj.in_features == self.d_kv
                    and lowbit_mm.mode() == "fp4"
                    and fp4_bwd.dw_armed()
                    and lowbit_mm._large_bwd(self.proj.out_features, self.proj.in_features)
                    and (batch * seq) % 16 == 0
                    and self.d_kv == self.n_heads * self.head_dim
                    and self.head_norm.shape == (self.head_dim,)
                ):
                    gated, codes, scales, tcodes, tscales = _RmsGateQuant.apply(
                        out,
                        gate_pre.view(batch, seq, self.n_heads, self.head_dim),
                        self.head_norm,
                        1e-6,
                    )
                    fp4_bwd.put_tpack(gated, tcodes.view(torch.float4_e2m1fn_x2), tscales)
                    lowbit_mm._PACK = (
                        weakref.ref(gated),
                        gated._version,
                        codes.view(torch.float4_e2m1fn_x2),
                        scales,
                    )
                    return cast(torch.Tensor, self.proj(gated))
            gated = cast(
                torch.Tensor,
                _RmsGate.apply(
                    out,
                    gate_pre.view(batch, seq, self.n_heads, self.head_dim),
                    self.head_norm,
                    1e-6,
                ),
            )
            return cast(torch.Tensor, self.proj(gated.reshape(batch, seq, self.d_kv)))
        normed = nn.functional.rms_norm(out, (self.head_dim,), self.head_norm, 1e-6)
        gate = torch.sigmoid(gate_pre).view_as(normed)
        # rms_norm promotes to fp32 under autocast; keep the bf16 path on the
        # bf16 low-bit projection instead of the fp32 fallback mm.
        gated = normed.to(torch.bfloat16) * gate.to(torch.bfloat16) if bf16_cast else normed * gate
        return cast(torch.Tensor, self.proj(gated.reshape(batch, seq, self.d_kv)))

    def _chunkwise(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        *,
        counters: Counters | None = None,
        state0: torch.Tensor | None = None,
        log_alpha: torch.Tensor | None = None,
        use_qk_l2norm: bool = False,
        use_gate_kernel: bool = False,
        bf16_path: bool = False,
        log_decay: bool = False,
        norm_rstd: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched chunk form; only the state carry is sequential."""
        batch, heads, _, _ = q.shape
        tile = self.gamma
        if q.shape[2] % tile:
            raise LoudError(
                f"a {q.shape[2]}-token forward does not tile chunk={tile}: "
                f"{q.shape[2] % tile} tokens are left over",
                f"pad the window to a multiple of {tile}, or build KDA with a "
                "chunk that divides it",
            )
        if (
            fla_requested()
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and self.chunk in (32, 64)
        ):
            if counters is not None:
                counters.count("kda_fla", q.shape[0] * q.shape[2])
            if log_alpha is not None and bf16_path:
                return _chunk_kda_bf16_fla(
                    q,
                    k,
                    v,
                    log_alpha,
                    beta,
                    chunk=self.chunk,
                    use_qk_l2norm=use_qk_l2norm,
                    raw_logits=not log_decay,
                    norm_rstd=norm_rstd,
                    initial_state=state0,
                )
            return _chunk_kda_fla(
                q,
                k,
                v,
                alpha,
                beta,
                chunk=self.chunk,
                log_alpha=log_alpha,
                use_qk_l2norm_in_kernel=use_qk_l2norm,
                use_gate_in_kernel=use_gate_kernel,
                disable_recompute=True,
                initial_state=state0,
            )
        if log_alpha is not None:
            raise LoudError(
                "KDA log-decay fast path requires the FLA backend",
                "keep the CUDA fp32/bf16 gate conditions, or pass alpha instead",
            )
        if state0 is not None and fla_requested() and q.is_cuda and counters is not None:
            counters.count("kda_eager_for_state", q.shape[0] * q.shape[2])
        count = q.shape[2] // tile

        def split(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(*t.shape[:2], count, tile, t.shape[-1])

        core = (split(q), split(k), split(v), split(alpha), beta.reshape(batch, heads, count, tile))
        # Eager core in the same fp32 arithmetic as the fused solve.
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            written, state = self._chunks(*core, state0=state0)
        return written.reshape(batch, heads, -1, written.shape[-1]), state

    def _chunks(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        *,
        state0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Eq. 2-9 over all chunks; decay is exp of summed logs, never a reciprocal."""
        work = torch.promote_types(q.dtype, torch.float32)
        out_dtype = q.dtype
        if q.dtype != work:
            q, k, v, alpha, beta = (t.to(work) for t in (q, k, v, alpha, beta))
        tile = q.shape[-2]
        masks = self._masks.get((tile, str(q.device)))
        if masks is None:
            incl = torch.tril(torch.ones(tile, tile, dtype=torch.bool, device=q.device))
            masks = (incl, torch.tril(incl, -1))
            self._masks[(tile, str(q.device))] = masks
        incl, strict = masks
        cs = torch.cumsum(alpha.log(), dim=-2)
        a = torch.exp(cs)
        divided = k * torch.exp(-cs)
        keyed = a * k
        as_query = a * q
        dt = divided.transpose(-1, -2)
        gram = (keyed @ dt).masked_fill(~strict, 0.0)
        qk = (as_query @ dt).masked_fill(~incl, 0.0)
        carried = k * torch.exp(cs[..., -1:, :] - cs)
        last = a[..., -1, :]
        width = q.shape[-1]
        state = q.new_zeros(*q.shape[:2], width, width) if state0 is None else state0.to(work)
        out: list[torch.Tensor] = []
        #: One view per chunk, hoisted: `t[..., i, :, :]` inside the loop is a
        #: SelectBackward per chunk whose backward scatters into a zero-filled
        #: full-size tensor (Memset + add per select, thousands per step).
        #: `unbind` backward is one stack per tensor instead.
        betas = beta.unbind(-2)
        grams = gram.unbind(-3)
        keyeds = keyed.unbind(-3)
        values = v.unbind(-3)
        queries = qk.unbind(-3)
        as_queries = as_query.unbind(-3)
        carries = carried.unbind(-3)
        lasts = last.unbind(-2)
        for i in range(q.shape[-3]):
            step = betas[i][..., None]
            pseudo = torch.linalg.solve_triangular(
                step * grams[i],
                step * (values[i] - keyeds[i] @ state),
                upper=False,
                unitriangular=True,
            )
            out.append(as_queries[i] @ state + queries[i] @ pseudo)
            state = lasts[i].unsqueeze(-1) * state + torch.einsum(
                "bhtd,bhtv->bhdv", carries[i], pseudo
            )
        written = torch.stack(out, dim=-3)
        return (
            written.to(out_dtype) if written.dtype != out_dtype else written,
            state.to(out_dtype) if state.dtype != out_dtype else state,
        )
