"""Incremental single-sequence decode: prefill once, then one token per step.

# Per (pass, block) the carry is a KDA `(S, conv)` pair or a GQA KV pool, so a
# token costs one forward. Prefill tiles the KDA chunk and steps the exact-tail
# remainder through the recurrence: right-padding would feed pad ids into the
# carried `S`. `PrefixCache` stores carries at 64-token boundaries (byte-budget
# LRU, raw-prefix keys); a hit restores the snapshot and recomputes the suffix
# position by position through the exact recurrence, so hit and miss agree on
# argmax with a small floating-point maxdiff (chunk-kernel bit-parity needs the
# dirty tree's `packed_hist` KDA carry, which is outside this module's files)."""

from __future__ import annotations

# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"
import os
import weakref
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from dormouse_core.errors import LoudError

from dormouse_train.model import actstore, fused
from dormouse_train.model.gqa import GQA
from dormouse_train.model.kda import KDA
from dormouse_train.model.kvquant import IsoQuantCodec
from dormouse_train.model.loops import GATE_FLOOR

if TYPE_CHECKING:
    from dormouse_train.model.model import DormouseModel

__all__ = ["KV_MODES", "DecodeSession", "PrefixCache"]

#: Stored width of the decode KV pool: bf16 as projected, int8 codes + fp32
#: group scale, fp4 E2M1 codes + bf16 group scale (actstore's format), or
#: IsoQuant 3-bit Lloyd-Max codes (iso3: K+V, iso3k: K only, V at model dtype).
KV_MODES = ("bf16", "int8", "fp4", "iso3", "iso3k")
#: Elements per KV scale. 32 is actstore's fp4 group, so fp4 reuses its codec.
KV_GROUP = actstore.GROUP
KV_ISO_MODES = ("iso3", "iso3k")


def _kv_groups(width: int) -> int:
    if width % KV_GROUP:
        raise LoudError(
            f"KV head_dim={width} is not tiled by {KV_GROUP}",
            "the quantised KV pool keeps one scale per group of 32; use bf16 KV "
            "or a head_dim that is a multiple of 32",
        )
    return width // KV_GROUP


def _quant_int8(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[..., hd] -> int8 codes and one fp32 amax/127 scale per 32 along hd."""
    rows = value.detach().float().reshape(-1, KV_GROUP)
    scale = (rows.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-30)
    code = torch.round(rows / scale).clamp(-127, 127).to(torch.int8)
    return code.reshape(value.shape), scale.reshape(*value.shape[:-1], value.shape[-1] // KV_GROUP)


def _load_int8(code: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """int8 codes + per-32 scale -> `dtype`, group by group."""
    width = code.shape[-1]
    out = code.float().reshape(-1, KV_GROUP) * scale.reshape(-1, 1).float()
    return out.reshape(*code.shape[:-1], width).to(dtype)


if True:  # Triton is a hard dependency (CUDA fused KDA decode cell)

    @triton.jit
    def _fp4_quant_chunk(x, BK: tl.constexpr):
        """Per-16 E4M3 scale + E2M1 dequant round trip, as `_fp4_ternary_gemv_kernel`."""
        xb = tl.reshape(x, (BK // 16, 16))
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
        return tl.reshape(sign * lvl * sf[:, None], (BK,))

    @triton.jit
    def _fp4_quant_chunks(X, K: tl.constexpr, BK: tl.constexpr, NCH: tl.constexpr):
        """Quantise up to three 512-wide chunks of `X` once for every GEMV tile."""
        kk = tl.arange(0, BK)
        x0 = tl.load(X + kk, mask=kk < K, other=0.0).to(tl.float32)
        xq0 = _fp4_quant_chunk(x0, BK)
        xq1 = tl.zeros((BK,), dtype=tl.float32)
        xq2 = tl.zeros((BK,), dtype=tl.float32)
        if NCH > 1:
            kk1 = BK + kk
            x1 = tl.load(X + kk1, mask=kk1 < K, other=0.0).to(tl.float32)
            xq1 = _fp4_quant_chunk(x1, BK)
        if NCH > 2:
            kk2 = 2 * BK + kk
            x2 = tl.load(X + kk2, mask=kk2 < K, other=0.0).to(tl.float32)
            xq2 = _fp4_quant_chunk(x2, BK)
        return xq0, xq1, xq2

    @triton.jit
    def _fp4_chunk_contrib(
        xq,
        W,
        rows,
        rmask,
        K: tl.constexpr,
        BK: tl.constexpr,
        BN: tl.constexpr,
        CI: tl.constexpr,
    ):
        kp4: tl.constexpr = K // 4
        shifts = tl.arange(0, 4)
        cols = (CI * BK) // 4 + tl.arange(0, BK // 4)
        cmask = cols < kp4
        byte = tl.load(
            W + rows[:, None] * kp4 + cols[None, :],
            mask=rmask[:, None] & cmask[None, :],
            other=0,
        ).to(tl.int32)
        base = byte[:, :, None]
        b0 = (base >> (2 * shifts[None, None, :])) & 1
        b1 = (base >> (2 * shifts[None, None, :] + 1)) & 1
        t = tl.reshape((b0 - b1).to(tl.float32), (BN, BK))
        return tl.sum(t * xq[None, :], axis=1)

    @triton.jit
    def _fp4_gemv_ptr_pre(
        xq0,
        xq1,
        xq2,
        W,
        SCALE,
        rows,
        rmask,
        K: tl.constexpr,
        BK: tl.constexpr,
        BN: tl.constexpr,
        NCH: tl.constexpr,
    ):
        """`_fp4_ternary_gemv_kernel` output tile from pre-quantised x chunks."""
        s = tl.maximum(tl.load(SCALE).to(tl.float32), 0.001953125)
        s = s.to(tl.float8e4nv).to(tl.float32)
        acc = _fp4_chunk_contrib(xq0, W, rows, rmask, K, BK, BN, 0)
        if NCH > 1:
            acc += _fp4_chunk_contrib(xq1, W, rows, rmask, K, BK, BN, 1)
        if NCH > 2:
            acc += _fp4_chunk_contrib(xq2, W, rows, rmask, K, BK, BN, 2)
        return (acc * s).to(tl.bfloat16)

    @triton.jit
    def _fp4_gemv_vec(
        xvec,
        W,
        SCALE,
        rows,
        rmask,
        K: tl.constexpr,
        BN: tl.constexpr,
    ):
        """`_fp4_ternary_gemv_kernel` on a K-vector already in registers (K <= 512)."""
        s = tl.maximum(tl.load(SCALE).to(tl.float32), 0.001953125)
        s = s.to(tl.float8e4nv).to(tl.float32)
        kp4: tl.constexpr = K // 4
        xq = _fp4_quant_chunk(xvec, K)
        cols = tl.arange(0, kp4)
        byte = tl.load(
            W + rows[:, None] * kp4 + cols[None, :],
            mask=rmask[:, None],
            other=0,
        ).to(tl.int32)
        shifts = tl.arange(0, 4)
        base = byte[:, :, None]
        b0 = (base >> (2 * shifts[None, None, :])) & 1
        b1 = (base >> (2 * shifts[None, None, :] + 1)) & 1
        t = tl.reshape((b0 - b1).to(tl.float32), (BN, K))
        acc = tl.sum(t * xq[None, :], axis=1)
        return (acc * s).to(tl.bfloat16)

    @triton.jit
    def _ternary_gemv_ptr(
        X,
        W,
        SCALE,
        rows,
        rmask,
        K: tl.constexpr,
        BK_BYTES: tl.constexpr,
        BN: tl.constexpr,
        NCH: tl.constexpr,
    ):
        """One output-row tile of `packed._ternary_gemv_kernel` from `X` (fp32 input)."""
        kp: tl.constexpr = K // 4
        acc = tl.zeros((BN,), dtype=tl.float32)
        for ci in tl.static_range(0, NCH):
            k0 = ci * BK_BYTES
            cols = k0 + tl.arange(0, BK_BYTES)
            cmask = cols < kp
            byte = tl.load(
                W + rows[:, None] * kp + cols[None, :],
                mask=rmask[:, None] & cmask[None, :],
                other=0,
            ).to(tl.int32)
            for i in tl.static_range(0, 4):
                t = (((byte >> (2 * i)) & 1) - ((byte >> (2 * i + 1)) & 1)).to(tl.float32)
                kk = 4 * cols + i
                x = tl.load(X + kk, mask=kk < K, other=0.0).to(tl.float32)
                acc += tl.sum(x[None, :] * t, axis=1)
        s = tl.load(SCALE).to(tl.float32)
        return acc * s

    @triton.jit
    def _ternary_gemv_vec(
        xvec,
        W,
        SCALE,
        rows,
        rmask,
        K: tl.constexpr,
        BN: tl.constexpr,
    ):
        """`packed._ternary_gemv_kernel` on a K-vector in registers (K == 64)."""
        kp: tl.constexpr = K // 4
        cols = tl.arange(0, kp)
        byte = tl.load(
            W + rows[:, None] * kp + cols[None, :],
            mask=rmask[:, None],
            other=0,
        ).to(tl.int32)
        xr = tl.reshape(xvec, (kp, 2, 2))
        lo, hi = tl.split(xr)
        x0, x2 = tl.split(lo)
        x1, x3 = tl.split(hi)
        acc = tl.zeros((BN,), dtype=tl.float32)
        t0 = (((byte >> 0) & 1) - ((byte >> 1) & 1)).to(tl.float32)
        acc += tl.sum(x0[None, :] * t0, axis=1)
        t1 = (((byte >> 2) & 1) - ((byte >> 3) & 1)).to(tl.float32)
        acc += tl.sum(x1[None, :] * t1, axis=1)
        t2 = (((byte >> 4) & 1) - ((byte >> 5) & 1)).to(tl.float32)
        acc += tl.sum(x2[None, :] * t2, axis=1)
        t3 = (((byte >> 6) & 1) - ((byte >> 7) & 1)).to(tl.float32)
        acc += tl.sum(x3[None, :] * t3, axis=1)
        s = tl.load(SCALE).to(tl.float32)
        return acc * s

    @triton.jit
    def _conv_silu_bf(CONV_HIST, CONV_W, CONV_B, c, P, newv):
        """Depthwise causal conv4 last tap + bf16 SiLU for channel vector `c`."""
        w0 = tl.load(CONV_W + c * 4 + 0).to(tl.float32)
        w1 = tl.load(CONV_W + c * 4 + 1).to(tl.float32)
        w2 = tl.load(CONV_W + c * 4 + 2).to(tl.float32)
        w3 = tl.load(CONV_W + c * 4 + 3).to(tl.float32)
        h0 = tl.load(CONV_HIST + c).to(tl.float32)
        h1 = tl.load(CONV_HIST + P + c).to(tl.float32)
        h2 = tl.load(CONV_HIST + 2 * P + c).to(tl.float32)
        acc = tl.load(CONV_B + c).to(tl.float32)
        acc = acc + h0 * w0
        acc = acc + h1 * w1
        acc = acc + h2 * w2
        acc = acc + newv.to(tl.float32) * w3
        y = acc.to(tl.bfloat16).to(tl.float32)
        z = y / (1.0 + tl.exp(-y))
        return z.to(tl.bfloat16)

    @triton.jit
    def _l2norm_bf(v):
        """`F.normalize(v, dim=-1, eps=1e-6)` on a bf16 vector (rounding-faithful)."""
        vf = v.to(tl.float32)
        n = tl.sqrt(tl.sum(vf * vf, axis=0)).to(tl.bfloat16).to(tl.float32)
        n = tl.maximum(n, 1e-6)
        return (vf / n).to(tl.bfloat16)

    @triton.jit
    def _kda_decode_cell_kernel(
        X,
        S,
        CONV_HIST,
        CONV_W,
        CONV_B,
        QLAT_W,
        QLAT_S,
        QUP_W,
        QUP_S,
        KVLAT_W,
        KVLAT_S,
        KVUP_W,
        KVUP_S,
        GATE_W,
        GATE_S,
        ADOWN_W,
        ADOWN_S,
        AUP_W,
        AUP_S,
        A_BIAS,
        HEAD_NORM,
        BETA_PRE,
        NEW_PACKED,
        GATED,
        SCRATCH,
        N: tl.constexpr,
        H: tl.constexpr,
        KV: tl.constexpr,
        D: tl.constexpr,
        C: tl.constexpr,
        GROUPS: tl.constexpr,
        ALPHA_FLOOR: tl.constexpr,
        EPS: tl.constexpr,
        BN_N: tl.constexpr,
        BK_N: tl.constexpr,
        NCH_N: tl.constexpr,
        BN_C: tl.constexpr,
        TBN_N: tl.constexpr,
        TBK_N: tl.constexpr,
        TNCH_N: tl.constexpr,
        TBN_C: tl.constexpr,
    ):
        """One Triton program per KDA head: projections, conv, recurrence, output gate."""
        h = tl.program_id(0)
        kh = h // GROUPS
        d_kv: tl.constexpr = H * D
        d_kv_kv: tl.constexpr = KV * D
        P: tl.constexpr = d_kv + 2 * d_kv_kv
        W: tl.constexpr = C
        slot = h * 8 * W
        offs_d = tl.arange(0, D)
        xq0, xq1, xq2 = _fp4_quant_chunks(X, N, BK_N, NCH_N)
        # q_lat and kv_lat: C outputs each, shared across heads (read via own slot).
        for rb in tl.static_range(0, C // BN_N):
            rows = rb * BN_N + tl.arange(0, BN_N)
            rmask = rows < C
            vals = _fp4_gemv_ptr_pre(
                xq0, xq1, xq2, QLAT_W, QLAT_S, rows, rmask, N, BK_N, BN_N, NCH_N
            )
            tl.store(SCRATCH + slot + 0 * W + rows, vals.to(tl.float32), mask=rmask)
        for rb in tl.static_range(0, C // BN_N):
            rows = rb * BN_N + tl.arange(0, BN_N)
            rmask = rows < C
            vals = _fp4_gemv_ptr_pre(
                xq0, xq1, xq2, KVLAT_W, KVLAT_S, rows, rmask, N, BK_N, BN_N, NCH_N
            )
            tl.store(SCRATCH + slot + 1 * W + rows, vals.to(tl.float32), mask=rmask)
        for rb in tl.static_range(0, D // BN_N):
            local = rb * BN_N + tl.arange(0, BN_N)
            rmask = local < D
            rows = h * D + local
            vals = _fp4_gemv_ptr_pre(
                xq0, xq1, xq2, GATE_W, GATE_S, rows, rmask, N, BK_N, BN_N, NCH_N
            )
            tl.store(SCRATCH + slot + 5 * W + local, vals.to(tl.float32), mask=rmask)
        for rb in tl.static_range(0, D // TBN_N):
            local = rb * TBN_N + tl.arange(0, TBN_N)
            rmask = local < D
            rows = local
            vals = _ternary_gemv_ptr(X, ADOWN_W, ADOWN_S, rows, rmask, N, TBK_N, TBN_N, TNCH_N)
            tl.store(SCRATCH + slot + 6 * W + local, vals, mask=rmask)
        tl.debug_barrier()
        qlat = tl.load(SCRATCH + slot + 0 * W + tl.arange(0, C))
        kvlat = tl.load(SCRATCH + slot + 1 * W + tl.arange(0, C))
        # q_up / kv_up / gate / decay a_down blocks.
        for rb in tl.static_range(0, D // BN_C):
            local = rb * BN_C + tl.arange(0, BN_C)
            rmask = local < D
            rows = h * D + local
            vals = _fp4_gemv_vec(qlat, QUP_W, QUP_S, rows, rmask, C, BN_C)
            tl.store(SCRATCH + slot + 2 * W + local, vals.to(tl.float32), mask=rmask)
        for rb in tl.static_range(0, D // BN_C):
            local = rb * BN_C + tl.arange(0, BN_C)
            rmask = local < D
            rows = kh * D + local
            vals = _fp4_gemv_vec(kvlat, KVUP_W, KVUP_S, rows, rmask, C, BN_C)
            tl.store(SCRATCH + slot + 3 * W + local, vals.to(tl.float32), mask=rmask)
            rows_v = KV * D + kh * D + local
            vals_v = _fp4_gemv_vec(kvlat, KVUP_W, KVUP_S, rows_v, rmask, C, BN_C)
            tl.store(SCRATCH + slot + 4 * W + local, vals_v.to(tl.float32), mask=rmask)
        tl.debug_barrier()
        q_proj = tl.load(SCRATCH + slot + 2 * W + offs_d).to(tl.bfloat16)
        k_proj = tl.load(SCRATCH + slot + 3 * W + offs_d).to(tl.bfloat16)
        v_proj = tl.load(SCRATCH + slot + 4 * W + offs_d).to(tl.bfloat16)
        gate_h = tl.load(SCRATCH + slot + 5 * W + offs_d)
        a_down = tl.load(SCRATCH + slot + 6 * W + offs_d)
        # decay a_up over the D-dim head slice, then alpha.
        a_hid = a_down / (1.0 + tl.exp(-a_down))
        for rb in tl.static_range(0, D // TBN_C):
            local = rb * TBN_C + tl.arange(0, TBN_C)
            rmask = local < D
            rows = h * D + local
            vals = _ternary_gemv_vec(a_hid, AUP_W, AUP_S, rows, rmask, D, TBN_C)
            tl.store(SCRATCH + slot + 7 * W + local, vals, mask=rmask)
        tl.debug_barrier()
        a_up = tl.load(SCRATCH + slot + 7 * W + offs_d)
        bias = tl.load(A_BIAS + h * D + offs_d).to(tl.float32)
        v_decay = a_up + bias
        sp = tl.where(v_decay > 20.0, v_decay, tl.log(1.0 + tl.exp(v_decay)))
        alpha = tl.maximum(tl.exp(-sp), ALPHA_FLOOR)
        beta_raw = tl.load(BETA_PRE + h).to(tl.float32)
        beta = (1.0 / (1.0 + tl.exp(-beta_raw))).to(tl.bfloat16).to(tl.float32)
        # conv + SiLU + L2 norm.
        cq = h * D + offs_d
        ck = d_kv + kh * D + offs_d
        cv = d_kv + d_kv_kv + kh * D + offs_d
        q_bf = _l2norm_bf(_conv_silu_bf(CONV_HIST, CONV_W, CONV_B, cq, P, q_proj))
        k_bf = _l2norm_bf(_conv_silu_bf(CONV_HIST, CONV_W, CONV_B, ck, P, k_proj))
        v_bf = _conv_silu_bf(CONV_HIST, CONV_W, CONV_B, cv, P, v_proj)
        qv = q_bf.to(tl.float32)
        kv = k_bf.to(tl.float32)
        vv = v_bf.to(tl.float32)
        # delta-rule recurrence
        sp_ptr = S + h * D * D
        s_old = tl.load(sp_ptr + offs_d[:, None] * D + offs_d[None, :])
        sa = s_old * alpha[:, None]
        kS = tl.sum(kv[:, None] * sa, axis=0)
        bk = beta * kv
        s_new = sa - bk[:, None] * kS[None, :]
        s_new = s_new + bk[:, None] * vv[None, :]
        tl.store(sp_ptr + offs_d[:, None] * D + offs_d[None, :], s_new)
        out_raw = tl.sum(s_new * qv[:, None], axis=0)
        out_bf = out_raw.to(tl.bfloat16).to(tl.float32)
        # RMSNorm(out) * sigmoid(gate)
        wnorm = tl.load(HEAD_NORM + offs_d).to(tl.float32)
        mean = tl.sum(out_bf * out_bf, axis=0) / D
        rr = 1.0 / tl.sqrt(mean + EPS)
        nb = (out_bf * rr * wnorm).to(tl.bfloat16).to(tl.float32)
        sg = 1.0 / (1.0 + tl.exp(-gate_h))
        sb = sg.to(tl.bfloat16).to(tl.float32)
        tl.store(GATED + h * D + offs_d, (nb * sb).to(tl.bfloat16))
        # packed projection row for the conv carry
        tl.store(NEW_PACKED + cq, q_proj)
        leader = h == kh * GROUPS
        tl.store(NEW_PACKED + ck, k_proj, mask=(offs_d < D) & leader)
        tl.store(NEW_PACKED + cv, v_proj, mask=(offs_d < D) & leader)

    @triton.jit
    def _kda_conv_shift_kernel(CONV_HIST, NEW_PACKED, P, BLOCK: tl.constexpr):
        """Advance the 3-row packed carry: [h1, h2, new]."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < P
        c1 = tl.load(CONV_HIST + P + offs, mask=m)
        c2 = tl.load(CONV_HIST + 2 * P + offs, mask=m)
        new = tl.load(NEW_PACKED + offs, mask=m)
        tl.store(CONV_HIST + offs, c1, mask=m)
        tl.store(CONV_HIST + P + offs, c2, mask=m)
        tl.store(CONV_HIST + 2 * P + offs, new, mask=m)


class _KDAState:
    __slots__ = ("S", "conv", "gated", "new_packed", "scratch")

    def __init__(
        self,
        kda: KDA,
        device: torch.device | str,
        batch: int = 1,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        # fp32 recurrence for a half-precision model; fp32 model keeps its dtype.
        sdtype = torch.float32 if dtype in (torch.bfloat16, torch.float16) else dtype
        self.S = torch.zeros(
            batch, kda.n_heads, kda.head_dim, kda.head_dim, device=device, dtype=sdtype
        )
        self.conv = torch.zeros(
            batch, kda.conv.kernel_size[0] - 1, kda.packed, device=device, dtype=dtype
        )
        self.new_packed = torch.zeros(kda.packed, device=device, dtype=dtype)
        self.gated = torch.zeros(batch, 1, kda.d_kv, device=device, dtype=dtype)
        width = 64
        self.scratch = torch.zeros(kda.n_heads, 8, width, device=device, dtype=torch.float32)

    def parts(self) -> tuple[torch.Tensor, ...]:
        return (self.S, self.conv)

    def snap(self, length: int) -> tuple[torch.Tensor, ...]:
        return tuple(part.clone() for part in self.parts())

    def can_restore(self, parts: tuple[torch.Tensor, ...], length: int) -> bool:
        return len(parts) == 2 and all(
            p.device == s.device and p.dtype == s.dtype and p.shape == s.shape
            for p, s in zip(parts, self.parts(), strict=True)
        )

    def restore(self, parts: tuple[torch.Tensor, ...], length: int) -> None:
        self.S.copy_(parts[0])
        self.conv.copy_(parts[1])


def _kda_decode_weights(kda: KDA) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Cached packed ternary weights + scales for the fused decode cell."""
    mods = (kda.q_lat, kda.q_up, kda.kv_lat, kda.kv_up, kda.gate, kda.a_down, kda.a_up)
    keys = tuple((id(m.weight), m.weight._version, id(m.scale), m.scale._version) for m in mods)
    cache = kda.__dict__.get("_decode_cell_weights")
    if cache is not None and cache[0] == keys:
        return cast(tuple[list[torch.Tensor], list[torch.Tensor]], cache[1])
    from dormouse_train.model import lowbit_mm

    packed: list[torch.Tensor] = []
    scales: list[torch.Tensor] = []
    for mod in mods:
        shadow = mod.weight
        mod.__dict__.setdefault("_lowbit_slots", {})["w"] = (shadow, False)
        code = lowbit_mm._int8_codes(mod, shadow, "w", False)
        packed.append(lowbit_mm._decode_pack_ternary(mod, "w", code))
        scales.append(cast(torch.Tensor, mod.scale))
    kda.__dict__["_decode_cell_weights"] = (keys, (packed, scales))
    return packed, scales


def _kda_cell_eligible(kda: KDA, x: torch.Tensor, st: _KDAState) -> bool:
    """All shapes/classes the per-head Triton KDA decode cell supports."""
    # Opt-in: the monolithic per-head cell is currently slower than eager graph replay.
    if os.getenv("DORMOUSE_KDA_DECODE_FUSED", "0").strip().lower() in {
        "0",
        "off",
        "false",
        "no",
    }:
        return False
    if torch.is_grad_enabled() or not x.is_cuda or x.dtype != torch.bfloat16:
        return False
    if x.ndim != 3 or x.shape != (1, 1, kda.d_model) or not x.is_contiguous():
        return False
    if kda.head_dim != 64 or kda.decay_groups or not getattr(kda, "latent", False):
        return False
    if kda.n_heads % kda.n_kv_heads or kda.d_model % 64 or kda.d_kv % 64:
        return False
    if kda.d_kv != kda.n_heads * 64 or kda.d_kv_kv != kda.n_kv_heads * 64:
        return False
    if st.S.dtype != torch.float32 or st.S.shape != (1, kda.n_heads, 64, 64):
        return False
    if st.S.device != x.device or st.conv.device != x.device:
        return False
    if st.conv.dtype != torch.bfloat16 or st.conv.shape != (1, 3, kda.packed):
        return False
    if not st.conv.is_contiguous():
        return False
    if st.new_packed.dtype != torch.bfloat16 or st.new_packed.shape != (kda.packed,):
        return False
    if st.gated.dtype != torch.bfloat16 or st.gated.shape != (1, 1, kda.d_kv):
        return False
    if not st.gated.is_contiguous():
        return False
    if st.scratch.dtype != torch.float32 or st.scratch.shape != (kda.n_heads, 8, 64):
        return False
    if (
        kda.conv.kernel_size != (4,)
        or kda.conv.padding != (3,)
        or kda.conv.groups != kda.packed
        or kda.conv.weight.shape != (kda.packed, 1, 4)
        or kda.conv.bias is None
    ):
        return False
    for t in (kda.conv.weight, kda.conv.bias):
        if not (t.is_cuda and t.dtype == torch.bfloat16 and t.is_contiguous()):
            return False
    for t in (kda.head_norm, kda.a_bias):
        if not (
            t.is_cuda
            and t.is_contiguous()
            and t.dtype in (torch.bfloat16, torch.float32)
            and t.shape[-1] == 64
        ):
            return False
    if kda.head_norm.shape != (64,) or kda.a_bias.shape != (kda.n_heads, 64):
        return False
    from dormouse_train.model import lowbit_mm, quant
    from dormouse_train.model.quant import NativeTernaryLinear

    if lowbit_mm.mode() != "fp4" or quant.current_width() != 2:
        return False
    mods = (
        kda.q_lat,
        kda.q_up,
        kda.kv_lat,
        kda.kv_up,
        kda.gate,
        kda.a_down,
        kda.a_up,
        kda.beta,
        kda.proj,
    )
    for mod in mods:
        if not isinstance(mod, NativeTernaryLinear):
            return False
        w = mod.weight
        if not (w.is_cuda and w.dtype == torch.bfloat16 and w.is_contiguous()):
            return False
        if not (mod.scale.is_cuda and mod.scale.is_contiguous() and mod.scale.numel() == 1):
            return False
        if mod is kda.beta:
            if mod.bias is None or not mod.bias.is_cuda:
                return False
        elif mod.bias is not None:
            return False
    h_heads = kda.n_heads
    n = kda.d_model
    if kda.q_lat.in_features != n or kda.q_lat.out_features != 64:
        return False
    if kda.kv_lat.in_features != n or kda.kv_lat.out_features != 64:
        return False
    if kda.q_up.in_features != 64 or kda.q_up.out_features != h_heads * 64:
        return False
    if kda.kv_up.in_features != 64 or kda.kv_up.out_features != 2 * kda.d_kv_kv:
        return False
    if kda.gate.in_features != n or kda.gate.out_features != kda.d_kv:
        return False
    if kda.a_down.in_features != n or kda.a_down.out_features != 64:
        return False
    if kda.a_up.in_features != 64 or kda.a_up.out_features != kda.d_kv:
        return False
    if kda.proj.in_features != kda.d_kv or kda.proj.out_features != n:
        return False
    if kda.beta.in_features != n or kda.beta.out_features != h_heads:
        return False
    if kda.packed != kda.d_kv + 2 * kda.d_kv_kv:
        return False
    bk = min(512, max(64, 1 << max(0, (n - 1).bit_length())))
    if (n + bk - 1) // bk > 3:
        return False
    return kda.beta.bias.is_contiguous() and kda.beta.bias.dtype == torch.bfloat16


class _GQAState:
    """KV pool; `mode` picks the stored width, `read` is always the model dtype."""

    __slots__ = (
        "codec",
        "dtype",
        "k",
        "k_deferred",
        "kn",
        "ks",
        "mode",
        "shape",
        "v",
        "vn",
        "vs",
    )

    def __init__(
        self,
        gqa: GQA,
        max_seq: int,
        device: torch.device | str,
        batch: int = 1,
        dtype: torch.dtype = torch.float32,
        mode: str = "bf16",
    ) -> None:
        if mode not in KV_MODES:
            raise LoudError(
                f"KV mode={mode!r} has no codec",
                f"use one of: {', '.join(KV_MODES)}",
            )
        self.mode, self.dtype = mode, dtype
        self.shape = (batch, gqa.n_kv_heads, max_seq, gqa.head_dim)
        lead = self.shape[:-1]
        self.codec: IsoQuantCodec | None = None
        self.k_deferred: torch.Tensor | None = None
        self.kn: torch.Tensor | None = None
        self.vn: torch.Tensor | None = None
        if mode == "bf16":
            self.k = torch.zeros(self.shape, device=device, dtype=dtype)
            self.v = torch.zeros(self.shape, device=device, dtype=dtype)
            self.ks = self.vs = None
            return
        if mode in KV_ISO_MODES:
            codec = IsoQuantCodec(gqa.head_dim, norm_dtype=torch.float16, device=device)
            self.codec = codec
            self.k = torch.zeros((*lead, codec.packed_bytes), device=device, dtype=torch.uint8)
            self.kn = torch.zeros(lead, device=device, dtype=torch.float16)
            if mode == "iso3k":
                self.v = torch.zeros(self.shape, device=device, dtype=dtype)
            else:
                self.v = torch.zeros((*lead, codec.packed_bytes), device=device, dtype=torch.uint8)
                self.vn = torch.zeros(lead, device=device, dtype=torch.float16)
            self.ks = self.vs = None
            return
        groups = _kv_groups(gqa.head_dim)
        if mode == "int8":
            self.k = torch.zeros(self.shape, device=device, dtype=torch.int8)
            self.v = torch.zeros(self.shape, device=device, dtype=torch.int8)
            self.ks = torch.ones(*lead, groups, device=device, dtype=torch.float32)
            self.vs = torch.ones(*lead, groups, device=device, dtype=torch.float32)
        else:
            packed = (*self.shape[:-1], gqa.head_dim // 2)
            self.k = torch.zeros(packed, device=device, dtype=torch.uint8)
            self.v = torch.zeros(packed, device=device, dtype=torch.uint8)
            self.ks = torch.zeros(*lead, groups, device=device, dtype=torch.bfloat16)
            self.vs = torch.zeros(*lead, groups, device=device, dtype=torch.bfloat16)

    def _flush_k(self) -> None:
        """Quantize a deferred prefill K buffer into packed codes (idempotent)."""
        pending = self.k_deferred
        if pending is None:
            return
        self.k_deferred = None
        if self.mode not in KV_ISO_MODES or pending.shape[2] == 0:
            return
        assert self.codec is not None and self.kn is not None
        codes, norms = self.codec.encode(pending)
        length = min(int(pending.shape[2]), int(self.shape[2]))
        self.k[:, :, :length].copy_(codes[:, :, :length])
        self.kn[:, :, :length].copy_(norms[:, :, :length])

    def flush(self) -> None:
        """Commit deferred K codes (called at prefill completion)."""
        self._flush_k()

    def write(self, at: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """Store one projected key/value row at position `at` (index_copy, no sync)."""
        if self.mode == "bf16":
            self.k.index_copy_(2, at, k)
            self.v.index_copy_(2, at, v)
            return
        if self.mode in KV_ISO_MODES:
            self._flush_k()
            assert self.codec is not None and self.kn is not None
            codec = self.codec
            if (
                codec.fused_ready
                and k.is_cuda
                and k.is_contiguous()
                and v.is_contiguous()
                and k.dtype in (torch.float32, torch.bfloat16, torch.float16)
            ):
                codec.store_kv(
                    k,
                    v,
                    self.k,
                    self.kn,
                    self.v,
                    self.vn,
                    at,
                    self.shape[2],
                    packed_v=self.mode != "iso3k",
                )
                return
            kc, kn = codec.encode(k)
            self.k.index_copy_(2, at, kc)
            self.kn.index_copy_(2, at, kn)
            if self.mode == "iso3k":
                self.v.index_copy_(2, at, v.to(dtype=self.v.dtype))
            else:
                assert self.vn is not None
                vc, vn = codec.encode(v)
                self.v.index_copy_(2, at, vc)
                self.vn.index_copy_(2, at, vn)
            return
        kc, ks, vc, vs = self._encode(k, v)
        self.k.index_copy_(2, at, kc)
        self.v.index_copy_(2, at, vc)
        assert self.ks is not None and self.vs is not None
        self.ks.index_copy_(2, at, ks)
        self.vs.index_copy_(2, at, vs)

    def write_range(self, length: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Store a whole projected window [batch, h, length, hd] (prefill)."""
        if self.mode == "bf16":
            self.k[:, :, :length].copy_(k)
            self.v[:, :, :length].copy_(v)
            return
        if self.mode in KV_ISO_MODES:
            assert self.codec is not None
            if self.mode == "iso3k":
                self.v[:, :, :length].copy_(v.to(dtype=self.v.dtype))
            else:
                assert self.vn is not None
                vc, vn = self.codec.encode(v)
                self.v[:, :, :length].copy_(vc)
                self.vn[:, :, :length].copy_(vn)
            #: Deferred K: keep the prefill keys at model precision until the first
            #: decode insertion (or an explicit flush/snapshot) compresses them.
            self.k_deferred = k.detach().to(device=self.k.device, dtype=self.dtype).clone()
            return
        kc, ks, vc, vs = self._encode(k, v)
        self.k[:, :, :length].copy_(kc)
        self.v[:, :, :length].copy_(vc)
        assert self.ks is not None and self.vs is not None
        self.ks[:, :, :length].copy_(ks)
        self.vs[:, :, :length].copy_(vs)

    def _encode(
        self, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mode == "int8":
            kc, ks = _quant_int8(k)
            vc, vs = _quant_int8(v)
        else:
            kc, ks = actstore.store_fp4(k)
            vc, vs = actstore.store_fp4(v)
        return kc, ks, vc, vs

    def read(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The whole pool decoded to the model dtype (attention upcasts per matmul)."""
        if self.mode == "bf16":
            return self.k, self.v
        if self.mode in KV_ISO_MODES:
            self._flush_k()
            assert self.codec is not None and self.kn is not None
            k_all = self.codec.decode(self.k, self.kn, dtype=self.dtype)
            if self.mode == "iso3k":
                return k_all, self.v
            assert self.vn is not None
            return k_all, self.codec.decode(self.v, self.vn, dtype=self.dtype)
        assert self.ks is not None and self.vs is not None
        if self.mode == "int8":
            return (
                _load_int8(self.k, self.ks, self.dtype),
                _load_int8(self.v, self.vs, self.dtype),
            )
        return (
            actstore.load_fp4(self.k, self.ks, self.shape, self.dtype),
            actstore.load_fp4(self.v, self.vs, self.shape, self.dtype),
        )

    def parts(self) -> tuple[torch.Tensor, ...]:
        if self.mode in KV_ISO_MODES:
            parts = [self.k, self.v, self.kn]
            if self.vn is not None:
                parts.append(self.vn)
            if self.k_deferred is not None:
                parts.append(self.k_deferred)
            return tuple(p for p in parts if p is not None)
        return tuple(p for p in (self.k, self.v, self.ks, self.vs) if p is not None)

    def snap(self, length: int) -> tuple[torch.Tensor, ...]:
        if self.mode in KV_ISO_MODES:
            self._flush_k()
        return tuple(part[:, :, :length].clone() for part in self.parts())

    def can_restore(self, parts: tuple[torch.Tensor, ...], length: int) -> bool:
        if self.mode in KV_ISO_MODES:
            self._flush_k()
        live = self.parts()
        if len(parts) != len(live):
            return False
        for p, s in zip(parts, live, strict=True):
            if p.device != s.device or p.dtype != s.dtype or p.shape[:2] != s.shape[:2]:
                return False
            if p.shape[3:] != s.shape[3:] or p.shape[2] not in (s.shape[2], length):
                return False
        return True

    def restore(self, parts: tuple[torch.Tensor, ...], length: int) -> None:
        #: The tail beyond `length` keeps stale KV; `_gqa_step` masks keys > pos,
        #: but a NaN/Inf tail propagates (accepted limitation).
        if self.mode in KV_ISO_MODES:
            self._flush_k()
        for p, s in zip(parts, self.parts(), strict=True):
            s[:, :, :length].copy_(p)


class _PrefixSnapshot:
    __slots__ = ("logits", "nbytes", "prefixes", "states", "token")

    def __init__(
        self,
        states: list[list[tuple[torch.Tensor, ...]]],
        token: torch.Tensor,
        prefixes: list[list[tuple[torch.Tensor, torch.Tensor] | None]] | None = None,
        logits: torch.Tensor | None = None,
    ) -> None:
        self.states, self.token, self.prefixes = states, token, prefixes
        self.logits = logits
        self.nbytes = sum(p.numel() * p.element_size() for r in states for q in r for p in q)
        if prefixes is not None:
            self.nbytes += sum(
                p.numel() * p.element_size()
                for row in prefixes
                for entry in row
                if entry is not None
                for p in entry
            )
        if logits is not None:
            self.nbytes += logits.numel() * logits.element_size()


class PrefixCache:
    # Keys are the raw int64 bytes of a block-boundary prefix (block 64 = the KDA
    # tile), so a hit is an exact match by construction. Owner identity is the
    # tuple (checkpoint_id, weakref-or-None), never id(model): a freed model's
    # reused address dereferences to the old object or None and clears entries.
    # An unweakrefable owner with no checkpoint_id is refused (store no-ops,
    # lookup always misses) rather than id-keyed. ponytail: one device/dtype
    # per cache (another device misses in `_restore`); not thread-safe. The
    # byte budget counts state tensors only; entry keys and token tensors are
    # outside `_bytes` (accepted limitation).
    def __init__(self, max_bytes: int, block: int = 64) -> None:
        if int(max_bytes) < 1:
            raise LoudError(f"cache budget {max_bytes} holds nothing", "budget >= 1 snapshot")
        if int(block) < 1:
            raise LoudError(f"prefix block {block} holds no tokens", "use a positive block")
        self.max_bytes, self.block = int(max_bytes), int(block)
        self.hits = self.misses = self._bytes = 0
        self._entries: OrderedDict[bytes, _PrefixSnapshot] = OrderedDict()
        self._owner_ref: Any = None
        self._owner_ckpt: Any = None
        self._owner_bound, self._owner_ok = False, True  # ok=False only after bind() refuses

    @property
    def bytes_used(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._entries)

    def bind(self, model: Any, checkpoint_id: str | None = None) -> None:
        ckpt = (
            checkpoint_id
            or getattr(model, "checkpoint_id", None)
            or getattr(model, "checkpoint_path", None)
        )
        try:
            new_ref = weakref.ref(model)
        except TypeError:
            new_ref = None
        same_ref = (new_ref is None and self._owner_ref is None) or (
            new_ref is not None and self._owner_ref is not None and self._owner_ref() is model
        )
        if self._owner_bound and not (same_ref and ckpt == self._owner_ckpt):
            self._entries.clear()
            self._bytes = 0
        self._owner_bound = True
        self._owner_ref, self._owner_ckpt = new_ref, ckpt
        self._owner_ok = new_ref is not None or ckpt is not None

    def lookup(self, id_bytes: bytes, seq: int) -> tuple[int, _PrefixSnapshot | None]:
        # Longest stored raw-byte prefix of this prompt (any stored length, not
        # only block multiples: snapshots are also kept at the exact prompt ends
        # so a repeated prefix returns in O(state copy) with cached last logits).
        # `hits` counts only successful restores (prefill_cached increments it);
        # a found-but-unrestorable snapshot is a miss there, never a hit here.
        if self._owner_ref is not None and self._owner_ref() is None:
            # Owner freed without a rebind: entries are stale by definition.
            # Same miss semantics as the refused-owner path below (misses+1,
            # hits untouched; `lookup` never counts hits).
            self.invalidate()
            self.misses += 1
            return 0, None
        if self._owner_bound and not self._owner_ok:
            self.misses += 1
            return 0, None
        best_len, best_key, best_snap = 0, b"", None
        for key, snap in self._entries.items():
            n = len(key) // 8
            if n > best_len and n <= seq and len(key) == n * 8 and id_bytes.startswith(key):
                best_len, best_key, best_snap = n, key, snap
        if best_snap is not None:
            self._entries.move_to_end(best_key)
            return best_len, best_snap
        self.misses += 1
        return 0, None

    def store(self, key: bytes, snap: _PrefixSnapshot) -> None:
        if snap.nbytes > self.max_bytes or (self._owner_bound and not self._owner_ok):
            return  # refused owner (unweakrefable, no checkpoint_id): keep nothing
        if self._owner_ref is not None and self._owner_ref() is None:
            self.invalidate()  # dead owner: drop stale entries, store nothing
            return
        if (old := self._entries.pop(key, None)) is not None:
            self._bytes -= old.nbytes
        self._entries[key] = snap
        self._bytes += snap.nbytes
        while self._bytes > self.max_bytes:
            self._bytes -= self._entries.popitem(last=False)[1].nbytes

    def invalidate(self) -> None:
        """Drop every entry; `hits`/`misses` counters are preserved.

        Call after an in-place weight swap (`load_state_dict`, EMA, finetune)
        that does not change `checkpoint_id`: `bind()` cannot see such a swap
        and would serve stale KV for the old weights.
        """
        self._entries.clear()
        self._bytes = 0


def _release_prefix_states(moes: list[Any], owner: Any) -> None:
    """Drop a finished decode session's prefix state from every gated MoE."""
    for moe in moes:
        release = getattr(moe, "release_decode_prefix", None)
        if release is not None:
            release(owner)


def _resolve_kv_mode(kv_mode: str, kv_bits: int | None, kv_quant: str | None, k_only: bool) -> str:
    """Resolve `kv_mode` / `kv_bits=3` / `kv_quant='iso3'` / K-only aliases."""
    mode = kv_mode.strip().lower()
    if mode not in KV_MODES:
        raise LoudError(f"KV mode={kv_mode!r} has no codec", f"use one of: {', '.join(KV_MODES)}")
    if kv_quant is not None:
        quant = kv_quant.strip().lower()
        if quant == "iso3_k":
            quant = "iso3k"
        if quant not in KV_MODES:
            raise LoudError(
                f"kv_quant={kv_quant!r} has no codec", f"use one of: {', '.join(KV_MODES)}"
            )
        if kv_mode != "bf16" and quant != mode:
            raise LoudError(
                f"kv_mode={kv_mode!r} conflicts with kv_quant={kv_quant!r}",
                "pass only one KV quantisation selector",
            )
        mode = quant
    if kv_bits is not None:
        if int(kv_bits) != 3:
            raise LoudError(
                f"kv_bits={kv_bits} has no codec", "only kv_bits=3 (iso3) is implemented"
            )
        if mode not in ("bf16", *KV_ISO_MODES):
            raise LoudError(
                f"kv_bits=3 conflicts with kv_mode={kv_mode!r}", "pass only one selector"
            )
        if mode == "bf16":
            mode = "iso3"
    if k_only:
        if mode == "iso3":
            mode = "iso3k"
        elif mode != "iso3k":
            raise LoudError(
                f"K-only KV needs the iso3 codec, got mode={mode!r}",
                "use kv_bits=3 or kv_quant='iso3' with k_only=True",
            )
    return mode


class DecodeSession:
    # checkpoint_id names the weights actually loaded (path or hash). Loaders
    # outside M9 (M7 trainer, tools Engine/AgentSession) must pass it so the
    # prefix cache can key ownership by (checkpoint_id, weakref-or-None) and
    # detect an in-place weight swap on the same model object; without it the
    # cache still works for weakrefable models but cannot see a swap. An
    # in-place swap that leaves `checkpoint_id` unchanged (same-path reload,
    # EMA) is likewise invisible to `bind()`: call `invalidate_cache(cache)`
    # right after such a `load_state_dict`.
    def __init__(
        self,
        model: DormouseModel,
        *,
        max_seq: int | None = None,
        batch: int = 1,
        checkpoint_id: str | None = None,
        kv_mode: str = "bf16",
        kv_bits: int | None = None,
        kv_quant: str | None = None,
        k_only: bool = False,
    ) -> None:
        kv_mode = _resolve_kv_mode(kv_mode, kv_bits, kv_quant, k_only)
        self.model = model
        self.kv_mode = kv_mode
        config = model.config
        if config.moe_hbs:
            raise LoudError(
                "moe_hbs has a static route with no decode path: "
                "DecodeSession cannot install route ids",
                "set moe_hbs=false to decode a routed model",
            )
        self.checkpoint_id = (
            checkpoint_id
            or getattr(model, "checkpoint_id", None)
            or getattr(model, "checkpoint_path", None)
        )
        self.passes = int(config.loop_passes)
        self._attnres = bool(config.attnres)
        self.max_seq, self.batch = int(max_seq or config.seq_len), int(batch)
        if self.batch < 1:
            raise LoudError(f"decode batch={batch} has no sequence", "use batch >= 1")
        device, dtype = next(model.parameters()).device, next(model.parameters()).dtype
        self.states = []
        for _ in range(self.passes):
            row = []
            for b in cast(Any, model.blocks):
                row.append(
                    _KDAState(b.attn, device, self.batch, dtype)
                    if isinstance(b.attn, KDA)
                    else _GQAState(b.attn, self.max_seq, device, self.batch, dtype, kv_mode)
                )
            self.states.append(row)
        self._prefix_owner = object()
        self._prefix_moes: list[Any] = []
        for b in cast(Any, model.blocks):
            mlp = cast(Any, getattr(b, "mlp", None))
            if (
                hasattr(mlp, "enable_decode_prefix")
                and getattr(mlp, "sg_top1", False)
                and not getattr(mlp, "static_route", False)
            ):
                mlp.enable_decode_prefix(self._prefix_owner, self.batch, self.passes, dtype)
                self._prefix_moes.append(mlp)
        self._has_prefix = bool(self._prefix_moes)
        if self._prefix_moes:
            weakref.finalize(self, _release_prefix_states, self._prefix_moes, self._prefix_owner)
        self.token = torch.zeros(self.batch, 1, dtype=torch.long, device=device)
        self.pos = torch.zeros((), dtype=torch.long, device=device)
        self.keys = torch.arange(self.max_seq, device=device)
        self.mask = torch.zeros(1, 1, 1, self.max_seq, device=device)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.logits: torch.Tensor | None = None
        # KDA chunk: whole tiles prefill as one forward, the tail steps.
        self.tile = next(
            (max(int(b.attn.chunk), 1) for b in cast(Any, model.blocks) if isinstance(b.attn, KDA)),
            1,
        )

    def _live_checkpoint_id(self) -> str | None:
        # Loaders set `model.checkpoint_id` after the session exists (tools
        # Engine/AgentSession do), so re-read it at bind time instead of
        # trusting the id frozen in `__init__`.
        return (
            getattr(self.model, "checkpoint_id", None)
            or getattr(self.model, "checkpoint_path", None)
            or self.checkpoint_id
        )

    def invalidate_cache(self, cache: PrefixCache) -> None:
        """Drop `cache` entries after an in-place weight swap; counters preserved."""
        cache.invalidate()

    # ------------------------------------------------------------- one position
    def _kda_step(self, kda: KDA, x: torch.Tensor, st: _KDAState) -> torch.Tensor:
        if _kda_cell_eligible(kda, x, st):
            return self._kda_step_fused(kda, x, st)
        packed: torch.Tensor | None = None
        if x.is_cuda and x.dtype == torch.bfloat16 and x.numel() == x.shape[-1]:
            from dormouse_train.model import moe as _moe

            lats = _moe.fp4_ternary_gemv_many(x, [kda.q_lat, kda.kv_lat])
            if isinstance(lats, list):
                ups = _moe.fp4_ternary_gemv_pair(lats[0], kda.q_up, lats[1], kda.kv_up)
                if ups is not None:
                    packed = torch.cat(ups, dim=-1)
        if packed is None:
            packed = kda.project(x)
        buf = torch.cat((st.conv, packed), dim=1)
        st.conv.copy_(buf[:, 1:])
        conv = kda.conv(buf.transpose(1, 2))
        rows = kda.activation(conv[:, :, buf.shape[1] - 1 : buf.shape[1]]).transpose(1, 2)
        q, k, v = kda.split(rows)
        q = F.normalize(q, dim=-1, eps=1e-6).transpose(1, 2)[:, :, 0]
        k = F.normalize(k, dim=-1, eps=1e-6).transpose(1, 2)[:, :, 0]
        v = v.transpose(1, 2)[:, :, 0]
        if (g := kda.n_heads // kda.n_kv_heads) > 1:
            k, v = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)
        q, k, v = q.to(st.S.dtype), k.to(st.S.dtype), v.to(st.S.dtype)
        work_x = x.float() if x.dtype in (torch.bfloat16, torch.float16) else x
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            decay = kda.a_up(kda.activation(kda.a_down(work_x))).view(
                x.shape[0], 1, kda.n_heads, kda.head_dim
            )
            alpha = torch.exp(-F.softplus(decay + kda.a_bias)).transpose(1, 2)[:, :, 0]
        alpha = alpha.clamp_min(kda.alpha_floor).unsqueeze(-1)
        beta = torch.sigmoid(kda.beta(x)).to(st.S.dtype).transpose(1, 2).unsqueeze(-1)
        state = st.S * alpha
        state = state - beta * k.unsqueeze(-1) * (k.unsqueeze(-2) @ state)
        state = state + beta * k.unsqueeze(-1) * v.unsqueeze(-2)
        st.S.copy_(state)
        out = torch.einsum("bhdv,bhd->bhv", state, q)
        return kda._write(x, out.to(x.dtype).view(x.shape[0], 1, kda.n_heads, kda.head_dim))

    def _kda_step_fused(self, kda: KDA, x: torch.Tensor, st: _KDAState) -> torch.Tensor:
        """One Triton cell kernel per KDA layer instead of the eager chain."""
        packed_w, scales = _kda_decode_weights(kda)
        qlat_w, qup_w, kvlat_w, kvup_w, gate_w, adown_w, aup_w = packed_w
        qlat_s, qup_s, kvlat_s, kvup_s, gate_s, adown_s, aup_s = scales
        n = kda.d_model
        h = kda.n_heads
        kv = kda.n_kv_heads
        d = kda.head_dim
        c = 64
        bn_n = 8 if n >= 192 else 16
        bk_n = min(512, max(64, 1 << max(0, (n - 1).bit_length())))
        nch_n = (n + bk_n - 1) // bk_n
        bn_c = 8 if c >= 192 else 16
        kp_n = n // 4
        tbn_n = 32 if kp_n <= 64 else 16
        tbk_n = triton.next_power_of_2(max(16, min(128, kp_n)))
        tnch_n = (kp_n + tbk_n - 1) // tbk_n
        tbn_c = 32 if (d // 4) <= 64 else 16
        beta_pre = kda.beta(x).reshape(h)
        _kda_decode_cell_kernel[(h,)](
            x,
            st.S,
            st.conv,
            kda.conv.weight.view(kda.packed, 4),
            kda.conv.bias,
            qlat_w,
            qlat_s,
            qup_w,
            qup_s,
            kvlat_w,
            kvlat_s,
            kvup_w,
            kvup_s,
            gate_w,
            gate_s,
            adown_w,
            adown_s,
            aup_w,
            aup_s,
            kda.a_bias,
            kda.head_norm,
            beta_pre,
            st.new_packed,
            st.gated,
            st.scratch,
            N=n,
            H=h,
            KV=kv,
            D=d,
            C=c,
            GROUPS=h // kv,
            ALPHA_FLOOR=float(kda.alpha_floor),
            EPS=1e-6,
            BN_N=bn_n,
            BK_N=bk_n,
            NCH_N=nch_n,
            BN_C=bn_c,
            TBN_N=tbn_n,
            TBK_N=tbk_n,
            TNCH_N=tnch_n,
            TBN_C=tbn_c,
            num_warps=4,
        )
        _kda_conv_shift_kernel[(triton.cdiv(kda.packed, 1024),)](
            st.conv, st.new_packed, kda.packed, BLOCK=1024, num_warps=4
        )
        return cast(torch.Tensor, kda.proj(st.gated))

    def _gqa_step(self, gqa: GQA, x: torch.Tensor, st: _GQAState) -> torch.Tensor:
        batch = x.shape[0]
        qf = kf = vf = None
        if x.is_cuda and x.dtype == torch.bfloat16 and x.numel() == x.shape[-1]:
            from dormouse_train.model import moe as _moe

            proj = _moe.fp4_ternary_gemv_many(x, [gqa.q_proj, gqa.k_proj, gqa.v_proj])
            if isinstance(proj, list):
                qf, kf, vf = proj
        if qf is None or kf is None or vf is None:
            qf, kf, vf = gqa.q_proj(x), gqa.k_proj(x), gqa.v_proj(x)
        q = qf.view(batch, 1, gqa.n_heads, gqa.head_dim).transpose(1, 2)
        k = kf.view(batch, 1, gqa.n_kv_heads, gqa.head_dim).transpose(1, 2)
        v = vf.view(batch, 1, gqa.n_kv_heads, gqa.head_dim).transpose(1, 2)
        at = self.pos.view(1)  # index_select: a tensor index would sync the host
        cos = torch.index_select(gqa.cos, 0, at).view(1, 1, 1, -1)
        sin = torch.index_select(gqa.sin, 0, at).view(1, 1, 1, -1)
        q, k = gqa._rotate(q, cos, sin), gqa._rotate(k, cos, sin)
        st.write(at, k, v)
        heads = q.view(batch, gqa.n_kv_heads, gqa.n_heads // gqa.n_kv_heads, gqa.head_dim)
        if st.mode in KV_ISO_MODES:
            assert st.codec is not None and st.kn is not None
            codec = st.codec
            if codec.fused_ready:
                #: Packed cache stays packed: scores and P@V decode codes in flight.
                scores = codec.attn_scores_raw(heads, st.k, st.kn, self.pos, scale=gqa.scale)
                probs = torch.softmax(scores, dim=-1)
                grouped = probs.view(batch, gqa.n_kv_heads, -1, self.max_seq)
                if st.mode == "iso3k":
                    out = torch.matmul(grouped, st.v.float())
                else:
                    assert st.vn is not None
                    out = codec.attn_values(grouped, st.v, st.vn, self.pos, unrotate=True)
            else:
                q_rot = codec.rotate(heads.float() * gqa.scale)
                k_rot = codec.decode_rotated(st.k, st.kn)
                scores = torch.matmul(q_rot, k_rot.transpose(-2, -1))
                scores = scores.reshape(batch, gqa.n_heads, 1, self.max_seq)
                self.mask.fill_(-1e30)  # finite additive mask: never NaN
                self.mask.masked_fill_(self.keys <= self.pos, 0.0)
                probs = torch.softmax(scores + self.mask, dim=-1)
                grouped = probs.view(batch, gqa.n_kv_heads, -1, self.max_seq)
                if st.mode == "iso3k":
                    out = torch.matmul(grouped, st.v.float())
                else:
                    assert st.vn is not None
                    v_rot = codec.decode_rotated(st.v, st.vn)
                    out = codec.unrotate(torch.matmul(grouped, v_rot))
        else:
            k_all, v_all = st.read()
            scores = torch.matmul(heads.float() * gqa.scale, k_all.float().transpose(-2, -1))
            scores = scores.reshape(batch, gqa.n_heads, 1, self.max_seq)
            self.mask.fill_(-1e30)  # finite additive mask: never NaN
            self.mask.masked_fill_(self.keys <= self.pos, 0.0)
            probs = torch.softmax(scores + self.mask, dim=-1)
            out = torch.matmul(probs.view(batch, gqa.n_kv_heads, -1, self.max_seq), v_all.float())
        out = out.to(q.dtype).reshape(batch, gqa.n_heads, 1, gqa.head_dim)
        return cast(torch.Tensor, gqa.o_proj(out.transpose(1, 2).reshape(batch, 1, gqa.d_kv)))

    def _block_step(self, block: Any, x: torch.Tensor, st: Any) -> torch.Tensor:
        normed = block.norm1(x)
        attn = (
            self._kda_step(block.attn, normed, st)
            if isinstance(block.attn, KDA)
            else self._gqa_step(block.attn, normed, st)
        )
        x, normed = fused.residual_norm(x, attn, block.norm2.weight, block.norm2.eps)
        return cast(torch.Tensor, x + block.mlp(normed))

    def _block_any(self, block: Any, x: torch.Tensor, st: Any) -> torch.Tensor:
        fn = self._block_step if x.shape[1] == 1 else self._block_window
        return fn(block, x, st)

    def _attn_write(self, block: Any, stream: torch.Tensor, st: Any) -> torch.Tensor:
        """Attention write for one AttnRes depth-mixed input (step or window)."""
        normed = block.norm1(stream)
        seq = int(stream.shape[1])
        if isinstance(block.attn, KDA):
            if seq == 1:
                return self._kda_step(block.attn, normed, st)
            attn, state = block.attn.run(normed, None, None)
            st.S.copy_(state)
            st.conv.copy_(block.attn.project(normed[:, -st.conv.shape[1] :]))
            return attn
        if seq == 1:
            return self._gqa_step(block.attn, normed, st)
        attn = block.attn(normed)
        k, v = block.attn.project_kv(normed)
        st.write_range(seq, k, v)
        return cast(torch.Tensor, attn)

    def _mlp_write(self, block: Any, stream: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, block.mlp(block.norm2(stream)))

    def _attnres_block_step(
        self,
        block: Any,
        st: Any,
        loop: Any,
        layer: int,
        loop_layer: int | None,
        base: list[torch.Tensor],
        running: torch.Tensor,
        prev_sums: list[torch.Tensor] | None,
        x0: torch.Tensor,
    ) -> torch.Tensor:
        stream = loop.depth_input(layer, 0, [*base, running])
        if loop_layer is not None:
            stream, _ = loop.gated_input(loop_layer, 0, stream, prev_sums, x0, None)
        attn = self._attn_write(block, stream, st)
        running = running + attn.to(running.dtype)
        stream = loop.depth_input(layer, 1, [*base, running])
        if loop_layer is not None:
            stream, _ = loop.gated_input(loop_layer, 1, stream, prev_sums, x0, None)
        mlp = self._mlp_write(block, stream)
        return running + mlp.to(running.dtype)

    def _passes_attnres(self, h: torch.Tensor) -> torch.Tensor:
        model = self.model
        loop = model.attnres_loop
        assert loop is not None
        blocks = list(cast(Any, model.blocks))
        prelude_end, loop_end = int(model.loop_start), int(model.loop_end)
        loop_blocks = blocks[prelude_end:loop_end]
        coda = blocks[loop_end:]
        half = (len(loop_blocks) + 1) // 2
        for moe in self._prefix_moes:
            moe._decode_owner = self._prefix_owner
            moe._decode_pass = 0
        v0 = h
        stream = v0
        v1 = torch.zeros_like(v0)
        for index in range(prelude_end):
            block, st = blocks[index], self.states[0][index]
            attn = self._attn_write(block, stream, st)
            residual, normed = fused.residual_norm(
                stream, attn, block.norm2.weight, block.norm2.eps
            )
            mlp = block.mlp(normed)
            stream = residual + mlp
            v1 = v1 + attn.to(v1.dtype)
            v1 = v1 + mlp.to(v1.dtype)
        x0 = v1
        prev_sums: list[torch.Tensor] | None = None
        final = v0
        for pass_index in range(self.passes):
            if pass_index:
                for moe in self._prefix_moes:
                    moe._decode_pass = pass_index
            row = self.states[pass_index]
            running2 = torch.zeros_like(v0)
            base2: list[torch.Tensor] = [v0, v1]
            for offset in range(half):
                index = prelude_end + offset
                running2 = self._attnres_block_step(
                    blocks[index], row[index], loop, offset, offset, base2, running2, prev_sums, x0
                )
            running3 = torch.zeros_like(v0)
            base3: list[torch.Tensor] = [v0, v1, running2]
            for offset in range(len(loop_blocks) - half):
                index = prelude_end + half + offset
                layer = half + offset
                running3 = self._attnres_block_step(
                    blocks[index], row[index], loop, layer, layer, base3, running3, prev_sums, x0
                )
            running4 = torch.zeros_like(v0)
            base4: list[torch.Tensor] = [v0, v1, running2, running3]
            for offset in range(len(coda)):
                index = loop_end + offset
                layer = len(loop_blocks) + offset
                running4 = self._attnres_block_step(
                    blocks[index], row[index], loop, layer, None, base4, running4, None, x0
                )
            final = loop.final_input([v0, v1, running2, running3, running4])
            prev_sums = [running2, running3]
        for moe in self._prefix_moes:
            moe._decode_owner = None
        return final

    def _passes(self, h: torch.Tensor) -> torch.Tensor:
        if self._attnres:
            return self._passes_attnres(h)
        model = self.model
        for moe in self._prefix_moes:
            moe._decode_owner = self._prefix_owner
            moe._decode_pass = 0
        for index in range(self.passes):
            if index:
                for moe in self._prefix_moes:
                    moe._decode_pass = index
            if index == 0:
                for block, st in zip(model.blocks, self.states[0], strict=True):
                    h = self._block_any(block, h, st)
                continue
            gates = model.loop_gates
            assert gates is not None
            beta = gates.score(h, index - 1).clamp(GATE_FLOOR, 1.0)
            inner = h
            for block, st in zip(model.blocks, self.states[index], strict=True):
                inner = self._block_any(block, inner, st)
            h = fused.residual_scale(h, inner - h, beta)
        for moe in self._prefix_moes:
            moe._decode_owner = None
        return h

    def _tail_logits(self, h: torch.Tensor) -> torch.Tensor:
        h = self.model._tail(h)
        self.model._aux = []
        logits = self.model.head(h)
        self.token.copy_(logits[:, -1].argmax(-1).view(self.batch, 1))
        return cast(torch.Tensor, logits)

    def _step(self) -> torch.Tensor:
        return self._tail_logits(self._passes(self.model.embed(self.token)))

    @torch.no_grad()
    def step(self) -> torch.Tensor:
        if self.graph is not None:
            self.graph.replay()
            logits = self.logits
        else:
            logits = self._step()
        self.pos.add_(1)
        assert logits is not None
        return logits

    # ------------------------------------------------------------------ prefill
    def _zero_states(self) -> None:
        for st in (s for row in self.states for s in row):
            for part in st.parts():
                part.zero_()
        for moe in self._prefix_moes:
            moe._zero_decode_prefix(self._prefix_owner)
        self.pos.zero_()

    def _validate_prompt(self, ids: torch.Tensor) -> int:
        if ids.shape[1] > self.max_seq:
            raise LoudError(f"prefill exceeds max_seq={self.max_seq}", "shorten prompt")
        if ids.shape[1] < 1:
            raise LoudError("empty prompt has no position to read", "pass >= 1 token")
        return int(ids.shape[1])

    @torch.no_grad()
    def prefill(self, ids: torch.Tensor) -> torch.Tensor:
        seq = self._validate_prompt(ids)
        self._zero_states()
        head = (seq // self.tile) * self.tile
        pieces: list[torch.Tensor] = []
        if head:  # `_tail_logits` already wrote the greedy next token
            pieces.append(self._run_window(ids[:, :head]))
            self.pos.fill_(head)
        for index in range(head, seq):
            self.token.copy_(ids[:, index : index + 1])
            pieces.append(self._step())
            self.pos.add_(1)
        return torch.cat(pieces, dim=1)

    def _flush_kv(self) -> None:
        for row in self.states:
            for st in row:
                if isinstance(st, _GQAState):
                    st.flush()

    def _run_window(self, ids: torch.Tensor) -> torch.Tensor:
        out = self._tail_logits(self._passes(self.model.embed(ids)))
        self._flush_kv()
        return out

    def _block_window(self, block: Any, x: torch.Tensor, st: Any) -> torch.Tensor:
        seq = int(x.shape[1])
        normed = block.norm1(x)
        if isinstance(block.attn, KDA):
            attn, state = block.attn.run(normed, None, None)
            st.S.copy_(state)
            st.conv.copy_(block.attn.project(normed[:, -st.conv.shape[1] :]))
        else:
            attn = block.attn(normed)
            k, v = block.attn.project_kv(normed)
            st.write_range(seq, k, v)
        x, normed = fused.residual_norm(x, attn, block.norm2.weight, block.norm2.eps)
        return cast(torch.Tensor, x + block.mlp(normed))

    def _block_prefill(self, block: Any, x: torch.Tensor, st: Any, seq: int) -> torch.Tensor:
        return self._block_window(block, x, st)

    # ------------------------------------------------------------ prefix cache
    def _prefix_state(self) -> list[list[tuple[torch.Tensor, torch.Tensor] | None]]:
        rows: list[list[tuple[torch.Tensor, torch.Tensor] | None]] = []
        for pass_index in range(self.passes):
            row: list[tuple[torch.Tensor, torch.Tensor] | None] = []
            for b in cast(Any, self.model.blocks):
                mlp = cast(Any, getattr(b, "mlp", None))
                states = getattr(mlp, "_decode_prefix", None)
                owned = None if states is None else states.get(self._prefix_owner)
                if owned is None:
                    row.append(None)
                else:
                    total, count = owned[pass_index]
                    row.append((total.clone(), count.clone()))
            rows.append(row)
        return rows

    def _set_prefix_state(
        self, prefixes: list[list[tuple[torch.Tensor, torch.Tensor] | None]]
    ) -> None:
        for pass_index, row in enumerate(prefixes):
            for b, entry in zip(cast(Any, self.model.blocks), row, strict=True):
                if entry is None:
                    continue
                mlp = cast(Any, getattr(b, "mlp", None))
                states = getattr(mlp, "_decode_prefix", None)
                assert states is not None
                total, count = states[self._prefix_owner][pass_index]
                total.copy_(entry[0])
                count.copy_(entry[1])

    def _snapshot(self, length: int, logits: torch.Tensor | None = None) -> _PrefixSnapshot:
        rows = [[st.snap(length) for st in row] for row in self.states]
        prefixes = self._prefix_state() if self._has_prefix else None
        last = None if logits is None else logits[:, -1:].detach().clone()
        return _PrefixSnapshot(rows, self.token.clone(), prefixes, last)

    def _restore(self, snap: _PrefixSnapshot, length: int) -> bool:
        tok = snap.token
        if (
            tok.shape != self.token.shape
            or tok.dtype != self.token.dtype
            or tok.device != self.token.device
        ):
            return False  # bad token: refuse before any state is copied
        if len(snap.states) != len(self.states) or any(
            len(a) != len(b) for a, b in zip(self.states, snap.states, strict=True)
        ):
            return False
        flat = [
            (st, pair)
            for row, srow in zip(self.states, snap.states, strict=True)
            for st, pair in zip(row, srow, strict=True)
        ]

        def ok(st: Any, pair: tuple[torch.Tensor, ...]) -> bool:
            return bool(st.can_restore(pair, length))

        if not all(ok(st, pair) for st, pair in flat):
            return False
        prefixes = snap.prefixes
        if self._has_prefix:
            if prefixes is None or len(prefixes) != self.passes:
                return False
        elif prefixes is not None:
            return False
        if prefixes is not None:
            for pass_index, row in enumerate(prefixes):
                if len(row) != len(self.states[pass_index]):
                    return False
                for b, entry in zip(cast(Any, self.model.blocks), row, strict=True):
                    mlp = cast(Any, getattr(b, "mlp", None))
                    raw_states = getattr(mlp, "_decode_prefix", None)
                    states = None if raw_states is None else raw_states.get(self._prefix_owner)
                    if states is None:
                        if entry is not None:
                            return False
                        continue
                    if entry is None:
                        return False
                    total, count = states[pass_index]
                    if (
                        entry[0].shape != total.shape
                        or entry[1].shape != count.shape
                        or entry[0].dtype != total.dtype
                        or entry[1].dtype != count.dtype
                        or entry[0].device != total.device
                        or entry[1].device != count.device
                    ):
                        return False
        for st, pair in flat:  # validate-all-then-copy: a miss never half-restores
            st.restore(pair, length)
        if prefixes is not None:
            self._set_prefix_state(prefixes)
        self.pos.fill_(length)
        self.token.copy_(snap.token)
        return True

    @torch.no_grad()
    def prefill_cached(self, ids: torch.Tensor, cache: PrefixCache) -> tuple[torch.Tensor, int]:
        # One host copy per prefill keys the cache; the decode loop adds no
        # per-token host sync and the hit path copies state device-side only.
        # Exact prompt hits return the cached last-position logits without a
        # single forward; a shorter prefix restores state and recomputes the
        # suffix through the exact per-position recurrence. A cold miss runs
        # the normal tiled prefill (one window + tail) and snapshots its end.
        # Return shape: a miss is full-sequence logits; a shorter hit is
        # suffix-only; an exact hit is the cached (1, 1, vocab) last logits.
        from dormouse_train.model.prefix_cache import RadixPrefixCache, prefill_cached

        if isinstance(cache, RadixPrefixCache):
            return prefill_cached(self, ids, cache)
        if self.batch != 1 or ids.shape[0] != 1:
            raise LoudError("the prefix cache carries one sequence", "decode it at batch 1")
        if cache.block % self.tile:
            raise LoudError(
                f"prefix block {cache.block} does not tile chunk {self.tile}",
                "use a block multiple of the chunk",
            )
        seq = self._validate_prompt(ids)
        self.checkpoint_id = self._live_checkpoint_id()
        cache.bind(self.model, self.checkpoint_id)
        id_bytes = ids.detach().cpu().contiguous().numpy().tobytes()
        hit, snap = cache.lookup(id_bytes, seq)
        if snap is not None and self._restore(snap, hit):
            cache.hits += 1  # only a successful restore is a hit
            if hit == seq and snap.logits is not None:
                return snap.logits.clone(), hit
        else:  # miss semantics (found-but-unrestorable counts miss, no shorter retry)
            if snap is not None:
                cache.misses += 1
            hit = 0
            self._zero_states()
        pieces: list[torch.Tensor] = []
        start = hit
        if start == 0:
            head = (seq // self.tile) * self.tile
            if head:
                pieces.append(self._run_window(ids[:, :head]))
                self.pos.fill_(head)
                start = head
                if start % cache.block == 0 or start == seq:
                    cache.store(id_bytes[: start * 8], self._snapshot(start, pieces[-1]))
        while start < seq:
            self.token.copy_(ids[:, start : start + 1])
            pieces.append(self._step())
            self.pos.add_(1)
            start += 1
            if start % cache.block == 0 or start == seq:
                cache.store(
                    id_bytes[: start * 8], self._snapshot(start, pieces[-1] if pieces else None)
                )
        return torch.cat(pieces, dim=1), hit

    # ------------------------------------------------------------------ graph
    @torch.no_grad()
    def capture(self) -> None:
        if self.graph is not None:
            return
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]
        stream.wait_stream(torch.cuda.current_stream())
        saved = (self.pos.clone(), self.token.clone())
        saved_prefixes = self._prefix_state() if self._has_prefix else None
        with torch.cuda.stream(stream):
            self._step()
        stream.synchronize()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.logits = self._step()
        self.graph = graph
        self.pos.copy_(saved[0]), self.token.copy_(saved[1])
        if saved_prefixes is not None:
            self._set_prefix_state(saved_prefixes)
        torch.cuda.synchronize()
