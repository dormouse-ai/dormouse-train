"""Dense grouped-query attention with RoPE (Ainslie et al. 2023; Su et al. 2021).

    q = RoPE(W_q x), k = RoPE(W_k x), v = W_v x;  o_t = softmax_{s<=t}(q_t.k_s/sqrt(d)) v_s

Query head `h` reads kv head `h // (n_heads // n_kv_heads)` (SDPA `enable_gqa`, no
materialised copies). Causality is structural; the rotation table is a non-persistent
buffer, a function of `(rope_base, head_dim, max_seq)`.
"""

from __future__ import annotations

import os
from typing import Any, cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

__all__ = ["GQA"]

INIT_STD = 0.02
ROPE_BASE = 10_000.0
_ROPE_OLD = os.getenv("DORMOUSE_ROPE_OLD", "0").strip().lower() in {"1", "on", "true", "yes"}

#: Deterministic SDPA backend: Flash/Efficient backward accumulate dQ atomically and
#: cuDNN's plan selection is not bitwise repeatable across runs; the math backend
#: costs ~0.006 s per GQA call but keeps identical runs bit-identical.
_SDPA_BACKENDS = [SDPBackend.MATH]

#: Devices where the FLA Triton call raised: one failure pins this device to MATH
#: SDPA for the rest of the process, so two identical steps never pick different
#: kernels after an intermittent failure.
_FLA_UNAVAILABLE: set[torch.device] = set()


def _reraise_fatal(exc: BaseException) -> None:
    """Keep the sticky FLA fallback from swallowing OOMs and interrupts."""
    if isinstance(exc, (MemoryError, KeyboardInterrupt, SystemExit, torch.cuda.OutOfMemoryError)):
        raise exc


def _rope_tables(
    rope_base: float, head_dim: int, max_seq: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables `[max_seq, head_dim/2]`: pair `i` turns by `pos * base^(-2i/d)`."""
    half = head_dim // 2
    freq = rope_base ** (-2.0 * torch.arange(half, dtype=torch.float32) / head_dim)
    angle = torch.outer(torch.arange(max_seq, dtype=torch.float32), freq)
    return angle.cos(), angle.sin()


def _rotate_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent channel pairs of `x [..., head_dim]`; cos/sin broadcast over heads.

    Pair `(x_2i, x_2i+1)` maps to
    `(x_2i cos - x_2i+1 sin, x_2i sin + x_2i+1 cos)` per position.
    """
    even, odd = x[..., 0::2], x[..., 1::2]
    turned = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return turned.flatten(-2)


if True:  # Triton is a hard dependency on the CUDA path
    import triton
    import triton.language as tl

    @triton.jit
    def _bf16_rtne(x):  # type: ignore[no-untyped-def]
        """Round fp32 to the nearest bf16 value and back, without cast fusion."""
        bits = x.to(tl.int32, bitcast=True)
        bits = bits + 0x7FFF + ((bits >> 16) & 1)
        return (bits & -65536).to(tl.float32, bitcast=True)

    @triton.jit  # type: ignore[untyped-decorator]
    def _rope_kernel(  # type: ignore[no-untyped-def]
        X,
        OUT,
        COS,
        SIN,
        SEQ,
        HEADS,
        D: tl.constexpr,
        HALF: tl.constexpr,
        BP: tl.constexpr,
        INVERSE: tl.constexpr,
    ):
        """bf16 RoPE `[batch*seq, heads, D]` matching `_rotate_pairs`'s bf16 ops."""
        row = tl.program_id(0)
        bp = tl.program_id(1)
        p = bp * BP + tl.arange(0, BP)
        tot = HEADS * HALF
        mask = p < tot
        head = p // HALF
        pair = p - head * HALF
        t = row % SEQ
        base = row * (HEADS * D) + head * D + pair * 2
        even = tl.load(X + base, mask=mask, other=0.0).to(tl.float32)
        odd = tl.load(X + base + 1, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(COS + t * HALF + pair, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(SIN + t * HALF + pair, mask=mask, other=0.0).to(tl.float32)
        if INVERSE:
            #: Adjoint of the two forward bf16 multiplies, in the same op order.
            ne = _bf16_rtne((_bf16_rtne(even * c) + _bf16_rtne(odd * s)).to(tl.float32))
            no = _bf16_rtne((_bf16_rtne(odd * c) - _bf16_rtne(even * s)).to(tl.float32))
        else:
            ec = _bf16_rtne(even * c)
            os = _bf16_rtne(odd * s)
            es = _bf16_rtne(even * s)
            oc = _bf16_rtne(odd * c)
            ne = _bf16_rtne(ec - os)
            no = _bf16_rtne(es + oc)
        tl.store(OUT + base, ne.to(tl.bfloat16), mask=mask)
        tl.store(OUT + base + 1, no.to(tl.bfloat16), mask=mask)


class _RopeFn(torch.autograd.Function):
    """In-place bf16 RoPE with the adjoint rotation in backward."""

    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seq: int
    ) -> torch.Tensor:
        _rope_launch(x, x, cos, sin, seq, inverse=False)
        ctx.save_for_backward(cos, sin)
        ctx.seq = seq
        return x

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        cos, sin = ctx.saved_tensors
        g = grad.contiguous()
        out = torch.empty_like(g)
        _rope_launch(g, out, cos, sin, ctx.seq, inverse=True)
        return out, None, None, None


def _rope_launch(
    x: torch.Tensor,
    out: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    seq: int,
    *,
    inverse: bool,
) -> None:
    batch, lseq, heads, dim = x.shape
    if lseq != seq:
        raise LoudError(f"rope seq={seq} != x seq={lseq}", "pass the matching cos/sin slice")
    half = dim // 2
    rows = batch * lseq
    bp = 128
    grid = (rows, (heads * half + bp - 1) // bp)
    _rope_kernel[grid](
        x,
        out,
        cos,
        sin,
        seq,
        heads,
        D=dim,
        HALF=half,
        BP=bp,
        INVERSE=inverse,
        num_warps=2,
    )


def _rotate_inplace(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seq: int
) -> torch.Tensor:
    """Rotate a contiguous bf16 `[b, s, h, d]` tensor in place via `_RopeFn`."""
    return cast(torch.Tensor, _RopeFn.apply(x, cos, sin, seq))


def _fla_available(q: torch.Tensor) -> bool:
    """True when the FLA Triton attention fast path applies to `q [b, h, s, d]`.

    FLA's `parallel_attn` kernel tiles `BK/BV = next_power_of_2(K/V)` (capped at 256)
    and masks `o_d < K`, so head_dim 64 (the 650M GQA arm) and 128 both qualify;
    the forward asserts only `K <= 256`. Smaller head dims stay on MATH SDPA.
    """
    return q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and q.shape[-1] in {64, 128}


#: Devices where the 4-warp parallel_attn wrapper has already been screened.
_TUNED_READY: dict[torch.device, bool] = {}
_TUNED_ON = os.getenv("DORMOUSE_GQA_TUNED", "1").strip().lower() not in {
    "0",
    "off",
    "false",
    "no",
}


def _tuned_ready(q: torch.Tensor) -> bool:
    """Blackwell bf16 GQA: FLA's non-ampere branch picks 2 warps; 4 matches its
    tensor-core tile width (measured 16.6% faster on sm120, bitwise-equal parity)."""
    if not _TUNED_ON or not q.is_cuda or q.dtype != torch.bfloat16 or q.shape[-1] not in {64, 128}:
        return False
    ready = _TUNED_READY.get(q.device)
    if ready is None:
        try:
            major, _minor = torch.cuda.get_device_capability(q.device)
        except Exception as exc:  # pragma: no cover - defensive on odd drivers
            _reraise_fatal(exc)
            major = 0
        ready = major >= 10
        _TUNED_READY[q.device] = ready
    return ready


class _TunedParallelAttn(torch.autograd.Function):
    """FLA `parallel_attn` kernels with 4 warps on the sm120 else-branch tiles."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        window: int = 0,
    ) -> torch.Tensor:
        from fla.ops.attn.parallel import parallel_attn_fwd_kernel

        batch, seq, hq, kdim = q.shape
        heads, vdim = k.shape[2], v.shape[-1]
        groups = hq // heads
        bt = 64
        bs = min(32, max(16, 1 << (seq - 1).bit_length()))
        bk = min(256, max(16, 1 << (kdim - 1).bit_length()))
        bv = min(64, max(16, 1 << (vdim - 1).bit_length()))
        o = torch.empty((batch, seq, hq, vdim), dtype=v.dtype, device=q.device)
        lse = torch.empty((batch, seq, hq), dtype=torch.float32, device=q.device)
        grid = (((seq + bt - 1) // bt) * ((vdim + bv - 1) // bv), batch * hq)
        w = window if window > 0 else None
        parallel_attn_fwd_kernel[grid](
            q=q,
            k=k,
            v=v,
            o=o,
            g_cumsum=None,
            sink_bias=None,
            lse=lse,
            scale=scale,
            cu_seqlens=None,
            chunk_indices=None,
            B=batch,
            T=seq,
            W=w,
            H=heads,
            HQ=hq,
            G=groups,
            K=kdim,
            V=vdim,
            BT=bt,
            BS=bs,
            BK=bk,
            BV=bv,
            num_warps=4,
        )
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.scale = scale
        ctx.window = w
        return o

    @staticmethod
    def backward(
        ctx: Any, do: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        from fla.ops.attn.parallel import (
            parallel_attn_bwd_kernel_dkv,
            parallel_attn_bwd_kernel_dq,
            parallel_attn_bwd_kernel_preprocess,
        )

        q, k, v, o, lse = ctx.saved_tensors
        batch, seq, hq, kdim = q.shape
        heads, vdim = k.shape[2], v.shape[-1]
        groups = hq // heads
        bt = 32
        bs = 32
        bk = max(16, 1 << (kdim - 1).bit_length())
        bv = max(16, 1 << (vdim - 1).bit_length())
        do = do.contiguous()
        delta = torch.empty_like(o[..., 0], dtype=torch.float32)
        parallel_attn_bwd_kernel_preprocess[(delta.numel(),)](
            o=o, do=do, delta=delta, B=max(16, 1 << (vdim - 1).bit_length()), V=vdim
        )
        grad_dtype = k.dtype if heads == hq else torch.float32
        # dq is complete per query head (no GQA reduction), so rounding at store matches
        # the fp32->bf16 cast and saves an allocation plus a full-tensor cast pass.
        dq = torch.empty((batch, seq, hq, kdim), dtype=k.dtype, device=q.device)
        dk = torch.empty((batch, seq, hq, kdim), dtype=grad_dtype, device=q.device)
        dv = torch.empty(
            (batch, seq, hq, vdim),
            dtype=v.dtype if heads == hq else torch.float32,
            device=q.device,
        )
        grid = (
            ((seq + bt - 1) // bt) * ((vdim + bv - 1) // bv),
            batch * hq,
        )
        parallel_attn_bwd_kernel_dq[grid](
            q=q,
            k=k,
            v=v,
            g_cumsum=None,
            lse=lse,
            delta=delta,
            do=do,
            dq=dq,
            dg_cumsum=None,
            cu_seqlens=None,
            chunk_indices=None,
            scale=ctx.scale,
            T=seq,
            B=batch,
            H=heads,
            HQ=hq,
            G=groups,
            K=kdim,
            V=vdim,
            BT=bt,
            BS=bs,
            BK=bk,
            BV=bv,
            W=ctx.window,
            num_warps=4,
        )
        parallel_attn_bwd_kernel_dkv[grid](
            q=q,
            k=k,
            v=v,
            g_cumsum=None,
            lse=lse,
            delta=delta,
            do=do,
            dk=dk,
            dv=dv,
            dg_cumsum=None,
            cu_seqlens=None,
            chunk_indices=None,
            scale=ctx.scale,
            T=seq,
            B=batch,
            H=heads,
            HQ=hq,
            G=groups,
            K=kdim,
            V=vdim,
            BT=bt,
            BS=bs,
            BK=bk,
            BV=bv,
            W=ctx.window,
            num_warps=4,
        )
        dk = dk.reshape(batch, seq, heads, groups, kdim).sum(dim=3)
        dv = dv.reshape(batch, seq, heads, groups, vdim).sum(dim=3)
        return dq.to(q), dk.to(k), dv.to(v), None, None


def _fla_attn_bshd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, scale: float
) -> torch.Tensor:
    """FLA attention on contiguous `[b, s, h, d]`; tuned wrapper when supported."""
    if _tuned_ready(q):
        return cast(torch.Tensor, _TunedParallelAttn.apply(q, k, v, scale, 0))
    from fla.ops.attn import parallel_attn

    return cast(torch.Tensor, parallel_attn(q, k, v, scale=scale))


def _fla_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """FLA's Triton `parallel_attn` in this module's `[b, h, s, d]` layout."""
    out = _fla_attn_bshd(
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        scale=scale,
    )
    return out.transpose(1, 2)


def _causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    enable_gqa: bool,
) -> torch.Tensor:
    """Deterministic causal GQA in `[batch, heads, seq, head_dim]` layout.

    Flash/Efficient SDPA backward accumulate dQ atomically and cuDNN's plan
    selection is not bitwise repeatable across runs. FLA's Triton parallel_attn
    has no atomics and runs at the fast path's speed; fall back to MATH SDPA when
    FLA or CUDA is unavailable, or when the Triton/FLA call itself fails. A failure
    pins the device to MATH SDPA for the process lifetime (sticky fallback).
    """
    device = q.device
    if device not in _FLA_UNAVAILABLE and _fla_available(q):
        try:
            return _fla_attention(q, k, v, scale=scale)
        except Exception as exc:  # any Triton/FLA failure pins this device to SDPA MATH
            from torch.utils.checkpoint import _StopRecomputationError

            _reraise_fatal(exc)
            if isinstance(exc, _StopRecomputationError):
                raise
            _FLA_UNAVAILABLE.add(device)
    with sdpa_kernel(_SDPA_BACKENDS, set_priority=True):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=scale,
            enable_gqa=enable_gqa,
        )


def _masked_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    enable_gqa: bool,
    attn_mask: torch.Tensor,
) -> torch.Tensor:
    """SDPA with a caller-supplied additive mask (vision/text block masks)."""
    if attn_mask.dtype != q.dtype:
        attn_mask = attn_mask.to(q.dtype)
    with sdpa_kernel(_SDPA_BACKENDS, set_priority=True):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            scale=scale,
            enable_gqa=enable_gqa,
        )


class GQA(nn.Module):
    """Causal GQA: `W_o(SDPA(RoPE(W_q x), RoPE(W_k x), W_v x))`."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        *,
        max_seq: int,
        rope: bool = True,
        rope_base: float = ROPE_BASE,
        write_std: float = INIT_STD,
    ) -> None:
        super().__init__()
        if d_model < 1 or n_heads < 1 or head_dim < 2:
            raise LoudError(
                f"attention needs positive widths and head_dim >= 2, got "
                f"d_model={d_model}, n_heads={n_heads}, head_dim={head_dim}",
                "head_dim 1 has no pair for RoPE to rotate",
            )
        if n_kv_heads < 1 or n_heads % n_kv_heads:
            raise LoudError(
                f"n_heads={n_heads} does not tile {n_kv_heads} key/value heads",
                "GQA shares one key/value head among a whole number of query heads",
            )
        if rope and head_dim % 2:
            raise LoudError(
                f"head_dim={head_dim} is odd: RoPE rotates pairs of channels",
                "use an even head_dim, or rope=false",
            )
        if max_seq < 1:
            raise LoudError(
                f"max_seq={max_seq} holds no positions",
                "set max_seq to the window the run will train on",
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.rope = rope
        self.d_kv = n_heads * head_dim
        self.scale = head_dim**-0.5
        self.max_seq = max_seq
        self.q_proj = nn.Linear(d_model, self.d_kv, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(self.d_kv, d_model, bias=False)
        for linear in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.normal_(linear.weight, std=INIT_STD)
        nn.init.normal_(self.o_proj.weight, std=write_std)
        cos, sin = _rope_tables(rope_base, head_dim, max_seq)
        self.cos: torch.Tensor
        self.sin: torch.Tensor
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self._rope: dict[tuple[torch.dtype, str], tuple[torch.Tensor, torch.Tensor]] = {}

    # Kept public-by-use: decode.py rotates through this name.
    _rotate = staticmethod(_rotate_pairs)

    def _tables(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotation tables at `dtype`, cast once per (dtype, device)."""
        key = (dtype, str(self.cos.device))
        tables = self._rope.get(key)
        if tables is None:
            tables = (self.cos.to(dtype), self.sin.to(dtype))
            self._rope[key] = tables
        return tables

    def _slice(
        self, dtype: torch.dtype, seq: int, positions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """cos/sin for `seq` steps, or gathered at `positions` with a head axis added."""
        cos, sin = self._tables(dtype)
        if positions is None:
            return cos[:seq], sin[:seq]
        return cos[positions].unsqueeze(1), sin[positions].unsqueeze(1)

    def _check_seq(self, seq: int) -> None:
        if seq > self.max_seq:
            raise LoudError(
                f"a {seq}-token forward exceeds max_seq={self.max_seq}",
                f"train on <= {self.max_seq} tokens, or rebuild with a longer window",
            )

    def _kv(
        self, x: torch.Tensor, positions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotated keys and values at `n_kv_heads` for `x [b,s,d_model]`."""
        batch, seq, _ = x.shape
        self._check_seq(seq)
        k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if not self.rope:
            return k, v
        cos, sin = self._slice(x.dtype, seq, positions)
        return _rotate_pairs(k, cos, sin), v

    def _window_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        window: int,
        *,
        pad: int = 0,
    ) -> torch.Tensor:
        """Sliding-window causal attention in `[b, h, s, d]`; `k/v` may carry `pad` prefix keys.

        Queries align with the tail of `k/v` (the current chunk). `window=0` keeps
        every past key (exact KV), `window>0` keeps `[i-window+1, i]`. FLA's
        `parallel_attn` wants equal query/key lengths, so the prefix slots are
        filled with zero queries whose outputs are sliced away (no gradient to them).
        """
        batch, heads, seq, dim = q.shape
        total = k.shape[2]
        if total != seq + pad:
            raise LoudError(
                f"window attention got {total} keys for {seq} queries and pad={pad}",
                "pass the cached prefix as the leading keys",
            )
        device = q.device
        if (
            device not in _FLA_UNAVAILABLE
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)
            and self.head_dim in (64, 128)
            and _fla_available(q)
        ):
            try:
                qs = q
                if pad:
                    zeros = torch.zeros((batch, heads, pad, dim), dtype=q.dtype, device=q.device)
                    qs = torch.cat((zeros, q), dim=2)
                qb = qs.transpose(1, 2).contiguous()
                kb = k.transpose(1, 2).contiguous()
                vb = v.transpose(1, 2).contiguous()
                if _tuned_ready(qb):
                    out = _TunedParallelAttn.apply(qb, kb, vb, self.scale, window)
                else:
                    from fla.ops.attn import parallel_attn

                    out = parallel_attn(
                        qb, kb, vb, scale=self.scale, window_size=window if window > 0 else None
                    )
                if pad:
                    out = out[:, pad:]
                return cast(torch.Tensor, out.transpose(1, 2))
            except Exception as exc:  # any Triton/FLA failure pins this device to SDPA MATH
                from torch.utils.checkpoint import _StopRecomputationError

                _reraise_fatal(exc)
                if isinstance(exc, _StopRecomputationError):
                    raise
                _FLA_UNAVAILABLE.add(device)
        block = min(256, seq)
        pieces: list[torch.Tensor] = []
        for start in range(0, seq, block):
            stop = min(seq, start + block)
            q_lo, q_hi = pad + start, pad + stop
            k_lo = max(0, q_lo - window + 1) if window > 0 else 0
            ks = k[:, :, k_lo:q_hi, :]
            vs = v[:, :, k_lo:q_hi, :]
            q_pos = torch.arange(q_lo, q_hi, device=device)
            k_pos = torch.arange(k_lo, q_hi, device=device)
            mask = k_pos.view(1, -1) <= q_pos.view(-1, 1)
            if window > 0:
                mask = mask & (k_pos.view(1, -1) > (q_pos.view(-1, 1) - window))
            mask = mask.view(1, 1, stop - start, q_hi - k_lo)
            with sdpa_kernel(_SDPA_BACKENDS, set_priority=True):
                out = F.scaled_dot_product_attention(
                    q[:, :, start:stop, :],
                    ks,
                    vs,
                    attn_mask=mask,
                    scale=self.scale,
                    enable_gqa=self.n_kv_heads != self.n_heads,
                )
            pieces.append(out)
        return torch.cat(pieces, dim=2) if len(pieces) > 1 else pieces[0]

    def forward(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        positions: torch.Tensor | None = None,
        window: int = 0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x [b,s,d_model]` -> write; `positions [b,s]` = original token indices.

        `window>0` applies a causal sliding window of that many tokens (including self)
        over the whole input; `window=0` keeps the original full causal attention.
        A caller-supplied additive `attn_mask` replaces the causal mask (vision prefix).
        """
        batch, seq, _ = x.shape
        self._check_seq(seq)
        if attn_mask is None and window > 0:
            q, k, v = self._project(x, positions)
            out = self._window_attention(q, k, v, window)
            y = cast(
                torch.Tensor,
                self.o_proj(out.transpose(1, 2).reshape(batch, seq, self.d_kv)),
            )
            if counters is not None:
                counters.count("gqa_fwd", batch * seq)
            return y
        if (
            attn_mask is None
            and positions is None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and self.head_dim in (64, 128)
        ):
            #: FLA's `parallel_attn` takes `[b, s, h, d]`; build RoPE directly in
            #: that layout so no transpose-contiguous copies reach the kernel.
            q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim)
            k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim)
            v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim)
            if self.rope:
                cos, sin = self._slice(x.dtype, seq, None)
                if (
                    not _ROPE_OLD
                    and q.dtype == torch.bfloat16
                    and q.is_contiguous()
                    and k.is_contiguous()
                    and cos.is_contiguous()
                    and sin.is_contiguous()
                ):
                    q = _rotate_inplace(q, cos, sin, seq)
                    k = _rotate_inplace(k, cos, sin, seq)
                else:
                    cos = cos.view(1, seq, 1, -1)
                    sin = sin.view(1, seq, 1, -1)
                    q = _rotate_pairs(q, cos, sin)
                    k = _rotate_pairs(k, cos, sin)
            device = q.device
            if device not in _FLA_UNAVAILABLE and _fla_available(q):
                try:
                    out = _fla_attn_bshd(q, k, v, scale=self.scale)
                except Exception as exc:  # any Triton/FLA failure pins this device to SDPA MATH
                    from torch.utils.checkpoint import _StopRecomputationError

                    _reraise_fatal(exc)
                    if isinstance(exc, _StopRecomputationError):
                        raise
                    _FLA_UNAVAILABLE.add(device)
                else:
                    y = cast(torch.Tensor, self.o_proj(out.reshape(batch, seq, self.d_kv)))
                    if counters is not None:
                        counters.count("gqa_fwd", batch * seq)
                    return y
            out = _causal_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                scale=self.scale,
                enable_gqa=self.n_kv_heads != self.n_heads,
            )
            y = cast(
                torch.Tensor,
                self.o_proj(out.transpose(1, 2).reshape(batch, seq, self.d_kv)),
            )
            if counters is not None:
                counters.count("gqa_fwd", batch * seq)
            return y
        q, k, v = self._project(x, positions)
        gqa = self.n_kv_heads != self.n_heads
        if attn_mask is None:
            out = _causal_attention(q, k, v, scale=self.scale, enable_gqa=gqa)
        else:
            out = _masked_attention(q, k, v, scale=self.scale, enable_gqa=gqa, attn_mask=attn_mask)
        y = cast(torch.Tensor, self.o_proj(out.transpose(1, 2).reshape(batch, seq, self.d_kv)))
        if counters is not None:
            counters.count("gqa_fwd", batch * seq)
        return y

    def run(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        positions: torch.Tensor | None = None,
        state0: tuple[torch.Tensor, torch.Tensor] | None = None,
        window: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """One carry chunk: attend to cached rotated KV plus this chunk, return the new cache.

        `state0` is `(k_cache, v_cache)` of the previous chunk (`[b, n_kv, L, d]`)
        already rotated at its absolute positions. `window>0` keeps the last
        `window` keys; `window=0` keeps the exact prefix (grows O(seq)).
        """
        batch, seq, _ = x.shape
        self._check_seq(seq)
        if positions is None:
            positions = torch.arange(seq, device=x.device).unsqueeze(0).expand(batch, -1)
        if positions.shape != (batch, seq):
            raise LoudError(
                f"positions {tuple(positions.shape)} do not match queries {tuple(x.shape)}",
                "one original position per query token",
            )
        q, k, v = self._project(x, positions)
        if state0 is not None:
            k_cache, v_cache = state0
            k_all = torch.cat((k_cache, k), dim=2)
            v_all = torch.cat((v_cache, v), dim=2)
        else:
            k_all, v_all = k, v
        pad = k_all.shape[2] - seq
        out = self._window_attention(q, k_all, v_all, window, pad=pad)
        y = cast(torch.Tensor, self.o_proj(out.transpose(1, 2).reshape(batch, seq, self.d_kv)))
        if window > 0:
            new_k = k_all[:, :, -window:, :]
            new_v = v_all[:, :, -window:, :]
        else:
            new_k, new_v = k_all, v_all
        if counters is not None:
            counters.count("gqa_fwd", batch * seq)
        return y, (new_k, new_v)

    def _project(
        self, x: torch.Tensor, positions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`x` -> rotated `q [b, h, s, d]`, rotated `k` and `v` at `n_kv_heads`."""
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self._kv(x, positions)
        if not self.rope:
            return q, k, v
        cos, sin = self._slice(x.dtype, seq, positions)
        return _rotate_pairs(q, cos, sin), k, v

    def project_kv(
        self, x: torch.Tensor, positions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotated keys and values `[batch, n_kv_heads, seq, head_dim]` for sharing."""
        return self._kv(x, positions)

    def attend_from(
        self,
        x: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """Queries at `positions` attend causally to cached `kv` from a first pass."""
        batch, seq, _ = x.shape
        k, v = kv
        if positions.shape != (batch, seq):
            raise LoudError(
                f"positions {tuple(positions.shape)} do not match queries {tuple(x.shape)}",
                "one original position per query token",
            )
        if k.shape[0] != batch or v.shape[0] != batch:
            raise LoudError(
                f"cached KV batch={k.shape[0]} does not match queries batch={batch}",
                "share KV only inside one sequence batch",
            )
        if (
            k.ndim != 4
            or v.ndim != 4
            or k.shape != v.shape
            or k.shape[1] != self.n_kv_heads
            or k.shape[-1] != self.head_dim
        ):
            raise LoudError(
                f"cached KV shapes k={tuple(k.shape)} v={tuple(v.shape)} do not match "
                f"n_kv_heads={self.n_kv_heads}, head_dim={self.head_dim}",
                "share KV projected by this layer's project_kv",
            )
        if positions.numel():
            lo, hi = int(positions.min()), int(positions.max())
            if lo < 0 or hi >= self.max_seq:
                raise LoudError(
                    f"positions out of range: min={lo}, max={hi} for max_seq={self.max_seq}",
                    f"keep every position in [0, {self.max_seq})",
                )
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        if self.rope:
            cos, sin = self._slice(x.dtype, seq, positions)
            q = _rotate_pairs(q, cos, sin)
        key_pos = torch.arange(k.shape[-2], device=x.device)
        mask = (key_pos.view(1, 1, -1) <= positions.unsqueeze(-1)).unsqueeze(1)
        with sdpa_kernel(_SDPA_BACKENDS, set_priority=True):
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                scale=self.scale,
                enable_gqa=self.n_kv_heads != self.n_heads,
            )
        y = cast(torch.Tensor, self.o_proj(out.transpose(1, 2).reshape(batch, seq, self.d_kv)))
        if counters is not None:
            counters.count("gqa_fwd", batch * seq)
        return y
