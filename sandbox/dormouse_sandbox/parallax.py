"""Parallax (Zuo et al. 2026, arXiv:2605.29157) as a drop-in GQA attention path.

THE MECHANISM. Parallax keeps the softmax attention weights and adds a second
query-side projection `r = W_R x` that probes the key covariance:

    s1 = scale · q kᵀ,   s2 = r kᵀ
    p1 = softmax(s1),    d1 = Σ p1,   p2 = p1 · s2,   d2 = Σ p2
    out = (p1 v)/d1 · (1 + d2/d1) - (p2 v)/d1

`r = 0` makes `s2`, `d2` and `p2 v` zero, so the expression collapses to
`softmax(q kᵀ/√d) v`: exactly GQA. That identity is the wiring gate, not an
approximation. `tests/test_parallax.py` pins it in float64 against SDPA.

TWO BACKENDS. `parallax_attention` calls the Triton kernel in
`fla.ops.parallax` (bf16/fp16, CUDA, fwd+bwd). `naive_parallax` is this
repository's own float32/float64 reference, written from the equations above so
the kernel is never its own oracle. The reference runs on CPU and is what the
`make check` parity gate can execute without a GPU.
"""

from __future__ import annotations

from typing import cast

import torch
from dormouse_core.errors import LoudError

__all__ = ["naive_parallax", "parallax_attention"]

#: The kernel accumulates in fp32; this is the dtype its loads and stores accept.
_KERNEL_DTYPES = (torch.bfloat16, torch.float16)


def naive_parallax(
    q: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Algorithm 1 in torch, layouts `q, r [B, HQ, T, D]`, `k, v [B, H, T, D]`.

    Computes in float64 when the inputs are float64, float32 otherwise, and returns
    the input dtype. GQA broadcasts `HQ / H` query heads onto each KV head. This is
    the independent reference: it shares no line with the Triton kernel.
    """
    batch, heads_q, seq, width = q.shape
    heads_kv = k.shape[1]
    if heads_kv < 1 or heads_q % heads_kv:
        raise LoudError(
            f"{heads_q} query heads do not tile {heads_kv} key/value heads",
            "GQA shares one KV head among a whole number of query heads",
        )
    groups = heads_q // heads_kv
    work = torch.float64 if q.dtype == torch.float64 else torch.float32
    qf = q.to(work).reshape(batch, heads_kv, groups, seq, width)
    rf = r.to(work).reshape(batch, heads_kv, groups, seq, width)
    kf = k.to(work)
    vf = v.to(work)

    s1 = torch.einsum("bhgtd,bhsd->bhgts", qf, kf) * scale
    s2 = torch.einsum("bhgtd,bhsd->bhgts", rf, kf)
    causal = torch.triu(torch.ones(seq, seq, dtype=torch.bool, device=q.device), diagonal=1)
    s1 = s1.masked_fill(causal, float("-inf"))
    p1 = torch.softmax(s1, dim=-1)
    d1 = p1.sum(dim=-1)
    p2 = p1 * s2
    d2 = p2.sum(dim=-1)
    o1 = torch.einsum("bhgts,bhsd->bhgtd", p1, vf)
    o2 = torch.einsum("bhgts,bhsd->bhgtd", p2, vf)
    inv = 1.0 / d1
    out = o1 * inv[..., None] * (1.0 + d2 * inv)[..., None] - o2 * inv[..., None]
    return out.reshape(batch, heads_q, seq, width).to(q.dtype)


def parallax_attention(
    q: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Causal Parallax through the fused Triton kernel; `[B, H, T, D]` in and out.

    A missing `fla` install is a LoudError, never a silent fall back: the reference
    implementation is quadratic and would turn an 8k training step into a 4 GiB
    score matrix. The kernel only accepts bf16/fp16, so an fp32 caller is cast and
    the result cast back; under the trainer's bf16 autocast the cast is a no-op.
    """
    if not q.is_cuda:
        raise LoudError(
            "attn_parallax needs the Triton kernel on CUDA",
            "run the arm on CUDA; naive_parallax is the reference, not a training path",
        )
    try:
        from fla.ops.parallax import parallel_parallax
    except ImportError as exc:
        raise LoudError(
            "attn_parallax is on but flash-linear-attention is not importable",
            "install the GPU extra (flash-linear-attention with fla.ops.parallax), "
            "or set model.attn_parallax = 0",
        ) from exc
    dtype = q.dtype
    if dtype not in _KERNEL_DTYPES:
        q, r, k, v = (tile.to(torch.bfloat16) for tile in (q, r, k, v))
    out = cast(
        torch.Tensor,
        parallel_parallax(
            q.transpose(1, 2).contiguous(),
            r.transpose(1, 2).contiguous(),
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
            scale=scale,
        ),
    )
    return out.transpose(1, 2).to(dtype)
