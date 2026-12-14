"""Parallax reference: the `W_R=0` identity and the Triton kernel parity.

`naive_parallax` is this repository's float64 reference, so the Triton kernel is
compared against equations written from the paper, never against itself. The kernel
gate runs only where `fla` and CUDA exist.
"""

from __future__ import annotations

import importlib.util

import pytest
import torch
from dormouse_sandbox.parallax import naive_parallax, parallax_attention
from torch.nn import functional as F

_HAVE_FLA = importlib.util.find_spec("fla") is not None

#: The kernel gate's forward ceiling, as the task states it.
FORWARD_TOL = 1e-4

#: The backward ceiling measured in fp16 at init scale (max 4.9e-4 on grad_v).
GRAD_TOL = 1e-3


def _tiles(
    *, batch: int = 2, seq: int = 33, heads_q: int = 6, heads_kv: int = 2, width: int = 16
) -> tuple[torch.Tensor, ...]:
    """`q, r, k, v` in float64; `r` is zero so the identity is the subject."""
    generator = torch.Generator().manual_seed(0)
    q = torch.randn((batch, heads_q, seq, width), generator=generator, dtype=torch.float64)
    r = torch.zeros_like(q)
    k = torch.randn((batch, heads_kv, seq, width), generator=generator, dtype=torch.float64)
    v = torch.randn((batch, heads_kv, seq, width), generator=generator, dtype=torch.float64)
    return q, r, k, v


def test_zero_probe_is_exact_gqa_in_float64() -> None:
    """`W_R=0` must reproduce softmax-GQA to float64 noise, not merely close."""
    q, r, k, v = _tiles()
    scale = q.shape[-1] ** -0.5
    got = naive_parallax(q, r, k, v, scale=scale)
    want = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=True)
    assert (got - want).abs().max().item() <= 1e-6


def test_probe_is_live_and_trainable_from_zero() -> None:
    """A non-zero `r` changes the output, and `r=0` still has a non-zero gradient."""
    q, _, k, v = _tiles()
    r = torch.zeros_like(q, requires_grad=True)
    scale = q.shape[-1] ** -0.5
    zero = naive_parallax(q, r, k, v, scale=scale)
    with torch.no_grad():
        moved = naive_parallax(q, r + 0.1, k, v, scale=scale)
    assert (zero - moved).abs().max().item() > 1e-3
    zero.square().sum().backward()
    assert r.grad is not None
    assert r.grad.abs().max().item() > 0.0


@pytest.mark.skipif(
    not (_HAVE_FLA and torch.cuda.is_available()),
    reason="Parallax kernel parity needs CUDA and flash-linear-attention",
)
def test_triton_matches_the_float_reference() -> None:
    """fp16 forward within 1e-4 of the independent reference; backward within 1e-3."""
    torch.manual_seed(1)
    batch, seq, heads_q, heads_kv, width = 1, 256, 9, 3, 64
    scale = width**-0.5
    shape_q = (batch, heads_q, seq, width)
    shape_kv = (batch, heads_kv, seq, width)
    base = [
        (torch.randn(shape, device="cuda", dtype=torch.float16) * 0.02)
        for shape in (shape_q, shape_q, shape_kv, shape_kv)
    ]

    def run(fn: object, tiles: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        ins = [tile.detach().clone().requires_grad_(True) for tile in tiles]
        out = fn(*ins, scale=scale)  # type: ignore[operator]
        out.float().square().sum().backward()
        return out.detach(), [tile.grad for tile in ins]

    got, got_grads = run(parallax_attention, base)
    want, want_grads = run(naive_parallax, base)
    assert (got.float() - want.float()).abs().max().item() <= FORWARD_TOL
    for name, got_grad, want_grad in zip("qrkv", got_grads, want_grads, strict=True):
        assert got_grad is not None and want_grad is not None
        error = (got_grad.float() - want_grad.float()).abs().max().item()
        assert error <= GRAD_TOL, f"grad_{name} error {error:.2e}"
