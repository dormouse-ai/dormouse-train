"""FLA parity gate: the fused adapter against an independent fp64 reference.

The gate is skipped unless CUDA, `flash-linear-attention`, and `dormouse_kernels`
are all present, which is the GPU interpreter only (`make check` runs CPU). The
forward anchor is numpy float64, written here so neither backend is its own oracle;
the gradient anchor is the same recurrence differentiated in float64, because the
numpy forward is what proves that recurrence is the paper's eq. 1.

If these pass, the fused backend computes the same function as the eager chunk
core; the remaining decision is the quality gate (the paired dBPB arm), not parity.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import torch

_HAVE_FLA = importlib.util.find_spec("fla") is not None
_HAVE_KERNELS = importlib.util.find_spec("dormouse_kernels") is not None

pytestmark = pytest.mark.skipif(
    not (_HAVE_FLA and _HAVE_KERNELS and torch.cuda.is_available()),
    reason="FLA parity needs CUDA, flash-linear-attention and dormouse_kernels",
)

#: One shipped chunk, a window of one chunk, two heads: the smallest real shape.
CHUNK, SEQ, HEADS, HEAD_DIM = 64, 64, 2, 8
#: fp32 Triton `tl.dot` (tf32 on Ampere+) against an fp64 reference over 64 steps.
ATOL = 2e-3


def inputs(seed: int) -> tuple[torch.Tensor, ...]:
    """`q, k, v, alpha [b, h, s, d]` and `beta [b, h, s]` in float64."""
    generator = torch.Generator().manual_seed(seed)
    shape = (2, HEADS, SEQ, HEAD_DIM)
    q = torch.randn(shape, generator=generator, dtype=torch.float64)
    k = torch.randn(shape, generator=generator, dtype=torch.float64)
    v = torch.randn(shape, generator=generator, dtype=torch.float64)
    alpha = torch.exp(
        -torch.nn.functional.softplus(torch.randn(shape, generator=generator, dtype=torch.float64))
    )
    beta = torch.sigmoid(torch.randn((2, HEADS, SEQ), generator=generator, dtype=torch.float64))
    return q, k, v, alpha, beta


def numpy_rule(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    """Eq. 1 in numpy float64: no torch line is shared with either backend."""
    q, k, v, alpha, beta = (
        tile.detach().cpu().numpy().astype(np.float64) for tile in (q, k, v, alpha, beta)
    )
    batch, heads, seq, width = q.shape
    state = np.zeros((batch, heads, width, width), dtype=np.float64)
    out = np.empty_like(q)
    for t in range(seq):
        kt, vt = k[:, :, t], v[:, :, t]
        step = beta[:, :, t][..., None, None]
        state = state * alpha[:, :, t][..., None]
        state = state - step * kt[..., None] * (kt[..., None, :] @ state)
        state = state + step * kt[..., None] * vt[..., None, :]
        out[:, :, t] = np.einsum("bhdv,bhd->bhv", state, q[:, :, t])
    return out, state


def torch_rule(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The same recurrence in torch float64, for autograd."""
    batch, heads, seq, width = q.shape
    state = q.new_zeros(batch, heads, width, width)
    out = []
    for t in range(seq):
        kt = k[:, :, t]
        step = beta[:, :, t].view(batch, heads, 1, 1)
        state = state * alpha[:, :, t].unsqueeze(-1)
        state = state - step * kt.unsqueeze(-1) * (kt.unsqueeze(-2) @ state)
        state = state + step * kt.unsqueeze(-1) * v[:, :, t].unsqueeze(-2)
        out.append(torch.einsum("bhdv,bhd->bhv", state, q[:, :, t]))
    return torch.stack(out, dim=2), state


def test_fla_matches_numpy_fp64_forward() -> None:
    from dormouse_kernels.engine.kda_fla import chunk_kda_fla

    base = inputs(0)
    got, got_state = chunk_kda_fla(*(tile.float().cuda() for tile in base), chunk=CHUNK)
    want, want_state = numpy_rule(*base)
    assert np.allclose(got.cpu().double().numpy(), want, atol=ATOL, rtol=ATOL)
    assert np.allclose(got_state.cpu().double().numpy(), want_state, atol=ATOL, rtol=ATOL)


def test_fla_gradients_match_the_fp64_recurrence() -> None:
    from dormouse_kernels.engine.kda_fla import chunk_kda_fla

    base = inputs(1)
    fla_inputs = [tile.float().cuda().requires_grad_(True) for tile in base]
    out, state = chunk_kda_fla(*fla_inputs, chunk=CHUNK)
    fla_grads = torch.autograd.grad(out.square().sum() + state.square().sum(), fla_inputs)

    ref_inputs = [tile.clone().requires_grad_(True) for tile in base]
    ref_out, ref_state = torch_rule(*ref_inputs)
    ref_grads = torch.autograd.grad(ref_out.square().sum() + ref_state.square().sum(), ref_inputs)

    for index, (got, want) in enumerate(zip(fla_grads, ref_grads, strict=True)):
        assert torch.allclose(got.cpu().double(), want, atol=10 * ATOL, rtol=10 * ATOL), index
