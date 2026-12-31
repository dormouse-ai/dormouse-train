"""Fused chunk CE (`loss.chunk_ce`) vs ATen cross-entropy: values and gradients.

The fused path never materialises fp32 logits; on CPU it runs the same algebra
(`logsumexp - target logit`, softmax-minus-one-hot backward) in fp32, so parity
against `F.cross_entropy` must hold to fp32 rounding on every shape — including
vocab sizes that do not tile the kernel block.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from dormouse_train.model.loss import chunk_ce, chunked_loss


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


@pytest.mark.parametrize("rows,vocab", [(1, 2), (7, 1000), (64, 257), (33, 4097)])
def test_chunk_ce_matches_cross_entropy(rows: int, vocab: int) -> None:
    gen = torch.Generator().manual_seed(11)
    logits = torch.randn(rows, vocab, generator=gen, requires_grad=True)
    targets = torch.randint(0, vocab, (rows,), generator=gen)
    want_logits = logits.detach().clone().requires_grad_(True)

    got = chunk_ce(logits, targets)
    want = F.cross_entropy(want_logits, targets, reduction="none")

    assert _rel(got, want) <= 1e-6
    got.sum().backward()
    want.sum().backward()
    assert _rel(logits.grad, want_logits.grad) <= 1e-6


def test_chunk_ce_bf16_autocast_shape_parity() -> None:
    """bf16 logits through the torch formulation stay finite and close to fp32 CE."""
    gen = torch.Generator().manual_seed(3)
    logits32 = torch.randn(16, 512, generator=gen)
    targets = torch.randint(0, 512, (16,), generator=gen)
    logits = logits32.to(torch.bfloat16).requires_grad_(True)
    got = chunk_ce(logits, targets)
    want = F.cross_entropy(logits32, targets, reduction="none")
    assert got.dtype == torch.float32
    assert _rel(got.detach(), want) <= 2e-3
    got.sum().backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="streaming CE kernels are CUDA")
def test_chunk_ce_cuda_grads_match_cross_entropy() -> None:
    """bf16 logits: fused kernel grads vs the fp32-cast ATen path, expanded grad_ce included.

    `.sum().backward()` delivers a stride-0 `grad_ce`; the kernel must not assume
    stride 1 (regression: rows past the first read garbage scale factors).
    """
    gen = torch.Generator(device="cuda").manual_seed(9)
    logits = (torch.randn(33, 4097, generator=gen, device="cuda") * 2).to(torch.bfloat16)
    targets = torch.randint(0, 4097, (33,), generator=gen, device="cuda")
    got_logits = logits.clone().requires_grad_(True)
    got = chunk_ce(got_logits, targets)
    got.sum().backward()
    want_logits = logits.clone().requires_grad_(True)
    want = F.cross_entropy(want_logits.float(), targets, reduction="none")
    want.sum().backward()
    assert _rel(got.detach(), want.detach()) <= 1e-5
    assert _rel(got_logits.grad, want_logits.grad.to(torch.bfloat16)) <= 1e-3


def test_chunked_loss_parity_with_weights() -> None:
    torch.manual_seed(5)
    head = nn.Linear(32, 257)
    hidden = torch.randn(300, 32, requires_grad=True)
    targets = torch.randint(0, 257, (300,))
    weights = (torch.rand(300) > 0.4).float()

    got = chunked_loss(head, hidden, targets, weights=weights, chunk=64)
    got.backward()
    grad_got = hidden.grad.clone()

    hidden.grad = None
    logits = head(hidden)
    want = (F.cross_entropy(logits, targets, reduction="none") * weights).sum() / weights.sum()
    want.backward()

    assert _rel(got.detach(), want.detach()) <= 1e-6
    assert _rel(grad_got, hidden.grad) <= 1e-6
