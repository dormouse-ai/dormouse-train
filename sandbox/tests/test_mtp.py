"""Multi-token prediction: shared head, shifted targets, separate-head fallback.

The numeric tests compare the fused path against a per-horizon reference built
from the same logits.
"""

from __future__ import annotations

import pytest
import torch
from dormouse_sandbox.mtp import MtpSpec, build_mtp, chunked_mtp_loss
from torch import nn
from torch.nn import functional as F


def reference(
    head: nn.Module,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    seq_len: int,
    horizons: int,
    mask: torch.Tensor | None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Per-horizon mean CE, each over the targets its own document can see."""
    log_probs = F.log_softmax(head(hidden), dim=-1)
    rows = hidden.shape[0]
    means: list[torch.Tensor] = []
    for shift in range(horizons):
        keep = torch.tensor(
            [i for i in range(rows) if i % seq_len + shift < seq_len],
            dtype=torch.long,
        )
        picked = log_probs[keep].gather(1, targets[keep + shift].unsqueeze(1)).squeeze(1)
        if mask is None:
            means.append(-picked.mean())
        else:
            picked = picked * mask[keep + shift]
            means.append(-picked.sum() / mask[keep + shift].sum())
    return torch.stack(means).mean(), means


def test_shared_head_scores_every_shift_on_the_same_logits() -> None:
    torch.manual_seed(0)
    head = nn.Linear(16, 23)
    hidden = torch.randn(3 * 6, 16)
    targets = torch.randint(0, 23, (3 * 6,))
    spec = MtpSpec(tokens=2, weights=(1.0, 1.0, 1.0))

    got, per_shift = chunked_mtp_loss(head, hidden, targets, seq_len=6, spec=spec, chunk=4)
    want, want_shift = reference(head, hidden, targets, seq_len=6, horizons=3, mask=None)

    assert float(got.detach()) == pytest.approx(float(want.detach()), abs=1e-6)
    assert per_shift == pytest.approx([float(value.detach()) for value in want_shift], abs=1e-6)


def test_mask_moves_with_the_target_not_with_the_hidden_row() -> None:
    torch.manual_seed(1)
    head = nn.Linear(12, 19)
    hidden = torch.randn(2 * 7, 12)
    targets = torch.randint(0, 19, (2 * 7,))
    mask = torch.ones(2 * 7)
    mask[[3, 5, 9, 10, 13]] = 0.0
    spec = MtpSpec(tokens=2, weights=(1.0, 1.0, 1.0))

    got, per_shift = chunked_mtp_loss(
        head, hidden, targets, seq_len=7, spec=spec, weights=mask, chunk=5
    )
    want, want_shift = reference(head, hidden, targets, seq_len=7, horizons=3, mask=mask)

    assert float(got.detach()) == pytest.approx(float(want.detach()), abs=1e-6)
    assert per_shift == pytest.approx([float(value.detach()) for value in want_shift], abs=1e-6)


def test_a_shift_never_reads_the_next_document() -> None:
    """A target stream whose documents differ: a crossing would score the wrong token."""
    torch.manual_seed(2)
    head = nn.Linear(8, 11)
    hidden = torch.randn(2 * 5, 8)
    targets = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    spec = MtpSpec(tokens=2, weights=(1.0, 1.0, 1.0))

    got, _ = chunked_mtp_loss(head, hidden, targets, seq_len=5, spec=spec)
    want, _ = reference(head, hidden, targets, seq_len=5, horizons=3, mask=None)

    assert float(got.detach()) == pytest.approx(float(want.detach()), abs=1e-6)


def test_separate_heads_score_each_horizon_with_decaying_weights() -> None:
    """The fallback: one untied head per horizon, weight 1, 1/2, 1/4, normalised."""
    torch.manual_seed(5)
    head = nn.Linear(16, 23)
    hidden = torch.randn(2 * 8, 16)
    targets = torch.randint(0, 23, (2 * 8,))
    spec = build_mtp(2, "separate")
    heads = nn.ModuleList(nn.Linear(16, 23) for _ in range(2))

    terms = [F.cross_entropy(head(hidden), targets)]
    for shift, extra in enumerate(heads, start=1):
        keep = torch.tensor([i for i in range(hidden.shape[0]) if i % 8 + shift < 8])
        terms.append(F.cross_entropy(extra(hidden[keep]), targets[keep + shift]))
    raw = [1.0, 0.5, 0.25]
    want = sum(weight * term for weight, term in zip(raw, terms, strict=True)) / sum(raw)

    got, _ = chunked_mtp_loss(head, hidden, targets, seq_len=8, spec=spec, extra_heads=heads)
    assert float(got.detach()) == pytest.approx(float(want.detach()), abs=1e-5)
    assert spec.normalized == pytest.approx((4 / 7, 2 / 7, 1 / 7))


def test_default_is_off_and_builds_no_weights() -> None:
    spec = build_mtp(0)
    assert spec.tokens == 0
    assert spec.weights == (1.0,)
    assert spec.normalized == (1.0,)
