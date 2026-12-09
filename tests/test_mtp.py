"""Multi-token prediction: shared head, shifted targets, honest reporting.

The numeric tests compare the fused path against a per-horizon reference built
from the same logits. The mechanism tests check the two failure modes this
project has paid for: an enabled flag with a zero counter, and a combination the
loss cannot score but the loader accepts anyway.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
from dormouse_core.counters import Counters, MissingReport
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F

from dormouse_train.config import ModelConfig
from dormouse_train.model.loss import chunked_loss
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.mtp import MtpSpec, build_mtp, chunked_mtp_loss

BASE = ModelConfig(
    layers=1,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=64,
    seq_len=8,
)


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


def test_eval_scores_next_token_only() -> None:
    """Held-out BPB must be the ordinary CE, or two arms report different objectives."""
    torch.manual_seed(3)
    model = DormouseModel(dataclasses.replace(BASE, mtp_tokens=2))
    x = torch.randint(0, BASE.vocab, (2, BASE.seq_len))
    y = torch.randint(0, BASE.vocab, (2, BASE.seq_len))
    model.eval()

    got = float(model.loss(x, y).detach())
    want = float(
        chunked_loss(
            model.head,
            model._hidden(x).reshape(-1, BASE.d_model),
            y.reshape(-1),
        ).detach()
    )

    assert got == pytest.approx(want, abs=1e-6)
    assert model.last_mtp_losses == []


def test_mtp_counter_zero_with_horizons_raises_and_then_fires() -> None:
    counters = Counters()
    counters.enable("mtp", counter="mtp_steps")
    with pytest.raises(MissingReport, match="mtp"):
        counters.check()

    torch.manual_seed(4)
    model = DormouseModel(dataclasses.replace(BASE, mtp_tokens=2))
    x = torch.randint(0, BASE.vocab, (2, BASE.seq_len))
    y = torch.randint(0, BASE.vocab, (2, BASE.seq_len))
    model.loss(x, y, counters=counters)

    assert counters.counts["mtp_steps"] == 1
    counters.check()
    assert len(model.last_mtp_losses) == 3


def test_separate_heads_score_each_horizon_with_decaying_weights() -> None:
    """The fallback: one untied head per horizon, weight 1, 1/2, 1/4, normalised."""
    torch.manual_seed(5)
    config = dataclasses.replace(BASE, mtp_tokens=2, mtp_mode="separate")
    model = DormouseModel(config)
    x = torch.randint(0, BASE.vocab, (2, BASE.seq_len))
    y = torch.randint(0, BASE.vocab, (2, BASE.seq_len))
    hidden = model._hidden(x).reshape(-1, BASE.d_model)

    terms = [F.cross_entropy(model.head(hidden), y.reshape(-1))]
    assert model.mtp_heads is not None
    for shift, extra in enumerate(model.mtp_heads, start=1):
        keep = torch.tensor(
            [i for i in range(hidden.shape[0]) if i % BASE.seq_len + shift < BASE.seq_len]
        )
        terms.append(F.cross_entropy(extra(hidden[keep]), y.reshape(-1)[keep + shift]))
    raw = [1.0, 0.5, 0.25]
    want = sum(weight * term for weight, term in zip(raw, terms, strict=True)) / sum(raw)

    got = model.loss(x, y)
    assert float(got.detach()) == pytest.approx(float(want.detach()), abs=1e-5)
    assert model.mtp.normalized == pytest.approx((4 / 7, 2 / 7, 1 / 7))
    assert all(extra.weight is not model.embed.weight for extra in model.mtp_heads)


@pytest.mark.parametrize(
    "change",
    [
        {"patch_size": 2},
        {"sleep_chunks": 2},
        {"loop_passes": 2, "loop_stagger": True},
        {"token_merge_ratio": 0.1},
        {"loop_passes": 2, "loop_scan": True},
        {"mtp_tokens": 8},
        {"mtp_tokens": -1},
        {"mtp_mode": "bogus"},
    ],
)
def test_unsupported_combinations_refuse_instead_of_ignoring_the_flag(
    change: dict[str, object],
) -> None:
    base = dataclasses.replace(BASE, mtp_tokens=2)
    config = dataclasses.replace(base, **change)
    with pytest.raises(LoudError, match="mtp"):
        DormouseModel(config)


def test_default_is_off_and_builds_no_weights() -> None:
    spec = build_mtp(BASE)
    assert spec.tokens == 0
    assert spec.weights == (1.0,)
    assert spec.normalized == (1.0,)
