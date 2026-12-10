"""Prefill accepts any prompt length: the KDA kernel tiles, a short prompt must not refuse.

The bug was that `DecodeSession.prefill` ran one KDA call over the whole prompt and the
kernel refuses a length that is not a multiple of its chunk, so a 2-4 token greeting raised
`LoudError`. The fix keeps the tiled forward for a chunk-aligned prompt, and runs the
leftover tokens through the exact single-position recurrence, so no pad id ever enters the
carried state.
"""

from __future__ import annotations

import pytest
import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.decode import DecodeSession
from dormouse_train.model.model import DormouseModel

VOCAB = 64
SEQ = 256


@pytest.fixture()
def model() -> DormouseModel:
    """A tiny seeded model with one KDA block and one GQA block, chunk 64."""
    torch.manual_seed(0)
    config = ModelConfig(
        layers=2,
        d_model=16,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ffn=32,
        vocab=VOCAB,
        seq_len=SEQ,
        attn_pattern=("kda", "gqa"),
        kda_chunk=64,
    )
    built = DormouseModel(config)
    built.eval()
    return built


def _ids(length: int, start: int = 3) -> torch.Tensor:
    return (torch.arange(length) + start).view(1, -1) % VOCAB


@pytest.mark.parametrize("length", [1, 4, 30, 63, 64])
def test_prefill_accepts_a_prompt_shorter_than_one_kda_chunk(
    model: DormouseModel, length: int
) -> None:
    """1, 4, 30, 63 and 64 tokens all prefill and leave a next position."""
    session = DecodeSession(model, max_seq=SEQ)
    logits = session.prefill(_ids(length))

    assert logits.shape == (1, length, VOCAB)
    assert torch.isfinite(logits).all()
    assert int(session.pos) == length
    assert 0 <= int(session.token) < VOCAB


def test_a_64_token_prefill_is_still_the_single_forward(
    model: DormouseModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chunk-aligned prompt keeps the old path: one forward, bit-for-bit, no step."""
    stepped: list[int] = []
    original = DecodeSession._step

    def spy(self: DecodeSession) -> torch.Tensor:
        stepped.append(1)
        return original(self)

    monkeypatch.setattr(DecodeSession, "_step", spy)
    ids = _ids(64)
    logits = DecodeSession(model, max_seq=SEQ).prefill(ids)

    assert stepped == []
    with torch.no_grad():
        assert torch.equal(logits, model(ids))


def test_the_leftover_tail_is_the_same_recurrence_as_a_tiled_window(
    model: DormouseModel,
) -> None:
    """Position 62 of a 63-token prompt equals position 62 of the 64-token chunk.

    The tiled window holds one pad token at position 63; causal attention and the KDA
    carry only read backwards, so the real position must not move.
    """
    ids = _ids(64)
    short = DecodeSession(model, max_seq=SEQ).prefill(ids[:, :63])
    full = DecodeSession(model, max_seq=SEQ).prefill(ids)

    assert torch.allclose(short[0, -1], full[0, 62], atol=1e-6)
    assert int(short[0, -1].argmax()) == int(full[0, 62].argmax())


def test_a_short_prompt_continues_like_the_same_prompt_in_a_64_token_window(
    model: DormouseModel,
) -> None:
    """The short path and a right-padded 64-token window read the same next token.

    Causality makes the logits at the real last position invariant to the pads. The
    padded window's *carried* state is not reused: `prefill` never feeds a pad id through
    the recurrence, so the short session continues from the true 4-token state. On this
    fixed fixture the greedy continuation also stays equal for eight steps.
    """
    prompt = _ids(4, start=5)
    short = DecodeSession(model, max_seq=SEQ)
    short_logits = short.prefill(prompt)

    padded_ids = torch.cat([prompt, torch.zeros(1, 60, dtype=torch.long)], dim=1)
    padded = DecodeSession(model, max_seq=SEQ)
    padded_logits = padded.prefill(padded_ids)

    assert torch.allclose(short_logits[0, -1], padded_logits[0, 3], atol=1e-5)
    assert int(short.token) == int(padded_logits[0, 3].argmax())

    # Rebase the padded session onto the real prefix, as a caller that sliced the logits
    # would, and compare the greedy continuations.
    padded.token.copy_(padded_logits[:, 3].argmax(-1).view(1, 1))
    padded.pos.fill_(4)
    for _ in range(8):
        assert int(short.token) == int(padded.token)
        short.step()
        padded.step()
