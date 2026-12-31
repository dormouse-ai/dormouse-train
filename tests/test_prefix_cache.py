"""The prefix cache resumes a prompt from a stored exact-prefix state.

A hit must be indistinguishable from a cold prefill: same last-position
logits (bit-for-bit on this CPU fixture, where both paths run the eager
kernels), same greedy continuation, and no state leaking from a different
prompt that merely shares a block. Eviction must hold the byte budget.
"""

from __future__ import annotations

import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.config import ModelConfig
from dormouse_train.model.decode import DecodeSession, PrefixCache
from dormouse_train.model.model import DormouseModel

VOCAB = 64
SEQ = 256


@pytest.fixture()
def model() -> DormouseModel:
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


def _greedy(session: DecodeSession, steps: int) -> list[int]:
    out: list[int] = []
    for _ in range(steps):
        out.append(int(session.token))
        session.step()
    return out


def test_cache_hit_logits_are_bit_identical_and_continue_the_same(model: DormouseModel) -> None:
    prompt = _ids(192)
    cold = DecodeSession(model, max_seq=SEQ)
    want = cold.prefill(prompt)[0, -1]

    cache = PrefixCache(max_bytes=1 << 24)
    first = DecodeSession(model, max_seq=SEQ)
    first_logits, first_hit = first.prefill_cached(prompt, cache)
    assert first_hit == 0
    assert torch.equal(first_logits[0, -1], want)

    second = DecodeSession(model, max_seq=SEQ)
    hit_logits, hit = second.prefill_cached(prompt, cache)
    assert hit == 128  # longest stored boundary strictly inside the prompt
    assert torch.equal(hit_logits[0, -1], want)
    assert int(second.pos) == 192
    assert _greedy(second, 16) == _greedy(cold, 16)


def test_a_shared_block_of_a_different_prompt_does_not_leak(model: DormouseModel) -> None:
    cache = PrefixCache(max_bytes=1 << 24)
    DecodeSession(model, max_seq=SEQ).prefill_cached(_ids(192), cache)

    divergent = _ids(192)
    divergent[0, 100] = (int(divergent[0, 100]) + 7) % VOCAB
    want_session = DecodeSession(model, max_seq=SEQ)
    want = want_session.prefill(divergent)[0, -1]

    got_session = DecodeSession(model, max_seq=SEQ)
    got_logits, hit = got_session.prefill_cached(divergent, cache)
    assert hit == 64  # only the first block is shared exact prefix
    assert torch.equal(got_logits[0, -1], want)
    assert _greedy(got_session, 16) == _greedy(want_session, 16)


def test_eviction_respects_the_byte_budget(model: DormouseModel) -> None:
    roomy = PrefixCache(max_bytes=1 << 24)
    DecodeSession(model, max_seq=SEQ).prefill_cached(_ids(192), roomy)
    budget = roomy.bytes_used
    assert budget > 0 and len(roomy) == 3  # boundaries at 64, 128, 192

    tight = PrefixCache(max_bytes=budget)
    DecodeSession(model, max_seq=SEQ).prefill_cached(_ids(192, start=11), tight)
    assert tight.bytes_used <= budget

    other = _ids(192, start=23)
    DecodeSession(model, max_seq=SEQ).prefill_cached(other, tight)
    assert tight.bytes_used <= budget
    _, hit = DecodeSession(model, max_seq=SEQ).prefill_cached(_ids(192, start=11), tight)
    assert hit == 0  # the first prompt's entries were evicted, not served stale


def test_a_cache_never_serves_another_models_state(model: DormouseModel) -> None:
    cache = PrefixCache(max_bytes=1 << 24)
    DecodeSession(model, max_seq=SEQ).prefill_cached(_ids(192), cache)

    torch.manual_seed(1)
    other = DormouseModel(
        ModelConfig(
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
    )
    other.eval()
    want = DecodeSession(other, max_seq=SEQ).prefill(_ids(192))[0, -1]
    got_logits, hit = DecodeSession(other, max_seq=SEQ).prefill_cached(_ids(192), cache)
    assert hit == 0
    assert torch.equal(got_logits[0, -1], want)


def test_cached_prefill_refuses_a_batch(model: DormouseModel) -> None:
    session = DecodeSession(model, max_seq=SEQ, batch=2)
    with pytest.raises(LoudError):
        session.prefill_cached(_ids(64).repeat(2, 1), PrefixCache(max_bytes=1 << 20))
