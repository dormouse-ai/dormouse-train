"""Wave1b M9 fixes: stale-cache invalidation, atomic restore, handler validation.

Accepted limitations (report-only, no behavior change): a NaN/Inf KV tail beyond
the restored length propagates; the byte budget counts state tensors only (entry
keys and token tensors excluded); a found-but-unrestorable snapshot is retained
and counts as a miss with no shorter-prefix retry; a `store()` before the first
`bind()` survives that bind; `prefill_cached` returns full-sequence logits on a
miss and suffix-only logits on a hit; cache keys assume int64 token ids.

Pre-fix probe numbers (integrated tree, tiny 2-layer GQA, prompt 130):
same-object `mul_(0.37)` weight swap with no checkpoint_id change served a stale
hit=128, maxdiff 0.00177 vs a cold run on the new weights and 5.37 vs the old
output (audit probe on the wt branch: 0.0018 / 4.85). Changing `checkpoint_id`
after the session was built was likewise invisible (hit=128) because the session
froze the id in `__init__`.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.config import ModelConfig
from dormouse_train.model.decode import DecodeSession, PrefixCache, _PrefixSnapshot
from dormouse_train.model.model import DormouseModel
from dormouse_train.tools.serve_openai import Reply, chat_completion

torch.set_num_threads(2)


def _gqa(**kw: object) -> DormouseModel:
    cfg = ModelConfig(
        layers=2,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=128,
        seq_len=256,
        attn_pattern=("gqa", "gqa"),
        **kw,  # type: ignore[arg-type]
    )
    return DormouseModel(cfg).eval()


def _prompt(seed: int = 0, n: int = 130) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 128, (1, n), generator=gen)


def _maxdiff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


# ----------------------------------------------------------------- stale cache


def test_swap_without_checkpoint_change_needs_explicit_invalidate() -> None:
    torch.manual_seed(0)
    model = _gqa()
    model.checkpoint_id = "ckpt-a"
    session = DecodeSession(model, max_seq=256)
    cache = PrefixCache(max_bytes=10**9, block=64)
    prompt = _prompt()
    with torch.no_grad():
        _, hit = session.prefill_cached(prompt, cache)
        assert hit == 0
        _, hit = session.prefill_cached(prompt, cache)
        assert hit == 128  # cache is live before the swap
        for param in model.parameters():
            param.mul_(0.37)  # in-place swap, checkpoint_id unchanged
        stale, hit = session.prefill_cached(prompt, cache)
        assert hit == 128  # the hole: stale KV still served
        cold = DecodeSession(model, max_seq=256).prefill(prompt)
        assert _maxdiff(cold[:, hit:], stale) > 1e-3  # stale really diverges
        hits, misses = cache.hits, cache.misses
        session.invalidate_cache(cache)
        assert (cache.hits, cache.misses) == (hits, misses)  # counters preserved
        assert len(cache) == 0 and cache.bytes_used == 0
        fresh, hit = session.prefill_cached(prompt, cache)
        assert hit == 0  # detected via explicit invalidate()
        assert _maxdiff(cold, fresh) < 1e-4


def test_swap_with_checkpoint_change_after_session_init_is_detected() -> None:
    torch.manual_seed(0)
    model = _gqa()
    model.checkpoint_id = "ckpt-a"
    session = DecodeSession(model, max_seq=256)
    cache = PrefixCache(max_bytes=10**9, block=64)
    prompt = _prompt()
    with torch.no_grad():
        session.prefill_cached(prompt, cache)
        _, hit = session.prefill_cached(prompt, cache)
        assert hit == 128
        for param in model.parameters():
            param.mul_(0.37)
        model.checkpoint_id = "ckpt-b"  # loader ran after session construction
        fresh, hit = session.prefill_cached(prompt, cache)
        assert hit == 0  # bind() saw the new id and cleared entries
        assert session.checkpoint_id == "ckpt-b"
        cold = DecodeSession(model, max_seq=256).prefill(prompt)
        assert _maxdiff(cold, fresh) < 1e-4


def test_invalidate_on_empty_cache_is_a_noop() -> None:
    cache = PrefixCache(max_bytes=10**6)
    cache.invalidate()
    assert len(cache) == 0 and cache.bytes_used == 0
    assert (cache.hits, cache.misses) == (0, 0)


# ---------------------------------------------------------------- atomic restore


def _poisoned_token_cache(
    model: DormouseModel, prompt: torch.Tensor, bad_token: torch.Tensor
) -> tuple[DecodeSession, PrefixCache, bytes]:
    session = DecodeSession(model, max_seq=256)
    cache = PrefixCache(max_bytes=10**9, block=64)
    with torch.no_grad():
        session.prefill_cached(prompt, cache)
    key = prompt.cpu().numpy().tobytes()[: 128 * 8]
    snap = cache._entries[key]
    rows = [[(a.clone(), b.clone()) for (a, b) in row] for row in snap.states]
    cache.store(key, _PrefixSnapshot(rows, bad_token))
    return session, cache, key


@pytest.mark.parametrize(
    "bad_token",
    [
        torch.zeros(2, 1, dtype=torch.long),  # wrong shape (audit probe)
        torch.zeros(1, 1, dtype=torch.float32),  # wrong dtype
    ],
)
def test_bad_token_restore_refused_without_mutation(bad_token: torch.Tensor) -> None:
    torch.manual_seed(0)
    model = _gqa()
    prompt = _prompt()
    session, cache, key = _poisoned_token_cache(model, prompt, bad_token)
    snap = cache._entries[key]
    before = (
        [(st.k.clone(), st.v.clone()) for row in session.states for st in row],
        int(session.pos),
        session.token.clone(),
    )
    assert session._restore(snap, 128) is False
    flat = [st for row in session.states for st in row]
    assert all(
        torch.equal(a, st.k) and torch.equal(b, st.v)
        for (a, b), st in zip(before[0], flat, strict=True)
    )
    assert int(session.pos) == before[1]
    assert torch.equal(session.token, before[2])
    # Through the public path: no exception, miss counted, hits unchanged.
    hits, misses = cache.hits, cache.misses
    with torch.no_grad():
        out, hit = session.prefill_cached(prompt, cache)
        cold = DecodeSession(model, max_seq=256).prefill(prompt)
    assert hit == 0
    assert cache.hits == hits
    assert cache.misses == misses + 1
    assert _maxdiff(cold, out) < 1e-4


# -------------------------------------------------------------- chat_completion


class _CountingReply:
    def __init__(self) -> None:
        self.calls = 0

    def model(self, ids: list[int], stop_ids: Any = None, **kw: Any) -> list[int]:
        self.calls += 1
        return [7, 8, 9]


def _reply() -> tuple[Reply, _CountingReply]:
    counter = _CountingReply()
    return Reply(counter.model, [], 10), counter  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "prompt",
    [
        "abc",  # str
        123,  # bare int
        None,  # explicit None
        [float("inf")],  # inf element
        [-1],  # negative
        [],  # empty
        [True],  # bool element
        [1.0],  # float element
        [1, "x"],  # str element
        {"a": 1},  # dict
    ],
)
def test_chat_completion_rejects_bad_prompt_ids_before_generation(prompt: object) -> None:
    reply, counter = _reply()
    with pytest.raises(LoudError):
        chat_completion({"prompt_ids": prompt}, reply)
    assert counter.calls == 0


def test_chat_completion_rejects_missing_prompt_ids() -> None:
    reply, counter = _reply()
    with pytest.raises(LoudError):
        chat_completion({}, reply)
    assert counter.calls == 0


@pytest.mark.parametrize("cap", [float("inf"), "x", -3, True, 1.5])
def test_chat_completion_rejects_bad_cap_before_generation(cap: object) -> None:
    reply, counter = _reply()
    with pytest.raises(LoudError):
        chat_completion({"prompt_ids": [1, 2], "max_tokens": cap}, reply)
    assert counter.calls == 0


@pytest.mark.parametrize("temperature", [None, "hot", float("inf"), True])
def test_chat_completion_rejects_bad_temperature_before_generation(temperature: object) -> None:
    reply, counter = _reply()
    with pytest.raises(LoudError):
        chat_completion({"prompt_ids": [1, 2], "temperature": temperature}, reply)
    assert counter.calls == 0


@pytest.mark.parametrize("bad_request", [None, [1, 2], "x"])
def test_chat_completion_rejects_non_dict_request(bad_request: object) -> None:
    reply, counter = _reply()
    with pytest.raises(LoudError):
        chat_completion(bad_request, reply)  # type: ignore[arg-type]
    assert counter.calls == 0


def test_chat_completion_valid_path_unchanged() -> None:
    reply, counter = _reply()
    body = chat_completion({"prompt_ids": (1, 2), "max_tokens": 2}, reply, created=42)
    assert counter.calls == 1
    assert body["id"] == "chatcmpl-42"
    assert body["usage"] == {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4}
    assert body["choices"][0]["finish_reason"] == "length"
    body = chat_completion({"prompt_ids": [5]}, reply, created=43)
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["prompt_tokens"] == 1


# ----------------------------------------------------------------------- scratch


def test_scratch_multiple_passes_plain_prefill_refused() -> None:
    torch.manual_seed(0)
    model = _gqa(scratch_cells=2, loop_passes=3)
    session = DecodeSession(model, max_seq=256)
    with torch.no_grad(), pytest.raises(LoudError, match="scratchpad"):
        session.prefill(_prompt(n=20))


def test_scratch_single_pass_prefill_unchanged() -> None:
    torch.manual_seed(0)
    model = _gqa(scratch_cells=2, loop_passes=1)
    prompt = _prompt(n=20)
    with torch.no_grad():
        got = DecodeSession(model, max_seq=256).prefill(prompt)
        want = model(prompt)
    assert torch.allclose(got, want, atol=1e-6)


def test_scratch_prefill_cached_still_refused() -> None:
    torch.manual_seed(0)
    model = _gqa(scratch_cells=2, loop_passes=3)
    session = DecodeSession(model, max_seq=256)
    with torch.no_grad(), pytest.raises(LoudError, match="scratchpad"):
        session.prefill_cached(_prompt(n=20), PrefixCache(max_bytes=10**6))
