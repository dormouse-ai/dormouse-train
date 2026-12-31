"""Decode session: prefill of any length, step parity, prefix cache ownership.

Ported from the M9 re-debug baseline (`prefill` tiled window plus exact-tail
recurrence) and extended to the integrated `PrefixCache` / `checkpoint_id`
contracts. The tiled KDA kernel refuses a forward whose length is not a
multiple of its chunk, so every full-forward comparison below either uses a
chunk-aligned prompt or a right-padded window read at the real last position
(causality makes the pads invisible there).
"""

from __future__ import annotations

import gc
import weakref
from typing import cast

import pytest
import torch
from dormouse_core.errors import LoudError
from torch import nn

from dormouse_train.config import ModelConfig
from dormouse_train.model.decode import DecodeSession, PrefixCache, _PrefixSnapshot
from dormouse_train.model.model import DormouseModel

VOCAB = 64
SEQ = 256
TILE = 64
BIG_BUDGET = 10**9


def _make_model(seed: int = 0) -> DormouseModel:
    """A tiny seeded model with one KDA block and one GQA block, chunk 64."""
    torch.manual_seed(seed)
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


@pytest.fixture()
def model() -> DormouseModel:
    return _make_model(0)


def _ids(length: int, start: int = 3) -> torch.Tensor:
    return (torch.arange(length) + start).view(1, -1) % VOCAB


def _snap64(model: DormouseModel) -> _PrefixSnapshot:
    """One real 64-token snapshot, used as the cache unit fixture."""
    session = DecodeSession(model, max_seq=SEQ)
    session.prefill(_ids(TILE))
    return session._snapshot(TILE)


def _padded_argmax(model: DormouseModel, hist: torch.Tensor) -> int:
    """Argmax of a full forward at the real last position, via a padded window."""
    n = int(hist.shape[1])
    padded_len = ((n + TILE - 1) // TILE) * TILE
    padded = torch.zeros(1, padded_len, dtype=torch.long)
    padded[:, :n] = hist
    with torch.no_grad():
        return int(model(padded)[0, n - 1].argmax())


# --------------------------------------------------------------- prefill (f9c)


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


@pytest.mark.parametrize("length", [65, 128])
def test_prefill_accepts_a_prompt_longer_than_one_kda_chunk(
    model: DormouseModel, length: int
) -> None:
    """Past one chunk the window runs whole and the tail steps; pos still lands."""
    session = DecodeSession(model, max_seq=SEQ)
    logits = session.prefill(_ids(length))

    assert logits.shape == (1, length, VOCAB)
    assert torch.isfinite(logits).all()
    assert int(session.pos) == length
    assert int(session.token) == int(logits[0, -1].argmax())


def test_a_64_token_prefill_is_still_the_single_forward(
    model: DormouseModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chunk-aligned prompt keeps the old path: one forward, bit-for-bit, no step."""
    stepped: list[int] = []
    original = DecodeSession._step

    def spy(self: DecodeSession) -> torch.Tensor:
        stepped.append(1)
        return cast(torch.Tensor, original(self))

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


def test_decode_step_matches_full_forward_argmax(model: DormouseModel) -> None:
    """Each greedy `step()` token equals the padded full-forward argmax, 8 deep."""
    session = DecodeSession(model, max_seq=SEQ)
    hist = _ids(16, start=5)
    session.prefill(hist)
    for _ in range(8):
        want = _padded_argmax(model, hist)
        assert int(session.token) == want
        logits = session.step()
        assert logits.shape == (1, 1, VOCAB)
        assert torch.isfinite(logits).all()
        hist = torch.cat([hist, torch.tensor([[want]])], dim=1)


# ------------------------------------------------------------ prefix cache


def test_decode_cache_cold_miss_then_warm_hit(model: DormouseModel) -> None:
    """Cold prefill misses and stores; an exact repeat returns cached last logits."""
    cache = PrefixCache(max_bytes=BIG_BUDGET)
    prompt = _ids(128)

    cold_session = DecodeSession(model, max_seq=SEQ)
    cold, cold_hit = cold_session.prefill_cached(prompt, cache)
    assert cold_hit == 0
    assert (cache.hits, cache.misses) == (0, 1)
    assert cold.shape == (1, 128, VOCAB)
    assert torch.isfinite(cold).all()
    assert int(cold_session.pos) == 128

    warm_session = DecodeSession(model, max_seq=SEQ)
    warm, warm_hit = warm_session.prefill_cached(prompt, cache)
    assert warm_hit == 128
    assert (cache.hits, cache.misses) == (1, 1)
    assert warm.shape == (1, 1, VOCAB)
    assert torch.isfinite(warm).all()
    assert int(warm_session.pos) == 128
    assert torch.equal(warm[0, -1], cold[0, -1])
    assert int(warm[0, -1].argmax()) == int(cold[0, -1].argmax())
    assert int(warm_session.token) == int(cold_session.token)


def test_decode_cache_eviction_drops_the_oldest_prefix(model: DormouseModel) -> None:
    """A budget holding exactly one snapshot evicts the first prefix, keeps the second."""
    snap = _snap64(model)
    cache = PrefixCache(max_bytes=snap.nbytes)
    cache.bind(model)
    key_a = b"A" * (TILE * 8)
    key_b = b"B" * (TILE * 8)

    cache.store(key_a, snap)
    assert len(cache) == 1
    cache.store(key_b, snap)

    assert len(cache) == 1
    assert cache.bytes_used == snap.nbytes
    assert cache.lookup(key_a + b"A" * (TILE * 8), 128) == (0, None)
    length, found = cache.lookup(key_b + b"B" * (TILE * 8), 128)
    assert length == TILE
    assert found is not None


def test_decode_cache_isolation_different_prefix_misses(model: DormouseModel) -> None:
    """A different raw prefix never hits, and the first prefix stays cached."""
    cache = PrefixCache(max_bytes=BIG_BUDGET)
    first = _ids(128, start=3)
    other = _ids(128, start=40)

    _, hit_first = DecodeSession(model, max_seq=SEQ).prefill_cached(first, cache)
    _, hit_other = DecodeSession(model, max_seq=SEQ).prefill_cached(other, cache)
    _, hit_again = DecodeSession(model, max_seq=SEQ).prefill_cached(first, cache)

    assert (hit_first, hit_other, hit_again) == (0, 0, 128)
    assert (cache.hits, cache.misses) == (1, 2)


def test_decode_cache_isolation_different_model_object_misses(model: DormouseModel) -> None:
    """Same checkpoint label on a new model object still misses: bind clears entries."""
    cache = PrefixCache(max_bytes=BIG_BUDGET)
    prompt = _ids(128)
    _, warm = DecodeSession(model, max_seq=SEQ, checkpoint_id="A").prefill_cached(prompt, cache)
    _, warm2 = DecodeSession(model, max_seq=SEQ, checkpoint_id="A").prefill_cached(prompt, cache)
    assert (warm, warm2) == (0, 128)

    other_model = _make_model(7)
    _, hit_other = DecodeSession(other_model, max_seq=SEQ, checkpoint_id="A").prefill_cached(
        prompt, cache
    )
    assert hit_other == 0
    assert cache.hits == 1


def test_decode_cache_refuses_batch_sequences(model: DormouseModel) -> None:
    """`prefill_cached` is single-sequence: batch on the session or the ids refuses."""
    cache = PrefixCache(max_bytes=BIG_BUDGET)
    prompt = _ids(128)

    with pytest.raises(LoudError, match="prefix cache carries one sequence"):
        DecodeSession(model, max_seq=SEQ, batch=2).prefill_cached(prompt, cache)
    with pytest.raises(LoudError, match="prefix cache carries one sequence"):
        DecodeSession(model, max_seq=SEQ).prefill_cached(prompt.repeat(2, 1), cache)


# ------------------------------------------------- checkpoint_id ownership


def test_decode_checkpoint_id_swap_misses_then_warms(model: DormouseModel) -> None:
    """Same model object, A then B: the swap drops the cache, B warms on its own."""
    cache = PrefixCache(max_bytes=BIG_BUDGET)
    prompt = _ids(128)

    sess_a = DecodeSession(model, max_seq=SEQ, checkpoint_id="A")
    _, hit_a_cold = sess_a.prefill_cached(prompt, cache)
    sess_a2 = DecodeSession(model, max_seq=SEQ, checkpoint_id="A")
    _, hit_a_warm = sess_a2.prefill_cached(prompt, cache)
    assert (hit_a_cold, hit_a_warm) == (0, 128)
    assert (cache.hits, cache.misses) == (1, 1)

    sess_b = DecodeSession(model, max_seq=SEQ, checkpoint_id="B")
    assert sess_a.checkpoint_id == "A"
    assert sess_b.checkpoint_id == "B"
    _, hit_b_cold = sess_b.prefill_cached(prompt, cache)
    assert hit_b_cold == 0
    assert (cache.hits, cache.misses) == (1, 2)

    sess_b2 = DecodeSession(model, max_seq=SEQ, checkpoint_id="B")
    _, hit_b_warm = sess_b2.prefill_cached(prompt, cache)
    assert hit_b_warm == 128
    assert (cache.hits, cache.misses) == (2, 2)


class _UnweakrefableOwner:
    """No `__weakref__` slot and no checkpoint label: the cache must refuse it."""

    __slots__ = ("label",)

    def __init__(self) -> None:
        self.label = "stub"


def test_decode_unweakrefable_owner_refused(model: DormouseModel) -> None:
    """An unweakrefable owner with no checkpoint_id: entries clear, store refuses, lookup misses."""
    stub = _UnweakrefableOwner()
    with pytest.raises(TypeError):
        weakref.ref(stub)
    assert getattr(stub, "checkpoint_id", None) is None

    snap = _snap64(model)
    cache = PrefixCache(max_bytes=BIG_BUDGET)
    cache.bind(model)
    key_a = b"A" * (TILE * 8)
    cache.store(key_a, snap)
    assert len(cache) == 1

    cache.bind(stub)
    assert len(cache) == 0
    cache.store(b"B" * (TILE * 8), snap)
    assert len(cache) == 0
    assert cache.lookup(b"B" * (64 * 8), 128) == (0, None)
    assert cache.lookup(key_a + b"A" * (TILE * 8), 128) == (0, None)
    assert cache.hits == 0


class _OwnerModule(nn.Module):
    """A plain `nn.Module`: weakrefable, freed by dropping the last reference."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 2)


def test_decode_freed_owner_lookup_misses_without_rebind(model: DormouseModel) -> None:
    """After the owner dies, `lookup` must miss, not hand back the stale snapshot.

    SAFE contract pinned here: owner identity is the weakref, so a dead ref
    means no live owner backs the entries. Fails on the integrated tree at
    time of writing (lookup returns the stale hit); see the manager report.
    """
    owner = _OwnerModule()
    owner_ref = weakref.ref(owner)
    snap = _snap64(model)
    cache = PrefixCache(max_bytes=BIG_BUDGET)
    cache.bind(owner)
    key = b"A" * (TILE * 8)
    cache.store(key, snap)
    alive_length, alive_snap = cache.lookup(key + b"A" * (TILE * 8), 128)
    assert (alive_length, alive_snap is not None) == (TILE, True)

    del owner
    gc.collect()
    assert owner_ref() is None

    length, found = cache.lookup(key + b"A" * (TILE * 8), 128)
    assert (length, found) == (0, None), "lookup hit a snapshot whose owner is freed"


def test_decode_freed_owner_rebind_misses_on_new_model() -> None:
    """Through `prefill_cached` the fresh model rebinds, clears, and misses (hit 0)."""
    cache = PrefixCache(max_bytes=BIG_BUDGET)
    prompt = _ids(128)
    first_model = _make_model(0)
    _, hit_first = DecodeSession(first_model, max_seq=SEQ, checkpoint_id="A").prefill_cached(
        prompt, cache
    )
    _, hit_warm = DecodeSession(first_model, max_seq=SEQ, checkpoint_id="A").prefill_cached(
        prompt, cache
    )
    assert (hit_first, hit_warm) == (0, 128)

    del first_model
    gc.collect()
    second_model = _make_model(11)
    _, hit_second = DecodeSession(second_model, max_seq=SEQ, checkpoint_id="A").prefill_cached(
        prompt, cache
    )
    assert hit_second == 0
    assert cache.hits == 1


# --------------------------------------------------------------- quantised KV


def _make_kv_model() -> DormouseModel:
    """A tiny model whose head_dim (32) tiles the KV scale group."""
    torch.manual_seed(0)
    config = ModelConfig(
        layers=2,
        d_model=64,
        n_heads=2,
        n_kv_heads=1,
        head_dim=32,
        d_ffn=64,
        vocab=VOCAB,
        seq_len=SEQ,
        attn_pattern=("kda", "gqa"),
        kda_chunk=64,
    )
    built = DormouseModel(config)
    built.eval()
    return built


def _decode_tail(session: DecodeSession, steps: int) -> torch.Tensor:
    return torch.cat([session.step() for _ in range(steps)], dim=1)


@pytest.mark.parametrize(
    ("mode", "bound"),
    [("int8", 1e-4), ("fp4", 2e-3), ("iso3", 5e-3), ("iso3k", 5e-4)],
)
def test_quantised_kv_matches_bf16_logits(mode: str, bound: float) -> None:
    """KV at int8/fp4/iso3 is a storage change: logits stay inside the codec bound.

    Measured on this fixture: int8 6.3e-5, fp4 9.7e-4, iso3 1.9e-3, iso3k 5.9e-5
    relative L2 (both far under the accepted nvfp4 activation bound 0.085-0.101);
    the greedy continuation agrees for 20 steps.
    """
    model = _make_kv_model()
    base = DecodeSession(model, max_seq=SEQ)
    quant = DecodeSession(model, max_seq=SEQ, kv_mode=mode)
    prompt = _ids(128)
    base.prefill(prompt)
    quant.prefill(prompt)
    want = _decode_tail(base, 20)
    got = _decode_tail(quant, 20)
    assert float((got - want).norm() / want.norm()) <= bound
    assert torch.equal(got.argmax(-1), want.argmax(-1))


def test_quantised_kv_refuses_a_head_dim_the_group_does_not_tile() -> None:
    """head_dim=8 has no group of 32; bf16 is the only KV mode there."""
    model = _make_model(0)
    with pytest.raises(LoudError, match="not tiled by 32"):
        DecodeSession(model, max_seq=SEQ, kv_mode="int8")
    with pytest.raises(LoudError, match="has no codec"):
        DecodeSession(model, max_seq=SEQ, kv_mode="int2")


def test_quantised_kv_prefix_cache_hit_recomputes_the_same_suffix() -> None:
    """A restored int8/fp4 snapshot is byte-identical state, so the suffix is exact."""
    model = _make_kv_model()
    prompt = _ids(128)
    for mode in ("int8", "fp4"):
        cache = PrefixCache(max_bytes=BIG_BUDGET)
        cold, _ = DecodeSession(model, max_seq=SEQ, kv_mode=mode).prefill_cached(prompt, cache)
        warm, hit = DecodeSession(model, max_seq=SEQ, kv_mode=mode).prefill_cached(prompt, cache)
        assert hit == 128
        assert torch.equal(warm[0, -1], cold[0, -1])


def test_quantised_kv_snapshot_is_smaller() -> None:
    """The stored KV shrinks: bf16 > int8 > fp4; iso3 < bf16, iso3k between them."""
    model = _make_kv_model()
    sizes: dict[str, int] = {}
    for mode in ("bf16", "int8", "fp4", "iso3", "iso3k"):
        session = DecodeSession(model, max_seq=SEQ, kv_mode=mode)
        session.prefill(_ids(64))
        sizes[mode] = session._snapshot(64).nbytes
    assert sizes["int8"] < sizes["bf16"]
    assert sizes["fp4"] < sizes["int8"]
    assert sizes["iso3"] < sizes["bf16"]
    assert sizes["iso3k"] < sizes["bf16"]
    assert sizes["iso3k"] > sizes["iso3"]


@pytest.mark.parametrize(
    ("kwargs", "mode"),
    [
        ({"kv_bits": 3}, "iso3"),
        ({"kv_quant": "iso3"}, "iso3"),
        ({"kv_quant": "iso3", "k_only": True}, "iso3k"),
        ({"kv_bits": 3, "k_only": True}, "iso3k"),
    ],
)
def test_kv_quantisation_selector_aliases(kwargs: dict[str, object], mode: str) -> None:
    session = DecodeSession(_make_kv_model(), max_seq=SEQ, **kwargs)
    assert session.kv_mode == mode


def test_iso3_kv_mode_refusals() -> None:
    model = _make_kv_model()
    with pytest.raises(LoudError, match="has no codec"):
        DecodeSession(model, max_seq=SEQ, kv_bits=4)
    with pytest.raises(LoudError, match="conflicts"):
        DecodeSession(model, max_seq=SEQ, kv_mode="fp4", kv_bits=3)
    with pytest.raises(LoudError, match="K-only"):
        DecodeSession(model, max_seq=SEQ, kv_mode="bf16", k_only=True)


def test_iso3_deferred_prefill_k_quantises_on_cache_write() -> None:
    """Prefill K is held at model precision until the first cache write/flush."""
    model = _make_kv_model()
    session = DecodeSession(model, max_seq=SEQ, kv_mode="iso3")
    st = next(s for s in session.states[0] if hasattr(s, "k_deferred"))
    k = torch.randn(1, 1, 64, 32)
    v = torch.randn(1, 1, 64, 32)
    st.write_range(64, k, v)
    assert st.k_deferred is not None and st.k_deferred.dtype == torch.float32
    assert torch.equal(st.k_deferred, k)
    st.write(torch.tensor([64]), k[:, :, :1], v[:, :, :1])
    assert st.k_deferred is None
    k_all, v_all = st.read()
    assert float((k_all[0, 0, :64] - k[0, 0]).norm() / k[0, 0].norm()) < 0.3
    assert k_all.shape == (1, 1, SEQ, 32) and v_all.shape == (1, 1, SEQ, 32)
    # A prefill session flushes its deferred K before returning.
    live = DecodeSession(model, max_seq=SEQ, kv_mode="iso3")
    live.prefill(_ids(64))
    gqa_states = [s for s in live.states[0] if hasattr(s, "k_deferred")]
    assert gqa_states and all(s.k_deferred is None for s in gqa_states)


def test_iso3_kv_prefix_cache_hit_recomputes_the_same_suffix() -> None:
    """A restored iso3/iso3k snapshot is byte-identical state, so the suffix is exact."""
    model = _make_kv_model()
    prompt = _ids(128)
    for mode in ("iso3", "iso3k"):
        cache = PrefixCache(max_bytes=BIG_BUDGET)
        cold, _ = DecodeSession(model, max_seq=SEQ, kv_mode=mode).prefill_cached(prompt, cache)
        warm, hit = DecodeSession(model, max_seq=SEQ, kv_mode=mode).prefill_cached(prompt, cache)
        assert hit == 128
        assert torch.equal(warm[0, -1], cold[0, -1])


def test_attnres_decode_prefill_and_step_match_full_forward() -> None:
    """AttnRes prelude/loop/coda depth mixes run in decode, not the plain stack."""
    torch.manual_seed(0)
    config = ModelConfig(
        layers=4,
        d_model=16,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ffn=32,
        vocab=VOCAB,
        seq_len=SEQ,
        attn_pattern=("kda", "gqa", "kda", "gqa"),
        kda_chunk=64,
        loop_passes=1,
        attnres=True,
        loop_start_frac=0.25,
        loop_end_frac=0.75,
    )
    model = DormouseModel(config)
    model.eval()
    prompt = _ids(TILE)
    with torch.no_grad():
        want = model(prompt)
    session = DecodeSession(model, max_seq=SEQ)
    got = session.prefill(prompt)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)
    history = prompt[0].tolist()
    for _ in range(3):
        token = int(session.token[0, 0])
        history.append(token)
        padded_len = ((len(history) + TILE - 1) // TILE) * TILE
        padded = torch.zeros(1, padded_len, dtype=torch.long)
        padded[0, : len(history)] = torch.tensor(history, dtype=torch.long)
        with torch.no_grad():
            ref = model(padded)[0, len(history) - 1]
        step = session.step()[0, 0]
        assert torch.allclose(step, ref, atol=1e-3, rtol=1e-3)
        assert int(step.argmax()) == int(ref.argmax())
